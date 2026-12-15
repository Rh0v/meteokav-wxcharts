"""
charts/pace/sitecustomize.py - KEEPS THE GENERATORS UNDER A PROVIDER'S REQUEST LIMIT (2026-12-07) AND LETS THEM WAIT FOR
A FILE THE PROVIDER IS STILL WRITING (2026-12-15).

WHY: NOMADS allows about 120 requests a minute per address and answers above it with "302" (a temporary block). The
owner's NOAA generator spaces its byte-range requests only 0.18 s apart (~330 a minute): the first full HGEFS build on
GitHub got blocked at +192 h and failed. We stay under the limit - we never work around it. gen/ stays verbatim (it is
replaced as a whole when the owner sends a new version), so the pacing lives OUTSIDE it: build.py puts this folder on
the generator's PYTHONPATH, Python imports `sitecustomize` at start-up, and every requests.Session request to a PACED
host waits until its minimum gap since the previous one has passed (one lock per process: the generators download in
their main process only; their drawing workers never reach a paced host).

LATE FILES (2026-12-15, owner: "apply this fix ... careful to not break anything else"): the check (sources.ready_files)
calls a run complete when its LAST step is out, but a provider does not always write in step order. Seen on 15 Dec:
HGEFS 00Z f000 .spr.grib2 = 404 on NOMADS at 06:46 while its .idx and f240 were out; IFS-ENS 06Z 132 h -ef.grib2 = 404
on the Google mirror at 14:17 while that mirror already served its .index. Both generators stop at their first 404, so
the run failed and reached the site ~20-25 min late (the next kick rebuilt it). Now a GET of a DATA FILE OF THE RUN BEING
BUILT that answers 404 is asked again every LATE_POLL_S until the file is there, for at most LATE_WAIT_S per process
(from its first such 404; after that a 404 passes straight through = the old failure). Only for the generators build.py
names in its LATE table (env WXCHARTS_LATE_RUN = the run, WXCHARTS_LATE_EXT = the file endings): those whose data files
have no fallback. Never touched: HEAD probes, other runs' or other files' URLs (the IFS-ENS generator's .index lookups
expect a 404 to move on to the next mirror), every other generator (the AIFS / IFS HRES ones already try all three
ECMWF mirrors in rounds; the Met Office and ICON-EU ones treat some missing files as normal). No request is added while
every file is there; a waiting request still goes through the pacing.
"""

import os
import sys
import threading
import time
from urllib.parse import urlsplit

# host -> minimum seconds between two requests: NOMADS 0.6 s = 100 a minute (the old pipeline's spacing, under 120)
PACED = {"nomads.ncep.noaa.gov": 0.6}
# a late data file: ask again every LATE_POLL_S, for at most LATE_WAIT_S per process (both seen late files of 15 Dec
# were there by the rebuild ~15-25 min after the 404; a job's limit is 180 min)
LATE_POLL_S = 60
LATE_WAIT_S = 1200


def _late_config() -> tuple[str, str, tuple[str, ...]] | None:
    """(yyyymmdd, cc, file endings) from build.py's env, or None = no waiting for this generator"""
    run = os.environ.get("WXCHARTS_LATE_RUN", "")
    exts = tuple(e for e in os.environ.get("WXCHARTS_LATE_EXT", "").split(",") if e)
    if len(run) != 10 or not run.isdigit() or not exts:
        return None
    return run[:8], run[8:], exts


def _is_late_file(method: str, url: str, cfg: tuple[str, str, tuple[str, ...]]) -> bool:
    """a GET of one of the run's data files: NOMADS <model>.<yyyymmdd>/<cc>/..., ECMWF <yyyymmdd>/<cc>z/..."""
    if str(method).upper() != "GET":
        return False
    ymd, cc, exts = cfg
    path = urlsplit(url).path
    return path.endswith(exts) and ymd in path and (f"/{cc}/" in path or f"/{cc}z/" in path)


def _install() -> None:
    try:
        import requests
    except Exception:          # a process without requests has nothing to pace
        return
    orig = requests.Session.request
    if getattr(orig, "_paced", False):
        return
    lock = threading.Lock()
    last: dict[str, float] = {}
    late = _late_config()
    late_lock = threading.Lock()
    late_state: dict[str, float] = {}      # "deadline": monotonic time the waiting ends for this process

    def paced(self, method, url, *args, **kwargs):
        host = urlsplit(str(url)).hostname or ""
        gap = PACED.get(host)
        if gap:
            with lock:
                wait = last.get(host, 0.0) + gap - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                last[host] = time.monotonic()
        return orig(self, method, url, *args, **kwargs)

    def wait_late(self, method, url, resp, args, kwargs):
        with late_lock:
            deadline = late_state.setdefault("deadline", time.monotonic() + LATE_WAIT_S)
        t0 = time.monotonic()
        while resp.status_code == 404 and time.monotonic() < deadline:
            left = deadline - time.monotonic()
            print(f"[late file] 404 {url} - the provider may still be writing it; again in {LATE_POLL_S} s "
                  f"({left / 60:.0f} min of waiting left)", file=sys.stderr, flush=True)
            resp.close()
            time.sleep(min(LATE_POLL_S, max(left, 1.0)))
            resp = paced(self, method, url, *args, **kwargs)
        if resp.status_code != 404:
            print(f"[late file] {url} arrived after {time.monotonic() - t0:.0f} s", file=sys.stderr, flush=True)
        return resp

    def request(self, method, url, *args, **kwargs):
        resp = paced(self, method, url, *args, **kwargs)
        if late and resp.status_code == 404 and _is_late_file(method, str(url), late):
            resp = wait_late(self, method, url, resp, args, kwargs)
        return resp

    request._paced = True
    requests.Session.request = request


_install()
