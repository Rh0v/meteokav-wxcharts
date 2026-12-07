"""
charts/pace/sitecustomize.py - KEEPS THE GENERATORS UNDER A PROVIDER'S REQUEST LIMIT (2026-12-07).

WHY: NOMADS allows about 120 requests a minute per address and answers above it with "302" (a temporary block). The
owner's NOAA generator spaces its byte-range requests only 0.18 s apart (~330 a minute): the first full HGEFS build on
GitHub got blocked at +192 h and failed. We stay under the limit - we never work around it. gen/ stays verbatim (it is
replaced as a whole when the owner sends a new version), so the pacing lives OUTSIDE it: build.py puts this folder on
the generator's PYTHONPATH, Python imports `sitecustomize` at start-up, and every requests.Session request to a PACED
host waits until its minimum gap since the previous one has passed (one lock per process: the generators download in
their main process only; their drawing workers never reach a paced host).
"""

import threading
import time
from urllib.parse import urlsplit

# host -> minimum seconds between two requests: NOMADS 0.6 s = 100 a minute (the old pipeline's spacing, under 120)
PACED = {"nomads.ncep.noaa.gov": 0.6}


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

    def request(self, method, url, *args, **kwargs):
        host = urlsplit(str(url)).hostname or ""
        gap = PACED.get(host)
        if gap:
            with lock:
                wait = last.get(host, 0.0) + gap - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                last[host] = time.monotonic()
        return orig(self, method, url, *args, **kwargs)

    request._paced = True
    requests.Session.request = request


_install()
