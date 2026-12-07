"""
charts/check.py - the workflow's cheap first job: which models have a complete run NEWER than the one published?
Standard library only (no installs, ~seconds), so the heavy build jobs start only when there is work.

  python -m charts check --published-dir pub [--models aigfs,hgefs] [--force] [--hand-off]

pub/<model>.json = the model's published latest.json (downloaded from its GitHub release; missing = none yet).
GitHub outputs: matrix = {"include": [{"model": "aigfs", "run": "2026120206", "parts": ["all"]}, ...]} (parts =
sources.MODELS[model]["parts"], one runner each), any = true / false.
--force: the newest complete run even if it is the published one (rebuild after a format change).
--hand-off: a model with its own lane (sources.MODELS "own_lane": the Met Office) that has a run to build is NOT put in
the matrix but listed in the output handoff = "ukmo_hd" (comma-separated): the workflow starts its own run for it.
"""

import argparse
import calendar
import json
import os
import time
import urllib.error
import urllib.request

from .sources import ECMWF_MIRRORS, MODELS, UA, is_ecmwf, ready_files

LOOKBACK = 8                   # cycles (6 h apart) looked back for the newest complete run = 48 h
TIMEOUT_S = 20
TRIES = 2


def head_ok(url: str) -> bool:
    """True when the file is there (200); 403 / 404 = not (S3 answers 403 for a missing key); errors retried once"""
    for t in range(TRIES):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA}, method="HEAD")
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
                return r.status == 200
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return False
        except Exception:
            pass
        time.sleep(2 * (t + 1))
    return False


def present(model: str, path: str) -> bool:
    if not is_ecmwf(model):
        return head_ok(path)
    return any(head_ok(f"{m}/{path}") for m in ECMWF_MIRRORS)


def complete(model: str, run: int) -> bool:
    g = time.gmtime(run)
    ymd, cc = time.strftime("%Y%m%d", g), f"{g.tm_hour:02d}"
    return all(present(model, p) for p in ready_files(model, ymd, cc))


def newest(model: str, published: int, force: bool) -> int | None:
    """the newest complete run of the model's cycles newer than `published` (or equal with force), else None"""
    now = int(time.time()) // 21600 * 21600
    for k in range(LOOKBACK):
        run = now - k * 21600
        if run < published or (run == published and not force):
            break
        if time.gmtime(run).tm_hour not in MODELS[model]["cycles"]:
            continue
        if complete(model, run):
            return run
    return None


def published_run(path: str) -> int:
    """the published run (epoch s); a partial TEST build (--steps) counts as one second older, so the same run is
    still built in full by the next check (the site never takes a partial run: it would otherwise wait a cycle)"""
    try:
        with open(path, encoding="utf-8") as f:
            j = json.load(f)
        run = calendar.timegm(time.strptime(str(j["run"]), "%Y%m%d%H"))
        return run - 1 if j.get("partial") else run
    except Exception:
        return 0


def output(**kv: str) -> None:
    """step outputs for the workflow (GITHUB_OUTPUT), printed too"""
    p = os.environ.get("GITHUB_OUTPUT")
    for k, v in kv.items():
        print(f"{k}={v}")
        if p:
            with open(p, "a", encoding="utf-8") as f:
                f.write(f"{k}={v}\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="charts check")
    ap.add_argument("--published-dir", default="pub")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--hand-off", action="store_true")
    a = ap.parse_args(argv)

    jobs, handoff = [], []
    for model in [m.strip() for m in a.models.split(",") if m.strip()]:
        if model not in MODELS:
            raise SystemExit(f"unknown model: {model}")
        pub = published_run(os.path.join(a.published_dir, f"{model}.json"))
        run = newest(model, pub, a.force)
        pub_txt = (time.strftime("%Y%m%d%H", time.gmtime(pub + pub % 3600 // 3599))
                   + (" test build" if pub % 3600 else "")) if pub else "nothing"
        if run is None:
            print(f"{model}: up to date ({pub_txt} published)")
            continue
        run_txt = time.strftime("%Y%m%d%H", time.gmtime(run))
        if a.hand_off and MODELS[model].get("own_lane"):
            print(f"{model}: {run_txt} to build ({pub_txt} published) - handed to its own lane")
            handoff.append(model)
            continue
        print(f"{model}: build {run_txt} ({pub_txt} published)")
        jobs.append({"model": model, "run": run_txt, "parts": list(MODELS[model]["parts"])})
    output(matrix=json.dumps({"include": jobs}, separators=(",", ":")), any="true" if jobs else "false",
           handoff=",".join(handoff))
