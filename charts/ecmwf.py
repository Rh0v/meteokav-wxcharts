"""
charts/ecmwf.py - ECMWF AIFS Single / AIFS-ENS fields from ECMWF open data (CC BY 4.0), ported from the prototype's
generate_ecmwf_europe_gallery.py (2026-12-02).

HOW: every GRIB2 file has a JSON-lines .index (param, level, step, _offset, _length); only our messages are fetched
with HTTP Range requests, neighbouring ones in one request, from the first mirror that has the file (sources.py).
  - AIFS Single: one file per step; rain = tp(step) - tp(step - 6 h) (tp is accumulated from the start, kg/m2 = mm).
  - AIFS-ENS: the -ep file holds the ensemble MEAN (type em), SPREAD (es) and the 24 h rain PROBABILITIES (ep,
    tpg1 / tpg10 / tpg25) of every step. It has no rain mean, so the 6 h rain mean is built from the members: only the
    tp message of the control (cf) + 50 perturbed (pf) members, MEMBER_WORKERS at a time.
  - The -ep file is three GRIB streams glued together and _offset restarts at 0 in each - parse_index() turns them
    into true file offsets (the prototype's finding).
The prototype's separate "ep" / "tp" cron jobs are gone: the workflow builds a run once BOTH parts are out.
"""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from requests.adapters import HTTPAdapter

from .core import NH_N_ROWS, decode_grib_to_nh
from .sources import ECMWF_MIRRORS, HORIZON, UA, ecmwf_ep, ecmwf_member, ecmwf_oper

MEMBER_WORKERS = 8             # parallel member downloads (cloud mirrors; the prototype's tested value)
ROUNDS = 3                     # passes over all mirrors per request; waits 1.5, 3 s between passes
TIMEOUT_S = 60
PROB_PARAMS = (("tpg1", "prob_ge1_pct"), ("tpg10", "prob_ge10_pct"), ("tpg25", "prob_ge25_pct"))

_local = threading.local()


def _session() -> requests.Session:
    s = getattr(_local, "s", None)
    if s is None:
        s = requests.Session()
        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
        s.mount("https://", adapter)
        s.headers.update({"User-Agent": UA, "Accept-Encoding": "identity"})
        _local.s = s
    return s


def _get(rel: str, byte_range: tuple[int, int] | None = None, verify_grib: bool = False) -> bytes:
    """a file or a byte range [a, b] from the first mirror that has it; FileNotFoundError when no mirror does"""
    headers = {"Range": f"bytes={byte_range[0]}-{byte_range[1]}"} if byte_range else {}
    err: Exception | None = None
    for rnd in range(ROUNDS):
        missing = 0
        for base in ECMWF_MIRRORS:
            url = f"{base}/{rel}"
            try:
                r = _session().get(url, headers=headers, timeout=TIMEOUT_S)
                if r.status_code in (200, 206):
                    data = r.content
                    if verify_grib and (len(data) < 8 or data[:4] != b"GRIB" or data[-4:] != b"7777"):
                        err = RuntimeError(f"cut GRIB message from {url}")
                        continue
                    return data
                if r.status_code in (403, 404):
                    missing += 1
                    err = FileNotFoundError(f"HTTP {r.status_code} at {url}")
                    continue
                err = RuntimeError(f"HTTP {r.status_code} at {url}")
            except Exception as e:
                err = e
        if missing == len(ECMWF_MIRRORS):
            raise FileNotFoundError(f"on no ECMWF mirror: {rel}")
        time.sleep(1.5 * 2 ** rnd)
    raise err  # type: ignore[misc]


def parse_index(text: str) -> list[dict]:
    """JSON-lines .index -> records with _true_offset (see the header: -ep restarts _offset per stream)"""
    recs = [json.loads(line) for line in text.splitlines() if line.strip()]
    base, prev_end = 0, 0
    for rec in recs:
        off, ln = int(rec["_offset"]), int(rec["_length"])
        if off < prev_end:
            base += prev_end
        rec["_true_offset"] = base + off
        prev_end = off + ln
    return recs


def _select(recs: list[dict], param: str, levtype: str | None = None, levelist: int | None = None,
            rtype: str | None = None, step: str | int | None = None) -> dict:
    for rec in recs:
        if rec.get("param") != param:
            continue
        if levtype is not None and rec.get("levtype") != levtype:
            continue
        if levelist is not None and str(rec.get("levelist")) != str(levelist):
            continue
        if rtype is not None and rec.get("type") != rtype:
            continue
        if step is not None and str(rec.get("step")) != str(step):
            continue
        return rec
    raise KeyError(f"not in the ECMWF index: {param} {levtype} {levelist} {rtype} step {step}")


def _fetch(grib_rel: str, targets: list[tuple[str, dict]]) -> dict[str, np.ndarray]:
    """{key: NH grid} for (key, index record) pairs of one file, contiguous records coalesced"""
    targets = sorted(targets, key=lambda kr: int(kr[1]["_true_offset"]))
    groups: list[list[tuple[str, dict]]] = []
    for item in targets:
        if groups:
            prev = groups[-1][-1][1]
            if int(item[1]["_true_offset"]) == int(prev["_true_offset"]) + int(prev["_length"]):
                groups[-1].append(item)
                continue
        groups.append([item])
    out: dict[str, np.ndarray] = {}
    for group in groups:
        g0 = int(group[0][1]["_true_offset"])
        last = group[-1][1]
        buf = _get(grib_rel, (g0, int(last["_true_offset"]) + int(last["_length"]) - 1))
        for key, rec in group:
            a = int(rec["_true_offset"]) - g0
            out[key] = decode_grib_to_nh(buf[a:a + int(rec["_length"])])
    return out


def _index(rel: str) -> list[dict]:
    return parse_index(_get(rel).decode("utf-8"))


# ----------------------------- AIFS Single ---------------------------------------------------------------------
def _single_tp_cum(ymd: str, cc: str, step: int, cache: Path) -> np.ndarray:
    """accumulated rain (mm) from the start to `step` - cached, the next step subtracts it"""
    if step <= 0:
        return np.zeros((NH_N_ROWS, 1440), dtype=np.float32)
    path = cache / f"tp_single_{step:03d}.npy"
    if path.exists():
        return np.load(path)
    recs = _index(ecmwf_oper(ymd, cc, step, "index"))
    raw = _fetch(ecmwf_oper(ymd, cc, step, "grib2"), [("tp", _select(recs, "tp", levtype="sfc"))])
    tp = np.clip(raw["tp"], 0.0, None).astype(np.float32)
    np.save(path, tp)
    return tp


def _single_step(ymd: str, cc: str, fhr: int, cache: Path) -> dict[str, np.ndarray]:
    recs = _index(ecmwf_oper(ymd, cc, fhr, "index"))
    want = [
        ("z500", _select(recs, "z", levtype="pl", levelist=500)),
        ("t850", _select(recs, "t", levtype="pl", levelist=850)),
        ("u300", _select(recs, "u", levtype="pl", levelist=300)),
        ("v300", _select(recs, "v", levtype="pl", levelist=300)),
        ("msl", _select(recs, "msl", levtype="sfc")),
        ("t2m", _select(recs, "2t", levtype="sfc")),
        ("u10", _select(recs, "10u", levtype="sfc")),
        ("v10", _select(recs, "10v", levtype="sfc")),
    ]
    if fhr >= 6:
        want.append(("tp", _select(recs, "tp", levtype="sfc")))
    raw = _fetch(ecmwf_oper(ymd, cc, fhr, "grib2"), want)
    f = {
        "z500_dam": raw["z500"] / 98.0665,       # geopotential m2/s2 -> dam
        "mslp_hpa": raw["msl"] / 100.0,
        "t850_c": raw["t850"] - 273.15,
        "t2m_c": raw["t2m"] - 273.15,
        "u10": raw["u10"], "v10": raw["v10"], "u300": raw["u300"], "v300": raw["v300"],
    }
    if fhr >= 6:
        tp = np.clip(raw["tp"], 0.0, None).astype(np.float32)
        np.save(cache / f"tp_single_{fhr:03d}.npy", tp)
        f["apcp_mm"] = np.clip(tp - _single_tp_cum(ymd, cc, fhr - 6, cache), 0.0, None)
    return f


# ----------------------------- AIFS-ENS ------------------------------------------------------------------------
_ep_cache: dict[tuple[str, str], list[dict]] = {}


def _ep_index(ymd: str, cc: str) -> list[dict]:
    key = (ymd, cc)
    if key not in _ep_cache:
        _ep_cache[key] = _index(ecmwf_ep(ymd, cc, f"{HORIZON}h", "index"))
    return _ep_cache[key]


def _member_tp(grib_rel: str, rec: dict) -> np.ndarray:
    a = int(rec["_true_offset"])
    return decode_grib_to_nh(_get(grib_rel, (a, a + int(rec["_length"]) - 1), verify_grib=True))


def _ens_tp_mean(ymd: str, cc: str, step: int, cache: Path) -> np.ndarray:
    """51-member mean of the accumulated rain (mm) at `step` - cached, the next step subtracts it"""
    if step <= 0:
        return np.zeros((NH_N_ROWS, 1440), dtype=np.float32)
    path = cache / f"tp_ens_{step:03d}.npy"
    if path.exists():
        return np.load(path)
    jobs = []
    for tag in ("cf", "pf"):
        recs = _index(ecmwf_member(ymd, cc, step, tag, "index"))
        tps = [r for r in recs if r.get("param") == "tp" and r.get("levtype") == "sfc"]
        jobs += [(ecmwf_member(ymd, cc, step, tag, "grib2"), r) for r in tps]
    if len(jobs) < 51:
        raise RuntimeError(f"expected 51 tp members at +{step} h, found {len(jobs)}")
    total = np.zeros((NH_N_ROWS, 1440), dtype=np.float64)
    with ThreadPoolExecutor(max_workers=MEMBER_WORKERS) as pool:
        for grid in pool.map(lambda job: _member_tp(*job), jobs):
            total += grid
    mean = np.clip(total / len(jobs), 0.0, None).astype(np.float32)
    np.save(path, mean)
    return mean


def _ens_step(ymd: str, cc: str, fhr: int, cache: Path) -> dict[str, np.ndarray]:
    recs = _ep_index(ymd, cc)
    want = [
        ("z500_em", _select(recs, "z", levtype="pl", levelist=500, rtype="em", step=fhr)),
        ("msl_em", _select(recs, "msl", levtype="sfc", rtype="em", step=fhr)),
        ("t850_em", _select(recs, "t", levtype="pl", levelist=850, rtype="em", step=fhr)),
        ("z500_es", _select(recs, "z", levtype="pl", levelist=500, rtype="es", step=fhr)),
        ("t850_es", _select(recs, "t", levtype="pl", levelist=850, rtype="es", step=fhr)),
    ]
    has_prob = fhr >= 24 and fhr % 12 == 0              # 24 h windows ending every 12 h
    if has_prob:
        want += [(key, _select(recs, param, levtype="sfc", rtype="ep", step=f"{fhr - 24}-{fhr}"))
                 for param, key in PROB_PARAMS]
    raw = _fetch(ecmwf_ep(ymd, cc, f"{HORIZON}h", "grib2"), want)
    f = {
        "z500_dam": raw["z500_em"] / 98.0665,
        "mslp_hpa": raw["msl_em"] / 100.0,
        "t850_c": raw["t850_em"] - 273.15,
        "z500_spr_dam": np.clip(raw["z500_es"] / 98.0665, 0.0, None),
        "t850_spr_c": np.clip(raw["t850_es"], 0.0, None),   # a spread in K IS deg C - never subtract 273.15
    }
    if has_prob:
        for _, key in PROB_PARAMS:
            f[key] = np.clip(raw[key], 0.0, 100.0)
    if fhr >= 6:
        f["apcp_mm"] = np.clip(_ens_tp_mean(ymd, cc, fhr, cache) - _ens_tp_mean(ymd, cc, fhr - 6, cache), 0.0, None)
    return f


def fetch_step(model: str, ymd: str, cc: str, fhr: int, cache: Path) -> dict[str, np.ndarray]:
    """every field the model's charts need at `fhr`, in chart units; `cache` keeps the accumulated rain per step"""
    cache.mkdir(parents=True, exist_ok=True)
    if model == "aifs-single":
        f = _single_step(ymd, cc, fhr, cache)
    elif model == "aifs-ens":
        f = _ens_step(ymd, cc, fhr, cache)
    else:
        raise ValueError(f"not an ECMWF model: {model}")
    return {k: np.asarray(v, dtype=np.float32) for k, v in f.items()}
