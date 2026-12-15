#!/usr/bin/env python3
"""
ECMWF IFS-ENS 0.25 deg 51-Member Ensemble Gallery Generator (4 Cycles: 00/06/12/18Z)
for Meteokav.gr (`europe_zoom`, `euro_atlantic`, `greece_zoom`).

Data source: ECMWF Open Data (`ifs/0p25/oper` control + `ifs/0p25/enfo` 50 perturbed members,
plus `enfo-ep` ensemble products on 00Z/12Z cycles) across Google Cloud Storage,
ECMWF data.ecmwf.int, and AWS S3 mirrors.

Exact step cadence matches AIFS-ENS (6-hourly steps; 12-hourly probabilities) within each
cycle's native horizon (00Z/12Z -> 360h; 06Z/18Z -> 144h).
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import datetime as dt
import gc
import json
import os
from pathlib import Path
import threading
import time
import urllib3
from typing import Any

import numpy as np
import pygrib
import requests
from requests.adapters import HTTPAdapter

from ecmwf_ens import (
    ALL_CYCLES,
    BASE_DIR,
    CYCLE_MAX_FHR,
    DEFAULT_OUT_ROOT,
    ERA5NHClimatology,
    IFS_ENS_SLUGS,
    MapSpec,
    MapTemplateCache,
    NH_LAT_MIN,
    NH_N_COLS,
    NH_N_ROWS,
    PROB_PRECIP_THRESHOLDS,
    PROB_WIND10_THRESHOLDS,
    SUPPORTED_IMG_FORMATS,
    build_projectors,
    clean_stale_tmp_files,
    default_fhrs_for_cycle,
    image_ext_for_format,
    is_valid_fhr_for_cycle,
    parse_utc_cycle,
    project_step_fields,
    prune_old_runs,
    required_nh_keys_for_specs,
    required_proj_keys_for_specs,
    select_specs,
    write_manifests,
)

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

ECMWF_MIRRORS = (
    "https://storage.googleapis.com/ecmwf-open-data",
    "https://data.ecmwf.int/forecasts",
    "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com",
)
MODEL_SLUG = "ifs-ens"
REQUEST_TIMEOUT_SEC = 45
HTTP_RETRY_COUNT = 3
N_TOTAL_MEMBERS = 51  # 1 oper control (`fc`) + 50 perturbed (`pf`)

_THREAD_LOCAL = threading.local()
_WORKER_STATE: dict[str, Any] = {}


def _get_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        sess.headers.update({"User-Agent": "meteokav-ecmwf-ens-gallery/1.0"})
        _THREAD_LOCAL.session = sess
    return sess


def _is_tls_cert_error(exc: Exception) -> bool:
    txt = str(exc).upper()
    return "CERTIFICATE_VERIFY_FAILED" in txt or "SSLCERTVERIFICATIONERROR" in txt


def _fetch_bytes(url: str, headers: dict[str, str] | None = None, timeout: int = REQUEST_TIMEOUT_SEC) -> bytes:
    last_exc: Exception | None = None
    sess = _get_session()
    for attempt in range(HTTP_RETRY_COUNT):
        for verify in (True, False):
            try:
                resp = sess.get(url, headers=headers, timeout=timeout, verify=verify)
                resp.raise_for_status()
                return resp.content
            except requests.exceptions.SSLError as exc:
                last_exc = exc
                if verify and _is_tls_cert_error(exc):
                    continue
                break
            except Exception as exc:
                last_exc = exc
                break
        if attempt + 1 < HTTP_RETRY_COUNT:
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"Failed GET {url}: {last_exc}")


def _head_exists(url: str, timeout: int = 12) -> bool:
    sess = _get_session()
    for verify in (True, False):
        try:
            r = sess.head(url, timeout=timeout, verify=verify, allow_redirects=True)
            if r.status_code == 200:
                return True
            if r.status_code == 404:
                return False
        except requests.exceptions.SSLError as exc:
            if verify and _is_tls_cert_error(exc):
                continue
            return False
        except Exception:
            return False
    return False


def _probe_with_mirrors(rel_path: str) -> tuple[str, list[dict[str, Any]]]:
    last_err: Exception | None = None
    for base in ECMWF_MIRRORS:
        idx_url = f"{base}/{rel_path}.index"
        grib_url = f"{base}/{rel_path}.grib2"
        try:
            raw = _fetch_bytes(idx_url, timeout=20).decode("utf-8")
            recs = [json.loads(line) for line in raw.strip().splitlines() if line.strip()]
            if recs:
                return grib_url, recs
        except Exception as exc:
            last_err = exc
            continue
    raise RuntimeError(f"Could not fetch ECMWF index {rel_path}.index from any mirror: {last_err}")


def _oper_fc_relpath(ymd: str, cyc: str, fhr: int) -> str:
    return f"{ymd}/{cyc}z/ifs/0p25/oper/{ymd}{cyc}0000-{fhr}h-oper-fc"


def _enfo_ef_relpath(ymd: str, cyc: str, fhr: int) -> str:
    return f"{ymd}/{cyc}z/ifs/0p25/enfo/{ymd}{cyc}0000-{fhr}h-enfo-ef"


def _enfo_ep_relpath(ymd: str, cyc: str, part_end_hr: int) -> str:
    return f"{ymd}/{cyc}z/ifs/0p25/enfo/{ymd}{cyc}0000-{part_end_hr}h-enfo-ep"


def _index_has_valid_run(ymd: str, cyc: str) -> bool:
    """Check whether `ifs/0p25` cycle is fully published up to its max forecast hour."""
    max_hr = CYCLE_MAX_FHR[cyc]
    if cyc in ("00", "12"):
        checks = [
            f"{_enfo_ep_relpath(ymd, cyc, max_hr)}.index",
            f"{_enfo_ef_relpath(ymd, cyc, max_hr)}.index",
            f"{_oper_fc_relpath(ymd, cyc, max_hr)}.index",
        ]
    else:
        checks = [
            f"{_enfo_ef_relpath(ymd, cyc, max_hr)}.index",
            f"{_oper_fc_relpath(ymd, cyc, max_hr)}.index",
        ]
    for rel in checks:
        if not any(_head_exists(f"{base}/{rel}") for base in ECMWF_MIRRORS):
            return False
    return True


def detect_latest_available_cycle(cycles_filter: tuple[str, ...] = ALL_CYCLES) -> tuple[str, str]:
    now_utc = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    candidates: list[dt.datetime] = []
    for day_back in (0, 1, 2):
        d = (now_utc - dt.timedelta(days=day_back)).date()
        for cyc in ("18", "12", "06", "00"):
            if cyc not in cycles_filter:
                continue
            cand = dt.datetime.combine(d, dt.time(int(cyc), 0))
            if cand <= now_utc - dt.timedelta(hours=3):
                candidates.append(cand)
    candidates.sort(reverse=True)
    for cand in candidates:
        ymd, cyc = cand.strftime("%Y%m%d"), cand.strftime("%H")
        if _index_has_valid_run(ymd, cyc):
            return ymd, cyc
    raise RuntimeError("No complete ECMWF IFS-ENS 0.25 deg cycle found in the last 48 hours.")


def detect_latest_cycle_clock(cycles_filter: tuple[str, ...] = ALL_CYCLES) -> tuple[str, str]:
    now_utc = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    # Approximate Open Data completion offsets (00/12Z ~T+9.5h; 06/18Z ~T+8.5h)
    best: dt.datetime | None = None
    for day_back in (0, 1):
        d = (now_utc - dt.timedelta(days=day_back)).date()
        for cyc in ("18", "12", "06", "00"):
            if cyc not in cycles_filter:
                continue
            cand = dt.datetime.combine(d, dt.time(int(cyc), 0))
            ready_offset = 9.5 if cyc in ("00", "12") else 8.5
            if now_utc >= cand + dt.timedelta(hours=ready_offset):
                if best is None or cand > best:
                    best = cand
    if best is None:
        return detect_latest_available_cycle(cycles_filter=cycles_filter)
    return best.strftime("%Y%m%d"), best.strftime("%H")


def wait_for_cycle(ymd: str, cyc: str, wait_minutes: int, poll_sec: int = 120) -> bool:
    deadline = time.monotonic() + max(0, wait_minutes) * 60.0
    while True:
        if _index_has_valid_run(ymd, cyc):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(min(poll_sec, max(5.0, deadline - time.monotonic())))


# ---------------------------------------------------------------------------
# GRIB Decoding onto NH 0.25 deg Grid (5N..90N -> shape 341 x 1440)
# ---------------------------------------------------------------------------
def _decode_nh_0p25(raw_msg: bytes) -> tuple[np.ndarray, dict[str, Any]]:
    grb = pygrib.fromstring(raw_msg)
    raw_vals = grb.values
    if np.ma.isMaskedArray(raw_vals):
        vals = np.ma.filled(raw_vals, np.nan).astype(np.float32)
    else:
        vals = np.asarray(raw_vals, dtype=np.float32)
    nj, ni = vals.shape
    lat_first = float(grb["latitudeOfFirstGridPointInDegrees"])
    lat_last = float(grb["latitudeOfLastGridPointInDegrees"])
    lon_first = float(grb["longitudeOfFirstGridPointInDegrees"])
    if lat_first > lat_last:
        vals = vals[::-1, :]
        lat_south = min(lat_first, lat_last)
    else:
        lat_south = lat_first
    # Verified ifs/0p25 GRIB2 uses lonFirst=180.0 (col 0 = -180E); if 0E-start arrives, roll by ni // 2.
    if abs(lon_first) < 1.0:
        vals = np.roll(vals, ni // 2, axis=1)
    row0 = int(round((NH_LAT_MIN - lat_south) / 0.25))
    nh_arr = vals[row0 : row0 + NH_N_ROWS, :NH_N_COLS]
    if nh_arr.shape != (NH_N_ROWS, NH_N_COLS):
        raise ValueError(f"Unexpected NH slice shape {nh_arr.shape} from global ({nj}, {ni})")
    try:
        pert_num = int(grb["perturbationNumber"])
    except Exception:
        pert_num = 0
    meta = {
        "shortName": str(grb.shortName),
        "typeOfLevel": str(grb.typeOfLevel),
        "level": int(grb.level),
        "number": pert_num,
    }
    return np.ascontiguousarray(nh_arr, dtype=np.float32), meta


def _fetch_ranges_parallel(
    grib_url: str,
    records: list[dict[str, Any]],
    max_workers: int = 8,
    max_gap_bytes: int = 262144,
) -> list[tuple[dict[str, Any], bytes]]:
    """
    Coalesce strictly nearby byte ranges (`<= max_gap_bytes`) and fetch concurrently.
    Crucial for `enfo-ef`, where records for the same variable across 50 members are ~80 MB apart!
    """
    if not records:
        return []
    ordered = sorted(records, key=lambda r: int(r["_offset"]))
    batches: list[tuple[int, int, list[dict[str, Any]]]] = []
    cur_start = int(ordered[0]["_offset"])
    cur_end = cur_start + int(ordered[0]["_length"]) - 1
    cur_recs = [ordered[0]]
    for rec in ordered[1:]:
        r_start = int(rec["_offset"])
        r_end = r_start + int(rec["_length"]) - 1
        if r_start - cur_end - 1 <= max_gap_bytes:
            cur_end = max(cur_end, r_end)
            cur_recs.append(rec)
        else:
            batches.append((cur_start, cur_end, cur_recs))
            cur_start, cur_end, cur_recs = r_start, r_end, [rec]
    batches.append((cur_start, cur_end, cur_recs))

    out: list[tuple[dict[str, Any], bytes]] = []

    def _download_batch(b: tuple[int, int, list[dict[str, Any]]]) -> list[tuple[dict[str, Any], bytes]]:
        b_start, b_end, recs = b
        chunk = _fetch_bytes(grib_url, headers={"Range": f"bytes={b_start}-{b_end}"})
        res: list[tuple[dict[str, Any], bytes]] = []
        for rec in recs:
            rel_s = int(rec["_offset"]) - b_start
            rel_e = rel_s + int(rec["_length"])
            res.append((rec, chunk[rel_s:rel_e]))
        return res

    with ThreadPoolExecutor(max_workers=min(max_workers, len(batches))) as pool:
        for batch_res in pool.map(_download_batch, batches):
            out.extend(batch_res)
    return out


def _matches_rec(
    rec: dict[str, Any],
    param: str,
    levtype: str | None = None,
    levelist: str | None = None,
    rec_type: str | None = None,
    step_str: str | None = None,
) -> bool:
    if rec.get("param") != param:
        return False
    if levtype is not None and rec.get("levtype") != levtype:
        return False
    if levelist is not None and str(rec.get("levelist")) != str(levelist):
        return False
    if rec_type is not None and rec.get("type") != rec_type:
        return False
    if step_str is not None and str(rec.get("step")) != step_str:
        return False
    return True


def _cache_npz_path(cache_dir: Path, ymd: str, cyc: str, fhr: int) -> Path:
    return cache_dir / f"nh_{MODEL_SLUG}_{ymd}_{cyc}z_f{fhr:03d}.npz"


def _tp51_npz_path(cache_dir: Path, ymd: str, cyc: str, fhr: int) -> Path:
    return cache_dir / f"nh_{MODEL_SLUG}_tp51_{ymd}_{cyc}z_f{fhr:03d}.npz"


def _load_cached_nh(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k].astype(np.float32) for k in d.files}


def _save_npz_atomic(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}.npz")
    try:
        np.savez_compressed(tmp_path, **{k: v.astype(np.float32) for k, v in arrays.items()})
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# 51-Member Scientific Ensemble Accumulation
# ---------------------------------------------------------------------------
def _convert_ep_field(k: str, arr: np.ndarray) -> np.ndarray:
    if k in ("z500_dam", "z500_spr_dam"):
        return (arr / 10.0).astype(np.float32)
    if k in ("t500_c", "t850_c"):
        return (arr - 273.15).astype(np.float32)
    if k in ("mslp_hpa", "mslp_spr_hpa"):
        return (arr / 100.0).astype(np.float32)
    if k == "t850_spr_c":
        return np.maximum(arr, 0.0).astype(np.float32)  # Std Dev in K == delta C
    return np.clip(arr, 0.0, 100.0).astype(np.float32)


def _fetch_member_pair(
    oper_url: str, oper_recs: list[dict[str, Any]],
    ef_url: str, ef_recs: list[dict[str, Any]],
    param: str, levtype: str, levelist: str | None = None,
) -> list[tuple[int, np.ndarray]]:
    """Fetch 1 control (`oper-fc`) + 50 perturbed (`enfo-ef pf`) fields in `(number, nh_arr)` order."""
    op_matches = [r for r in oper_recs if _matches_rec(r, param, levtype, levelist, "fc")]
    pf_matches = [r for r in ef_recs if _matches_rec(r, param, levtype, levelist, "pf")]
    if len(op_matches) != 1 or len(pf_matches) != 50:
        raise RuntimeError(
            f"Expected 1 oper + 50 pf for {param}@{levtype}/{levelist}, got {len(op_matches)} + {len(pf_matches)}"
        )
    out: list[tuple[int, np.ndarray]] = []
    for _, raw in _fetch_ranges_parallel(oper_url, op_matches, max_workers=1):
        arr, _ = _decode_nh_0p25(raw)
        out.append((0, arr))
    for rec, raw in _fetch_ranges_parallel(ef_url, pf_matches, max_workers=8):
        arr, meta = _decode_nh_0p25(raw)
        num = int(rec.get("number") or meta["number"])
        out.append((num, arr))
    out.sort(key=lambda t: t[0])
    return out


def _accumulate_mean_and_spread(
    oper_url: str, oper_recs: list[dict[str, Any]],
    ef_url: str, ef_recs: list[dict[str, Any]],
    param: str, levtype: str, levelist: str | None = None,
    scale: float = 1.0, offset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact 51-member mean and population std dev (`ddof=0`, matching ECMWF `es`)."""
    s1 = np.zeros((NH_N_ROWS, NH_N_COLS), dtype=np.float64)
    s2 = np.zeros((NH_N_ROWS, NH_N_COLS), dtype=np.float64)
    count = 0
    for _, raw_arr in _fetch_member_pair(oper_url, oper_recs, ef_url, ef_recs, param, levtype, levelist):
        x = raw_arr.astype(np.float64) * scale + offset
        s1 += x
        s2 += x * x
        count += 1
    if count != N_TOTAL_MEMBERS:
        raise RuntimeError(f"Expected {N_TOTAL_MEMBERS} members for {param}, got {count}")
    mean = s1 / float(count)
    var = np.maximum(0.0, (s2 / float(count)) - mean * mean)
    return mean.astype(np.float32), np.sqrt(var).astype(np.float32)


def _accumulate_t2m_and_frost(
    oper_url: str, oper_recs: list[dict[str, Any]],
    ef_url: str, ef_recs: list[dict[str, Any]],
    compute_frost: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    s1_c = np.zeros((NH_N_ROWS, NH_N_COLS), dtype=np.float64)
    frost_cnt = np.zeros((NH_N_ROWS, NH_N_COLS), dtype=np.float64) if compute_frost else None
    count = 0
    for _, raw_k in _fetch_member_pair(oper_url, oper_recs, ef_url, ef_recs, "2t", "sfc"):
        s1_c += raw_k.astype(np.float64) - 273.15
        if frost_cnt is not None:
            frost_cnt += (raw_k < 273.15).astype(np.float64)
        count += 1
    if count != N_TOTAL_MEMBERS:
        raise RuntimeError(f"Expected {N_TOTAL_MEMBERS} members for 2t, got {count}")
    mean_c = (s1_c / float(count)).astype(np.float32)
    prob_frost = (100.0 * frost_cnt / float(count)).astype(np.float32) if frost_cnt is not None else None
    return mean_c, prob_frost


def _accumulate_wind10m_probs(
    oper_url: str, oper_recs: list[dict[str, Any]],
    ef_url: str, ef_recs: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    u_members = dict(_fetch_member_pair(oper_url, oper_recs, ef_url, ef_recs, "10u", "sfc"))
    v_members = dict(_fetch_member_pair(oper_url, oper_recs, ef_url, ef_recs, "10v", "sfc"))
    if len(u_members) != N_TOTAL_MEMBERS or len(v_members) != N_TOTAL_MEMBERS:
        raise RuntimeError("Incomplete 10u/10v member set")
    c10 = np.zeros((NH_N_ROWS, NH_N_COLS), dtype=np.float64)
    c15 = np.zeros((NH_N_ROWS, NH_N_COLS), dtype=np.float64)
    for num in sorted(u_members):
        wspd = np.hypot(u_members[num], v_members[num])
        c10 += (wspd > 10.0).astype(np.float64)
        c15 += (wspd > 15.0).astype(np.float64)
    return (
        (100.0 * c10 / float(N_TOTAL_MEMBERS)).astype(np.float32),
        (100.0 * c15 / float(N_TOTAL_MEMBERS)).astype(np.float32),
    )


def _accumulate_precip_mm(
    oper_url: str, oper_recs: list[dict[str, Any]],
    ef_url: str, ef_recs: list[dict[str, Any]],
    param: str,
    save_members: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Accumulate IFS `tp` or `sf` (`m` SWE) -> `mm` (`* 1000.0`) across 51 members."""
    s1 = np.zeros((NH_N_ROWS, NH_N_COLS), dtype=np.float64)
    cube = np.empty((N_TOTAL_MEMBERS, NH_N_ROWS, NH_N_COLS), dtype=np.float32) if save_members else None
    members = _fetch_member_pair(oper_url, oper_recs, ef_url, ef_recs, param, "sfc")
    for idx, (_, arr_m) in enumerate(members):
        arr_mm = np.maximum(arr_m, 0.0) * 1000.0
        s1 += arr_mm.astype(np.float64)
        if cube is not None:
            cube[idx] = arr_mm
    return (s1 / float(len(members))).astype(np.float32), cube


def fetch_step_nh_fields(
    ymd: str,
    cyc: str,
    fhr: int,
    needed_nh_keys: set[str],
    cache_dir: Path,
    ens_part: str = "both",
    ep_cache: dict[int, tuple[str, list[dict[str, Any]]]] | None = None,
    cache_only: bool = False,
    refresh_cache: bool = False,
) -> dict[str, np.ndarray]:
    cpath = _cache_npz_path(cache_dir, ymd, cyc, fhr)
    cached: dict[str, np.ndarray] = {}
    if cpath.exists() and not refresh_cache:
        cached = _load_cached_nh(cpath)
        missing = needed_nh_keys - set(cached.keys())
        if not missing:
            return cached
    if cache_only:
        if cached:
            return cached
        raise FileNotFoundError(f"Missing cache file in --cache-only mode: {cpath}")

    has_ep = cyc in ("00", "12")
    want_ep = ens_part in ("both", "ep")
    want_sfc = ens_part in ("both", "sfc")
    want_tp = ens_part in ("both", "tp")
    want_sf = ens_part in ("both", "sf")

    nh = dict(cached)

    # 1. Fast precomputed ensemble products (`enfo-ep`) on 00Z / 12Z runs
    need_ep_keys = {
        "z500_dam", "z500_spr_dam", "t500_c", "t850_c", "t850_spr_c",
        "mslp_hpa", "mslp_spr_hpa", "prob_ge1_pct", "prob_ge10_pct", "prob_ge25_pct", "prob_ge50_pct",
    } & needed_nh_keys
    if has_ep and want_ep and need_ep_keys:
        ep_part_hr = 240 if fhr <= 240 else 360
        assert ep_cache is not None
        if ep_part_hr not in ep_cache:
            ep_cache[ep_part_hr] = _probe_with_mirrors(_enfo_ep_relpath(ymd, cyc, ep_part_hr))
        ep_url, ep_recs = ep_cache[ep_part_hr]
        step_s = str(fhr)
        to_fetch: list[tuple[str, dict[str, Any]]] = []
        ep_specs = [
            ("z500_dam", "gh", "pl", "500", "em", step_s),
            ("z500_spr_dam", "gh", "pl", "500", "es", step_s),
            ("t500_c", "t", "pl", "500", "em", step_s),
            ("t850_c", "t", "pl", "850", "em", step_s),
            ("t850_spr_c", "t", "pl", "850", "es", step_s),
            ("mslp_hpa", "msl", "sfc", None, "em", step_s),
            ("mslp_spr_hpa", "msl", "sfc", None, "es", step_s),
        ]
        if fhr >= 24 and fhr % 12 == 0:
            win_s = f"{fhr - 24}-{fhr}"
            for pkey, _, thr in PROB_PRECIP_THRESHOLDS:
                ep_specs.append((pkey, f"tpg{thr}", "sfc", None, "ep", win_s))
            # Handle 228-252 crossing between 240h-enfo-ep and 360h-enfo-ep cleanly
        for k, param, lt, lvl, rt, st in ep_specs:
            if k not in needed_nh_keys or k in nh:
                continue
            matches = [r for r in ep_recs if _matches_rec(r, param, lt, lvl, rt, st)]
            if not matches and ep_part_hr == 240 and fhr > 228:
                if 360 not in ep_cache:
                    ep_cache[360] = _probe_with_mirrors(_enfo_ep_relpath(ymd, cyc, 360))
                u360, r360 = ep_cache[360]
                m360 = [r for r in r360 if _matches_rec(r, param, lt, lvl, rt, st)]
                if m360:
                    for _, raw in _fetch_ranges_parallel(u360, m360[:1], max_workers=1):
                        arr, _ = _decode_nh_0p25(raw)
                        nh[k] = _convert_ep_field(k, arr)
                    continue
            if matches:
                to_fetch.append((k, matches[0]))
        if to_fetch:
            rec_to_key = {int(r["_offset"]): k for k, r in to_fetch}
            for rec, raw in _fetch_ranges_parallel(ep_url, [r for _, r in to_fetch], max_workers=6):
                k = rec_to_key[int(rec["_offset"])]
                arr, _ = _decode_nh_0p25(raw)
                nh[k] = _convert_ep_field(k, arr)

    # 2. Live 51-member `oper-fc + enfo-ef` fields
    need_oper_ef = False
    if not has_ep and want_ep and need_ep_keys:
        need_oper_ef = True
    if want_sfc and ({"t2m_c", "prob_frost_pct", "prob_w10_10_pct", "prob_w10_15_pct"} & needed_nh_keys):
        need_oper_ef = True
    if fhr >= 6 and (want_tp and "tp_cum_mean_mm" in needed_nh_keys or want_sf and "sf_cum_mean_mm" in needed_nh_keys):
        need_oper_ef = True
    if not has_ep and want_tp and (fhr >= 12 and fhr % 12 == 0) and (
        {pk for pk, _, _ in PROB_PRECIP_THRESHOLDS} & needed_nh_keys
    ):
        need_oper_ef = True

    if need_oper_ef:
        oper_url, oper_recs = _probe_with_mirrors(_oper_fc_relpath(ymd, cyc, fhr))
        ef_url, ef_recs = _probe_with_mirrors(_enfo_ef_relpath(ymd, cyc, fhr))

        # Upper-air & MSLP fallback for 06Z / 18Z runs (where `enfo-ep` is not published)
        if not has_ep and want_ep:
            if ({"z500_dam", "z500_spr_dam"} & needed_nh_keys) and not ({"z500_dam", "z500_spr_dam"} <= set(nh)):
                zm, zs = _accumulate_mean_and_spread(oper_url, oper_recs, ef_url, ef_recs, "gh", "pl", "500", scale=0.1)
                nh["z500_dam"], nh["z500_spr_dam"] = zm, zs
            if ({"mslp_hpa", "mslp_spr_hpa"} & needed_nh_keys) and not ({"mslp_hpa", "mslp_spr_hpa"} <= set(nh)):
                mm, ms = _accumulate_mean_and_spread(oper_url, oper_recs, ef_url, ef_recs, "msl", "sfc", None, scale=0.01)
                nh["mslp_hpa"], nh["mslp_spr_hpa"] = mm, ms
            if "t500_c" in needed_nh_keys and "t500_c" not in nh:
                t5m, _ = _accumulate_mean_and_spread(oper_url, oper_recs, ef_url, ef_recs, "t", "pl", "500", offset=-273.15)
                nh["t500_c"] = t5m
            if ({"t850_c", "t850_spr_c"} & needed_nh_keys) and not ({"t850_c", "t850_spr_c"} <= set(nh)):
                t8m, t8s = _accumulate_mean_and_spread(oper_url, oper_recs, ef_url, ef_recs, "t", "pl", "850", offset=-273.15)
                nh["t850_c"], nh["t850_spr_c"] = t8m, t8s

        # 2m temperature & frost probability on ALL 4 runs
        if want_sfc and ({"t2m_c", "prob_frost_pct"} & needed_nh_keys):
            want_frost = (fhr >= 12 and fhr % 12 == 0 and "prob_frost_pct" in needed_nh_keys)
            if "t2m_c" not in nh or (want_frost and "prob_frost_pct" not in nh):
                t2m_mean, frost_prob = _accumulate_t2m_and_frost(oper_url, oper_recs, ef_url, ef_recs, compute_frost=want_frost)
                nh["t2m_c"] = t2m_mean
                if frost_prob is not None:
                    nh["prob_frost_pct"] = frost_prob

        # 10m wind exceedance probability (>10, >15 m/s) on ALL 4 runs
        if want_sfc and fhr >= 12 and fhr % 12 == 0 and ({"prob_w10_10_pct", "prob_w10_15_pct"} & needed_nh_keys):
            if not ({"prob_w10_10_pct", "prob_w10_15_pct"} <= set(nh)):
                p10, p15 = _accumulate_wind10m_probs(oper_url, oper_recs, ef_url, ef_recs)
                nh["prob_w10_10_pct"] = p10
                nh["prob_w10_15_pct"] = p15

        # Total precipitation mean + exact 51-member 24h probability (for 06Z/18Z)
        need_tp51 = (not has_ep) and fhr >= 12 and fhr % 12 == 0 and bool({pk for pk, _, _ in PROB_PRECIP_THRESHOLDS} & needed_nh_keys)
        if want_tp and fhr >= 6 and ("tp_cum_mean_mm" in needed_nh_keys or need_tp51):
            need_tp51_save = need_tp51 and fhr <= CYCLE_MAX_FHR[cyc] - 24 and not _tp51_npz_path(cache_dir, ymd, cyc, fhr).exists()
            if ("tp_cum_mean_mm" not in nh) or (need_tp51 and fhr >= 24 and not ({"prob_ge1_pct"} <= set(nh))) or need_tp51_save:
                tp_mean, tp_cube = _accumulate_precip_mm(oper_url, oper_recs, ef_url, ef_recs, "tp", save_members=need_tp51)
                nh["tp_cum_mean_mm"] = tp_mean
                if tp_cube is not None:
                    if fhr == 24:
                        for pkey, _, thr in PROB_PRECIP_THRESHOLDS:
                            nh[pkey] = (100.0 * np.mean(tp_cube >= float(thr), axis=0)).astype(np.float32)
                    elif fhr >= 36:
                        prev24_path = _tp51_npz_path(cache_dir, ymd, cyc, fhr - 24)
                        if prev24_path.exists():
                            with np.load(prev24_path, allow_pickle=False) as pd:
                                prev_cube = pd["tp51"]
                            diff24 = np.maximum(tp_cube - prev_cube, 0.0)
                            for pkey, _, thr in PROB_PRECIP_THRESHOLDS:
                                nh[pkey] = (100.0 * np.mean(diff24 >= float(thr), axis=0)).astype(np.float32)
                    if fhr <= CYCLE_MAX_FHR[cyc] - 24:
                        _save_npz_atomic(_tp51_npz_path(cache_dir, ymd, cyc, fhr), {"tp51": tp_cube})

        # Snowfall SWE mean
        if want_sf and fhr >= 6 and "sf_cum_mean_mm" in needed_nh_keys and "sf_cum_mean_mm" not in nh:
            sf_mean, _ = _accumulate_precip_mm(oper_url, oper_recs, ef_url, ef_recs, "sf", save_members=False)
            nh["sf_cum_mean_mm"] = sf_mean

    if fhr == 0:
        nh.setdefault("tp_cum_mean_mm", np.zeros((NH_N_ROWS, NH_N_COLS), dtype=np.float32))
        nh.setdefault("sf_cum_mean_mm", np.zeros((NH_N_ROWS, NH_N_COLS), dtype=np.float32))

    _save_npz_atomic(cpath, nh)
    return nh


# ---------------------------------------------------------------------------
# Multiprocess Step Worker
# ---------------------------------------------------------------------------
def _init_worker(
    view_arg: str,
    include_prefectures: bool,
    slug_list: list[str],
    cache_dir_str: str,
    out_root_str: str,
    ymd: str,
    cyc: str,
    run_id: str,
    img_format: str,
) -> None:
    specs = select_specs(MODEL_SLUG, set(slug_list) if slug_list else None)
    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        {
            "projectors": build_projectors(view_arg, include_prefectures=include_prefectures),
            "logos": MapTemplateCache(),
            "specs": specs,
            "proj_keys": required_proj_keys_for_specs(specs),
            "nh_keys": required_nh_keys_for_specs(specs),
            "clim": ERA5NHClimatology() if any("anom" in s.slug for s in specs) else None,
            "cache_dir": Path(cache_dir_str),
            "out_root": Path(out_root_str),
            "ymd": ymd,
            "cyc": cyc,
            "run_id": run_id,
            "init_dt": parse_utc_cycle(ymd, cyc),
            "img_format": img_format,
            "img_ext": image_ext_for_format(img_format),
        }
    )


def _render_single_step(fhr: int) -> dict[str, Any]:
    st = _WORKER_STATE
    ymd, cyc, run_id = st["ymd"], st["cyc"], st["run_id"]
    init_dt: dt.datetime = st["init_dt"]
    valid_dt = init_dt + dt.timedelta(hours=fhr)
    cache_dir: Path = st["cache_dir"]
    specs: tuple[MapSpec, ...] = st["specs"]
    img_format, img_ext = st["img_format"], st["img_ext"]
    out_root: Path = st["out_root"]

    nh = _load_cached_nh(_cache_npz_path(cache_dir, ymd, cyc, fhr))
    # Compute step increments (`6h`, `24h`, cumulative) from cached cumulative `tp`/`sf`
    if fhr >= 6:
        if "tp_cum_mean_mm" in nh:
            nh["accum_precip_mm"] = np.maximum(nh["tp_cum_mean_mm"], 0.0)
            p6_path = _cache_npz_path(cache_dir, ymd, cyc, fhr - 6)
            if p6_path.exists():
                with np.load(p6_path, allow_pickle=False) as d6:
                    prev6 = d6["tp_cum_mean_mm"] if "tp_cum_mean_mm" in d6.files else 0.0
                nh["apcp_mm"] = np.maximum(nh["tp_cum_mean_mm"] - prev6, 0.0).astype(np.float32)
            elif fhr == 6:
                nh["apcp_mm"] = nh["accum_precip_mm"]
        if fhr >= 24 and "tp_cum_mean_mm" in nh:
            if fhr == 24:
                nh["precip24h_mm"] = nh["accum_precip_mm"]
            else:
                p24_path = _cache_npz_path(cache_dir, ymd, cyc, fhr - 24)
                if p24_path.exists():
                    with np.load(p24_path, allow_pickle=False) as d24:
                        prev24 = d24["tp_cum_mean_mm"] if "tp_cum_mean_mm" in d24.files else 0.0
                    nh["precip24h_mm"] = np.maximum(nh["tp_cum_mean_mm"] - prev24, 0.0).astype(np.float32)
        if "sf_cum_mean_mm" in nh:
            nh["accum_snow_mm"] = np.maximum(nh["sf_cum_mean_mm"], 0.0)
            s6_path = _cache_npz_path(cache_dir, ymd, cyc, fhr - 6)
            if s6_path.exists():
                with np.load(s6_path, allow_pickle=False) as d6:
                    prev6s = d6["sf_cum_mean_mm"] if "sf_cum_mean_mm" in d6.files else 0.0
                nh["snow6h_mm"] = np.maximum(nh["sf_cum_mean_mm"] - prev6s, 0.0).astype(np.float32)
            elif fhr == 6:
                nh["snow6h_mm"] = nh["accum_snow_mm"]
        if fhr >= 24 and "sf_cum_mean_mm" in nh:
            if fhr == 24:
                nh["snow24h_mm"] = nh["accum_snow_mm"]
            else:
                s24_path = _cache_npz_path(cache_dir, ymd, cyc, fhr - 24)
                if s24_path.exists():
                    with np.load(s24_path, allow_pickle=False) as d24:
                        prev24s = d24["sf_cum_mean_mm"] if "sf_cum_mean_mm" in d24.files else 0.0
                    nh["snow24h_mm"] = np.maximum(nh["sf_cum_mean_mm"] - prev24s, 0.0).astype(np.float32)

    if st["clim"] is not None:
        nh.update(st["clim"].compute_nh_anomalies(nh, valid_dt))

    rendered_count = 0
    step_items: list[tuple[str, str, str | None, dict[str, Any]]] = []
    valid_utc_str = valid_dt.strftime("%Y-%m-%dT%H:%MZ")
    for proj in st["projectors"].values():
        fields = project_step_fields(proj, nh, keys=st["proj_keys"])
        for sp in specs:
            if not sp.applies(proj.view_name, fhr, cycle=cyc):
                continue
            if not (sp.proj_keys <= set(fields.keys())):
                continue
            if sp.kind == "precip_prob":
                start_fhr = fhr - 24
                for pkey, thr_slug, thr_mm in PROB_PRECIP_THRESHOLDS:
                    rel_file = f"{proj.view_name}/{MODEL_SLUG}/{sp.slug}/{thr_slug}/f{fhr:03d}{img_ext}"
                    out_p = out_root / run_id / rel_file
                    sp.renderer(proj, st["logos"], fields, pkey, thr_mm, MODEL_SLUG, init_dt, start_fhr, fhr, out_p, img_format=img_format)
                    rendered_count += 1
                    step_items.append((proj.view_name, sp.slug, thr_slug, {
                        "fhr": fhr,
                        "start_fhr": start_fhr,
                        "end_fhr": fhr,
                        "valid_utc": valid_utc_str,
                        "path": f"{run_id}/{rel_file}",
                    }))
            elif sp.kind == "wind_prob":
                for wkey, thr_slug, thr_kmh, thr_ms_lbl in PROB_WIND10_THRESHOLDS:
                    rel_file = f"{proj.view_name}/{MODEL_SLUG}/{sp.slug}/{thr_slug}/f{fhr:03d}{img_ext}"
                    out_p = out_root / run_id / rel_file
                    sp.renderer(proj, st["logos"], fields, wkey, thr_kmh, thr_ms_lbl, MODEL_SLUG, init_dt, valid_dt, fhr, out_p, img_format=img_format)
                    rendered_count += 1
                    step_items.append((proj.view_name, sp.slug, thr_slug, {
                        "fhr": fhr,
                        "valid_utc": valid_utc_str,
                        "path": f"{run_id}/{rel_file}",
                    }))
            else:
                rel_file = f"{proj.view_name}/{MODEL_SLUG}/{sp.slug}/f{fhr:03d}{img_ext}"
                out_p = out_root / run_id / rel_file
                sp.renderer(proj, st["logos"], fields, MODEL_SLUG, init_dt, valid_dt, fhr, out_p, img_format=img_format)
                rendered_count += 1
                step_items.append((proj.view_name, sp.slug, None, {
                    "fhr": fhr,
                    "valid_utc": valid_utc_str,
                    "path": f"{run_id}/{rel_file}",
                }))
    gc.collect()
    return {
        "fhr": fhr,
        "valid_utc": valid_utc_str,
        "rendered": rendered_count,
        "items": step_items,
    }


def _parse_fhrs(arg: str | None, cyc: str, max_fhr: int | None = None) -> list[int]:
    if not arg:
        fhrs = default_fhrs_for_cycle(cyc)
    else:
        out: list[int] = []
        for tok in arg.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if "-" in tok:
                a_s, b_s = tok.split("-", 1)
                for v in range(int(a_s), int(b_s) + 1, 6):
                    if is_valid_fhr_for_cycle(v, cyc):
                        out.append(v)
            else:
                v = int(tok)
                if not is_valid_fhr_for_cycle(v, cyc):
                    raise ValueError(f"Forecast step {v} is invalid for IFS-ENS cycle {cyc}Z (6h steps up to {CYCLE_MAX_FHR[cyc]}h).")
                out.append(v)
        fhrs = sorted(set(out))
    if max_fhr is not None:
        fhrs = [f for f in fhrs if f <= int(max_fhr)]
    return fhrs


def _needed_download_steps(target_fhrs: list[int], specs: tuple[MapSpec, ...], cyc: str) -> list[int]:
    """Include `fhr - 6` and `fhr - 24` prerequisite steps so 6h/24h diffs and probs compute cleanly."""
    extra: set[int] = set(target_fhrs)
    need_6 = any(sp.slug in ("precip6h_mean", "snow6h_mean") for sp in specs)
    need_24 = any(sp.slug in ("precip24h_mean", "snow24h_mean") for sp in specs)
    need_tp24_prob = cyc in ("06", "18") and any(sp.slug == "precip24h_prob" for sp in specs)
    for fhr in target_fhrs:
        if need_6 and fhr >= 6:
            extra.add(fhr - 6)
        if need_24 and fhr >= 24:
            extra.add(fhr - 24)
        if need_tp24_prob and fhr >= 36 and fhr % 12 == 0:
            extra.add(fhr - 24)
    return sorted(f for f in extra if is_valid_fhr_for_cycle(f, cyc))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate ECMWF IFS-ENS 0.25° 51-member Europe & Greece maps (all 4 cycles).")
    p.add_argument("--date", help="Cycle date YYYYMMDD (UTC)")
    p.add_argument("--cycle", choices=ALL_CYCLES, help="Cycle hour (00, 06, 12, 18)")
    p.add_argument("--auto-latest", action="store_true", help="Auto-detect latest published IFS-ENS cycle on mirrors")
    p.add_argument("--auto-target-cycle", action="store_true", help="Select latest clock-ready cycle and optionally --wait")
    p.add_argument("--cycles", default="00,06,12,18", help="Comma-separated cycles allowed during auto-detection")
    p.add_argument("--wait", type=int, default=0, help="Minutes to wait for target cycle readiness before failing")
    p.add_argument("--view", choices=("all", "europe_zoom", "euro_atlantic", "greece_zoom"), default="all")
    p.add_argument("--max-fhr", type=int, default=None, help="Optional upper forecast-hour cap (clamped to cycle horizon)")
    p.add_argument("--only-fhrs", help="Comma-separated forecast hours or ranges (e.g. '0,6,24' or '0-120')")
    p.add_argument("--only-slugs", help=f"Comma-separated parameter slugs from: {', '.join(IFS_ENS_SLUGS)}")
    p.add_argument("--ens-part", choices=("both", "ep", "sfc", "tp", "sf"), default="both")
    p.add_argument("--format", choices=SUPPORTED_IMG_FORMATS, default="png8")
    p.add_argument("--workers", type=int, default=1, help="Parallel step rendering processes (1 on <=2 GiB RAM hosts; 2 on >=4 GiB RAM)")
    p.add_argument("--out-dir", "--out-root", dest="out_dir", type=Path, default=DEFAULT_OUT_ROOT, help="Output gallery root directory")
    p.add_argument("--cache-dir", type=Path, default=BASE_DIR / "cache_ecmwf_ens")
    p.add_argument("--cache-only", action="store_true")
    p.add_argument("--refresh-cache", action="store_true")
    p.add_argument("--clean-cache", action="store_true", help="Remove stale tp51 / old cycle cache files after run")
    p.add_argument("--keep-runs", type=int, default=2)
    p.add_argument("--no-prefectures", action="store_true")
    p.add_argument("--no-update-latest", action="store_true", help="Do not update latest_ifs-ens.json pointer")
    p.add_argument("--force-latest", action="store_true", help="Overwrite latest_ifs-ens.json even if existing run_tag is newer")
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    allowed_cycles = tuple(c.strip().zfill(2) for c in args.cycles.split(",") if c.strip())
    if args.date and args.cycle:
        ymd, cyc = args.date, args.cycle
    elif args.auto_target_cycle:
        ymd, cyc = detect_latest_cycle_clock(cycles_filter=allowed_cycles)
    else:
        ymd, cyc = detect_latest_available_cycle(cycles_filter=allowed_cycles)

    if args.wait > 0 and not args.cache_only:
        if not wait_for_cycle(ymd, cyc, args.wait):
            raise RuntimeError(f"Timed out waiting {args.wait} min for ECMWF IFS-ENS {ymd}/{cyc}z.")

    only_slugs = {s.strip() for s in args.only_slugs.split(",") if s.strip()} if args.only_slugs else None
    specs = select_specs(MODEL_SLUG, only_slugs)
    needed_nh_keys = required_nh_keys_for_specs(specs)
    target_fhrs = _parse_fhrs(args.only_fhrs, cyc, max_fhr=args.max_fhr)
    if not target_fhrs:
        raise ValueError("No forecast hours matched --only-fhrs / --max-fhr / --cycle.")
    dl_steps = _needed_download_steps(target_fhrs, specs, cyc)

    run_id = f"{ymd}_{cyc}z"
    init_dt = parse_utc_cycle(ymd, cyc)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    clean_stale_tmp_files(args.out_dir)

    print(f"[ecmwf_ens] Run {run_id} (max +{CYCLE_MAX_FHR[cyc]}h) | views={args.view} | specs={len(specs)} | steps={len(target_fhrs)}")

    # Stage 1: Fetch and accumulate NH 0.25 deg grids in ascending step order (streams 51 members safely on low RAM)
    ep_cache: dict[int, tuple[str, list[dict[str, Any]]]] = {}
    for fhr in dl_steps:
        t0 = time.monotonic()
        fetch_step_nh_fields(
            ymd, cyc, fhr, needed_nh_keys, args.cache_dir,
            ens_part=args.ens_part, ep_cache=ep_cache,
            cache_only=args.cache_only, refresh_cache=args.refresh_cache,
        )
        # Reclaim tp51 file from (fhr - 24) once consumed on 06Z/18Z cycles
        if cyc in ("06", "18") and fhr >= 48 and fhr % 12 == 0:
            old_tp51 = _tp51_npz_path(args.cache_dir, ymd, cyc, fhr - 24)
            if old_tp51.exists() and (args.clean_cache or fhr - 24 not in target_fhrs):
                try:
                    old_tp51.unlink()
                except OSError:
                    pass
        print(f"  [fetch] +{fhr:03d}h ready in {time.monotonic() - t0:.1f}s")

    # Stage 2: Render PNG/WebP charts cleanly
    slug_list = [s.slug for s in specs]
    n_workers = max(1, int(args.workers))
    step_records: list[dict[str, Any]] = []
    if n_workers == 1:
        _init_worker(
            args.view, not args.no_prefectures, slug_list, str(args.cache_dir),
            str(args.out_dir), ymd, cyc, run_id, args.format,
        )
        for fhr in target_fhrs:
            res = _render_single_step(fhr)
            step_records.append(res)
            print(f"  [render] +{fhr:03d}h -> {res['rendered']} maps")
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_worker,
            initargs=(
                args.view, not args.no_prefectures, slug_list, str(args.cache_dir),
                str(args.out_dir), ymd, cyc, run_id, args.format,
            ),
        ) as pool:
            futs = {pool.submit(_render_single_step, fhr): fhr for fhr in target_fhrs}
            for fut in as_completed(futs):
                res = fut.result()
                step_records.append(res)
                print(f"  [render] +{res['fhr']:03d}h -> {res['rendered']} maps")

    if args.clean_cache:
        for p in args.cache_dir.glob(f"nh_{MODEL_SLUG}_tp51_{ymd}_{cyc}z_*.npz"):
            p.unlink(missing_ok=True)
        for p in args.cache_dir.glob("nh_*.npz"):
            if f"_{ymd}_{cyc}z_" not in p.name:
                p.unlink(missing_ok=True)

    views_dict: dict[str, dict[str, Any]] = {}
    max_fhr_seen = 0
    for rec in sorted(step_records, key=lambda r: int(r["fhr"])):
        max_fhr_seen = max(max_fhr_seen, int(rec["fhr"]))
        for vname, slug, thr_slug, item in rec["items"]:
            v_sec = views_dict.setdefault(vname, {})
            if thr_slug is not None:
                prob_box = v_sec.setdefault(slug, {"thresholds": {}})
                prob_box["thresholds"].setdefault(thr_slug, []).append(item)
            else:
                v_sec.setdefault(slug, []).append(item)

    model_payload = {
        "model": MODEL_SLUG,
        "run_tag": run_id,
        "init_utc": init_dt.strftime("%Y-%m-%dT%H:%MZ"),
        "max_fhr": max_fhr_seen,
        "views": views_dict,
    }
    mf_path = write_manifests(
        out_root=args.out_dir,
        run_tag=run_id,
        model_payload=model_payload,
        update_latest=not args.no_update_latest,
        force_latest=args.force_latest,
    )
    prune_old_runs(args.out_dir, args.keep_runs)
    print(f"[ecmwf_ens] Completed {run_id}. Manifest -> {mf_path}")


if __name__ == "__main__":
    main()
