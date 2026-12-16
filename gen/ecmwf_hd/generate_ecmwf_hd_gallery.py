#!/usr/bin/env python3
"""
Automated 4-View ECMWF IFS 0.1 deg HD Gallery Generator (`00Z`, `06Z`, `12Z`, `18Z`)
------------------------------------------------------------------------------------
Source: ECMWF Open Data IFS HRES 0.1 deg (`ifs/0p1/oper`, CC BY 4.0, $0.00 cost)
Horizons & Schedules (native ECMWF Open Data cadence across all 4 views):
  - `00Z` & `12Z`: 0h..120h every 3h (41 steps) + 126h..360h every 6h (40 steps) = 81 steps
  - `06Z` & `18Z`: 0h..120h every 3h (41 steps) + 126h..144h every 6h (4 steps)  = 45 steps
  - Plus static model topography (`topography`, `0.1 deg` orography)
  - 52 total parameters (51 forecast + topography): includes MUCAPE, 1h/3h/6h gusts,
    interval-mean solar, hydrostatic VV, 2 m screen, and native `tcwv` (PWAT).

Bandwidth & RAM Optimization:
  - Coalesced HTTP byte-range GRIB2 fetching across 3 ECMWF mirrors (`GCS`, `ECMWF`, `AWS S3`).
  - Decodes strictly the widest required 0.1 deg subgrid (`ea`, `eu`, or `gr`) and slices
    narrower subgrids in RAM with zero duplicate `.npz` caches.
"""

import argparse
import atexit
import datetime as dt
import gc
import json
import logging
import math
import multiprocessing
import os
import re
import shutil
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, as_completed, wait
from pathlib import Path
from typing import Any

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from scipy.ndimage import gaussian_filter

from ecmwf_hd import (
    ALL_SLUGS,
    DEFAULT_OUT_ROOT,
    EA_COL_END,
    EA_COL_START,
    EA_LAT0,
    EA_NX,
    EA_NY,
    EA_ROW_END,
    EA_ROW_START,
    ECMWF_DLAT,
    ECMWF_DLON,
    EU_COL_END,
    EU_COL_START,
    EU_IN_EA_C0,
    EU_IN_EA_C1,
    EU_IN_EA_R0,
    EU_IN_EA_R1,
    EU_LAT0,
    EU_NX,
    EU_NY,
    EU_ROW_END,
    EU_ROW_START,
    GR_COL_END,
    GR_COL_START,
    GR_IN_EA_C0,
    GR_IN_EA_C1,
    GR_IN_EA_R0,
    GR_IN_EA_R1,
    GR_IN_EU_C0,
    GR_IN_EU_C1,
    GR_IN_EU_R0,
    GR_IN_EU_R1,
    GR_LAT0,
    GR_NX,
    GR_NY,
    GR_ROW_END,
    GR_ROW_START,
    RENDERER_REGISTRY,
    SUPPORTED_IMG_FORMATS,
    BaseEcmwfProjector,
    MapTemplateCache,
    accum_hours_for_slug,
    build_projectors,
    can_render_slug,
    compute_streamline_cache,
    cycle_max_fhr,
    decode_grib_to_subgrid,
    default_ecmwf_fhrs,
    gust_hours_for_slug,
    image_ext_for_format,
    precip_period_for_fhr,
    project_ecmwf_fields,
    render_topography,
    required_streamline_tags_for_slugs,
    required_subgrid_keys_for_slugs,
    solar_window_for_fhr,
    write_ecmwf_hd_manifest,
)

logger = logging.getLogger("ecmwf_hd")

ECMWF_MIRRORS = [
    "https://storage.googleapis.com/ecmwf-open-data",
    "https://data.ecmwf.int/forecasts",
    "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com",
]
CACHE_SCHEMA_VERSION = 2

# Pressure levels (top-down 150..1000 hPa)
ALL_PL_LEVELS_HPA = [150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
FREEZE_LEVELS_HPA = [400, 500, 600, 700, 850, 925, 1000]
FREEZE_LEVELS_PA = [float(p * 100) for p in FREEZE_LEVELS_HPA]
ALL_PL_LEVELS_PA = [float(p * 100) for p in ALL_PL_LEVELS_HPA]
FREEZE_SLICE_IDX = [i for i, p in enumerate(ALL_PL_LEVELS_HPA) if p >= 400]
RH_850_500_SLICE_IDX = [i for i, p in enumerate(FREEZE_LEVELS_HPA) if 500 <= p <= 850]
RH_850_500_LEVELS_PA = [FREEZE_LEVELS_PA[i] for i in RH_850_500_SLICE_IDX]
VV_LEVELS_HPA = [850, 700, 500]

ALL_CACHE_REQUIRED = {
    "z500_dam", "z700_dam", "z850_dam", "z925_dam",
    "thick_850_1000_m", "thick_925_1000_m", "mslp_hpa",
    "t850_c", "t925_c", "t2m_c", "tw2m_c", "td2m_c", "rh2m_pct",
    "u10", "v10", "u300", "v300", "u500", "v500", "u700", "v700", "u850", "v850",
    "zfreeze_m", "zwbz_m", "rh850_pct", "rh700_pct", "rh500_pct", "rh_850_500_pct",
    "mucape_jkg", "theta_e850_c",
    "vort850_1e5", "vort700_1e5", "vort500_1e5",
    "u_mean_850_500", "v_mean_850_500",
    "shear01_u", "shear01_v", "shear03_u", "shear03_v", "shear06_u", "shear06_v",
    "lapse_700_500_ckm", "lapse_850_500_ckm", "tadv850_kh", "pva500_1e9",
    "cloud_total_pct", "cloud_low_pct", "cloud_mid_pct", "cloud_high_pct",
    "vv850_cms", "vv700_cms", "vv500_cms",
    "swe_mm", "tp_cum_mm", "ssrd_cum_jm2", "gust10m_kmh", "tcwv_mm",
}

SUBGRID_LAT0 = {"ea": EA_LAT0, "eu": EU_LAT0, "gr": GR_LAT0}
SUBGRID_SPECS: dict[str, dict[str, int]] = {
    "ea": {"r0": EA_ROW_START, "r1": EA_ROW_END, "c0": EA_COL_START, "c1": EA_COL_END, "ny": EA_NY, "nx": EA_NX},
    "eu": {"r0": EU_ROW_START, "r1": EU_ROW_END, "c0": EU_COL_START, "c1": EU_COL_END, "ny": EU_NY, "nx": EU_NX},
    "gr": {"r0": GR_ROW_START, "r1": GR_ROW_END, "c0": GR_COL_START, "c1": GR_COL_END, "ny": GR_NY, "nx": GR_NX},
}

_THREAD_LOCAL = threading.local()
_SESSIONS_LOCK = threading.Lock()
_ALL_SESSIONS: list[requests.Session] = []


# ---------------------------------------------------------------------------
# Thread-Local HTTP Session Pool, ECMWF Mirrors & Atomic NPZ I/O
# ---------------------------------------------------------------------------
def _new_session() -> requests.Session:
    sess = requests.Session()
    adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    sess.headers.update({"User-Agent": "Meteokav-ECMWF-HD-Gallery/1.0 (https://meteokav.gr)"})
    return sess


def _get_thread_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = _new_session()
        _THREAD_LOCAL.session = sess
        with _SESSIONS_LOCK:
            _ALL_SESSIONS.append(sess)
    return sess


def _close_all_sessions() -> None:
    with _SESSIONS_LOCK:
        for sess in _ALL_SESSIONS:
            try:
                sess.close()
            except Exception:
                pass
        _ALL_SESSIONS.clear()


atexit.register(_close_all_sessions)


def _atomic_savez(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        with open(tmp_path, "wb") as fh:
            np.savez_compressed(fh, **arrays)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def ecmwf_get_range(
    rel_path: str,
    byte_range: tuple[int, int] | None = None,
    timeout: int = 45,
    max_rounds: int = 3,
    verify_grib: bool = False,
) -> tuple[int, bytes]:
    sess = _get_thread_session()
    headers = {"Accept-Encoding": "identity"}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"

    last_exc: Exception | None = None
    seen_404 = 0
    for round_idx in range(max_rounds):
        for base in ECMWF_MIRRORS:
            url = f"{base}/{rel_path}"
            try:
                resp = sess.get(url, headers=headers, timeout=timeout)
                if resp.status_code in (200, 206):
                    data = resp.content
                    cl = resp.headers.get("Content-Length")
                    if cl is not None and len(data) != int(cl):
                        last_exc = RuntimeError(f"Short read from {url}: got {len(data)} of {cl} bytes")
                        continue
                    if verify_grib and (len(data) < 8 or data[:4] != b"GRIB" or data[-4:] != b"7777"):
                        last_exc = RuntimeError(f"Corrupt GRIB slice at {url}")
                        continue
                    return resp.status_code, data
                if resp.status_code in (403, 404):
                    seen_404 += 1
                    last_exc = FileNotFoundError(f"HTTP {resp.status_code} at {url}")
                    continue
                last_exc = RuntimeError(f"HTTP {resp.status_code} at {url}")
            except Exception as exc:
                last_exc = exc
        if seen_404 == len(ECMWF_MIRRORS) * (round_idx + 1):
            raise FileNotFoundError(f"Not found on any ECMWF mirror: {rel_path}")
        time.sleep(min(12.0, 1.5 * (2**round_idx)))

    assert last_exc is not None
    raise last_exc


def ecmwf_get(
    rel_path: str,
    byte_range: tuple[int, int] | None = None,
    timeout: int = 45,
    max_rounds: int = 3,
    verify_grib: bool = False,
) -> bytes:
    _, data = ecmwf_get_range(
        rel_path, byte_range=byte_range, timeout=timeout, max_rounds=max_rounds, verify_grib=verify_grib,
    )
    return data


def ecmwf_exists(rel_path: str) -> bool:
    sess = _get_thread_session()
    for base in ECMWF_MIRRORS:
        url = f"{base}/{rel_path}"
        try:
            resp = sess.head(url, timeout=12)
            if resp.status_code == 200:
                return True
        except Exception:
            continue
    return False


def parse_ecmwf_index(idx_text: str) -> list[dict[str, Any]]:
    records = [json.loads(line) for line in idx_text.splitlines() if line.strip()]
    part_base = 0
    prev_raw_end = 0
    for rec in records:
        off = int(rec["_offset"])
        ln = int(rec["_length"])
        if off < prev_raw_end:
            part_base += prev_raw_end
        rec["_true_offset"] = part_base + off
        prev_raw_end = off + ln
    return records


def select_ecmwf_record(
    records: list[dict[str, Any]],
    param: str,
    levtype: str | None = None,
    levelist: str | int | None = None,
) -> dict[str, Any]:
    for rec in records:
        if rec.get("param") != param:
            continue
        if levtype is not None and rec.get("levtype") != levtype:
            continue
        if levelist is not None and str(rec.get("levelist")) != str(levelist):
            continue
        return rec
    raise KeyError(f"ECMWF index record missing: param={param}, levtype={levtype}, levelist={levelist}")


def coalesce_byte_ranges(
    items: list[tuple[str, dict[str, Any]]],
    max_gap_bytes: int = 262_144,
    max_span_bytes: int = 8 * 1024 * 1024,
) -> list[list[tuple[str, dict[str, Any]]]]:
    if not items:
        return []
    ordered = sorted(items, key=lambda it: int(it[1]["_true_offset"]))
    groups: list[list[tuple[str, dict[str, Any]]]] = [[ordered[0]]]
    g_start = int(ordered[0][1]["_true_offset"])
    g_end = g_start + int(ordered[0][1]["_length"]) - 1
    for item in ordered[1:]:
        s = int(item[1]["_true_offset"])
        e = s + int(item[1]["_length"]) - 1
        if (s - g_end - 1) <= max_gap_bytes and (e - g_start + 1) <= max_span_bytes:
            groups[-1].append(item)
            g_end = max(g_end, e)
        else:
            groups.append([item])
            g_start, g_end = s, e
    return groups


def extract_range_slice(
    status_code: int,
    buf: bytes,
    group_start: int,
    group_end: int,
    rec_start: int,
    rec_end: int,
) -> bytes:
    if status_code == 200:
        if len(buf) <= rec_end:
            raise RuntimeError(f"Full HTTP 200 payload shorter ({len(buf)}) than record end {rec_end}")
        sl = buf[rec_start : rec_end + 1]
    else:
        expected_len = group_end - group_start + 1
        if len(buf) != expected_len:
            raise RuntimeError(f"HTTP 206 payload length mismatch: got {len(buf)}, expected {expected_len}")
        rel_s = rec_start - group_start
        rel_e = rec_end - group_start
        sl = buf[rel_s : rel_e + 1]
    if len(sl) < 8 or sl[:4] != b"GRIB" or sl[-4:] != b"7777":
        raise RuntimeError(f"Invalid GRIB2 slice bytes [{rec_start}:{rec_end}]")
    return sl


def fetch_coalesced_subgrid_records(
    grib_rel_path: str,
    targets: list[tuple[str, dict[str, Any]]],
    subgrid: str,
    zero_fill_keys: set[str] | None = None,
) -> dict[str, np.ndarray]:
    if not targets:
        return {}
    zf = zero_fill_keys or set()
    groups = coalesce_byte_ranges(targets)
    out: dict[str, np.ndarray] = {}

    def _fetch_group(group: list[tuple[str, dict[str, Any]]]) -> dict[str, np.ndarray]:
        g_start = int(group[0][1]["_true_offset"])
        last = group[-1][1]
        g_end = int(last["_true_offset"]) + int(last["_length"]) - 1
        status_code, buf = ecmwf_get_range(grib_rel_path, byte_range=(g_start, g_end), timeout=60, verify_grib=False)
        res: dict[str, np.ndarray] = {}
        for out_key, rec in group:
            rec_start = int(rec["_true_offset"])
            rec_end = rec_start + int(rec["_length"]) - 1
            msg_bytes = extract_range_slice(status_code, buf, g_start, g_end, rec_start, rec_end)
            fill_val = 0.0 if out_key in zf else float("nan")
            res[out_key] = decode_grib_to_subgrid(msg_bytes, subgrid=subgrid, fill_value=fill_val)
        return res

    if len(groups) == 1:
        return _fetch_group(groups[0])

    with ThreadPoolExecutor(max_workers=min(6, len(groups))) as pool:
        for part in pool.map(_fetch_group, groups):
            out.update(part)
    return out


# ---------------------------------------------------------------------------
# Path Builders, Readiness & 4-Cycle Resolution (`00Z`, `06Z`, `12Z`, `18Z`)
# ---------------------------------------------------------------------------
def sfc_rel(ymd: str, cyc: str, step: int, ext: str) -> str:
    return f"{ymd}/{cyc}z/ifs/0p1/oper/{ymd}{cyc}0000-{step}h-oper-fc-sfc.{ext}"


def pl_rel(ymd: str, cyc: str, step: int, ext: str) -> str:
    return f"{ymd}/{cyc}z/ifs/0p1/oper/{ymd}{cyc}0000-{step}h-oper-fc-pl.{ext}"


def is_ecmwf_hd_ready(ymd: str, cyc: str, check_fhr: int) -> bool:
    if cyc not in ("00", "06", "12", "18"):
        return False
    if check_fhr > cycle_max_fhr(cyc):
        return False
    return ecmwf_exists(sfc_rel(ymd, cyc, check_fhr, "index")) and ecmwf_exists(pl_rel(ymd, cyc, check_fhr, "index"))


def resolve_ecmwf_hd_cycle(
    date_arg: str | None,
    cycle_arg: str | None,
    max_fhr_cap: int | None,
    auto_target: bool,
) -> tuple[str, str]:
    if bool(date_arg) != bool(cycle_arg):
        raise ValueError("Both --date YYYYMMDD and --cycle 00|06|12|18 must be provided together.")
    if date_arg and cycle_arg:
        cyc = f"{int(cycle_arg):02d}"
        if cyc not in ("00", "06", "12", "18"):
            raise ValueError(f"Unsupported cycle {cycle_arg!r}; expected 00, 06, 12, or 18.")
        return date_arg, cyc

    now_utc = dt.datetime.now(dt.timezone.utc)
    if auto_target:
        cand_dt = now_utc - dt.timedelta(hours=8.5)
        cyc_hr = (cand_dt.hour // 6) * 6
        target_dt = cand_dt.replace(hour=cyc_hr, minute=0, second=0, microsecond=0)
        return target_dt.strftime("%Y%m%d"), f"{target_dt.hour:02d}"

    base_hr = (now_utc.hour // 6) * 6
    anchor = now_utc.replace(hour=base_hr, minute=0, second=0, microsecond=0)
    for step_back in range(0, 12):
        cand = anchor - dt.timedelta(hours=6 * step_back)
        ymd = cand.strftime("%Y%m%d")
        cyc = f"{cand.hour:02d}"
        chk = min(cycle_max_fhr(cyc), max_fhr_cap) if max_fhr_cap is not None else cycle_max_fhr(cyc)
        if is_ecmwf_hd_ready(ymd, cyc, chk):
            return ymd, cyc
    raise RuntimeError("Could not find an available ECMWF IFS 0.1 deg cycle on mirrors.")


def wait_for_ecmwf_hd_cycle(
    ymd: str, cyc: str, check_fhr: int, poll_seconds: int, timeout_minutes: int,
) -> None:
    deadline = time.time() + timeout_minutes * 60.0
    while True:
        if is_ecmwf_hd_ready(ymd, cyc, check_fhr):
            logger.info("[ECMWF-HD] Run %s %sZ (f%03d) is READY on ECMWF mirrors.", ymd, cyc, check_fhr)
            return
        remaining = deadline - time.time()
        if remaining <= 0:
            raise TimeoutError(f"Timed out waiting for ECMWF-HD {ymd} {cyc}Z (f{check_fhr:03d})")
        sleep_s = min(float(poll_seconds), remaining)
        logger.info("[ECMWF-HD] %s %sZ not yet complete; polling again in %.0fs...", ymd, cyc, sleep_s)
        time.sleep(sleep_s)


# ---------------------------------------------------------------------------
# Meteorological & Mathematical Computations
# ---------------------------------------------------------------------------
def compute_relative_vorticity_1e5(u: np.ndarray, v: np.ndarray, lat0_deg: float) -> np.ndarray:
    ny = u.shape[0]
    lat_deg = lat0_deg + np.arange(ny, dtype=np.float64) * ECMWF_DLAT
    lat_rad = np.radians(np.clip(lat_deg, -88.5, 88.5))[:, None]
    cos_phi = np.cos(lat_rad)
    dlat_rad = math.radians(ECMWF_DLAT)
    dlon_rad = math.radians(ECMWF_DLON)

    dv_dlon = np.gradient(v.astype(np.float64), dlon_rad, axis=1)
    du_cos_dlat = np.gradient(u.astype(np.float64) * cos_phi, dlat_rad, axis=0)
    zeta = (dv_dlon - du_cos_dlat) / (6371000.0 * cos_phi)
    zeta = np.where(np.abs(lat_deg[:, None]) > 88.5, 0.0, zeta)
    return (zeta * 1e5).astype(np.float32)


def compute_horizontal_advection(
    u: np.ndarray, v: np.ndarray, scalar: np.ndarray, lat0_deg: float,
) -> np.ndarray:
    ny = scalar.shape[0]
    lat_deg = lat0_deg + np.arange(ny, dtype=np.float64) * ECMWF_DLAT
    lat_rad = np.radians(np.clip(lat_deg, -88.5, 88.5))[:, None]
    cos_phi = np.cos(lat_rad)
    dlat_rad = math.radians(ECMWF_DLAT)
    dlon_rad = math.radians(ECMWF_DLON)

    s64 = scalar.astype(np.float64)
    ds_dlon = np.gradient(s64, dlon_rad, axis=1)
    ds_dlat = np.gradient(s64, dlat_rad, axis=0)
    adv = -(u.astype(np.float64) * ds_dlon / (6371000.0 * cos_phi) + v.astype(np.float64) * ds_dlat / 6371000.0)
    return np.where(np.abs(lat_deg[:, None]) > 88.5, 0.0, adv).astype(np.float32)


def compute_theta_e_bolton_c(t_c: np.ndarray, rh_pct: np.ndarray, p_hpa: float = 850.0) -> np.ndarray:
    tc = np.asarray(t_c, dtype=np.float64)
    tk = tc + 273.15
    rh_frac = np.clip(np.asarray(rh_pct, dtype=np.float64) / 100.0, 0.005, 1.0)

    es = 6.112 * np.exp((17.67 * tc) / (tc + 243.5))
    e = np.minimum(rh_frac * es, 0.98 * p_hpa)
    r = 0.62198 * e / np.maximum(p_hpa - e, 10.0)
    tl = 1.0 / (1.0 / np.maximum(tk - 55.0, 5.0) - np.log(rh_frac) / 2840.0) + 55.0
    th_dl = tk * np.power(1000.0 / np.maximum(p_hpa - e, 10.0), 0.2854) * np.power(tk / tl, 0.28 * r)
    theta_e_k = th_dl * np.exp((3036.0 / tl - 1.78) * r * (1.0 + 0.448 * r))
    return (theta_e_k - 273.15).astype(np.float32)


def compute_rh_pct_from_t_td(t_c: np.ndarray, td_c: np.ndarray) -> np.ndarray:
    """Compute relative humidity (%) from 2 m T and Td via Alduchov & Eskridge (1996) Magnus formula."""
    tc = np.asarray(t_c, dtype=np.float64)
    td = np.minimum(np.asarray(td_c, dtype=np.float64), tc)
    arg = (17.625 * td) / (243.04 + td) - (17.625 * tc) / (243.04 + tc)
    return np.clip(100.0 * np.exp(arg), 0.0, 100.0).astype(np.float32)


def compute_lapse_rate_ckm(
    t_lo_k: np.ndarray, z_lo_m: np.ndarray, t_hi_k: np.ndarray, z_hi_m: np.ndarray,
) -> np.ndarray:
    dz_km = np.maximum((z_hi_m.astype(np.float64) - z_lo_m.astype(np.float64)) / 1000.0, 0.05)
    return (-(t_hi_k.astype(np.float64) - t_lo_k.astype(np.float64)) / dz_km).astype(np.float32)


def compute_trapezoidal_pressure_weights(
    levels_pa: list[float],
    p_min_pa: float = 50000.0,
    p_max_pa: float = 85000.0,
) -> tuple[list[int], np.ndarray]:
    idxs = [i for i, p in enumerate(levels_pa) if p_min_pa <= p <= p_max_pa]
    pairs = sorted(((levels_pa[i], i) for i in idxs), key=lambda x: x[0])
    p_vals = np.asarray([p for p, _ in pairs], dtype=np.float64)
    weights = np.zeros(len(pairs), dtype=np.float64)
    for k in range(len(pairs) - 1):
        dp = p_vals[k + 1] - p_vals[k]
        weights[k] += 0.5 * dp
        weights[k + 1] += 0.5 * dp
    weights /= np.maximum(weights.sum(), 1.0)
    return [i for _, i in pairs], weights


def _above_ground_trapezoidal_weights(
    p_vals: np.ndarray,
    z_sel: np.ndarray,
    orog_m: np.ndarray,
) -> np.ndarray:
    n_levs, ny, nx = z_sel.shape
    valid = z_sel.astype(np.float64) >= orog_m.astype(np.float64)[None, :, :]
    w = np.zeros((n_levs, ny, nx), dtype=np.float64)
    for k in range(n_levs - 1):
        dp = float(p_vals[k + 1] - p_vals[k])
        both = valid[k] & valid[k + 1]
        if np.any(both):
            half_dp = 0.5 * dp
            w[k] += np.where(both, half_dp, 0.0)
            w[k + 1] += np.where(both, half_dp, 0.0)
    w_sum = w.sum(axis=0)
    fallback = w_sum <= 0.0
    if np.any(fallback):
        for k in range(n_levs):
            take = fallback & valid[k]
            if np.any(take):
                w[k] = np.where(take, 1.0, w[k])
                fallback = fallback & ~take
        if np.any(fallback):
            w[0] = np.where(fallback, 1.0, w[0])
        w_sum = w.sum(axis=0)
    return w / np.maximum(w_sum, 1e-12)[None, :, :]


def compute_mass_weighted_mean_scalar(
    cube: np.ndarray,
    levels_pa: list[float],
    p_min_pa: float = 50000.0,
    p_max_pa: float = 85000.0,
    z_cube: np.ndarray | None = None,
    orog_m: np.ndarray | None = None,
) -> np.ndarray:
    sel_idxs, weights = compute_trapezoidal_pressure_weights(levels_pa, p_min_pa, p_max_pa)
    sel = np.stack([cube[i] for i in sel_idxs], axis=0).astype(np.float64)
    if z_cube is not None and orog_m is not None:
        p_vals = np.asarray([levels_pa[i] for i in sel_idxs], dtype=np.float64)
        z_sel = np.stack([z_cube[i] for i in sel_idxs], axis=0)
        w3d = _above_ground_trapezoidal_weights(p_vals, z_sel, orog_m)
        return np.sum(w3d * sel, axis=0).astype(np.float32)
    return np.tensordot(weights, sel, axes=(0, 0)).astype(np.float32)


def compute_mass_weighted_mean_wind(
    u_cube: np.ndarray,
    v_cube: np.ndarray,
    levels_pa: list[float],
    p_min_pa: float = 50000.0,
    p_max_pa: float = 85000.0,
    z_cube: np.ndarray | None = None,
    orog_m: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    sel_idxs, weights = compute_trapezoidal_pressure_weights(levels_pa, p_min_pa, p_max_pa)
    sel_u = np.stack([u_cube[i] for i in sel_idxs], axis=0).astype(np.float64)
    sel_v = np.stack([v_cube[i] for i in sel_idxs], axis=0).astype(np.float64)
    if z_cube is not None and orog_m is not None:
        p_vals = np.asarray([levels_pa[i] for i in sel_idxs], dtype=np.float64)
        z_sel = np.stack([z_cube[i] for i in sel_idxs], axis=0)
        w3d = _above_ground_trapezoidal_weights(p_vals, z_sel, orog_m)
        return np.sum(w3d * sel_u, axis=0).astype(np.float32), np.sum(w3d * sel_v, axis=0).astype(np.float32)
    return np.tensordot(weights, sel_u, axes=(0, 0)).astype(np.float32), np.tensordot(weights, sel_v, axes=(0, 0)).astype(np.float32)


def compute_shear_agl_uv(
    z_cube: np.ndarray,
    u_cube: np.ndarray,
    v_cube: np.ndarray,
    u100: np.ndarray,
    v100: np.ndarray,
    u10: np.ndarray,
    v10: np.ndarray,
    orog_m: np.ndarray,
    target_agl_m: float = 6000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Interpolate `(u, v)` linearly in height to `orog_m + target_agl_m` across above-ground
    pressure levels (`gh >= orog_m + 100 m`) anchored at native `(orog_m + 100 m, u100, v100)`,
    then subtract 10 m wind `(u10, v10)`.
    """
    oro32 = orog_m.astype(np.float32)
    z_100 = oro32 + np.float32(100.0)
    z_target = oro32 + np.float32(target_agl_m)
    n_levs, ny, nx = z_cube.shape
    ut = np.empty((ny, nx), dtype=np.float32)
    vt = np.empty((ny, nx), dtype=np.float32)
    filled = np.zeros((ny, nx), dtype=bool)

    # Bracket strictly between pressure levels above `orog + 100 m` (top-down 150..1000 hPa)
    for k in range(n_levs - 1, 0, -1):
        z_lo = z_cube[k]
        z_hi = z_cube[k - 1]
        m = (~filled) & (z_lo >= z_100) & (z_lo <= z_target) & (z_target <= z_hi)
        if np.any(m):
            frac = (z_target[m] - z_lo[m]) / np.maximum(z_hi[m] - z_lo[m], np.float32(1.0))
            ut[m] = u_cube[k, m] + frac * (u_cube[k - 1, m] - u_cube[k, m])
            vt[m] = v_cube[k, m] + frac * (v_cube[k - 1, m] - v_cube[k, m])
            filled[m] = True

    # Gap between native `orog + 100 m` (100u/100v) and lowest pressure level strictly above `orog + 100 m`
    rem = ~filled
    if np.any(rem):
        for k in range(n_levs - 1, -1, -1):
            z_hi = z_cube[k]
            m = (~filled) & (z_hi >= z_100) & (z_100 <= z_target) & (z_target <= z_hi)
            if np.any(m):
                frac = (z_target[m] - z_100[m]) / np.maximum(z_hi[m] - z_100[m], np.float32(1.0))
                ut[m] = u100[m] + frac * (u_cube[k, m] - u100[m])
                vt[m] = v100[m] + frac * (v_cube[k, m] - v100[m])
                filled[m] = True

    rem = ~filled
    if np.any(rem):
        above_top = rem & (z_target > z_cube[0])
        ut[above_top] = u_cube[0, above_top]
        vt[above_top] = v_cube[0, above_top]
        below_100 = rem & (~above_top)
        ut[below_100] = u100[below_100]
        vt[below_100] = v100[below_100]

    return (ut - u10).astype(np.float32), (vt - v10).astype(np.float32)


def _scan_free_atm_zero_m(
    z_m: np.ndarray,
    val_c: np.ndarray,
    sfc_c: np.ndarray,
    orog_m: np.ndarray,
    sea_lvl_c: np.ndarray,
) -> np.ndarray:
    tc = np.asarray(val_c, dtype=np.float64)
    z64 = np.asarray(z_m, dtype=np.float64)
    oro64 = np.asarray(orog_m, dtype=np.float64)
    sf64 = np.asarray(sfc_c, dtype=np.float64)
    sea64 = np.asarray(sea_lvl_c, dtype=np.float64)

    n_levs, ny, nx = tc.shape
    z_out = np.zeros((ny, nx), dtype=np.float64)
    found = np.zeros((ny, nx), dtype=bool)

    for k in range(n_levs - 1):
        skip_sub_sea = ((z64[k] > oro64 + 2.0) | (z64[k] <= 0.0)) & (z64[k + 1] <= 0.0) & (sf64 > 0.0)
        m = (~found) & (~skip_sub_sea) & (tc[k] <= 0.0) & (tc[k + 1] > 0.0)
        if np.any(m):
            denom = np.maximum(tc[k + 1, m] - tc[k, m], 1e-4)
            frac = (0.0 - tc[k, m]) / denom
            z_out[m] = z64[k, m] + frac * (z64[k + 1, m] - z64[k, m])
            found[m] = True

    rem = ~found
    low_sfc = rem & (z64[-1] > oro64 + 2.0) & (tc[-1] <= 0.0) & (sf64 > 0.0)
    if np.any(low_sfc):
        denom = np.maximum(sf64[low_sfc] - tc[-1, low_sfc], 1e-4)
        frac = (0.0 - tc[-1, low_sfc]) / denom
        z_out[low_sfc] = z64[-1, low_sfc] + frac * ((oro64[low_sfc] + 2.0) - z64[-1, low_sfc])
        found[low_sfc] = True

    rem = ~found
    ug_sea = rem & (z64[-1] <= oro64 + 2.0) & (z64[-1] > 0.0) & (tc[-1] <= 0.0) & (sea64 > 0.0)
    if np.any(ug_sea):
        denom = np.maximum(sea64[ug_sea] - tc[-1, ug_sea], 1e-4)
        frac = (0.0 - tc[-1, ug_sea]) / denom
        z_out[ug_sea] = z64[-1, ug_sea] + frac * (0.0 - z64[-1, ug_sea])
        found[ug_sea] = True

    rem = ~found
    deep_low_sfc = rem & (z64[-1] <= 0.0) & (sf64 > 0.0)
    if np.any(deep_low_sfc):
        z_sfc = oro64 + 2.0
        for k in range(n_levs - 1, -1, -1):
            m = deep_low_sfc & (~found) & (z64[k] > z_sfc) & (tc[k] <= 0.0)
            if np.any(m):
                denom = np.maximum(sf64[m] - tc[k, m], 1e-4)
                frac = (0.0 - tc[k, m]) / denom
                z_out[m] = z64[k, m] + frac * (z_sfc[m] - z64[k, m])
                found[m] = True

    warm_top = (~found) & (tc[0] > 0.0)
    if np.any(warm_top):
        z_out[warm_top] = z64[0, warm_top]

    return np.clip(np.nan_to_num(z_out, nan=0.0), 0.0, 8000.0).astype(np.float32)


def _compute_subsurface_const_w_rh(
    z_m: np.ndarray,
    t_k: np.ndarray,
    rh_frac: np.ndarray,
    orog_m: np.ndarray,
    levels_pa: list[float],
) -> tuple[np.ndarray, np.ndarray]:
    n_levs, ny, nx = t_k.shape
    p_hpa_3d = (np.asarray(levels_pa, dtype=np.float64) / 100.0)[:, None, None]
    tc_3d = t_k.astype(np.float64) - 273.15
    rh_clip = np.clip(rh_frac.astype(np.float64), 0.005, 1.0)

    eps = 0.62198
    es_3d = 6.1094 * np.exp(17.625 * tc_3d / (tc_3d + 243.04))
    e_3d = np.minimum(rh_clip * es_3d, 0.99 * p_hpa_3d)
    w_3d = eps * e_3d / np.maximum(p_hpa_3d - e_3d, 1.0)

    above = z_m.astype(np.float64) >= orog_m.astype(np.float64)[None, :, :]
    k_base = np.where(above, np.arange(n_levs)[:, None, None], -1).max(axis=0)
    k_safe = np.clip(k_base, 0, n_levs - 1)
    yy, xx = np.indices((ny, nx))
    w_base = w_3d[k_safe, yy, xx]

    e_cw = (w_base[None, :, :] * p_hpa_3d) / (eps + w_base[None, :, :])
    rh_cw = np.clip(e_cw / np.maximum(es_3d, 1e-6), 0.005, 1.0)
    return np.where(above, rh_clip, rh_cw).astype(np.float32), w_base


def compute_freezing_level_m(
    z_m: np.ndarray,
    t_k: np.ndarray,
    t2m_c: np.ndarray,
    orog_m: np.ndarray,
    lapse_k_per_m: float = 0.0065,
) -> np.ndarray:
    t_c = t_k.astype(np.float64) - 273.15
    t0_c = t_c[-1] + lapse_k_per_m * z_m[-1].astype(np.float64)
    return _scan_free_atm_zero_m(z_m, t_c, t2m_c, orog_m, t0_c)


def compute_wet_bulb_c(t_k: np.ndarray, rh_frac: np.ndarray, p_pa: np.ndarray) -> np.ndarray:
    tc = np.asarray(t_k, dtype=np.float64) - 273.15
    rh = np.clip(np.asarray(rh_frac, dtype=np.float64), 0.005, 1.0)
    p_hpa = np.maximum(np.asarray(p_pa, dtype=np.float64) / 100.0, 50.0)

    eps = 0.62198
    es_tc = 6.1094 * np.exp(17.625 * tc / (tc + 243.04))
    e_hpa = np.minimum(rh * es_tc, 0.99 * p_hpa)
    w = eps * e_hpa / np.maximum(p_hpa - e_hpa, 1.0)
    ln_r = np.log(np.maximum(e_hpa / 6.1094, 1e-10))
    td = 243.04 * ln_r / (17.625 - ln_r)
    tw = 0.5 * (tc + td)

    cpm = 1005.0 + 1850.0 * w
    for _ in range(8):
        lv = 2.501e6 - 2370.0 * tw
        esw = 6.1094 * np.exp(17.625 * tw / (tw + 243.04))
        denom_p = np.maximum(p_hpa - esw, 1.0)
        ws = eps * esw / denom_p
        des = esw * (17.625 * 243.04) / ((tw + 243.04) ** 2)
        dws = (eps * p_hpa / (denom_p * denom_p)) * des
        fn = lv * (ws - w) - cpm * (tc - tw)
        dfn = lv * dws - 2370.0 * (ws - w) + cpm
        tw = np.clip(tw - fn / np.maximum(dfn, 1e-6), td - 1.0, tc)
    return tw.astype(np.float32)


def compute_wet_bulb_zero_m(
    z_m: np.ndarray,
    t_k: np.ndarray,
    rh_frac: np.ndarray,
    t2m_c: np.ndarray,
    rh2m_frac: np.ndarray,
    sp_pa: np.ndarray,
    mslp_hpa: np.ndarray,
    orog_m: np.ndarray,
    zfreeze_m: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    p_3d = np.asarray(FREEZE_LEVELS_PA, dtype=np.float32)[:, None, None]
    rh_cw_cube, w_base = _compute_subsurface_const_w_rh(z_m, t_k, rh_frac, orog_m, FREEZE_LEVELS_PA)
    tw_cube_c = compute_wet_bulb_c(t_k, rh_cw_cube, p_3d)
    p_sfc_pa = np.clip(np.asarray(sp_pa, dtype=np.float32), 30000.0, 108000.0)
    tw2m_c = compute_wet_bulb_c(t2m_c + np.float32(273.15), rh2m_frac, p_sfc_pa)

    tw0_c = np.full(orog_m.shape, -999.0, dtype=np.float64)
    ug_m = (z_m[-1].astype(np.float64) <= orog_m.astype(np.float64) + 2.0) & (z_m[-1].astype(np.float64) > 0.0) & (tw_cube_c[-1] <= 0.0)
    if np.any(ug_m):
        t0_c = (t_k[-1, ug_m].astype(np.float64) - 273.15) + 0.0065 * z_m[-1, ug_m].astype(np.float64)
        p0_hpa = np.maximum(mslp_hpa[ug_m].astype(np.float64), 500.0)
        es0 = 6.1094 * np.exp(17.625 * t0_c / (t0_c + 243.04))
        e0 = (w_base[ug_m] * p0_hpa) / (0.62198 + w_base[ug_m])
        rh0 = np.clip(e0 / np.maximum(es0, 1e-6), 0.005, 1.0)
        tw0_c[ug_m] = compute_wet_bulb_c(t0_c + 273.15, rh0, p0_hpa * 100.0).astype(np.float64)

    zwbz_m = _scan_free_atm_zero_m(z_m, tw_cube_c, tw2m_c, orog_m, tw0_c)
    if zfreeze_m is not None:
        zwbz_m = np.minimum(zwbz_m, zfreeze_m).astype(np.float32)
    return zwbz_m, tw2m_c.astype(np.float32)


def compute_vv_cms_masked(
    w_pas_cube: np.ndarray,
    t_vv_k: np.ndarray,
    q_vv_kgkg: np.ndarray,
    z_vv_m: np.ndarray,
    orog_m: np.ndarray,
) -> np.ndarray:
    """Convert pressure velocity `omega (Pa/s)` to geometric `w (cm/s)` hydrostatically, masked NaN below terrain."""
    p_pa = np.asarray([p * 100.0 for p in VV_LEVELS_HPA], dtype=np.float64)[:, None, None]
    tv = t_vv_k.astype(np.float64) * (1.0 + 0.608 * np.clip(q_vv_kgkg.astype(np.float64), 0.0, None))
    w_cms = -100.0 * w_pas_cube.astype(np.float64) * 287.058 * tv / (p_pa * 9.80665)
    below = z_vv_m.astype(np.float64) < orog_m.astype(np.float64)[None, :, :]
    return np.where(below, np.nan, w_cms).astype(np.float32)


def _slice_subgrid(arr: np.ndarray, r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
    if np.ndim(arr) == 0:
        return arr
    return np.ascontiguousarray(arr[..., r0:r1, c0:c1], dtype=arr.dtype)


def _slice_ea_to_eu(arr: np.ndarray) -> np.ndarray:
    return _slice_subgrid(arr, EU_IN_EA_R0, EU_IN_EA_R1, EU_IN_EA_C0, EU_IN_EA_C1)


def _slice_ea_to_gr(arr: np.ndarray) -> np.ndarray:
    return _slice_subgrid(arr, GR_IN_EA_R0, GR_IN_EA_R1, GR_IN_EA_C0, GR_IN_EA_C1)


def _slice_eu_to_gr(arr: np.ndarray) -> np.ndarray:
    return _slice_subgrid(arr, GR_IN_EU_R0, GR_IN_EU_R1, GR_IN_EU_C0, GR_IN_EU_C1)


# ---------------------------------------------------------------------------
# Cache-Deduplicated Orography & Auxiliary Previous-Step Fetchers
# ---------------------------------------------------------------------------
def fetch_orography_subgrid(ymd: str, cyc: str, subgrid: str, cache_dir: Path, cache_only: bool = False) -> np.ndarray:
    cache_dir.mkdir(parents=True, exist_ok=True)
    ea_cf = cache_dir / f"orography_ea_{ymd}_{cyc}z.npz"
    if subgrid in ("eu", "gr") and ea_cf.exists():
        with np.load(ea_cf, allow_pickle=False) as ld:
            raw_ea = ld["orog_m"]
        return (_slice_ea_to_eu(raw_ea) if subgrid == "eu" else _slice_ea_to_gr(raw_ea)).copy()
    if subgrid == "gr":
        eu_cf = cache_dir / f"orography_eu_{ymd}_{cyc}z.npz"
        if eu_cf.exists():
            with np.load(eu_cf, allow_pickle=False) as ld:
                return _slice_eu_to_gr(ld["orog_m"]).copy()

    cf = cache_dir / f"orography_{subgrid}_{ymd}_{cyc}z.npz"
    if cf.exists():
        with np.load(cf, allow_pickle=False) as ld:
            return ld["orog_m"]

    if cache_only:
        raise FileNotFoundError(f"Missing local orography cache in --cache-only mode: {cf}")

    idx_bytes = ecmwf_get(sfc_rel(ymd, cyc, 0, "index"), timeout=30)
    recs = parse_ecmwf_index(idx_bytes.decode("utf-8"))
    rec = select_ecmwf_record(recs, "z", levtype="sfc")
    raw = fetch_coalesced_subgrid_records(sfc_rel(ymd, cyc, 0, "grib2"), [("z_sfc", rec)], subgrid=subgrid)
    orog = np.clip(raw["z_sfc"] / 9.80665, 0.0, None).astype(np.float32)
    _atomic_savez(cf, orog_m=orog)
    return orog


def _load_cached_2d_field(
    ymd: str, cyc: str, fhr: int, field_key: str, subgrid: str, cache_dir: Path,
) -> np.ndarray | None:
    for src in ("ea", "eu", "gr"):
        if src == "eu" and subgrid == "ea":
            continue
        if src == "gr" and subgrid in ("ea", "eu"):
            continue
        cf = cache_dir / f"nh_ecmwf_{src}_{ymd}_{cyc}z_f{fhr:03d}.npz"
        if cf.exists():
            with np.load(cf, allow_pickle=False) as loaded:
                if field_key in loaded.files:
                    arr = loaded[field_key]
                    if src == subgrid:
                        return arr.astype(np.float32)
                    if src == "ea" and subgrid == "eu":
                        return _slice_ea_to_eu(arr).astype(np.float32)
                    if src == "ea" and subgrid == "gr":
                        return _slice_ea_to_gr(arr).astype(np.float32)
                    if src == "eu" and subgrid == "gr":
                        return _slice_eu_to_gr(arr).astype(np.float32)
    return None


def _fetch_aux_sfc_subgrid(
    ymd: str, cyc: str, fhr: int, param: str, scale: float,
    prefix: str, cache_key: str, subgrid: str, cache_dir: Path,
    zero_fill: bool = False, clip_nonneg: bool = False, cache_only: bool = False,
) -> np.ndarray | None:
    if fhr == 0 and param in ("tp", "ssrd"):
        sp = SUBGRID_SPECS[subgrid]
        return np.zeros((sp["ny"], sp["nx"]), dtype=np.float32)

    cached = _load_cached_2d_field(ymd, cyc, fhr, cache_key, subgrid, cache_dir)
    if cached is not None:
        return cached

    for src in ("ea", "eu", "gr"):
        if src == "eu" and subgrid == "ea":
            continue
        if src == "gr" and subgrid in ("ea", "eu"):
            continue
        aux_cf = cache_dir / f"{prefix}_{src}_{ymd}_{cyc}z_f{fhr:03d}.npz"
        if aux_cf.exists():
            with np.load(aux_cf, allow_pickle=False) as ld:
                arr = ld[cache_key]
            if src == subgrid:
                return arr
            if src == "ea" and subgrid == "eu":
                return _slice_ea_to_eu(arr).copy()
            if src == "ea" and subgrid == "gr":
                return _slice_ea_to_gr(arr).copy()
            return _slice_eu_to_gr(arr).copy()

    if cache_only:
        return None

    try:
        idx_bytes = ecmwf_get(sfc_rel(ymd, cyc, fhr, "index"), timeout=30)
        recs = parse_ecmwf_index(idx_bytes.decode("utf-8"))
        rec = select_ecmwf_record(recs, param, levtype="sfc")
        raw = fetch_coalesced_subgrid_records(
            sfc_rel(ymd, cyc, fhr, "grib2"),
            [(param, rec)],
            subgrid=subgrid,
            zero_fill_keys={param} if zero_fill else None,
        )
    except (FileNotFoundError, KeyError):
        return None

    arr = (raw[param] * scale).astype(np.float32)
    if clip_nonneg:
        arr = np.clip(arr, 0.0, None).astype(np.float32)
    _atomic_savez(cache_dir / f"{prefix}_{subgrid}_{ymd}_{cyc}z_f{fhr:03d}.npz", **{cache_key: arr})
    return arr


def get_prev_mslp_hpa(ymd: str, cyc: str, fhr: int, subgrid: str, cache_dir: Path, cache_only: bool = False) -> np.ndarray | None:
    if fhr < 0:
        return None
    return _fetch_aux_sfc_subgrid(
        ymd, cyc, fhr, "msl", 1.0 / 100.0, "aux_mslp", "mslp_hpa", subgrid, cache_dir, cache_only=cache_only,
    )


def get_prev_swe_mm(ymd: str, cyc: str, fhr: int, subgrid: str, cache_dir: Path, cache_only: bool = False) -> np.ndarray | None:
    if fhr < 0:
        return None
    return _fetch_aux_sfc_subgrid(
        ymd, cyc, fhr, "sd", 1000.0, "aux_swe", "swe_mm", subgrid, cache_dir,
        zero_fill=True, clip_nonneg=True, cache_only=cache_only,
    )


def get_prev_tp_mm(ymd: str, cyc: str, fhr: int, subgrid: str, cache_dir: Path, cache_only: bool = False) -> np.ndarray | None:
    if fhr < 0:
        return None
    return _fetch_aux_sfc_subgrid(
        ymd, cyc, fhr, "tp", 1000.0, "aux_tp", "tp_cum_mm", subgrid, cache_dir,
        zero_fill=True, clip_nonneg=True, cache_only=cache_only,
    )


def get_prev_ssrd_jm2(ymd: str, cyc: str, fhr: int, subgrid: str, cache_dir: Path, cache_only: bool = False) -> np.ndarray | None:
    if fhr < 0:
        return None
    return _fetch_aux_sfc_subgrid(
        ymd, cyc, fhr, "ssrd", 1.0, "aux_ssrd", "ssrd_cum_jm2", subgrid, cache_dir,
        zero_fill=True, clip_nonneg=True, cache_only=cache_only,
    )


# ---------------------------------------------------------------------------
# Subgrid Field Assembly
# ---------------------------------------------------------------------------
def _build_step_subgrid_fields(
    subgrid: str,
    z_all_cube: np.ndarray,
    t_freeze_cube: np.ndarray,
    r_freeze_pct_cube: np.ndarray,
    u_all_cube: np.ndarray,
    v_all_cube: np.ndarray,
    w_vv_cube: np.ndarray,
    q_vv_cube: np.ndarray,
    u10: np.ndarray,
    v10: np.ndarray,
    u100: np.ndarray,
    v100: np.ndarray,
    msl_pa: np.ndarray,
    sp_pa: np.ndarray,
    t2m_k: np.ndarray,
    td2m_k: np.ndarray,
    mucape_jkg: np.ndarray,
    cloud_total_frac: np.ndarray,
    cloud_low_frac: np.ndarray,
    cloud_mid_frac: np.ndarray,
    cloud_high_frac: np.ndarray,
    sd_m: np.ndarray,
    tp_m: np.ndarray,
    ssrd_jm2: np.ndarray,
    gust10m_ms: np.ndarray,
    tcwv_kgm2: np.ndarray,
    orog_m: np.ndarray,
) -> dict[str, np.ndarray]:
    """Assemble all 52-map fields for `ea`, `eu`, or `gr`."""
    lat0_deg = SUBGRID_LAT0[subgrid]
    z_freeze_cube = z_all_cube[FREEZE_SLICE_IDX]

    ip_500_f = FREEZE_LEVELS_HPA.index(500)
    ip_700_f = FREEZE_LEVELS_HPA.index(700)
    ip_850_f = FREEZE_LEVELS_HPA.index(850)
    ip_925_f = FREEZE_LEVELS_HPA.index(925)
    ip_1000_f = FREEZE_LEVELS_HPA.index(1000)

    ip_300_a = ALL_PL_LEVELS_HPA.index(300)
    ip_500_a = ALL_PL_LEVELS_HPA.index(500)
    ip_700_a = ALL_PL_LEVELS_HPA.index(700)
    ip_850_a = ALL_PL_LEVELS_HPA.index(850)

    # ECMWF IFS `r` is already in % (clamp spectral overshoot)
    rh_pct_cube = np.clip(r_freeze_pct_cube, 0.0, 100.0).astype(np.float32)
    rh_frac_cube = np.clip(rh_pct_cube / 100.0, 0.005, 1.0).astype(np.float32)

    mslp_hpa = (msl_pa / 100.0).astype(np.float32)
    t2m_c = (t2m_k - 273.15).astype(np.float32)
    td2m_c = np.minimum(td2m_k - 273.15, t2m_c).astype(np.float32)
    rh2m_pct = compute_rh_pct_from_t_td(t2m_c, td2m_c)
    rh2m_frac = np.clip(rh2m_pct / 100.0, 0.005, 1.0).astype(np.float32)

    zfreeze_m = compute_freezing_level_m(z_freeze_cube, t_freeze_cube, t2m_c, orog_m)
    zwbz_m, tw2m_c = compute_wet_bulb_zero_m(
        z_freeze_cube, t_freeze_cube, rh_frac_cube, t2m_c, rh2m_frac, sp_pa, mslp_hpa, orog_m, zfreeze_m=zfreeze_m,
    )

    rh_850_500_pct = np.clip(
        compute_mass_weighted_mean_scalar(
            rh_pct_cube[RH_850_500_SLICE_IDX], RH_850_500_LEVELS_PA, 50000.0, 85000.0,
            z_cube=z_freeze_cube[RH_850_500_SLICE_IDX], orog_m=orog_m,
        ),
        0.0, 100.0,
    ).astype(np.float32)

    u_mean_850_500, v_mean_850_500 = compute_mass_weighted_mean_wind(
        u_all_cube, v_all_cube, ALL_PL_LEVELS_PA, 50000.0, 85000.0, z_cube=z_all_cube, orog_m=orog_m,
    )
    shear01_u, shear01_v = compute_shear_agl_uv(z_all_cube, u_all_cube, v_all_cube, u100, v100, u10, v10, orog_m, 1000.0)
    shear03_u, shear03_v = compute_shear_agl_uv(z_all_cube, u_all_cube, v_all_cube, u100, v100, u10, v10, orog_m, 3000.0)
    shear06_u, shear06_v = compute_shear_agl_uv(z_all_cube, u_all_cube, v_all_cube, u100, v100, u10, v10, orog_m, 6000.0)

    u500 = u_all_cube[ip_500_a]
    v500 = v_all_cube[ip_500_a]
    u700 = u_all_cube[ip_700_a]
    v700 = v_all_cube[ip_700_a]
    u850 = u_all_cube[ip_850_a]
    v850 = v_all_cube[ip_850_a]
    t850_c = (t_freeze_cube[ip_850_f] - 273.15).astype(np.float32)

    vort500_1e5 = compute_relative_vorticity_1e5(u500, v500, lat0_deg)
    vort500_s = gaussian_filter(vort500_1e5.astype(np.float64), sigma=1.5) * 1e-5
    lat_deg = lat0_deg + np.arange(vort500_s.shape[0], dtype=np.float64) * ECMWF_DLAT
    f_cor = (2.0 * 7.292115e-5 * np.sin(np.radians(np.clip(lat_deg, -88.5, 88.5))))[:, None]
    pva500_1e9 = (compute_horizontal_advection(u500, v500, vort500_s + f_cor, lat0_deg) * 1e9).astype(np.float32)
    tadv850_kh = (compute_horizontal_advection(u850, v850, t850_c, lat0_deg) * 3600.0).astype(np.float32)

    vv_idx = [ALL_PL_LEVELS_HPA.index(p) for p in VV_LEVELS_HPA]
    vv_t_idx = [FREEZE_LEVELS_HPA.index(p) for p in VV_LEVELS_HPA]
    vv_cube = compute_vv_cms_masked(w_vv_cube, t_freeze_cube[vv_t_idx], q_vv_cube, z_all_cube[vv_idx], orog_m)

    return {
        "z500_dam": (z_freeze_cube[ip_500_f] / 10.0).astype(np.float32),
        "z700_dam": (z_freeze_cube[ip_700_f] / 10.0).astype(np.float32),
        "z850_dam": (z_freeze_cube[ip_850_f] / 10.0).astype(np.float32),
        "z925_dam": (z_freeze_cube[ip_925_f] / 10.0).astype(np.float32),
        "thick_850_1000_m": (z_freeze_cube[ip_850_f] - z_freeze_cube[ip_1000_f]).astype(np.float32),
        "thick_925_1000_m": (z_freeze_cube[ip_925_f] - z_freeze_cube[ip_1000_f]).astype(np.float32),
        "mslp_hpa": mslp_hpa,
        "t850_c": t850_c,
        "t925_c": (t_freeze_cube[ip_925_f] - 273.15).astype(np.float32),
        "t2m_c": t2m_c,
        "tw2m_c": tw2m_c,
        "td2m_c": td2m_c,
        "rh2m_pct": rh2m_pct,
        "u10": u10.astype(np.float32),
        "v10": v10.astype(np.float32),
        "u300": u_all_cube[ip_300_a].astype(np.float32),
        "v300": v_all_cube[ip_300_a].astype(np.float32),
        "u500": u500.astype(np.float32),
        "v500": v500.astype(np.float32),
        "u700": u700.astype(np.float32),
        "v700": v700.astype(np.float32),
        "u850": u850.astype(np.float32),
        "v850": v850.astype(np.float32),
        "zfreeze_m": zfreeze_m,
        "zwbz_m": zwbz_m,
        "rh850_pct": rh_pct_cube[ip_850_f],
        "rh700_pct": rh_pct_cube[ip_700_f],
        "rh500_pct": rh_pct_cube[ip_500_f],
        "rh_850_500_pct": rh_850_500_pct,
        "mucape_jkg": np.clip(mucape_jkg, 0.0, None).astype(np.float32),
        "theta_e850_c": compute_theta_e_bolton_c(t850_c, rh_pct_cube[ip_850_f], p_hpa=850.0),
        "vort850_1e5": compute_relative_vorticity_1e5(u850, v850, lat0_deg),
        "vort700_1e5": compute_relative_vorticity_1e5(u700, v700, lat0_deg),
        "vort500_1e5": vort500_1e5,
        "u_mean_850_500": u_mean_850_500,
        "v_mean_850_500": v_mean_850_500,
        "shear01_u": shear01_u,
        "shear01_v": shear01_v,
        "shear03_u": shear03_u,
        "shear03_v": shear03_v,
        "shear06_u": shear06_u,
        "shear06_v": shear06_v,
        "lapse_700_500_ckm": compute_lapse_rate_ckm(
            t_freeze_cube[ip_700_f], z_freeze_cube[ip_700_f], t_freeze_cube[ip_500_f], z_freeze_cube[ip_500_f]
        ),
        "lapse_850_500_ckm": compute_lapse_rate_ckm(
            t_freeze_cube[ip_850_f], z_freeze_cube[ip_850_f], t_freeze_cube[ip_500_f], z_freeze_cube[ip_500_f]
        ),
        "tadv850_kh": tadv850_kh,
        "pva500_1e9": pva500_1e9,
        "cloud_total_pct": np.clip(cloud_total_frac * 100.0, 0.0, 100.0).astype(np.float32),
        "cloud_low_pct": np.clip(cloud_low_frac * 100.0, 0.0, 100.0).astype(np.float32),
        "cloud_mid_pct": np.clip(cloud_mid_frac * 100.0, 0.0, 100.0).astype(np.float32),
        "cloud_high_pct": np.clip(cloud_high_frac * 100.0, 0.0, 100.0).astype(np.float32),
        "vv850_cms": vv_cube[0],
        "vv700_cms": vv_cube[1],
        "vv500_cms": vv_cube[2],
        "swe_mm": np.clip(sd_m * 1000.0, 0.0, None).astype(np.float32),
        "tp_cum_mm": np.clip(tp_m * 1000.0, 0.0, None).astype(np.float32),
        "ssrd_cum_jm2": np.clip(ssrd_jm2, 0.0, None).astype(np.float32),
        "gust10m_kmh": np.clip(gust10m_ms * 3.6, 0.0, None).astype(np.float32),
        "tcwv_mm": np.clip(tcwv_kgm2, 0.0, None).astype(np.float32),
        "_schema_version": np.int32(CACHE_SCHEMA_VERSION),
    }


def _fetch_gust_array_ms(
    ymd: str, cyc: str, fhr: int, sfc_recs: list[dict[str, Any]], sfc_raw: dict[str, np.ndarray], subgrid: str,
) -> np.ndarray:
    if fhr < 3:
        sp = SUBGRID_SPECS[subgrid]
        return np.zeros((sp["ny"], sp["nx"]), dtype=np.float32)

    if fhr <= 90 or fhr >= 150:
        return sfc_raw["gust"]

    if 126 <= fhr <= 144 and fhr % 6 == 0:
        g_curr = sfc_raw["gust"]
        prev_idx_bytes = ecmwf_get(sfc_rel(ymd, cyc, fhr - 3, "index"), timeout=30)
        prev_recs = parse_ecmwf_index(prev_idx_bytes.decode("utf-8"))
        prev_rec = select_ecmwf_record(prev_recs, "10fg3", levtype="sfc")
        g_prev = fetch_coalesced_subgrid_records(
            sfc_rel(ymd, cyc, fhr - 3, "grib2"), [("gust_prev", prev_rec)], subgrid=subgrid, zero_fill_keys={"gust_prev"},
        )["gust_prev"]
        return np.maximum(g_prev, g_curr).astype(np.float32)

    return sfc_raw["gust"]


def _download_subgrid_fields(
    ymd: str, cyc: str, fhr: int, subgrid: str, orog_m: np.ndarray,
) -> dict[str, np.ndarray]:
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_sfc_idx = pool.submit(ecmwf_get, sfc_rel(ymd, cyc, fhr, "index"), None, 30)
        f_pl_idx = pool.submit(ecmwf_get, pl_rel(ymd, cyc, fhr, "index"), None, 30)
        sfc_recs = parse_ecmwf_index(f_sfc_idx.result().decode("utf-8"))
        pl_recs = parse_ecmwf_index(f_pl_idx.result().decode("utf-8"))

    sfc_targets: list[tuple[str, dict[str, Any]]] = [
        ("msl", select_ecmwf_record(sfc_recs, "msl", levtype="sfc")),
        ("sp", select_ecmwf_record(sfc_recs, "sp", levtype="sfc")),
        ("2t", select_ecmwf_record(sfc_recs, "2t", levtype="sfc")),
        ("2d", select_ecmwf_record(sfc_recs, "2d", levtype="sfc")),
        ("10u", select_ecmwf_record(sfc_recs, "10u", levtype="sfc")),
        ("10v", select_ecmwf_record(sfc_recs, "10v", levtype="sfc")),
        ("100u", select_ecmwf_record(sfc_recs, "100u", levtype="sfc")),
        ("100v", select_ecmwf_record(sfc_recs, "100v", levtype="sfc")),
        ("sd", select_ecmwf_record(sfc_recs, "sd", levtype="sfc")),
        ("tcc", select_ecmwf_record(sfc_recs, "tcc", levtype="sfc")),
        ("lcc", select_ecmwf_record(sfc_recs, "lcc", levtype="sfc")),
        ("mcc", select_ecmwf_record(sfc_recs, "mcc", levtype="sfc")),
        ("hcc", select_ecmwf_record(sfc_recs, "hcc", levtype="sfc")),
        ("mucape", select_ecmwf_record(sfc_recs, "mucape", levtype="sfc")),
        ("tcwv", select_ecmwf_record(sfc_recs, "tcwv", levtype="sfc")),
    ]
    if fhr >= 3:
        sfc_targets.append(("tp", select_ecmwf_record(sfc_recs, "tp", levtype="sfc")))
        sfc_targets.append(("ssrd", select_ecmwf_record(sfc_recs, "ssrd", levtype="sfc")))
        gust_param = "10fg" if (fhr <= 90 or fhr >= 150) else "10fg3"
        sfc_targets.append(("gust", select_ecmwf_record(sfc_recs, gust_param, levtype="sfc")))

    pl_targets: list[tuple[str, dict[str, Any]]] = []
    for p_hpa in ALL_PL_LEVELS_HPA:
        pl_targets.append((f"gh_{p_hpa}", select_ecmwf_record(pl_recs, "gh", levtype="pl", levelist=p_hpa)))
        pl_targets.append((f"u_{p_hpa}", select_ecmwf_record(pl_recs, "u", levtype="pl", levelist=p_hpa)))
        pl_targets.append((f"v_{p_hpa}", select_ecmwf_record(pl_recs, "v", levtype="pl", levelist=p_hpa)))
    for p_hpa in FREEZE_LEVELS_HPA:
        pl_targets.append((f"t_{p_hpa}", select_ecmwf_record(pl_recs, "t", levtype="pl", levelist=p_hpa)))
        pl_targets.append((f"r_{p_hpa}", select_ecmwf_record(pl_recs, "r", levtype="pl", levelist=p_hpa)))
    for p_hpa in VV_LEVELS_HPA:
        pl_targets.append((f"w_{p_hpa}", select_ecmwf_record(pl_recs, "w", levtype="pl", levelist=p_hpa)))
        pl_targets.append((f"q_{p_hpa}", select_ecmwf_record(pl_recs, "q", levtype="pl", levelist=p_hpa)))

    sfc_zf = {"tp", "ssrd", "sd", "gust", "mucape", "tcc", "lcc", "mcc", "hcc", "tcwv"}
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_sfc = pool.submit(fetch_coalesced_subgrid_records, sfc_rel(ymd, cyc, fhr, "grib2"), sfc_targets, subgrid, sfc_zf)
        f_pl = pool.submit(fetch_coalesced_subgrid_records, pl_rel(ymd, cyc, fhr, "grib2"), pl_targets, subgrid, None)
        sfc_raw = f_sfc.result()
        pl_raw = f_pl.result()

    sp = SUBGRID_SPECS[subgrid]
    zeros2d = np.zeros((sp["ny"], sp["nx"]), dtype=np.float32)
    tp_m = sfc_raw.get("tp", zeros2d)
    ssrd_jm2 = sfc_raw.get("ssrd", zeros2d)
    gust_ms = _fetch_gust_array_ms(ymd, cyc, fhr, sfc_recs, sfc_raw, subgrid)

    z_all = np.stack([pl_raw[f"gh_{p}"] for p in ALL_PL_LEVELS_HPA], axis=0)
    u_all = np.stack([pl_raw[f"u_{p}"] for p in ALL_PL_LEVELS_HPA], axis=0)
    v_all = np.stack([pl_raw[f"v_{p}"] for p in ALL_PL_LEVELS_HPA], axis=0)
    t_frz = np.stack([pl_raw[f"t_{p}"] for p in FREEZE_LEVELS_HPA], axis=0)
    r_frz = np.stack([pl_raw[f"r_{p}"] for p in FREEZE_LEVELS_HPA], axis=0)
    w_vv = np.stack([pl_raw[f"w_{p}"] for p in VV_LEVELS_HPA], axis=0)
    q_vv = np.stack([pl_raw[f"q_{p}"] for p in VV_LEVELS_HPA], axis=0)

    return _build_step_subgrid_fields(
        subgrid, z_all, t_frz, r_frz, u_all, v_all, w_vv, q_vv,
        sfc_raw["10u"], sfc_raw["10v"], sfc_raw["100u"], sfc_raw["100v"],
        sfc_raw["msl"], sfc_raw["sp"], sfc_raw["2t"], sfc_raw["2d"],
        sfc_raw["mucape"], sfc_raw["tcc"], sfc_raw["lcc"], sfc_raw["mcc"], sfc_raw["hcc"],
        sfc_raw["sd"], tp_m, ssrd_jm2, gust_ms, sfc_raw["tcwv"], orog_m,
    )


def _is_cache_complete(files: list[str], npz_obj: Any) -> bool:
    if "_schema_version" not in files:
        return False
    ver = int(np.asarray(npz_obj["_schema_version"]).flat[0])
    return ver >= CACHE_SCHEMA_VERSION and ALL_CACHE_REQUIRED.issubset(files)


def _populate_step_aux_fields(
    ymd: str,
    cyc: str,
    fhr: int,
    subgrid: str,
    fields: dict[str, np.ndarray],
    cache_dir: Path,
    need_precip: bool = True,
    need_solar: bool = True,
    need_tend3h: bool = True,
    need_dswe24: bool = True,
    cache_only: bool = False,
) -> None:
    if need_precip and fhr >= 3 and "tp_cum_mm" in fields:
        tp_curr = fields["tp_cum_mm"]
        fields["accum_precip_mm"] = tp_curr
        acc_h = precip_period_for_fhr(fhr)
        if acc_h is not None:
            prev_tp = get_prev_tp_mm(ymd, cyc, fhr - acc_h, subgrid, cache_dir, cache_only=cache_only)
            if prev_tp is not None:
                fields["precip_mm"] = np.clip(tp_curr - prev_tp, 0.0, None).astype(np.float32)
        if fhr >= 24:
            prev_tp24 = get_prev_tp_mm(ymd, cyc, fhr - 24, subgrid, cache_dir, cache_only=cache_only)
            if prev_tp24 is not None:
                fields["precip_24h_mm"] = np.clip(tp_curr - prev_tp24, 0.0, None).astype(np.float32)

    if need_solar and fhr >= 3 and "ssrd_cum_jm2" in fields:
        sw = solar_window_for_fhr(fhr)
        if sw is not None:
            prev_ssrd = get_prev_ssrd_jm2(ymd, cyc, fhr - sw, subgrid, cache_dir, cache_only=cache_only)
            if prev_ssrd is not None:
                fields["solar_wm2"] = np.clip(
                    (fields["ssrd_cum_jm2"] - prev_ssrd) / (float(sw) * 3600.0), 0.0, None
                ).astype(np.float32)

    if need_tend3h and 3 <= fhr <= 144 and "mslp_hpa" in fields:
        prev_mslp = get_prev_mslp_hpa(ymd, cyc, fhr - 3, subgrid, cache_dir, cache_only=cache_only)
        if prev_mslp is not None:
            fields["mslp_tend3h_hpa"] = (fields["mslp_hpa"] - prev_mslp).astype(np.float32)

    if need_dswe24 and fhr >= 24 and "swe_mm" in fields:
        prev_swe = get_prev_swe_mm(ymd, cyc, fhr - 24, subgrid, cache_dir, cache_only=cache_only)
        if prev_swe is not None:
            fields["dswe_24h_mm"] = (fields["swe_mm"] - prev_swe).astype(np.float32)


def fetch_multi_step_subgrids(
    ymd: str,
    cyc: str,
    fhr: int,
    want_ea: bool,
    want_eu: bool,
    want_gr: bool,
    orog_ea: np.ndarray | None,
    orog_eu: np.ndarray | None,
    orog_gr: np.ndarray | None,
    cache_dir: Path,
    need_precip: bool = True,
    need_solar: bool = True,
    need_tend3h: bool = True,
    need_dswe24: bool = True,
    cache_only: bool = False,
) -> tuple[dict[str, np.ndarray] | None, dict[str, np.ndarray] | None, dict[str, np.ndarray] | None]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    loaded_map: dict[str, dict[str, np.ndarray] | None] = {"ea": None, "eu": None, "gr": None}
    ready: dict[str, bool] = {"ea": False, "eu": False, "gr": False}

    ea_cf = cache_dir / f"nh_ecmwf_ea_{ymd}_{cyc}z_f{fhr:03d}.npz"
    if ea_cf.exists():
        with np.load(ea_cf, allow_pickle=False) as loaded:
            ea_dict = {k: loaded[k] for k in loaded.files}
            if _is_cache_complete(loaded.files, ea_dict):
                loaded_map["ea"] = ea_dict
                ready["ea"] = True

    if want_ea and not ready["ea"]:
        if cache_only:
            raise FileNotFoundError(f"Missing local cache in --cache-only mode: {ea_cf}")
        assert orog_ea is not None
        loaded_map["ea"] = _download_subgrid_fields(ymd, cyc, fhr, "ea", orog_ea)
        _atomic_savez(ea_cf, **loaded_map["ea"])
        ready["ea"] = True

    if want_eu:
        if ready["ea"] and loaded_map["ea"] is not None:
            loaded_map["eu"] = {k: _slice_ea_to_eu(v) for k, v in loaded_map["ea"].items()}
            ready["eu"] = True
        else:
            eu_cf = cache_dir / f"nh_ecmwf_eu_{ymd}_{cyc}z_f{fhr:03d}.npz"
            if eu_cf.exists():
                with np.load(eu_cf, allow_pickle=False) as loaded:
                    eu_dict = {k: loaded[k] for k in loaded.files}
                    if _is_cache_complete(loaded.files, eu_dict):
                        loaded_map["eu"] = eu_dict
                        ready["eu"] = True
            if not ready["eu"]:
                if cache_only:
                    raise FileNotFoundError(f"Missing local cache in --cache-only mode: {eu_cf}")
                assert orog_eu is not None
                loaded_map["eu"] = _download_subgrid_fields(ymd, cyc, fhr, "eu", orog_eu)
                _atomic_savez(eu_cf, **loaded_map["eu"])
                ready["eu"] = True

    if want_gr:
        if ready["ea"] and loaded_map["ea"] is not None:
            loaded_map["gr"] = {k: _slice_ea_to_gr(v) for k, v in loaded_map["ea"].items()}
            ready["gr"] = True
        elif ready["eu"] and loaded_map["eu"] is not None:
            loaded_map["gr"] = {k: _slice_eu_to_gr(v) for k, v in loaded_map["eu"].items()}
            ready["gr"] = True
        else:
            gr_cf = cache_dir / f"nh_ecmwf_gr_{ymd}_{cyc}z_f{fhr:03d}.npz"
            if gr_cf.exists():
                with np.load(gr_cf, allow_pickle=False) as loaded:
                    gr_dict = {k: loaded[k] for k in loaded.files}
                    if _is_cache_complete(loaded.files, gr_dict):
                        loaded_map["gr"] = gr_dict
                        ready["gr"] = True
            if not ready["gr"]:
                if cache_only:
                    raise FileNotFoundError(f"Missing local cache in --cache-only mode: {gr_cf}")
                assert orog_gr is not None
                loaded_map["gr"] = _download_subgrid_fields(ymd, cyc, fhr, "gr", orog_gr)
                _atomic_savez(gr_cf, **loaded_map["gr"])
                ready["gr"] = True

    for sub_tag, want_flag in (("ea", want_ea), ("eu", want_eu), ("gr", want_gr)):
        if want_flag and loaded_map[sub_tag] is not None:
            _populate_step_aux_fields(
                ymd, cyc, fhr, sub_tag, loaded_map[sub_tag], cache_dir,
                need_precip=need_precip, need_solar=need_solar, need_tend3h=need_tend3h,
                need_dswe24=need_dswe24, cache_only=cache_only,
            )

    if want_ea and loaded_map["ea"] is not None and orog_ea is not None:
        loaded_map["ea"]["orog_m"] = orog_ea
    if want_eu and loaded_map["eu"] is not None and orog_eu is not None:
        loaded_map["eu"]["orog_m"] = orog_eu
    if want_gr and loaded_map["gr"] is not None and orog_gr is not None:
        loaded_map["gr"]["orog_m"] = orog_gr

    return (
        loaded_map["ea"] if want_ea else None,
        loaded_map["eu"] if want_eu else None,
        loaded_map["gr"] if want_gr else None,
    )


# ---------------------------------------------------------------------------
# View Rendering Driver & Multiprocess Worker Pool
# ---------------------------------------------------------------------------
_WORKER_PROJECTORS: dict[str, BaseEcmwfProjector] = {}
_WORKER_LOGOS: MapTemplateCache | None = None


def _init_render_worker(view_arg: str, include_prefectures: bool) -> None:
    global _WORKER_PROJECTORS, _WORKER_LOGOS
    _WORKER_PROJECTORS = build_projectors(view_arg, include_prefectures=include_prefectures)
    _WORKER_LOGOS = MapTemplateCache()


def _render_step_maps(
    proj: BaseEcmwfProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    view_dir: Path,
    img_format: str = "png8",
    target_slugs: list[str] | None = None,
    skip_existing: bool = False,
) -> list[tuple[str, int | None, int | None, bool]]:
    ext = image_ext_for_format(img_format)
    fname = f"f{fhr:03d}{ext}"
    slug_list = [s for s in (target_slugs or ALL_SLUGS) if s != "topography"]

    to_render: list[tuple[str, Path, int | None, int | None]] = []
    skipped: list[tuple[str, int | None, int | None, bool]] = []
    for slug in slug_list:
        if not can_render_slug(slug, proj, fields, fhr):
            continue
        out_path = view_dir / slug / fname
        acc_h = accum_hours_for_slug(slug, proj, fhr)
        gust_h = gust_hours_for_slug(slug, fhr)
        if skip_existing and out_path.exists() and out_path.stat().st_size > 0:
            skipped.append((slug, acc_h, gust_h, False))
        else:
            to_render.append((slug, out_path, acc_h, gust_h))

    if not to_render:
        return skipped

    stream_tags = required_streamline_tags_for_slugs([s for s, _, _, _ in to_render])
    stream_cache = compute_streamline_cache(proj, fields, levels=stream_tags) if stream_tags else None

    rendered: list[tuple[str, int | None, int | None, bool]] = list(skipped)
    for slug, out_path, _, gust_h in to_render:
        acc_h = RENDERER_REGISTRY[slug](proj, logos, fields, init_dt, valid_dt, fhr, out_path, img_format, stream_cache)
        rendered.append((slug, acc_h, gust_h, True))
    return rendered


def _execute_step_render_job(
    projectors: dict[str, BaseEcmwfProjector],
    logos: MapTemplateCache,
    ymd: str,
    cyc: str,
    fhr: int,
    want_ea: bool,
    want_eu: bool,
    want_gr: bool,
    aux_path: Path | None,
    ea_sub: dict[str, np.ndarray] | None,
    eu_sub: dict[str, np.ndarray] | None,
    gr_sub: dict[str, np.ndarray] | None,
    out_root: Path,
    cache_dir: Path,
    img_format: str,
    target_slugs: list[str] | None,
    skip_existing: bool,
) -> tuple[int, dict[str, list[tuple[str, int | None, int | None]]], int]:
    init_dt = dt.datetime.strptime(f"{ymd}{cyc}", "%Y%m%d%H").replace(tzinfo=dt.timezone.utc)
    valid_dt = init_dt + dt.timedelta(hours=fhr)
    run_tag = f"{ymd}_{cyc}z"
    run_dir = out_root / run_tag

    needed_keys: set[str] | None = (
        required_subgrid_keys_for_slugs([s for s in target_slugs if s != "topography"])
        if target_slugs is not None
        else None
    )

    if ea_sub is None and eu_sub is None and gr_sub is None:
        ea_cf = cache_dir / f"nh_ecmwf_ea_{ymd}_{cyc}z_f{fhr:03d}.npz"
        eu_cf = cache_dir / f"nh_ecmwf_eu_{ymd}_{cyc}z_f{fhr:03d}.npz"
        gr_cf = cache_dir / f"nh_ecmwf_gr_{ymd}_{cyc}z_f{fhr:03d}.npz"

        def _read_npz_filtered(path: Path) -> dict[str, np.ndarray] | None:
            if not path.exists():
                return None
            with np.load(path, allow_pickle=False) as ld:
                if not _is_cache_complete(ld.files, ld):
                    return None
                if needed_keys is None:
                    return {k: ld[k] for k in ld.files}
                return {k: ld[k] for k in ld.files if k in needed_keys}

        ea_raw = _read_npz_filtered(ea_cf) if (want_ea or want_eu or want_gr) else None
        if want_ea and ea_raw is not None:
            ea_sub = ea_raw
        if want_eu:
            eu_sub = {k: _slice_ea_to_eu(v) for k, v in ea_raw.items()} if ea_raw is not None else _read_npz_filtered(eu_cf)
        if want_gr:
            if ea_raw is not None:
                gr_sub = {k: _slice_ea_to_gr(v) for k, v in ea_raw.items()}
            elif eu_sub is not None:
                gr_sub = {k: _slice_eu_to_gr(v) for k, v in eu_sub.items()}
            else:
                gr_sub = _read_npz_filtered(gr_cf)

        if needed_keys is None or "orog_m" in needed_keys:
            if want_ea and ea_sub is not None:
                ea_sub["orog_m"] = fetch_orography_subgrid(ymd, cyc, "ea", cache_dir, cache_only=True)
            if want_eu and eu_sub is not None:
                eu_sub["orog_m"] = fetch_orography_subgrid(ymd, cyc, "eu", cache_dir, cache_only=True)
            if want_gr and gr_sub is not None:
                gr_sub["orog_m"] = fetch_orography_subgrid(ymd, cyc, "gr", cache_dir, cache_only=True)

        if aux_path is not None and aux_path.exists():
            with np.load(aux_path, allow_pickle=False) as ax_ld:
                for sub_tag, sub_dict in (("ea", ea_sub), ("eu", eu_sub), ("gr", gr_sub)):
                    if sub_dict is None:
                        continue
                    prefix = f"{sub_tag}__"
                    for k in ax_ld.files:
                        if k.startswith(prefix):
                            fk = k[len(prefix):]
                            if needed_keys is None or fk in needed_keys:
                                sub_dict[fk] = ax_ld[k]
        ea_raw = None

    ext = image_ext_for_format(img_format)
    fname = f"f{fhr:03d}{ext}"
    slug_list = [s for s in (target_slugs or ALL_SLUGS) if s != "topography"]

    per_view_results: dict[str, list[tuple[str, int | None, int | None]]] = {}
    new_pngs = 0
    for vname, enabled, sub in (
        ("euro_atlantic", want_ea, ea_sub),
        ("europe_zoom", want_eu, eu_sub),
        ("greece_zoom", want_gr, gr_sub),
        ("north_greece_zoom", want_gr, gr_sub),
    ):
        if not enabled or sub is None or vname not in projectors:
            if vname == "euro_atlantic":
                ea_sub = None
            elif vname == "europe_zoom":
                eu_sub = None
            elif vname == "north_greece_zoom":
                gr_sub = None
            continue
        proj = projectors[vname]
        view_dir = run_dir / vname / "ecmwf_hd"

        pending_slugs: list[str] = []
        skipped_entries: list[tuple[str, int | None, int | None]] = []
        for slug in slug_list:
            if not can_render_slug(slug, proj, sub, fhr):
                continue
            out_path = view_dir / slug / fname
            if skip_existing and out_path.exists() and out_path.stat().st_size > 0:
                skipped_entries.append((slug, accum_hours_for_slug(slug, proj, fhr), gust_hours_for_slug(slug, fhr)))
            else:
                pending_slugs.append(slug)

        if not pending_slugs:
            per_view_results[vname] = skipped_entries
        else:
            view_needed = required_subgrid_keys_for_slugs(pending_slugs)
            pf = project_ecmwf_fields(proj, sub, needed_keys=view_needed)
            rendered = _render_step_maps(
                proj, logos, pf, init_dt, valid_dt, fhr,
                view_dir,
                img_format=img_format, target_slugs=pending_slugs, skip_existing=False,
            )
            per_view_results[vname] = skipped_entries + [(slug, acc_h, gust_h) for slug, acc_h, gust_h, _ in rendered]
            new_pngs += sum(1 for _, _, _, was_written in rendered if was_written)
            del pf

        if vname == "euro_atlantic":
            ea_sub = None
        elif vname == "europe_zoom":
            eu_sub = None
        elif vname == "north_greece_zoom":
            gr_sub = None
        gc.collect()

    return fhr, per_view_results, new_pngs


def _worker_render_step(args_tuple: tuple[Any, ...]) -> tuple[int, dict[str, list[tuple[str, int | None, int | None]]], int]:
    (
        ymd, cyc, fhr, want_ea, want_eu, want_gr,
        aux_path_str, out_root_str, cache_dir_str,
        img_format, target_slugs, skip_existing,
    ) = args_tuple
    assert _WORKER_LOGOS is not None
    return _execute_step_render_job(
        _WORKER_PROJECTORS, _WORKER_LOGOS, ymd, cyc, fhr,
        want_ea, want_eu, want_gr,
        Path(aux_path_str) if aux_path_str else None,
        None, None, None,
        Path(out_root_str), Path(cache_dir_str),
        img_format, target_slugs, skip_existing,
    )


def _render_static_topography_views(
    projectors: dict[str, BaseEcmwfProjector],
    logos: MapTemplateCache,
    init_dt: dt.datetime,
    run_tag: str,
    run_dir: Path,
    orog_eu: np.ndarray | None,
    orog_gr: np.ndarray | None,
    views_manifest: dict[str, dict[str, list[dict[str, Any]]]],
    orog_ea: np.ndarray | None = None,
    img_format: str = "png8",
    skip_existing: bool = False,
) -> int:
    ext = image_ext_for_format(img_format)
    rendered = 0
    for vname, raw_orog in (
        ("europe_zoom", orog_eu),
        ("euro_atlantic", orog_ea),
        ("greece_zoom", orog_gr),
        ("north_greece_zoom", orog_gr),
    ):
        if vname not in projectors or raw_orog is None:
            continue
        proj = projectors[vname]
        out_path = run_dir / vname / "ecmwf_hd" / "topography" / f"f000{ext}"
        if not (skip_existing and out_path.exists() and out_path.stat().st_size > 0):
            pf = project_ecmwf_fields(proj, {"orog_m": raw_orog})
            render_topography(proj, logos, pf, init_dt, init_dt, 0, out_path, img_format=img_format)
            rendered += 1
        views_manifest[vname]["topography"] = [
            {
                "fhr": 0,
                "valid_utc": init_dt.strftime("%Y-%m-%dT%H:%MZ"),
                "static": True,
                "path": f"{run_tag}/{vname}/ecmwf_hd/topography/f000{ext}",
            }
        ]
    return rendered


def _write_step_aux_npz(
    aux_path: Path,
    ea_sub: dict[str, np.ndarray] | None,
    eu_sub: dict[str, np.ndarray] | None,
    gr_sub: dict[str, np.ndarray] | None,
) -> None:
    aux_keys = ("precip_mm", "accum_precip_mm", "precip_24h_mm", "solar_wm2", "mslp_tend3h_hpa", "dswe_24h_mm")
    payload: dict[str, np.ndarray] = {}
    for sub_tag, sub_dict in (("ea", ea_sub), ("eu", eu_sub), ("gr", gr_sub)):
        if sub_dict is None:
            continue
        for k in aux_keys:
            if k in sub_dict:
                payload[f"{sub_tag}__{k}"] = sub_dict[k]
    _atomic_savez(aux_path, **payload)


def process_ecmwf_hd_run(
    projectors: dict[str, BaseEcmwfProjector],
    logos: MapTemplateCache,
    ymd: str,
    cyc: str,
    eu_fhrs: list[int],
    gr_fhrs: list[int],
    out_root: Path,
    ea_fhrs: list[int] | None = None,
    workers: int = 1,
    img_format: str = "png8",
    only_slugs: list[str] | None = None,
    skip_existing: bool = False,
    view_arg: str = "all",
    include_prefectures: bool = True,
    cache_only: bool = False,
) -> dict[str, Any]:
    init_dt = dt.datetime.strptime(f"{ymd}{cyc}", "%Y%m%d%H").replace(tzinfo=dt.timezone.utc)
    run_tag = f"{ymd}_{cyc}z"
    run_dir = out_root / run_tag
    cache_dir = out_root / "cache" / run_tag
    ext = image_ext_for_format(img_format)

    enabled_views = set(projectors.keys())
    resolved_ea_fhrs = (eu_fhrs if "euro_atlantic" in enabled_views else []) if ea_fhrs is None else ea_fhrs
    ea_set = set(resolved_ea_fhrs)
    eu_set = set(eu_fhrs)
    gr_set = set(gr_fhrs)
    all_fhrs = sorted(ea_set | eu_set | gr_set)

    orog_ea = fetch_orography_subgrid(ymd, cyc, "ea", cache_dir, cache_only=cache_only) if resolved_ea_fhrs else None
    orog_eu = fetch_orography_subgrid(ymd, cyc, "eu", cache_dir, cache_only=cache_only) if eu_fhrs else None
    orog_gr = fetch_orography_subgrid(ymd, cyc, "gr", cache_dir, cache_only=cache_only) if gr_fhrs else None

    active_slugs = list(only_slugs) if only_slugs is not None else list(ALL_SLUGS)
    views_manifest: dict[str, dict[str, list[dict[str, Any]]]] = {
        vname: {s: [] for s in active_slugs}
        for vname in ("europe_zoom", "euro_atlantic", "greece_zoom", "north_greece_zoom")
        if vname in enabled_views
    }

    logger.info(
        "Processing ECMWF IFS 0.1 deg HD run %s (europe=%d, euro_atlantic=%d, greece/n_greece=%d, unique=%d, workers=%d, fmt=%s)",
        run_tag, len(eu_fhrs), len(resolved_ea_fhrs), len(gr_fhrs), len(all_fhrs), workers, img_format,
    )

    if "topography" in active_slugs:
        topo_cnt = _render_static_topography_views(
            projectors, logos, init_dt, run_tag, run_dir, orog_eu, orog_gr, views_manifest,
            orog_ea=orog_ea, img_format=img_format, skip_existing=skip_existing,
        )
        logger.info("  [static] ECMWF IFS HD model topography -> %d new maps", topo_cnt)

    if workers > 1:
        projectors.clear()
        gc.collect()

    need_precip = any(s in active_slugs for s in ("precip_mslp", "accum_precip", "precip_24h"))
    need_solar = "solar" in active_slugs
    need_tend3h = "mslp_tend3h" in active_slugs
    need_dswe24 = "dswe_24h" in active_slugs

    def _record_step_results(
        fhr_val: int, per_view: dict[str, list[tuple[str, int | None, int | None]]], new_cnt: int, idx_num: int,
    ) -> None:
        vdt = init_dt + dt.timedelta(hours=fhr_val)
        fname = f"f{fhr_val:03d}{ext}"
        tot_entries = 0
        for vname, entries in per_view.items():
            for slug, acc_h, gust_h in entries:
                entry: dict[str, Any] = {
                    "fhr": fhr_val,
                    "valid_utc": vdt.strftime("%Y-%m-%dT%H:%MZ"),
                    "path": f"{run_tag}/{vname}/ecmwf_hd/{slug}/{fname}",
                }
                if acc_h is not None:
                    entry["accum_hours"] = acc_h
                if gust_h is not None:
                    entry["gust_window_h"] = gust_h
                views_manifest[vname][slug].append(entry)
                tot_entries += 1
        logger.info(
            "  [%d/%d] ECMWF-HD f%03d (%s) -> %d entries (%d rendered)",
            idx_num, len(all_fhrs), fhr_val, vdt.strftime("%Y-%m-%d %HZ"), tot_entries, new_cnt,
        )

    if workers <= 1:
        for idx, fhr in enumerate(all_fhrs, start=1):
            want_ea = ("euro_atlantic" in enabled_views) and (fhr in ea_set)
            want_eu = ("europe_zoom" in enabled_views) and (fhr in eu_set)
            want_gr = any(v in enabled_views for v in ("greece_zoom", "north_greece_zoom")) and (fhr in gr_set)
            ea_sub, eu_sub, gr_sub = fetch_multi_step_subgrids(
                ymd, cyc, fhr, want_ea, want_eu, want_gr, orog_ea, orog_eu, orog_gr, cache_dir,
                need_precip=need_precip, need_solar=need_solar, need_tend3h=need_tend3h,
                need_dswe24=need_dswe24, cache_only=cache_only,
            )
            fhr_out, per_view, new_cnt = _execute_step_render_job(
                projectors, logos, ymd, cyc, fhr,
                want_ea, want_eu, want_gr,
                None, ea_sub, eu_sub, gr_sub,
                out_root, cache_dir, img_format, active_slugs, skip_existing,
            )
            ea_sub = eu_sub = gr_sub = None
            gc.collect()
            _record_step_results(fhr_out, per_view, new_cnt, idx)
    else:
        ctx = multiprocessing.get_context("spawn")
        aux_paths: list[Path] = []
        done_count = 0
        max_in_flight = max(2, 2 * workers)
        try:
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=ctx,
                initializer=_init_render_worker,
                initargs=(view_arg, include_prefectures),
            ) as pool:
                fut_to_aux: dict[Any, Path] = {}

                def _drain_completed(done_futs: Any) -> None:
                    nonlocal done_count
                    for dfut in done_futs:
                        aux_p = fut_to_aux.pop(dfut)
                        try:
                            fhr_out, per_view, new_cnt = dfut.result()
                            done_count += 1
                            _record_step_results(fhr_out, per_view, new_cnt, done_count)
                        finally:
                            if aux_p.exists():
                                try:
                                    aux_p.unlink()
                                except OSError:
                                    pass

                for fhr in all_fhrs:
                    while len(fut_to_aux) >= max_in_flight:
                        done_set, _ = wait(fut_to_aux.keys(), return_when=FIRST_COMPLETED)
                        _drain_completed(done_set)
                    want_ea = ("euro_atlantic" in enabled_views) and (fhr in ea_set)
                    want_eu = ("europe_zoom" in enabled_views) and (fhr in eu_set)
                    want_gr = any(v in enabled_views for v in ("greece_zoom", "north_greece_zoom")) and (fhr in gr_set)
                    ea_sub, eu_sub, gr_sub = fetch_multi_step_subgrids(
                        ymd, cyc, fhr, want_ea, want_eu, want_gr, orog_ea, orog_eu, orog_gr, cache_dir,
                        need_precip=need_precip, need_solar=need_solar, need_tend3h=need_tend3h,
                        need_dswe24=need_dswe24, cache_only=cache_only,
                    )
                    aux_path = cache_dir / f".aux_{os.getpid()}_f{fhr:03d}.npz"
                    _write_step_aux_npz(aux_path, ea_sub, eu_sub, gr_sub)
                    aux_paths.append(aux_path)
                    ea_sub = eu_sub = gr_sub = None
                    job_args = (
                        ymd, cyc, fhr, want_ea, want_eu, want_gr,
                        str(aux_path), str(out_root), str(cache_dir),
                        img_format, active_slugs, skip_existing,
                    )
                    fut = pool.submit(_worker_render_step, job_args)
                    fut_to_aux[fut] = aux_path

                for fut in as_completed(list(fut_to_aux.keys())):
                    _drain_completed((fut,))
        finally:
            for aux_p in aux_paths:
                if aux_p.exists():
                    try:
                        aux_p.unlink()
                    except OSError:
                        pass

        for vdata in views_manifest.values():
            for items in vdata.values():
                items.sort(key=lambda e: int(e["fhr"]))

    return {
        "model": "ecmwf_hd",
        "run_tag": run_tag,
        "init_utc": init_dt.strftime("%Y-%m-%dT%H:%MZ"),
        "europe_max_fhr": max(eu_fhrs) if (eu_fhrs and "europe_zoom" in enabled_views) else 0,
        "euro_atlantic_max_fhr": max(resolved_ea_fhrs) if (resolved_ea_fhrs and "euro_atlantic" in enabled_views) else 0,
        "greece_max_fhr": max(gr_fhrs) if (gr_fhrs and "greece_zoom" in enabled_views) else 0,
        "north_greece_max_fhr": max(gr_fhrs) if (gr_fhrs and "north_greece_zoom" in enabled_views) else 0,
        "views": views_manifest,
    }


def prune_old_runs(out_root: Path, keep_runs: int) -> None:
    if keep_runs < 1:
        return
    run_pat = re.compile(r"^\d{8}_(00|06|12|18)z$")
    for parent in (out_root, out_root / "cache"):
        if not parent.is_dir():
            continue
        run_dirs = sorted([d for d in parent.iterdir() if d.is_dir() and run_pat.match(d.name)], key=lambda d: d.name)
        if len(run_dirs) > keep_runs:
            for old_dir in run_dirs[:-keep_runs]:
                logger.info("Pruning old ECMWF HD directory: %s", old_dir)
                shutil.rmtree(old_dir, ignore_errors=True)


def _default_worker_count() -> int:
    cpus = os.cpu_count() or 1
    try:
        meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
        for line in meminfo.splitlines():
            if line.startswith("MemAvailable:"):
                avail_mb = int(line.split()[1]) // 1024
                return max(1, min(4, cpus, (avail_mb - 900) // 1000))
    except Exception:
        pass
    return 1


def _has_complete_local_caches(
    cache_dir: Path,
    ymd: str,
    cyc: str,
    ea_fhrs: list[int],
    eu_fhrs: list[int],
    gr_fhrs: list[int],
) -> bool:
    if not cache_dir.is_dir():
        return False

    orog_ea = (cache_dir / f"orography_ea_{ymd}_{cyc}z.npz").exists()
    orog_eu = orog_ea or (cache_dir / f"orography_eu_{ymd}_{cyc}z.npz").exists()
    orog_gr = orog_eu or (cache_dir / f"orography_gr_{ymd}_{cyc}z.npz").exists()
    if (ea_fhrs and not orog_ea) or (eu_fhrs and not orog_eu) or (gr_fhrs and not orog_gr):
        return False

    checked: dict[Path, bool] = {}

    def _is_ok(path: Path) -> bool:
        if path in checked:
            return checked[path]
        if not path.exists():
            checked[path] = False
            return False
        try:
            with np.load(path, allow_pickle=False) as ld:
                ok = _is_cache_complete(ld.files, ld)
        except Exception:
            ok = False
        checked[path] = ok
        return ok

    for fhr in ea_fhrs:
        if not _is_ok(cache_dir / f"nh_ecmwf_ea_{ymd}_{cyc}z_f{fhr:03d}.npz"):
            return False
    for fhr in eu_fhrs:
        if not (
            _is_ok(cache_dir / f"nh_ecmwf_ea_{ymd}_{cyc}z_f{fhr:03d}.npz")
            or _is_ok(cache_dir / f"nh_ecmwf_eu_{ymd}_{cyc}z_f{fhr:03d}.npz")
        ):
            return False
    for fhr in gr_fhrs:
        if not (
            _is_ok(cache_dir / f"nh_ecmwf_ea_{ymd}_{cyc}z_f{fhr:03d}.npz")
            or _is_ok(cache_dir / f"nh_ecmwf_eu_{ymd}_{cyc}z_f{fhr:03d}.npz")
            or _is_ok(cache_dir / f"nh_ecmwf_gr_{ymd}_{cyc}z_f{fhr:03d}.npz")
        ):
            return False
    return True


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    parser = argparse.ArgumentParser(
        description="Generate Meteokav.gr ECMWF IFS 0.1 deg HD gallery (00Z/06Z/12Z/18Z, 4 views, 51 parameters)."
    )
    parser.add_argument("--view", choices=["all", "both", "europe_zoom", "euro_atlantic", "greece_zoom", "north_greece_zoom"], default="all")
    parser.add_argument("--date", type=str, default=None, help="Run date YYYYMMDD (UTC)")
    parser.add_argument("--cycle", type=str, default=None, help="Run cycle: 00, 06, 12, or 18")
    parser.add_argument("--auto-latest", action="store_true", help="Auto-detect newest available 00Z/06Z/12Z/18Z run on ECMWF mirrors")
    parser.add_argument("--auto-target-cycle", action="store_true", help="Compute expected cycle for cron and wait if --wait is set")
    parser.add_argument("--max-fhr", type=int, default=None, help="Optional horizon cap (clamped to cycle max: 360h on 00/12Z, 144h on 06/18Z)")
    parser.add_argument("--only-fhrs", type=str, default=None, help="Comma-separated fhrs for testing (e.g. 0,6,24,96,126,150)")
    parser.add_argument("--only-slugs", type=str, default=None, help="Comma-separated map slugs to render (subset of ALL_SLUGS)")
    parser.add_argument("--workers", type=int, default=_default_worker_count(), help="Number of worker processes for rendering")
    parser.add_argument("--format", choices=list(SUPPORTED_IMG_FORMATS), default="png8", help="Output image format (default: png8)")
    parser.add_argument("--skip-existing", action="store_true", help="Skip rendering outputs that already exist and are non-empty")
    parser.add_argument("--clean-cache", action="store_true", help="Delete cache/<run_tag> after manifest write succeeds")
    parser.add_argument("--keep-runs", type=int, default=None, help="Keep only the newest N YYYYMMDD_CCz directories in out-root & cache")
    parser.add_argument("--no-update-latest", action="store_true", help="Do not update latest_ecmwf_hd.json")
    parser.add_argument("--force-latest", action="store_true", help="Overwrite latest_ecmwf_hd.json even when backfilling an older run")
    parser.add_argument("--no-prefectures", action="store_true", help="Disable Greek prefecture borders on greece_zoom & north_greece_zoom")
    parser.add_argument("--wait", action="store_true", help="Poll ECMWF mirrors until run completes up to max check hour")
    parser.add_argument("--poll-seconds", type=int, default=180, help="Seconds between readiness checks when --wait is set")
    parser.add_argument("--wait-timeout-minutes", type=int, default=180, help="Max wait minutes before failing")
    parser.add_argument(
        "--cache-only", action="store_true",
        help="Skip live mirror readiness HEAD check and render strictly from local cache (requires --date and --cycle)",
    )
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    args = parser.parse_args()

    only_slugs: list[str] | None = None
    if args.only_slugs:
        raw_slugs = [s.strip() for s in args.only_slugs.split(",") if s.strip()]
        invalid = [s for s in raw_slugs if s not in ALL_SLUGS]
        if invalid:
            raise ValueError(f"Unknown --only-slugs values: {invalid}. Valid slugs: {ALL_SLUGS}")
        only_slugs = raw_slugs

    if args.cache_only and not (args.date and args.cycle):
        raise ValueError("--cache-only requires explicit --date YYYYMMDD and --cycle 00|06|12|18.")

    ymd, cyc = resolve_ecmwf_hd_cycle(args.date, args.cycle, args.max_fhr, auto_target=args.auto_target_cycle)
    base_fhrs = default_ecmwf_fhrs(cyc)
    if args.max_fhr is not None:
        base_fhrs = [f for f in base_fhrs if f <= args.max_fhr]

    norm_view = "all" if args.view == "both" else args.view
    eu_base = list(base_fhrs) if norm_view in ("all", "europe_zoom") else []
    ea_base = list(base_fhrs) if norm_view in ("all", "euro_atlantic") else []
    gr_base = list(base_fhrs) if norm_view in ("all", "greece_zoom", "north_greece_zoom") else []

    if args.only_fhrs:
        only_set = {int(x.strip()) for x in args.only_fhrs.split(",") if x.strip()}
        cyc_cap = cycle_max_fhr(cyc)
        only_valid = sorted(f for f in only_set if 0 <= f <= cyc_cap and (args.max_fhr is None or f <= args.max_fhr))
        eu_fhrs = only_valid if eu_base else []
        ea_fhrs = only_valid if ea_base else []
        gr_fhrs = only_valid if gr_base else []
    else:
        eu_fhrs, ea_fhrs, gr_fhrs = eu_base, ea_base, gr_base

    if not ea_fhrs and not eu_fhrs and not gr_fhrs:
        raise ValueError("No forecast hours matched the requested --view / --only-fhrs / --cycle schedule.")

    check_fhr = max(ea_fhrs + eu_fhrs + gr_fhrs)
    include_prefectures = not args.no_prefectures

    logger.info("Initializing ECMWF IFS 0.1 deg HD projectors (%s) & 50m/10m Natural Earth assets...", args.view)
    projectors = build_projectors(args.view, include_prefectures=include_prefectures)
    logos = MapTemplateCache()

    run_cache_dir = args.out_root / "cache" / f"{ymd}_{cyc}z"
    explicit_run = bool(args.date and args.cycle)
    if args.cache_only:
        logger.info("Using --cache-only mode for %s_%sz (skipping live mirror HEAD check).", ymd, cyc)
    elif explicit_run and _has_complete_local_caches(run_cache_dir, ymd, cyc, ea_fhrs, eu_fhrs, gr_fhrs):
        logger.info(
            "Using complete local v%d cache for %s_%sz (skipping live mirror HEAD check).",
            CACHE_SCHEMA_VERSION, ymd, cyc,
        )
    elif args.wait:
        wait_for_ecmwf_hd_cycle(ymd, cyc, check_fhr, args.poll_seconds, args.wait_timeout_minutes)
    elif not is_ecmwf_hd_ready(ymd, cyc, check_fhr):
        raise FileNotFoundError(
            f"ECMWF-HD {ymd} {cyc}Z (f{check_fhr:03d}) is not ready on ECMWF mirrors yet; pass --wait to poll."
        )

    payload = process_ecmwf_hd_run(
        projectors, logos, ymd, cyc, eu_fhrs, gr_fhrs, args.out_root,
        ea_fhrs=ea_fhrs,
        workers=max(1, int(args.workers)),
        img_format=args.format,
        only_slugs=only_slugs,
        skip_existing=args.skip_existing,
        view_arg=args.view,
        include_prefectures=include_prefectures,
        cache_only=args.cache_only,
    )
    write_ecmwf_hd_manifest(
        args.out_root, f"{ymd}_{cyc}z", payload,
        update_latest=not args.no_update_latest,
        force_latest=args.force_latest,
    )

    if args.clean_cache:
        if run_cache_dir.exists():
            logger.info("Cleaning run cache: %s", run_cache_dir)
            shutil.rmtree(run_cache_dir, ignore_errors=True)

    if args.keep_runs is not None:
        prune_old_runs(args.out_root, args.keep_runs)


if __name__ == "__main__":
    main()
