#!/usr/bin/env python3
"""
Automated 3-View DWD ICON-EU (~6.5 km) Gallery Generator (`00Z`, `06Z`, `12Z`, `18Z`)
------------------------------------------------------------------------------------
Source: DWD Open Data ICON-EU (`v1/m/icon-eu/p`, CC BY 4.0, $0.00 cost)
Horizons & Schedules (uniform across ALL 4 daily cycles and ALL 3 views):
  - `00Z`, `06Z`, `12Z`, `18Z`: 0h..48h every 1h (49 steps) + 51h..120h every 3h (24 steps) = 73 steps
  - Plus static model topography (`topography`, `~6.5 km` native icosahedral mesh)
  - 56 total parameters (55 forecast + topography): includes lowest-50 hPa MLCAPE/MLCIN,
    2 m screen height, 1h/3h interval-mean solar, 6h rolling max from hourly VMAX_10M,
    10 m-anchored 14-level shear, RH-derived VV, plus `visibility`, `fog`, `htop_con`, and `lpi_con_max`.

Bandwidth & RAM Optimization:
  - Remaps native 768,608-cell icosahedral unstructured mesh once per field via precomputed
    Delaunay conformal barycentric weights (strictly `eu` when both `eu` & `gr` are enabled,
    slicing `gr` in RAM cleanly).
  - Decodes uncompressed `.grib2` directly in memory via `pygrib.fromstring`.
"""

import argparse
import atexit
import datetime as dt
import gc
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
import pygrib
import requests
from requests.adapters import HTTPAdapter
from scipy.ndimage import distance_transform_edt, gaussian_filter

from icon_eu import (
    ALL_SLUGS,
    DEFAULT_OUT_ROOT,
    EU_LAT0,
    EU_NX,
    EU_NY,
    GR_IN_EU_C0,
    GR_IN_EU_C1,
    GR_IN_EU_R0,
    GR_IN_EU_R1,
    GR_LAT0,
    GR_NX,
    GR_NY,
    ICON_DLAT,
    ICON_DLON,
    ICON_MESH_CELLS,
    RENDERER_REGISTRY,
    SUPPORTED_IMG_FORMATS,
    BaseIconEuProjector,
    IconEuRemapper,
    MapTemplateCache,
    accum_hours_for_slug,
    build_projectors,
    can_render_slug,
    compute_streamline_cache,
    cycle_max_fhr,
    default_icon_eu_fhrs,
    image_ext_for_format,
    precip_period_for_fhr,
    project_icon_fields,
    render_topography,
    required_streamline_tags_for_slugs,
    required_subgrid_keys_for_slugs,
    solar_window_for_fhr,
    write_icon_eu_manifest,
)

logger = logging.getLogger("icon_eu")

ICON_EU_BASE_URL = "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p"
CACHE_SCHEMA_VERSION = 2

# Vertical pressure levels on DWD ICON-EU v1 (top-down 300..1000 hPa)
ALL_PL_LEVELS_HPA = [300, 400, 500, 600, 700, 775, 800, 825, 850, 875, 900, 925, 950, 1000]
FREEZE_LEVELS_HPA = [400, 500, 600, 700, 775, 800, 825, 850, 875, 900, 925, 950, 1000]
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
    "mlcape_jkg", "mlcin_jkg", "theta_e850_c",
    "vort850_1e5", "vort700_1e5", "vort500_1e5",
    "u_mean_850_500", "v_mean_850_500",
    "shear01_u", "shear01_v", "shear03_u", "shear03_v", "shear06_u", "shear06_v",
    "lapse_700_500_ckm", "lapse_850_500_ckm", "tadv850_kh", "pva500_1e9",
    "cloud_total_pct", "cloud_low_pct", "cloud_mid_pct", "cloud_high_pct",
    "fog_pct", "ww_fog_frac", "ww_rime_fog_frac", "vis_dry_km",
    "htop_con_km", "lpi_con_max_jkg",
    "vv850_cms", "vv700_cms", "vv500_cms",
    "swe_mm", "tp_cum_mm", "sw_run_avg_wm2", "vmax10m_1h_kmh",
}

SUBGRID_LAT0 = {"eu": EU_LAT0, "gr": GR_LAT0}
SUBGRID_SPECS: dict[str, dict[str, int]] = {
    "eu": {"ny": EU_NY, "nx": EU_NX},
    "gr": {"ny": GR_NY, "nx": GR_NX},
}

_THREAD_LOCAL = threading.local()
_SESSIONS_LOCK = threading.Lock()
_ALL_SESSIONS: list[requests.Session] = []


# ---------------------------------------------------------------------------
# Thread-Local HTTP Session Pool & Atomic NPZ I/O
# ---------------------------------------------------------------------------
def _new_session() -> requests.Session:
    sess = requests.Session()
    adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    sess.headers.update({"User-Agent": "Meteokav-ICON-EU-Gallery/1.0 (https://meteokav.gr)"})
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


# ---------------------------------------------------------------------------
# DWD Open Data `v1/m/icon-eu/p` Discovery, Readiness & GRIB2 Fetching
# ---------------------------------------------------------------------------
def format_dwd_run_esc(ymd: str, cyc: str) -> str:
    return f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}T{cyc}%3A00"


def single_level_url(param: str, ymd: str, cyc: str, fhr: int) -> str:
    return f"{ICON_EU_BASE_URL}/{param}/r/{format_dwd_run_esc(ymd, cyc)}/s/PT{fhr:03d}H00M.grib2"


def pressure_level_url(param: str, p_hpa: int, ymd: str, cyc: str, fhr: int) -> str:
    return (
        f"{ICON_EU_BASE_URL}/{param}/lvt1/100/lv1/{int(p_hpa) * 100}"
        f"/r/{format_dwd_run_esc(ymd, cyc)}/s/PT{fhr:03d}H00M.grib2"
    )


def model_level_url(param: str, lvl: int, ymd: str, cyc: str, fhr: int) -> str:
    return (
        f"{ICON_EU_BASE_URL}/{param}/lvt1/150/lv1/{int(lvl)}"
        f"/r/{format_dwd_run_esc(ymd, cyc)}/s/PT{fhr:03d}H00M.grib2"
    )


def _http_get_bytes(url: str, timeout: int = 30, max_rounds: int = 3) -> bytes:
    sess = _get_thread_session()
    last_err: Exception | None = None
    for rnd in range(max_rounds):
        try:
            resp = sess.get(url, timeout=timeout)
            if resp.status_code == 200 and resp.content[:4] == b"GRIB":
                return resp.content
            last_err = RuntimeError(f"HTTP {resp.status_code} for {url} (len={len(resp.content)})")
        except requests.RequestException as exc:
            last_err = exc
        if rnd + 1 < max_rounds:
            time.sleep(1.0 * (2 ** rnd))
    raise FileNotFoundError(f"Failed fetching ICON-EU GRIB2 from {url}: {last_err}")


def _http_head_ok(url: str, timeout: int = 15) -> bool:
    sess = _get_thread_session()
    try:
        resp = sess.head(url, timeout=timeout, allow_redirects=True)
        if resp.status_code == 200:
            return True
        if resp.status_code == 405:
            g = sess.get(url, headers={"Range": "bytes=0-15"}, timeout=timeout)
            return g.status_code in (200, 206) and g.content[:4] == b"GRIB"
    except requests.RequestException:
        pass
    return False


def _fetch_grib_1d(url: str, expected_cells: int | None = ICON_MESH_CELLS) -> np.ndarray:
    content = _http_get_bytes(url)
    g = pygrib.fromstring(content)
    vals = np.asarray(np.ma.filled(g.values, np.nan), dtype=np.float32).ravel()
    if expected_cells is not None and vals.size != expected_cells:
        raise ValueError(f"Unexpected ICON-EU mesh size from {url}: got {vals.size}, expected {expected_cells}")
    return np.ascontiguousarray(vals, dtype=np.float32)


def list_icon_eu_runs() -> list[tuple[str, str]]:
    """Return available synoptic `(ymd, cyc)` runs (`00/06/12/18Z` only), sorted newest-first."""
    sess = _get_thread_session()
    resp = sess.get(f"{ICON_EU_BASE_URL}/PMSL/r/", timeout=20)
    resp.raise_for_status()
    matches = re.findall(r'href="(\d{4})-(\d{2})-(\d{2})T(00|06|12|18)%3A00/"', resp.text)
    seen: set[tuple[str, str]] = set()
    runs: list[tuple[str, str]] = []
    for yr, mo, dy, cyc in matches:
        key = (f"{yr}{mo}{dy}", cyc)
        if key not in seen:
            seen.add(key)
            runs.append(key)
    runs.sort(key=lambda it: (it[0], it[1]), reverse=True)
    return runs


def is_icon_eu_ready(ymd: str, cyc: str, check_fhr: int = 120) -> bool:
    """Verify synoptic run has reached `check_fhr` across surface, pressure-level, and gust streams."""
    urls = [
        single_level_url("PMSL", ymd, cyc, check_fhr),
        pressure_level_url("U", 500, ymd, cyc, check_fhr),
    ]
    if check_fhr >= 1:
        urls.append(single_level_url("VMAX_10M", ymd, cyc, check_fhr))
    return all(_http_head_ok(u) for u in urls)


def detect_latest_icon_eu_run(
    check_fhr: int = 120,
    target_cyc: str | None = None,
) -> tuple[str, str]:
    runs = list_icon_eu_runs()
    if target_cyc is not None:
        cyc_norm = f"{int(target_cyc):02d}"
        runs = [r for r in runs if r[1] == cyc_norm]
    for ymd, cyc in runs:
        if is_icon_eu_ready(ymd, cyc, check_fhr=check_fhr):
            return ymd, cyc
    raise RuntimeError(
        f"No complete ICON-EU synoptic run found up to f{check_fhr:03d} on {ICON_EU_BASE_URL} "
        f"(cycle filter={target_cyc!r})."
    )


def resolve_icon_eu_cycle(
    date_arg: str | None,
    cycle_arg: str | None,
    max_fhr: int | None,
    auto_target: bool = False,
    auto_latest: bool = False,
    check_fhr: int | None = None,
) -> tuple[str, str]:
    if date_arg and cycle_arg:
        ymd = date_arg.strip()
        cyc = f"{int(cycle_arg):02d}"
        cycle_max_fhr(cyc)
        return ymd, cyc

    if auto_target:
        now = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=3, minutes=30)
        cyc_h = (now.hour // 6) * 6
        target_dt = now.replace(hour=cyc_h, minute=0, second=0, microsecond=0)
        if cycle_arg:
            req_cyc = f"{int(cycle_arg):02d}"
            cycle_max_fhr(req_cyc)
            while target_dt.strftime("%H") != req_cyc:
                target_dt -= dt.timedelta(hours=6)
        return target_dt.strftime("%Y%m%d"), target_dt.strftime("%H")

    if cycle_arg and not date_arg:
        req_cyc = f"{int(cycle_arg):02d}"
        cycle_max_fhr(req_cyc)
        probe_f = check_fhr if check_fhr is not None else min(120, max_fhr or 120)
        return detect_latest_icon_eu_run(check_fhr=probe_f, target_cyc=req_cyc)

    if date_arg and not cycle_arg:
        raise ValueError("--date requires --cycle 00|06|12|18 (or omit --date and pass --auto-latest).")

    probe_f = check_fhr if check_fhr is not None else min(120, max_fhr or 120)
    if auto_latest or (date_arg is None and cycle_arg is None):
        return detect_latest_icon_eu_run(check_fhr=probe_f)
    raise ValueError("Unable to resolve ICON-EU cycle.")


def wait_for_icon_eu_cycle(
    ymd: str,
    cyc: str,
    check_fhr: int,
    poll_seconds: int = 180,
    timeout_minutes: int = 180,
) -> None:
    deadline = time.monotonic() + float(timeout_minutes) * 60.0
    while True:
        if is_icon_eu_ready(ymd, cyc, check_fhr=check_fhr):
            logger.info("ICON-EU %s_%sz (f%03d) is ready on DWD Open Data.", ymd, cyc, check_fhr)
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"Timed out waiting {timeout_minutes} min for ICON-EU {ymd} {cyc}Z (f{check_fhr:03d})."
            )
        sleep_s = min(float(poll_seconds), remaining)
        logger.info("ICON-EU %s_%sz f%03d not ready yet; sleeping %.0fs...", ymd, cyc, check_fhr, sleep_s)
        time.sleep(sleep_s)


# ---------------------------------------------------------------------------
# Static Mesh Remapper (`CLAT`/`CLON`) & Model Orography (`HSURF`)
# ---------------------------------------------------------------------------
def _slice_eu_to_gr(arr: np.ndarray) -> np.ndarray:
    if np.ndim(arr) == 0:
        return arr
    return np.ascontiguousarray(arr[..., GR_IN_EU_R0:GR_IN_EU_R1, GR_IN_EU_C0:GR_IN_EU_C1], dtype=arr.dtype)


def ensure_remapper_and_orog(
    ymd: str,
    cyc: str,
    subgrid: str,
    global_cache_dir: Path,
    run_cache_dir: Path,
    cache_only: bool = False,
) -> tuple[IconEuRemapper, np.ndarray]:
    remap_path = global_cache_dir / f"icon_eu_remap_{subgrid}.npz"
    orog_path = run_cache_dir / f"orography_{subgrid}_{ymd}_{cyc}z.npz"

    remapper: IconEuRemapper | None = None
    if remap_path.exists():
        remapper = IconEuRemapper.load_npz(remap_path)

    orog_2d: np.ndarray | None = None
    if orog_path.exists():
        with np.load(orog_path, allow_pickle=False) as ld:
            if "orog_m" in ld.files:
                orog_2d = np.asarray(ld["orog_m"], dtype=np.float32)

    if remapper is not None and orog_2d is not None:
        return remapper, orog_2d

    if cache_only:
        raise FileNotFoundError(f"Missing ICON-EU static remapper/orog cache in --cache-only mode: {remap_path}, {orog_path}")

    if remapper is None:
        logger.info("Fetching DWD ICON-EU mesh coordinates (CLAT/CLON) & building '%s' Delaunay remapper...", subgrid)
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_lat = pool.submit(_fetch_grib_1d, single_level_url("CLAT", ymd, cyc, 0))
            f_lon = pool.submit(_fetch_grib_1d, single_level_url("CLON", ymd, cyc, 0))
            clat = f_lat.result()
            clon = f_lon.result()
        remapper = IconEuRemapper.build(clon, clat, subgrid)
        remapper.save_npz(remap_path)

    if orog_2d is None:
        hsurf_1d = _fetch_grib_1d(single_level_url("HSURF", ymd, cyc, 0))
        orog_2d = remapper.remap(hsurf_1d, nan_aware=False)
        _atomic_savez(orog_path, orog_m=orog_2d)

    return remapper, orog_2d


# ---------------------------------------------------------------------------
# Pure Atmospheric Physics Kernels (Exact Reproducibility + NaN Safety)
# ---------------------------------------------------------------------------
def q_from_t_rh(t_k: np.ndarray, rh_pct: np.ndarray, p_hpa: np.ndarray | float) -> np.ndarray:
    """Derive specific humidity `q (kg/kg)` from `(T_K, RH_%, P_hPa)` via Alduchov & Eskridge (1996)."""
    tc = np.asarray(t_k, dtype=np.float64) - 273.15
    rh_frac = np.clip(np.asarray(rh_pct, dtype=np.float64) / 100.0, 0.005, 1.0)
    p = np.asarray(p_hpa, dtype=np.float64)
    es = 6.1094 * np.exp((17.625 * tc) / np.maximum(tc + 243.04, 1.0))
    e = np.minimum(rh_frac * es, 0.99 * p)
    eps = 0.62198
    q = (eps * e) / np.maximum(p - (1.0 - eps) * e, 1.0)
    return np.clip(q, 0.0, None).astype(np.float32)


def compute_relative_vorticity_1e5(u: np.ndarray, v: np.ndarray, lat0_deg: float) -> np.ndarray:
    ny = u.shape[0]
    lat_deg = lat0_deg + np.arange(ny, dtype=np.float64) * ICON_DLAT
    lat_rad = np.radians(np.clip(lat_deg, -88.5, 88.5))[:, None]
    cos_phi = np.cos(lat_rad)
    dlat_rad = math.radians(ICON_DLAT)
    dlon_rad = math.radians(ICON_DLON)

    dv_dlon = np.gradient(v.astype(np.float64), dlon_rad, axis=1)
    du_cos_dlat = np.gradient(u.astype(np.float64) * cos_phi, dlat_rad, axis=0)
    zeta = (dv_dlon - du_cos_dlat) / (6371000.0 * cos_phi)
    zeta = np.where(np.abs(lat_deg[:, None]) > 88.5, 0.0, zeta)
    return (zeta * 1e5).astype(np.float32)


def compute_horizontal_advection(
    u: np.ndarray, v: np.ndarray, scalar: np.ndarray, lat0_deg: float,
) -> np.ndarray:
    ny = scalar.shape[0]
    lat_deg = lat0_deg + np.arange(ny, dtype=np.float64) * ICON_DLAT
    lat_rad = np.radians(np.clip(lat_deg, -88.5, 88.5))[:, None]
    cos_phi = np.cos(lat_rad)
    dlat_rad = math.radians(ICON_DLAT)
    dlon_rad = math.radians(ICON_DLON)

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
    u10: np.ndarray,
    v10: np.ndarray,
    orog_m: np.ndarray,
    target_agl_m: float = 6000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Interpolate `(u, v)` linearly in height to `orog_m + target_agl_m` across above-ground
    pressure levels (`z >= orog_m + 10 m`) anchored at native `(orog_m + 10 m, u10, v10)`,
    then subtract `(u10, v10)`.
    """
    oro32 = orog_m.astype(np.float32)
    z_10 = oro32 + np.float32(10.0)
    z_target = oro32 + np.float32(target_agl_m)
    n_levs, ny, nx = z_cube.shape
    ut = np.empty((ny, nx), dtype=np.float32)
    vt = np.empty((ny, nx), dtype=np.float32)
    filled = np.zeros((ny, nx), dtype=bool)

    for k in range(n_levs - 1, 0, -1):
        z_lo = z_cube[k]
        z_hi = z_cube[k - 1]
        m = (~filled) & (z_lo >= z_10) & (z_lo <= z_target) & (z_target <= z_hi)
        if np.any(m):
            frac = (z_target[m] - z_lo[m]) / np.maximum(z_hi[m] - z_lo[m], np.float32(1.0))
            ut[m] = u_cube[k, m] + frac * (u_cube[k - 1, m] - u_cube[k, m])
            vt[m] = v_cube[k, m] + frac * (v_cube[k - 1, m] - v_cube[k, m])
            filled[m] = True

    rem = ~filled
    if np.any(rem):
        for k in range(n_levs - 1, -1, -1):
            z_hi = z_cube[k]
            m = (~filled) & (z_hi >= z_10) & (z_10 <= z_target) & (z_target <= z_hi)
            if np.any(m):
                frac = (z_target[m] - z_10[m]) / np.maximum(z_hi[m] - z_10[m], np.float32(1.0))
                ut[m] = u10[m] + frac * (u_cube[k, m] - u10[m])
                vt[m] = v10[m] + frac * (v_cube[k, m] - v10[m])
                filled[m] = True

    rem = ~filled
    if np.any(rem):
        above_top = rem & (z_target > z_cube[0])
        ut[above_top] = u_cube[0, above_top]
        vt[above_top] = v_cube[0, above_top]
        below_10 = rem & (~above_top)
        ut[below_10] = u10[below_10]
        vt[below_10] = v10[below_10]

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
    es_3d = 6.1094 * np.exp(17.625 * tc_3d / np.maximum(tc_3d + 243.04, 1.0))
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
    es_tc = 6.1094 * np.exp(17.625 * tc / np.maximum(tc + 243.04, 1.0))
    e_hpa = np.minimum(rh * es_tc, 0.99 * p_hpa)
    w = eps * e_hpa / np.maximum(p_hpa - e_hpa, 1.0)
    ln_r = np.log(np.maximum(e_hpa / 6.1094, 1e-10))
    td = 243.04 * ln_r / np.maximum(17.625 - ln_r, 1e-6)
    tw = 0.5 * (tc + td)

    cpm = 1005.0 + 1850.0 * w
    for _ in range(8):
        lv = 2.501e6 - 2370.0 * tw
        esw = 6.1094 * np.exp(17.625 * tw / np.maximum(tw + 243.04, 1.0))
        denom_p = np.maximum(p_hpa - esw, 1.0)
        ws = eps * esw / denom_p
        des = esw * (17.625 * 243.04) / (np.maximum(tw + 243.04, 1.0) ** 2)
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
        es0 = 6.1094 * np.exp(17.625 * t0_c / np.maximum(t0_c + 243.04, 1.0))
        e0 = (w_base[ug_m] * p0_hpa) / (0.62198 + w_base[ug_m])
        rh0 = np.clip(e0 / np.maximum(es0, 1e-6), 0.005, 1.0)
        tw0_c[ug_m] = compute_wet_bulb_c(t0_c + 273.15, rh0, p0_hpa * 100.0).astype(np.float64)

    zwbz_m = _scan_free_atm_zero_m(z_m, tw_cube_c, tw2m_c, orog_m, tw0_c)
    if zfreeze_m is not None:
        zwbz_m = np.minimum(zwbz_m, zfreeze_m).astype(np.float32)
    return zwbz_m, tw2m_c.astype(np.float32)


def compute_vv_cms_masked(
    omega_pas_cube: np.ndarray,
    t_vv_k: np.ndarray,
    rh_vv_pct: np.ndarray,
    z_vv_m: np.ndarray,
    orog_m: np.ndarray,
) -> np.ndarray:
    """Convert pressure velocity `omega (Pa/s)` to geometric `w (cm/s)` hydrostatically, masked NaN below terrain."""
    p_hpa_3d = np.asarray(VV_LEVELS_HPA, dtype=np.float64)[:, None, None]
    p_pa_3d = p_hpa_3d * 100.0
    q_vv = q_from_t_rh(t_vv_k, rh_vv_pct, p_hpa_3d)
    tv = t_vv_k.astype(np.float64) * (1.0 + 0.608 * q_vv.astype(np.float64))
    w_cms = -100.0 * omega_pas_cube.astype(np.float64) * 287.058 * tv / (p_pa_3d * 9.80665)
    below = z_vv_m.astype(np.float64) < orog_m.astype(np.float64)[None, :, :]
    return np.where(below, np.nan, w_cms).astype(np.float32)


def compute_deaccum_solar_wm2(
    sw_avg_curr: np.ndarray,
    sw_avg_prev: np.ndarray,
    fhr: int,
    prev_fhr: int,
) -> np.ndarray:
    """De-accumulate DWD run-mean downward shortwave radiation `(0..fhr]` over `(prev_fhr, fhr]`."""
    dt_h = max(1, int(fhr - prev_fhr))
    num = float(fhr) * sw_avg_curr.astype(np.float64) - float(prev_fhr) * sw_avg_prev.astype(np.float64)
    out = np.clip(num / float(dt_h), 0.0, None).astype(np.float32)
    return np.where(np.isfinite(sw_avg_curr) & np.isfinite(sw_avg_prev), out, np.nan).astype(np.float32)


def compute_6h_max_gust_kmh(hourly_vmax_kmh: list[np.ndarray]) -> np.ndarray:
    """Compute rolling 6-hour peak 10 m wind gust from 6 consecutive hourly `VMAX_10M` grids."""
    if not hourly_vmax_kmh:
        raise ValueError("hourly_vmax_kmh must contain at least one array.")
    acc = np.asarray(hourly_vmax_kmh[0], dtype=np.float32).copy()
    for arr in hourly_vmax_kmh[1:]:
        acc = np.fmax(acc, np.asarray(arr, dtype=np.float32))
    return acc


def compute_dry_visibility_km(
    qc74_kgkg: np.ndarray,
    qi74_kgkg: np.ndarray,
    clc74_pct: np.ndarray,
    rh2m_pct: np.ndarray,
    t2m_c: np.ndarray,
    ps_pa: np.ndarray,
) -> np.ndarray:
    """
    Physical surface horizontal visibility (km) before precipitation extinction.

    Combines Koschmieder's law (`Vis = -ln(0.02) / beta_ext = 3.912 / beta_ext`) with:
      1. Resolved cloud liquid water (`QC` lvl 74) and cloud ice (`QI` lvl 74) extinction
         via Stoelinga & Warner (1999): `beta_cl = 144.7 * LWC^0.88`, `beta_ci = 163.9 * IWC`
         (with LWC, IWC in g/m^3 using local air density `rho = ps / (Rd * T2m)`).
      2. Subgrid fog extinction floor from ICON-EU statistical cloud fraction (`CLC` lvl 74),
         using `max(beta_cl, beta_sub)` so resolved `QC` is never double-counted.
      3. Clear-air Rayleigh + hygroscopic aerosol haze via Kasten (1969) / Hanel (1976):
         `beta_haze = 0.013 + 0.065 * (1 - min(RH, 0.99))^(-2/3)`.
    """
    t_k = np.clip(t2m_c.astype(np.float64) + 273.15, 180.0, 340.0)
    rho = np.clip(ps_pa.astype(np.float64) / (287.058 * t_k), 0.4, 1.6)

    lwc_gm3 = rho * np.clip(qc74_kgkg.astype(np.float64), 0.0, None) * 1000.0
    iwc_gm3 = rho * np.clip(qi74_kgkg.astype(np.float64), 0.0, None) * 1000.0
    beta_cl = 144.7 * np.power(lwc_gm3, 0.88)
    beta_ci = 163.9 * iwc_gm3

    clc_frac = np.clip(clc74_pct.astype(np.float64), 0.0, 100.0) / 100.0
    lwc_sub = 0.025 * np.power(clc_frac, 1.5)
    beta_sub = 144.7 * np.power(lwc_sub, 0.88)
    beta_fog = np.maximum(beta_cl, beta_sub)

    rh_c = np.clip(rh2m_pct.astype(np.float64) / 100.0, 0.0, 0.99)
    beta_haze = 0.013 + 0.065 * np.power(1.0 - rh_c, -2.0 / 3.0)

    beta_tot = np.maximum(beta_fog + beta_ci + beta_haze, 3.912 / 50.0)
    vis_km = np.clip(3.912 / beta_tot, 0.05, 50.0)
    return vis_km.astype(np.float32)


def apply_precip_visibility_km(
    vis_dry_km: np.ndarray,
    precip_rate_mmh: np.ndarray,
    tw2m_c: np.ndarray,
) -> np.ndarray:
    """
    Add rain/snow optical extinction (Marshall-Palmer rain + Stallabrass/Rasmussen snow)
    to dry visibility, splitting rain vs snow smoothly around screen wet-bulb temperature `Tw2m`.
    """
    vis_d = np.clip(vis_dry_km.astype(np.float64), 0.05, 50.0)
    prate = np.clip(precip_rate_mmh.astype(np.float64), 0.0, None)
    snow_frac = np.clip((1.0 - tw2m_c.astype(np.float64)) / 1.5, 0.0, 1.0)
    rain_r = prate * (1.0 - snow_frac)
    snow_r = prate * snow_frac

    beta_rain = 0.33 * np.power(rain_r, 0.63)
    beta_snow = 1.70 * np.power(snow_r, 0.75)
    beta_tot = (3.912 / vis_d) + beta_rain + beta_snow
    vis_km = np.clip(3.912 / np.maximum(beta_tot, 3.912 / 50.0), 0.05, 50.0)
    invalid = (~np.isfinite(vis_dry_km)) | (~np.isfinite(precip_rate_mmh)) | (~np.isfinite(tw2m_c))
    return np.where(invalid, np.nan, vis_km).astype(np.float32)


# ---------------------------------------------------------------------------
# NaN-Safe Horizontal Derivative Helpers
# ---------------------------------------------------------------------------
def _fill_invalid_for_math(arr: np.ndarray, invalid_mask: np.ndarray, nn_idxs: np.ndarray | None) -> np.ndarray:
    if nn_idxs is None:
        return arr
    return np.where(invalid_mask, arr[nn_idxs[0], nn_idxs[1]], arr)


# ---------------------------------------------------------------------------
# ICON-EU Parallel Step Download, Remapping & Field Synthesis
# ---------------------------------------------------------------------------
def _download_subgrid_fields(
    ymd: str,
    cyc: str,
    fhr: int,
    subgrid: str,
    remapper: IconEuRemapper,
    orog_m: np.ndarray,
) -> dict[str, np.ndarray]:
    lat0_deg = float(SUBGRID_LAT0[subgrid])
    jobs: dict[tuple[str, int | None], str] = {}
    for param in ("FI", "U", "V"):
        for p in ALL_PL_LEVELS_HPA:
            jobs[(param, p)] = pressure_level_url(param, p, ymd, cyc, fhr)
    for param in ("T", "RELHUM"):
        for p in FREEZE_LEVELS_HPA:
            jobs[(param, p)] = pressure_level_url(param, p, ymd, cyc, fhr)
    for p in VV_LEVELS_HPA:
        jobs[("OMEGA", p)] = pressure_level_url("OMEGA", p, ymd, cyc, fhr)

    sfc_params = [
        "PMSL", "PS", "T_2M", "TD_2M", "RELHUM_2M", "U_10M", "V_10M",
        "CAPE_ML", "CIN_ML", "CLCT", "CLCL", "CLCM", "CLCH", "W_SNOW", "TOT_PREC",
        "WW", "HTOP_CON", "LPI_CON_MAX",
    ]
    if fhr >= 1:
        sfc_params.extend(["ASWDIR_S", "ASWDIFD_S", "VMAX_10M"])
    for param in sfc_params:
        jobs[(param, None)] = single_level_url(param, ymd, cyc, fhr)
    for ml_param in ("QC", "QI", "CLC"):
        jobs[(ml_param, 74)] = model_level_url(ml_param, 74, ymd, cyc, fhr)

    logger.info("  Downloading & remapping ICON-EU %s_%sz f%03d (%d GRIB2 files) onto '%s'...", ymd, cyc, fhr, len(jobs), subgrid)

    raw_1d: dict[tuple[str, int | None], np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = {pool.submit(_fetch_grib_1d, url): key for key, url in jobs.items()}
        for fut in as_completed(futs):
            raw_1d[futs[fut]] = fut.result()

    # Remap single-level fields immediately and free 1D vectors as we go
    def _pop_remap(param: str, p: int | None = None, nan_aware: bool = False) -> np.ndarray:
        vec = raw_1d.pop((param, p))
        return remapper.remap(vec, nan_aware=nan_aware)

    mslp_hpa = (_pop_remap("PMSL") / np.float32(100.0)).astype(np.float32)
    sp_pa = _pop_remap("PS")
    t2m_c = (_pop_remap("T_2M") - np.float32(273.15)).astype(np.float32)
    td2m_c = np.minimum((_pop_remap("TD_2M") - np.float32(273.15)), t2m_c).astype(np.float32)
    rh2m_pct = np.clip(_pop_remap("RELHUM_2M"), 0.0, 100.0).astype(np.float32)
    u10 = _pop_remap("U_10M")
    v10 = _pop_remap("V_10M")
    mlcape_jkg = np.clip(_pop_remap("CAPE_ML"), 0.0, None).astype(np.float32)

    # Convert DWD -999.9 "no LFC" sentinel BEFORE Delaunay remapping so sentinel never bleeds
    cin_raw_1d = raw_1d.pop(("CIN_ML", None))
    cin_clean_1d = np.where(cin_raw_1d < -900.0, np.nan, -np.maximum(cin_raw_1d, 0.0)).astype(np.float32)
    mlcin_jkg = remapper.remap(cin_clean_1d, nan_aware=True)
    del cin_raw_1d, cin_clean_1d

    cloud_total_pct = np.clip(_pop_remap("CLCT"), 0.0, 100.0).astype(np.float32)
    cloud_low_pct = np.clip(_pop_remap("CLCL"), 0.0, 100.0).astype(np.float32)
    cloud_mid_pct = np.clip(_pop_remap("CLCM"), 0.0, 100.0).astype(np.float32)
    cloud_high_pct = np.clip(_pop_remap("CLCH"), 0.0, 100.0).astype(np.float32)
    swe_mm = np.clip(_pop_remap("W_SNOW"), 0.0, None).astype(np.float32)
    tp_cum_mm = np.clip(_pop_remap("TOT_PREC"), 0.0, None).astype(np.float32)

    # Extra ICON-EU parameters: surface fog/visibility (`QC`, `QI`, `CLC` lvl 74 + `WW`), `HTOP_CON`, `LPI_CON_MAX`
    qc74_kgkg = np.clip(_pop_remap("QC", 74), 0.0, None).astype(np.float32)
    qi74_kgkg = np.clip(_pop_remap("QI", 74), 0.0, None).astype(np.float32)
    fog_pct = np.clip(_pop_remap("CLC", 74), 0.0, 100.0).astype(np.float32)

    # Convert categorical WMO `WW` code into binary fog indicators BEFORE Delaunay remapping
    ww_raw_1d = np.rint(raw_1d.pop(("WW", None)))
    ww_fog_1d = np.where((ww_raw_1d == 45.0) | (ww_raw_1d == 48.0), 1.0, 0.0).astype(np.float32)
    ww_rime_1d = np.where(ww_raw_1d == 48.0, 1.0, 0.0).astype(np.float32)
    ww_fog_frac = np.clip(remapper.remap(ww_fog_1d, nan_aware=False), 0.0, 1.0).astype(np.float32)
    ww_rime_fog_frac = np.clip(remapper.remap(ww_rime_1d, nan_aware=False), 0.0, 1.0).astype(np.float32)
    del ww_raw_1d, ww_fog_1d, ww_rime_1d

    # Convert DWD -500 m "no convective cloud" sentinel to NaN BEFORE nan-aware remapping
    htop_raw_1d = raw_1d.pop(("HTOP_CON", None))
    htop_clean_1d = np.where(htop_raw_1d <= 0.0, np.nan, htop_raw_1d / np.float32(1000.0)).astype(np.float32)
    htop_con_km = remapper.remap(htop_clean_1d, nan_aware=True)
    del htop_raw_1d, htop_clean_1d

    lpi_con_max_jkg = np.clip(_pop_remap("LPI_CON_MAX"), 0.0, None).astype(np.float32)

    if fhr >= 1:
        sw_dir = np.clip(_pop_remap("ASWDIR_S"), 0.0, None)
        sw_dif = np.clip(_pop_remap("ASWDIFD_S"), 0.0, None)
        sw_run_avg_wm2 = np.clip(sw_dir + sw_dif, 0.0, None).astype(np.float32)
        vmax10m_1h_kmh = np.clip(_pop_remap("VMAX_10M") * np.float32(3.6), 0.0, None).astype(np.float32)
    else:
        sw_run_avg_wm2 = np.where(np.isfinite(mslp_hpa), np.float32(0.0), np.nan).astype(np.float32)
        vmax10m_1h_kmh = np.where(np.isfinite(mslp_hpa), np.float32(0.0), np.nan).astype(np.float32)

    # Remap pressure-level cubes
    z_all_cube = np.stack([(_pop_remap("FI", p) / np.float32(9.80665)).astype(np.float32) for p in ALL_PL_LEVELS_HPA], axis=0)
    u_all_cube = np.stack([_pop_remap("U", p) for p in ALL_PL_LEVELS_HPA], axis=0)
    v_all_cube = np.stack([_pop_remap("V", p) for p in ALL_PL_LEVELS_HPA], axis=0)
    t_freeze_cube = np.stack([_pop_remap("T", p) for p in FREEZE_LEVELS_HPA], axis=0)
    rh_pct_cube = np.stack([np.clip(_pop_remap("RELHUM", p), 0.5, 100.0).astype(np.float32) for p in FREEZE_LEVELS_HPA], axis=0)
    omega_vv_cube = np.stack([_pop_remap("OMEGA", p) for p in VV_LEVELS_HPA], axis=0)
    raw_1d.clear()

    # Convex hull outside-domain NaNs (`eu` SW corner ~0.84%); fill briefly for horizontal derivatives / vertical scans
    invalid_dom = (~np.isfinite(mslp_hpa)) | (~np.isfinite(orog_m))
    has_invalid = bool(np.any(invalid_dom))
    nn_idxs = (
        distance_transform_edt(invalid_dom, return_distances=False, return_indices=True)
        if has_invalid
        else None
    )

    def _f2d(a: np.ndarray) -> np.ndarray:
        return _fill_invalid_for_math(a, invalid_dom, nn_idxs)

    def _f3d(c: np.ndarray) -> np.ndarray:
        if not has_invalid:
            return c
        return np.stack([_fill_invalid_for_math(c[i], invalid_dom, nn_idxs) for i in range(c.shape[0])], axis=0)

    orog_f = _f2d(orog_m)
    mslp_f = _f2d(mslp_hpa)
    sp_f = _f2d(sp_pa)
    t2m_f = _f2d(t2m_c)
    rh2m_f = _f2d(rh2m_pct)
    u10_f = _f2d(u10)
    v10_f = _f2d(v10)

    z_all_f = _f3d(z_all_cube)
    u_all_f = _f3d(u_all_cube)
    v_all_f = _f3d(v_all_cube)
    t_freeze_f = _f3d(t_freeze_cube)
    rh_pct_f = _f3d(rh_pct_cube)
    z_freeze_f = z_all_f[FREEZE_SLICE_IDX]
    rh_frac_f = (rh_pct_f / np.float32(100.0)).astype(np.float32)

    ip_500_f = FREEZE_LEVELS_HPA.index(500)
    ip_700_f = FREEZE_LEVELS_HPA.index(700)
    ip_850_f = FREEZE_LEVELS_HPA.index(850)
    ip_925_f = FREEZE_LEVELS_HPA.index(925)
    ip_1000_f = FREEZE_LEVELS_HPA.index(1000)

    ip_300_a = ALL_PL_LEVELS_HPA.index(300)
    ip_500_a = ALL_PL_LEVELS_HPA.index(500)
    ip_700_a = ALL_PL_LEVELS_HPA.index(700)
    ip_850_a = ALL_PL_LEVELS_HPA.index(850)

    zfreeze_m = compute_freezing_level_m(z_freeze_f, t_freeze_f, t2m_f, orog_f)
    zwbz_m, tw2m_c = compute_wet_bulb_zero_m(
        z_freeze_f, t_freeze_f, rh_frac_f, t2m_f, (rh2m_f / np.float32(100.0)),
        sp_f, mslp_f, orog_f, zfreeze_m=zfreeze_m,
    )

    rh_850_500_pct = np.clip(
        compute_mass_weighted_mean_scalar(
            rh_pct_f[RH_850_500_SLICE_IDX], RH_850_500_LEVELS_PA, 50000.0, 85000.0,
            z_cube=z_freeze_f[RH_850_500_SLICE_IDX], orog_m=orog_f,
        ),
        0.0, 100.0,
    ).astype(np.float32)

    u_mean_850_500, v_mean_850_500 = compute_mass_weighted_mean_wind(
        u_all_f, v_all_f, ALL_PL_LEVELS_PA, 50000.0, 85000.0, z_cube=z_all_f, orog_m=orog_f,
    )
    shear01_u, shear01_v = compute_shear_agl_uv(z_all_f, u_all_f, v_all_f, u10_f, v10_f, orog_f, 1000.0)
    shear03_u, shear03_v = compute_shear_agl_uv(z_all_f, u_all_f, v_all_f, u10_f, v10_f, orog_f, 3000.0)
    shear06_u, shear06_v = compute_shear_agl_uv(z_all_f, u_all_f, v_all_f, u10_f, v10_f, orog_f, 6000.0)

    u500 = u_all_f[ip_500_a]
    v500 = v_all_f[ip_500_a]
    u700 = u_all_f[ip_700_a]
    v700 = v_all_f[ip_700_a]
    u850 = u_all_f[ip_850_a]
    v850 = v_all_f[ip_850_a]
    t850_f = (t_freeze_f[ip_850_f] - np.float32(273.15)).astype(np.float32)

    vort500_1e5 = compute_relative_vorticity_1e5(u500, v500, lat0_deg)
    vort500_s = gaussian_filter(vort500_1e5.astype(np.float64), sigma=2.4) * 1e-5
    lat_deg = lat0_deg + np.arange(vort500_s.shape[0], dtype=np.float64) * ICON_DLAT
    f_cor = (2.0 * 7.292115e-5 * np.sin(np.radians(np.clip(lat_deg, -88.5, 88.5))))[:, None]
    pva500_1e9 = (compute_horizontal_advection(u500, v500, vort500_s + f_cor, lat0_deg) * 1e9).astype(np.float32)
    tadv850_kh = (compute_horizontal_advection(u850, v850, t850_f, lat0_deg) * 3600.0).astype(np.float32)

    vv_idx = [ALL_PL_LEVELS_HPA.index(p) for p in VV_LEVELS_HPA]
    vv_t_idx = [FREEZE_LEVELS_HPA.index(p) for p in VV_LEVELS_HPA]
    vv_cube = compute_vv_cms_masked(
        _f3d(omega_vv_cube), t_freeze_f[vv_t_idx], rh_pct_f[vv_t_idx], z_all_f[vv_idx], orog_f,
    )
    vis_dry_km = compute_dry_visibility_km(
        _f2d(qc74_kgkg), _f2d(qi74_kgkg), _f2d(fog_pct), rh2m_f, t2m_f, sp_f,
    )

    out: dict[str, np.ndarray] = {
        "z500_dam": (z_freeze_f[ip_500_f] / np.float32(10.0)).astype(np.float32),
        "z700_dam": (z_freeze_f[ip_700_f] / np.float32(10.0)).astype(np.float32),
        "z850_dam": (z_freeze_f[ip_850_f] / np.float32(10.0)).astype(np.float32),
        "z925_dam": (z_freeze_f[ip_925_f] / np.float32(10.0)).astype(np.float32),
        "thick_850_1000_m": (z_freeze_f[ip_850_f] - z_freeze_f[ip_1000_f]).astype(np.float32),
        "thick_925_1000_m": (z_freeze_f[ip_925_f] - z_freeze_f[ip_1000_f]).astype(np.float32),
        "mslp_hpa": mslp_hpa,
        "t850_c": t850_f,
        "t925_c": (t_freeze_f[ip_925_f] - np.float32(273.15)).astype(np.float32),
        "t2m_c": t2m_c,
        "tw2m_c": np.minimum(tw2m_c, t2m_c).astype(np.float32),
        "td2m_c": td2m_c,
        "rh2m_pct": rh2m_pct,
        "u10": u10,
        "v10": v10,
        "u300": u_all_f[ip_300_a].astype(np.float32),
        "v300": v_all_f[ip_300_a].astype(np.float32),
        "u500": u500.astype(np.float32),
        "v500": v500.astype(np.float32),
        "u700": u700.astype(np.float32),
        "v700": v700.astype(np.float32),
        "u850": u850.astype(np.float32),
        "v850": v850.astype(np.float32),
        "zfreeze_m": zfreeze_m,
        "zwbz_m": zwbz_m,
        "rh850_pct": rh_pct_f[ip_850_f],
        "rh700_pct": rh_pct_f[ip_700_f],
        "rh500_pct": rh_pct_f[ip_500_f],
        "rh_850_500_pct": rh_850_500_pct,
        "mlcape_jkg": mlcape_jkg,
        "mlcin_jkg": mlcin_jkg,
        "theta_e850_c": compute_theta_e_bolton_c(t850_f, rh_pct_f[ip_850_f], p_hpa=850.0),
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
            t_freeze_f[ip_700_f], z_freeze_f[ip_700_f], t_freeze_f[ip_500_f], z_freeze_f[ip_500_f],
        ),
        "lapse_850_500_ckm": compute_lapse_rate_ckm(
            t_freeze_f[ip_850_f], z_freeze_f[ip_850_f], t_freeze_f[ip_500_f], z_freeze_f[ip_500_f],
        ),
        "tadv850_kh": tadv850_kh,
        "pva500_1e9": pva500_1e9,
        "cloud_total_pct": cloud_total_pct,
        "cloud_low_pct": cloud_low_pct,
        "cloud_mid_pct": cloud_mid_pct,
        "cloud_high_pct": cloud_high_pct,
        "fog_pct": fog_pct,
        "ww_fog_frac": ww_fog_frac,
        "ww_rime_fog_frac": ww_rime_fog_frac,
        "vis_dry_km": vis_dry_km,
        "htop_con_km": htop_con_km,
        "lpi_con_max_jkg": lpi_con_max_jkg,
        "vv850_cms": vv_cube[0],
        "vv700_cms": vv_cube[1],
        "vv500_cms": vv_cube[2],
        "swe_mm": swe_mm,
        "tp_cum_mm": tp_cum_mm,
        "sw_run_avg_wm2": sw_run_avg_wm2,
        "vmax10m_1h_kmh": vmax10m_1h_kmh,
    }
    if has_invalid:
        for k, arr in out.items():
            out[k] = np.where(invalid_dom, np.nan, arr).astype(np.float32)

    out["_schema_version"] = np.int32(CACHE_SCHEMA_VERSION)
    return out


# ---------------------------------------------------------------------------
# Multi-Step Auxiliary Cache Lookups (Precip, Solar, Tend3h, Gust6h, dSWE24h)
# ---------------------------------------------------------------------------
def _fetch_aux_scalar(
    ymd: str,
    cyc: str,
    fhr: int,
    subgrid: str,
    aux_tag: str,
    cache_key: str,
    main_key: str,
    fetch_fn: Any,
    remapper: IconEuRemapper | None,
    cache_dir: Path,
    cache_only: bool = False,
) -> np.ndarray | None:
    if subgrid == "gr":
        eu_main = cache_dir / f"icon_eu_eu_{ymd}_{cyc}z_f{fhr:03d}.npz"
        if eu_main.exists():
            with np.load(eu_main, allow_pickle=False) as ld:
                if main_key in ld.files:
                    return _slice_eu_to_gr(ld[main_key])
        eu_aux = cache_dir / f"aux_icon_{aux_tag}_eu_{ymd}_{cyc}z_f{fhr:03d}.npz"
        if eu_aux.exists():
            with np.load(eu_aux, allow_pickle=False) as ld:
                if cache_key in ld.files:
                    return _slice_eu_to_gr(ld[cache_key])

    main_cf = cache_dir / f"icon_eu_{subgrid}_{ymd}_{cyc}z_f{fhr:03d}.npz"
    if main_cf.exists():
        with np.load(main_cf, allow_pickle=False) as ld:
            if main_key in ld.files:
                return ld[main_key]

    aux_cf = cache_dir / f"aux_icon_{aux_tag}_{subgrid}_{ymd}_{cyc}z_f{fhr:03d}.npz"
    if aux_cf.exists():
        with np.load(aux_cf, allow_pickle=False) as ld:
            if cache_key in ld.files:
                return ld[cache_key]

    if cache_only or remapper is None:
        return None

    arr = fetch_fn(ymd, cyc, fhr, remapper)
    _atomic_savez(aux_cf, **{cache_key: arr})
    return arr


def _dl_tp_mm(ymd: str, cyc: str, fhr: int, remapper: IconEuRemapper) -> np.ndarray:
    return np.clip(remapper.remap(_fetch_grib_1d(single_level_url("TOT_PREC", ymd, cyc, fhr))), 0.0, None).astype(np.float32)


def _dl_sw_avg_wm2(ymd: str, cyc: str, fhr: int, remapper: IconEuRemapper) -> np.ndarray:
    with ThreadPoolExecutor(max_workers=2) as pool:
        fd = pool.submit(_fetch_grib_1d, single_level_url("ASWDIR_S", ymd, cyc, fhr))
        ff = pool.submit(_fetch_grib_1d, single_level_url("ASWDIFD_S", ymd, cyc, fhr))
        v_dir = np.clip(remapper.remap(fd.result()), 0.0, None)
        v_dif = np.clip(remapper.remap(ff.result()), 0.0, None)
    return np.clip(v_dir + v_dif, 0.0, None).astype(np.float32)


def _dl_mslp_hpa(ymd: str, cyc: str, fhr: int, remapper: IconEuRemapper) -> np.ndarray:
    return (remapper.remap(_fetch_grib_1d(single_level_url("PMSL", ymd, cyc, fhr))) / np.float32(100.0)).astype(np.float32)


def _dl_swe_mm(ymd: str, cyc: str, fhr: int, remapper: IconEuRemapper) -> np.ndarray:
    return np.clip(remapper.remap(_fetch_grib_1d(single_level_url("W_SNOW", ymd, cyc, fhr))), 0.0, None).astype(np.float32)


def _dl_vmax_kmh(ymd: str, cyc: str, fhr: int, remapper: IconEuRemapper) -> np.ndarray:
    return np.clip(remapper.remap(_fetch_grib_1d(single_level_url("VMAX_10M", ymd, cyc, fhr))) * np.float32(3.6), 0.0, None).astype(np.float32)


def _is_cache_complete(files: list[str], loaded: Any) -> bool:
    try:
        ver = int(loaded["_schema_version"])
    except Exception:
        return False
    return ver >= CACHE_SCHEMA_VERSION and ALL_CACHE_REQUIRED.issubset(files)


def _populate_step_aux_fields(
    ymd: str,
    cyc: str,
    fhr: int,
    subgrid: str,
    fields: dict[str, np.ndarray],
    remapper: IconEuRemapper | None,
    cache_dir: Path,
    need_precip: bool = True,
    need_solar: bool = True,
    need_gust6h: bool = True,
    need_tend3h: bool = True,
    need_dswe24: bool = True,
    need_vis: bool = True,
    cache_only: bool = False,
    slice_from_eu: bool = False,
) -> None:
    def _get_prev(prev_h: int, aux_tag: str, key: str, dl_fn: Any) -> np.ndarray | None:
        fetch_sub = "eu" if slice_from_eu else subgrid
        arr = _fetch_aux_scalar(
            ymd, cyc, prev_h, fetch_sub, aux_tag, key, key,
            dl_fn, remapper, cache_dir, cache_only=cache_only,
        )
        if arr is None:
            return None
        return _slice_eu_to_gr(arr) if slice_from_eu else arr

    if need_precip and fhr >= 1 and "tp_cum_mm" in fields:
        tp_curr = fields["tp_cum_mm"]
        fields["accum_precip_mm"] = tp_curr
        acc_h = precip_period_for_fhr(fhr)
        if acc_h is not None:
            prev_h = fhr - acc_h
            if prev_h <= 0:
                fields["precip_mm"] = np.clip(tp_curr, 0.0, None).astype(np.float32)
            else:
                prev_tp = _get_prev(prev_h, "tp", "tp_cum_mm", _dl_tp_mm)
                if prev_tp is not None:
                    fields["precip_mm"] = np.clip(tp_curr - prev_tp, 0.0, None).astype(np.float32)
        if fhr >= 24:
            if fhr == 24:
                fields["precip_24h_mm"] = np.clip(tp_curr, 0.0, None).astype(np.float32)
            else:
                prev_tp24 = _get_prev(fhr - 24, "tp", "tp_cum_mm", _dl_tp_mm)
                if prev_tp24 is not None:
                    fields["precip_24h_mm"] = np.clip(tp_curr - prev_tp24, 0.0, None).astype(np.float32)

    if need_solar and fhr >= 1 and "sw_run_avg_wm2" in fields:
        sw = solar_window_for_fhr(fhr)
        if sw is not None:
            prev_h = fhr - sw
            sw_curr = fields["sw_run_avg_wm2"]
            if prev_h <= 0:
                prev_sw = np.where(np.isfinite(sw_curr), np.float32(0.0), np.nan).astype(np.float32)
            else:
                prev_sw = _get_prev(prev_h, "sw", "sw_run_avg_wm2", _dl_sw_avg_wm2)
            if prev_sw is not None:
                fields["solar_wm2"] = compute_deaccum_solar_wm2(sw_curr, prev_sw, fhr, max(0, prev_h))

    if need_gust6h and fhr >= 6 and "vmax10m_1h_kmh" in fields:
        hourly_list: list[np.ndarray] = []
        ok = True
        for h in range(fhr - 5, fhr + 1):
            if h == fhr:
                hourly_list.append(fields["vmax10m_1h_kmh"])
            else:
                vh = _get_prev(h, "vmax", "vmax10m_1h_kmh", _dl_vmax_kmh)
                if vh is None:
                    ok = False
                    break
                hourly_list.append(vh)
        if ok and len(hourly_list) == 6:
            fields["gust6h_kmh"] = compute_6h_max_gust_kmh(hourly_list)

    if need_tend3h and fhr >= 3 and "mslp_hpa" in fields:
        prev_mslp = _get_prev(fhr - 3, "mslp", "mslp_hpa", _dl_mslp_hpa)
        if prev_mslp is not None:
            fields["mslp_tend3h_hpa"] = (fields["mslp_hpa"] - prev_mslp).astype(np.float32)

    if need_dswe24 and fhr >= 24 and "swe_mm" in fields:
        prev_swe = _get_prev(fhr - 24, "swe", "swe_mm", _dl_swe_mm)
        if prev_swe is not None:
            fields["dswe_24h_mm"] = (fields["swe_mm"] - prev_swe).astype(np.float32)

    if need_vis and "vis_dry_km" in fields:
        acc_h = precip_period_for_fhr(fhr)
        if fhr >= 1 and acc_h is not None and "precip_mm" in fields and "tw2m_c" in fields:
            prate = np.clip(fields["precip_mm"] / np.float32(acc_h), 0.0, None).astype(np.float32)
            fields["vis_km"] = apply_precip_visibility_km(fields["vis_dry_km"], prate, fields["tw2m_c"])
        else:
            fields["vis_km"] = fields["vis_dry_km"]


def fetch_step_subgrids(
    ymd: str,
    cyc: str,
    fhr: int,
    want_eu: bool,
    want_gr: bool,
    remap_eu: IconEuRemapper | None,
    remap_gr: IconEuRemapper | None,
    orog_eu: np.ndarray | None,
    orog_gr: np.ndarray | None,
    cache_dir: Path,
    need_precip: bool = True,
    need_solar: bool = True,
    need_gust6h: bool = True,
    need_tend3h: bool = True,
    need_dswe24: bool = True,
    need_vis: bool = True,
    cache_only: bool = False,
) -> tuple[dict[str, np.ndarray] | None, dict[str, np.ndarray] | None]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    loaded_map: dict[str, dict[str, np.ndarray] | None] = {"eu": None, "gr": None}
    ready = {"eu": False, "gr": False}

    eu_cf = cache_dir / f"icon_eu_eu_{ymd}_{cyc}z_f{fhr:03d}.npz"
    if eu_cf.exists():
        with np.load(eu_cf, allow_pickle=False) as ld:
            eu_dict = {k: ld[k] for k in ld.files}
            if _is_cache_complete(ld.files, eu_dict):
                loaded_map["eu"] = eu_dict
                ready["eu"] = True

    if want_eu and not ready["eu"]:
        if cache_only:
            raise FileNotFoundError(f"Missing local cache in --cache-only mode: {eu_cf}")
        assert remap_eu is not None and orog_eu is not None
        loaded_map["eu"] = _download_subgrid_fields(ymd, cyc, fhr, "eu", remap_eu, orog_eu)
        _atomic_savez(eu_cf, **loaded_map["eu"])
        ready["eu"] = True

    if want_gr:
        if ready["eu"] and loaded_map["eu"] is not None:
            loaded_map["gr"] = {k: _slice_eu_to_gr(v) for k, v in loaded_map["eu"].items()}
            ready["gr"] = True
        else:
            gr_cf = cache_dir / f"icon_eu_gr_{ymd}_{cyc}z_f{fhr:03d}.npz"
            if gr_cf.exists():
                with np.load(gr_cf, allow_pickle=False) as ld:
                    gr_dict = {k: ld[k] for k in ld.files}
                    if _is_cache_complete(ld.files, gr_dict):
                        loaded_map["gr"] = gr_dict
                        ready["gr"] = True
            if not ready["gr"]:
                if cache_only:
                    raise FileNotFoundError(f"Missing local cache in --cache-only mode: {gr_cf}")
                assert remap_gr is not None and orog_gr is not None
                loaded_map["gr"] = _download_subgrid_fields(ymd, cyc, fhr, "gr", remap_gr, orog_gr)
                _atomic_savez(gr_cf, **loaded_map["gr"])
                ready["gr"] = True

    if want_eu and loaded_map["eu"] is not None:
        _populate_step_aux_fields(
            ymd, cyc, fhr, "eu", loaded_map["eu"], remap_eu, cache_dir,
            need_precip=need_precip, need_solar=need_solar, need_gust6h=need_gust6h,
            need_tend3h=need_tend3h, need_dswe24=need_dswe24, need_vis=need_vis, cache_only=cache_only,
        )
        if orog_eu is not None:
            loaded_map["eu"]["orog_m"] = orog_eu

    if want_gr and loaded_map["gr"] is not None:
        _populate_step_aux_fields(
            ymd, cyc, fhr, "gr", loaded_map["gr"],
            remap_gr if remap_gr is not None else remap_eu, cache_dir,
            need_precip=need_precip, need_solar=need_solar, need_gust6h=need_gust6h,
            need_tend3h=need_tend3h, need_dswe24=need_dswe24, need_vis=need_vis, cache_only=cache_only,
            slice_from_eu=(remap_gr is None),
        )
        if orog_gr is not None:
            loaded_map["gr"]["orog_m"] = orog_gr

    return (
        loaded_map["eu"] if want_eu else None,
        loaded_map["gr"] if want_gr else None,
    )


# ---------------------------------------------------------------------------
# View Rendering Driver & Multiprocess Worker Pool
# ---------------------------------------------------------------------------
_WORKER_PROJECTORS: dict[str, BaseIconEuProjector] = {}
_WORKER_LOGOS: MapTemplateCache | None = None


def _init_render_worker(view_arg: str, include_prefectures: bool) -> None:
    global _WORKER_PROJECTORS, _WORKER_LOGOS
    _WORKER_PROJECTORS = build_projectors(view_arg, include_prefectures=include_prefectures)
    _WORKER_LOGOS = MapTemplateCache()


def _render_step_maps(
    proj: BaseIconEuProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    view_dir: Path,
    img_format: str = "png8",
    target_slugs: list[str] | None = None,
    skip_existing: bool = False,
) -> list[tuple[str, int | None, bool]]:
    ext = image_ext_for_format(img_format)
    fname = f"f{fhr:03d}{ext}"
    slug_list = [s for s in (target_slugs or ALL_SLUGS) if s != "topography"]

    to_render: list[tuple[str, Path, int | None]] = []
    skipped: list[tuple[str, int | None, bool]] = []
    for slug in slug_list:
        if not can_render_slug(slug, proj, fields, fhr):
            continue
        out_path = view_dir / slug / fname
        acc_h = accum_hours_for_slug(slug, proj, fhr)
        if skip_existing and out_path.exists() and out_path.stat().st_size > 0:
            skipped.append((slug, acc_h, False))
        else:
            to_render.append((slug, out_path, acc_h))

    if not to_render:
        return skipped

    stream_tags = required_streamline_tags_for_slugs([s for s, _, _ in to_render])
    stream_cache = compute_streamline_cache(proj, fields, levels=stream_tags) if stream_tags else None

    rendered: list[tuple[str, int | None, bool]] = list(skipped)
    for slug, out_path, _ in to_render:
        acc_h = RENDERER_REGISTRY[slug](proj, logos, fields, init_dt, valid_dt, fhr, out_path, img_format, stream_cache)
        rendered.append((slug, acc_h, True))
    return rendered


def _execute_step_render_job(
    projectors: dict[str, BaseIconEuProjector],
    logos: MapTemplateCache,
    ymd: str,
    cyc: str,
    fhr: int,
    want_eu: bool,
    want_gr: bool,
    aux_path: Path | None,
    eu_sub: dict[str, np.ndarray] | None,
    gr_sub: dict[str, np.ndarray] | None,
    out_root: Path,
    cache_dir: Path,
    img_format: str,
    target_slugs: list[str] | None,
    skip_existing: bool,
) -> tuple[int, dict[str, list[tuple[str, int | None]]], int]:
    init_dt = dt.datetime.strptime(f"{ymd}{cyc}", "%Y%m%d%H").replace(tzinfo=dt.timezone.utc)
    valid_dt = init_dt + dt.timedelta(hours=fhr)
    run_tag = f"{ymd}_{cyc}z"
    run_dir = out_root / run_tag

    needed_keys: set[str] | None = (
        required_subgrid_keys_for_slugs([s for s in target_slugs if s != "topography"])
        if target_slugs is not None
        else None
    )

    if eu_sub is None and gr_sub is None:
        eu_cf = cache_dir / f"icon_eu_eu_{ymd}_{cyc}z_f{fhr:03d}.npz"
        gr_cf = cache_dir / f"icon_eu_gr_{ymd}_{cyc}z_f{fhr:03d}.npz"

        def _read_npz_filtered(path: Path) -> dict[str, np.ndarray] | None:
            if not path.exists():
                return None
            with np.load(path, allow_pickle=False) as ld:
                if not _is_cache_complete(ld.files, ld):
                    return None
                if needed_keys is None:
                    return {k: ld[k] for k in ld.files}
                return {k: ld[k] for k in ld.files if k in needed_keys}

        eu_raw = _read_npz_filtered(eu_cf) if (want_eu or want_gr) else None
        if want_eu and eu_raw is not None:
            eu_sub = eu_raw
        if want_gr:
            if eu_raw is not None:
                gr_sub = {k: _slice_eu_to_gr(v) for k, v in eu_raw.items()}
            else:
                gr_sub = _read_npz_filtered(gr_cf)

        if needed_keys is None or "orog_m" in needed_keys:
            if want_eu and eu_sub is not None:
                with np.load(cache_dir / f"orography_eu_{ymd}_{cyc}z.npz", allow_pickle=False) as ld:
                    eu_sub["orog_m"] = np.asarray(ld["orog_m"], dtype=np.float32)
            if want_gr and gr_sub is not None:
                gr_orog_p = cache_dir / f"orography_gr_{ymd}_{cyc}z.npz"
                if gr_orog_p.exists():
                    with np.load(gr_orog_p, allow_pickle=False) as ld:
                        gr_sub["orog_m"] = np.asarray(ld["orog_m"], dtype=np.float32)
                else:
                    with np.load(cache_dir / f"orography_eu_{ymd}_{cyc}z.npz", allow_pickle=False) as ld:
                        gr_sub["orog_m"] = _slice_eu_to_gr(np.asarray(ld["orog_m"], dtype=np.float32))

        if aux_path is not None and aux_path.exists():
            with np.load(aux_path, allow_pickle=False) as ax_ld:
                for sub_tag, sub_dict in (("eu", eu_sub), ("gr", gr_sub)):
                    if sub_dict is None:
                        continue
                    prefix = f"{sub_tag}__"
                    for k in ax_ld.files:
                        if k.startswith(prefix):
                            fk = k[len(prefix):]
                            if needed_keys is None or fk in needed_keys:
                                sub_dict[fk] = ax_ld[k]
        eu_raw = None

    ext = image_ext_for_format(img_format)
    fname = f"f{fhr:03d}{ext}"
    slug_list = [s for s in (target_slugs or ALL_SLUGS) if s != "topography"]

    per_view_results: dict[str, list[tuple[str, int | None]]] = {}
    new_pngs = 0
    for vname, enabled, sub in (
        ("europe_zoom", want_eu, eu_sub),
        ("greece_zoom", want_gr, gr_sub),
        ("north_greece_zoom", want_gr, gr_sub),
    ):
        if not enabled or sub is None or vname not in projectors:
            if vname == "europe_zoom":
                eu_sub = None
            elif vname == "north_greece_zoom":
                gr_sub = None
            continue
        proj = projectors[vname]
        view_dir = run_dir / vname / "icon_eu"

        pending_slugs: list[str] = []
        skipped_entries: list[tuple[str, int | None]] = []
        for slug in slug_list:
            if not can_render_slug(slug, proj, sub, fhr):
                continue
            out_path = view_dir / slug / fname
            if skip_existing and out_path.exists() and out_path.stat().st_size > 0:
                skipped_entries.append((slug, accum_hours_for_slug(slug, proj, fhr)))
            else:
                pending_slugs.append(slug)

        if not pending_slugs:
            per_view_results[vname] = skipped_entries
        else:
            view_needed = required_subgrid_keys_for_slugs(pending_slugs)
            pf = project_icon_fields(proj, sub, needed_keys=view_needed)
            rendered = _render_step_maps(
                proj, logos, pf, init_dt, valid_dt, fhr,
                view_dir,
                img_format=img_format, target_slugs=pending_slugs, skip_existing=False,
            )
            per_view_results[vname] = skipped_entries + [(slug, acc_h) for slug, acc_h, _ in rendered]
            new_pngs += sum(1 for _, _, was_written in rendered if was_written)
            del pf

        if vname == "europe_zoom":
            eu_sub = None
        elif vname == "north_greece_zoom":
            gr_sub = None
        gc.collect()

    return fhr, per_view_results, new_pngs


def _worker_render_step(args_tuple: tuple[Any, ...]) -> tuple[int, dict[str, list[tuple[str, int | None]]], int]:
    (
        ymd, cyc, fhr, want_eu, want_gr,
        aux_path_str, out_root_str, cache_dir_str,
        img_format, target_slugs, skip_existing,
    ) = args_tuple
    assert _WORKER_LOGOS is not None
    return _execute_step_render_job(
        _WORKER_PROJECTORS, _WORKER_LOGOS, ymd, cyc, fhr,
        want_eu, want_gr,
        Path(aux_path_str) if aux_path_str else None,
        None, None,
        Path(out_root_str), Path(cache_dir_str),
        img_format, target_slugs, skip_existing,
    )


def _render_static_topography_views(
    projectors: dict[str, BaseIconEuProjector],
    logos: MapTemplateCache,
    init_dt: dt.datetime,
    run_tag: str,
    run_dir: Path,
    orog_eu: np.ndarray | None,
    orog_gr: np.ndarray | None,
    views_manifest: dict[str, dict[str, list[dict[str, Any]]]],
    img_format: str = "png8",
    skip_existing: bool = False,
) -> int:
    ext = image_ext_for_format(img_format)
    rendered = 0
    for vname, raw_orog in (
        ("europe_zoom", orog_eu),
        ("greece_zoom", orog_gr),
        ("north_greece_zoom", orog_gr),
    ):
        if vname not in projectors or raw_orog is None:
            continue
        proj = projectors[vname]
        out_path = run_dir / vname / "icon_eu" / "topography" / f"f000{ext}"
        if not (skip_existing and out_path.exists() and out_path.stat().st_size > 0):
            pf = project_icon_fields(proj, {"orog_m": raw_orog}, needed_keys={"orog_m"})
            render_topography(proj, logos, pf, init_dt, init_dt, 0, out_path, img_format=img_format)
            rendered += 1
        views_manifest[vname]["topography"] = [
            {
                "fhr": 0,
                "valid_utc": init_dt.strftime("%Y-%m-%dT%H:%MZ"),
                "static": True,
                "path": f"{run_tag}/{vname}/icon_eu/topography/f000{ext}",
            }
        ]
    return rendered


def _write_step_aux_npz(
    aux_path: Path,
    eu_sub: dict[str, np.ndarray] | None,
    gr_sub: dict[str, np.ndarray] | None,
) -> None:
    aux_keys = (
        "precip_mm", "accum_precip_mm", "precip_24h_mm", "solar_wm2",
        "gust6h_kmh", "mslp_tend3h_hpa", "dswe_24h_mm", "vis_km",
    )
    payload: dict[str, np.ndarray] = {}
    for sub_tag, sub_dict in (("eu", eu_sub), ("gr", gr_sub)):
        if sub_dict is None:
            continue
        for k in aux_keys:
            if k in sub_dict:
                payload[f"{sub_tag}__{k}"] = sub_dict[k]
    _atomic_savez(aux_path, **payload)


def process_icon_eu_run(
    projectors: dict[str, BaseIconEuProjector],
    logos: MapTemplateCache,
    ymd: str,
    cyc: str,
    eu_fhrs: list[int],
    gr_fhrs: list[int],
    out_root: Path,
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
    global_cache_dir = out_root / "cache"
    cache_dir = global_cache_dir / run_tag
    ext = image_ext_for_format(img_format)

    enabled_views = set(projectors.keys())
    eu_set = set(eu_fhrs)
    gr_set = set(gr_fhrs)
    all_fhrs = sorted(eu_set | gr_set)

    remap_eu: IconEuRemapper | None = None
    remap_gr: IconEuRemapper | None = None
    orog_eu: np.ndarray | None = None
    orog_gr: np.ndarray | None = None

    if eu_fhrs:
        remap_eu, orog_eu = ensure_remapper_and_orog(ymd, cyc, "eu", global_cache_dir, cache_dir, cache_only=cache_only)
    if gr_fhrs:
        if orog_eu is not None:
            orog_gr = _slice_eu_to_gr(orog_eu)
            gr_orog_p = cache_dir / f"orography_gr_{ymd}_{cyc}z.npz"
            if not gr_orog_p.exists():
                _atomic_savez(gr_orog_p, orog_m=orog_gr)
        else:
            remap_gr, orog_gr = ensure_remapper_and_orog(ymd, cyc, "gr", global_cache_dir, cache_dir, cache_only=cache_only)

    active_slugs = list(only_slugs) if only_slugs is not None else list(ALL_SLUGS)
    views_manifest: dict[str, dict[str, list[dict[str, Any]]]] = {
        vname: {s: [] for s in active_slugs}
        for vname in ("europe_zoom", "greece_zoom", "north_greece_zoom")
        if vname in enabled_views
    }

    logger.info(
        "Processing DWD ICON-EU (~6.5 km) run %s (europe=%d, greece/n_greece=%d, unique=%d, workers=%d, fmt=%s)",
        run_tag, len(eu_fhrs), len(gr_fhrs), len(all_fhrs), workers, img_format,
    )

    if "topography" in active_slugs:
        topo_cnt = _render_static_topography_views(
            projectors, logos, init_dt, run_tag, run_dir, orog_eu, orog_gr, views_manifest,
            img_format=img_format, skip_existing=skip_existing,
        )
        logger.info("  [static] ICON-EU model topography -> %d new maps", topo_cnt)

    if workers > 1:
        projectors.clear()
        gc.collect()

    need_precip = any(s in active_slugs for s in ("precip_mslp", "accum_precip", "precip_24h", "visibility"))
    need_solar = "solar" in active_slugs
    need_gust6h = "gust6h_max" in active_slugs
    need_tend3h = "mslp_tend3h" in active_slugs
    need_dswe24 = "dswe_24h" in active_slugs
    need_vis = "visibility" in active_slugs

    def _record_step_results(
        fhr_val: int, per_view: dict[str, list[tuple[str, int | None]]], new_cnt: int, idx_num: int,
    ) -> None:
        vdt = init_dt + dt.timedelta(hours=fhr_val)
        fname = f"f{fhr_val:03d}{ext}"
        tot_entries = 0
        for vname, entries in per_view.items():
            for slug, acc_h in entries:
                entry: dict[str, Any] = {
                    "fhr": fhr_val,
                    "valid_utc": vdt.strftime("%Y-%m-%dT%H:%MZ"),
                    "path": f"{run_tag}/{vname}/icon_eu/{slug}/{fname}",
                }
                if acc_h is not None:
                    entry["accum_hours"] = acc_h
                views_manifest[vname][slug].append(entry)
                tot_entries += 1
        logger.info(
            "  [%d/%d] ICON-EU f%03d (%s) -> %d entries (%d rendered)",
            idx_num, len(all_fhrs), fhr_val, vdt.strftime("%Y-%m-%d %HZ"), tot_entries, new_cnt,
        )

    if workers <= 1:
        for idx, fhr in enumerate(all_fhrs, start=1):
            want_eu = ("europe_zoom" in enabled_views) and (fhr in eu_set)
            want_gr = any(v in enabled_views for v in ("greece_zoom", "north_greece_zoom")) and (fhr in gr_set)
            eu_sub, gr_sub = fetch_step_subgrids(
                ymd, cyc, fhr, want_eu, want_gr,
                remap_eu, remap_gr, orog_eu, orog_gr, cache_dir,
                need_precip=need_precip, need_solar=need_solar, need_gust6h=need_gust6h,
                need_tend3h=need_tend3h, need_dswe24=need_dswe24, need_vis=need_vis, cache_only=cache_only,
            )
            fhr_out, per_view, new_cnt = _execute_step_render_job(
                projectors, logos, ymd, cyc, fhr,
                want_eu, want_gr, None, eu_sub, gr_sub,
                out_root, cache_dir, img_format, active_slugs, skip_existing,
            )
            eu_sub = gr_sub = None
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
                    want_eu = ("europe_zoom" in enabled_views) and (fhr in eu_set)
                    want_gr = any(v in enabled_views for v in ("greece_zoom", "north_greece_zoom")) and (fhr in gr_set)
                    eu_sub, gr_sub = fetch_step_subgrids(
                        ymd, cyc, fhr, want_eu, want_gr,
                        remap_eu, remap_gr, orog_eu, orog_gr, cache_dir,
                        need_precip=need_precip, need_solar=need_solar, need_gust6h=need_gust6h,
                        need_tend3h=need_tend3h, need_dswe24=need_dswe24, need_vis=need_vis, cache_only=cache_only,
                    )
                    aux_path = cache_dir / f".aux_{os.getpid()}_f{fhr:03d}.npz"
                    _write_step_aux_npz(aux_path, eu_sub, gr_sub)
                    aux_paths.append(aux_path)
                    eu_sub = gr_sub = None
                    job_args = (
                        ymd, cyc, fhr, want_eu, want_gr,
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
        "model": "icon_eu",
        "run_tag": run_tag,
        "init_utc": init_dt.strftime("%Y-%m-%dT%H:%MZ"),
        "europe_max_fhr": max(eu_fhrs) if (eu_fhrs and "europe_zoom" in enabled_views) else 0,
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
                logger.info("Pruning old ICON-EU directory: %s", old_dir)
                shutil.rmtree(old_dir, ignore_errors=True)


def _default_worker_count() -> int:
    cpus = os.cpu_count() or 1
    try:
        meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
        for line in meminfo.splitlines():
            if line.startswith("MemAvailable:"):
                avail_mb = int(line.split()[1]) // 1024
                if avail_mb < 4096:
                    return 1
                return max(1, min(4, cpus, (avail_mb - 900) // 1000))
    except Exception:
        pass
    return 1


def _has_complete_local_caches(
    cache_dir: Path,
    ymd: str,
    cyc: str,
    eu_fhrs: list[int],
    gr_fhrs: list[int],
) -> bool:
    if not cache_dir.is_dir():
        return False

    orog_eu = (cache_dir / f"orography_eu_{ymd}_{cyc}z.npz").exists()
    orog_gr = orog_eu or (cache_dir / f"orography_gr_{ymd}_{cyc}z.npz").exists()
    if (eu_fhrs and not orog_eu) or (gr_fhrs and not orog_gr):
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

    for fhr in eu_fhrs:
        if not _is_ok(cache_dir / f"icon_eu_eu_{ymd}_{cyc}z_f{fhr:03d}.npz"):
            return False
    for fhr in gr_fhrs:
        if not (
            _is_ok(cache_dir / f"icon_eu_eu_{ymd}_{cyc}z_f{fhr:03d}.npz")
            or _is_ok(cache_dir / f"icon_eu_gr_{ymd}_{cyc}z_f{fhr:03d}.npz")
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
        description="Generate Meteokav.gr DWD ICON-EU (~6.5 km) gallery (00Z/06Z/12Z/18Z -> 120h, 3 views, 52 parameters)."
    )
    parser.add_argument("--view", choices=["all", "both", "europe_zoom", "greece_zoom", "north_greece_zoom"], default="all")
    parser.add_argument("--date", type=str, default=None, help="Run date YYYYMMDD (UTC)")
    parser.add_argument("--cycle", type=str, default=None, help="Run cycle: 00, 06, 12, or 18")
    parser.add_argument("--auto-latest", action="store_true", help="Auto-detect newest complete 00Z/06Z/12Z/18Z run up to 120h on DWD")
    parser.add_argument("--auto-target-cycle", action="store_true", help="Compute expected cycle for cron and wait if --wait is set")
    parser.add_argument("--max-fhr", type=int, default=None, help="Optional horizon cap (default 120h on all cycles)")
    parser.add_argument("--only-fhrs", type=str, default=None, help="Comma-separated fhrs for testing (e.g. 0,1,6,24,51)")
    parser.add_argument("--only-slugs", type=str, default=None, help="Comma-separated map slugs to render (subset of ALL_SLUGS)")
    parser.add_argument("--workers", type=int, default=_default_worker_count(), help="Number of worker processes for rendering")
    parser.add_argument("--format", choices=list(SUPPORTED_IMG_FORMATS), default="png8", help="Output image format (default: png8)")
    parser.add_argument("--skip-existing", action="store_true", help="Skip rendering outputs that already exist and are non-empty")
    parser.add_argument("--clean-cache", action="store_true", help="Delete cache/<run_tag> after manifest write succeeds")
    parser.add_argument("--keep-runs", type=int, default=None, help="Keep only the newest N YYYYMMDD_CCz directories in out-root & cache")
    parser.add_argument("--no-update-latest", action="store_true", help="Do not update latest_icon_eu.json")
    parser.add_argument("--force-latest", action="store_true", help="Overwrite latest_icon_eu.json even when backfilling an older run")
    parser.add_argument("--no-prefectures", action="store_true", help="Disable Greek prefecture borders on greece_zoom & north_greece_zoom")
    parser.add_argument("--wait", action="store_true", help="Poll DWD Open Data until run completes up to max check hour")
    parser.add_argument("--poll-seconds", type=int, default=180, help="Seconds between readiness checks when --wait is set")
    parser.add_argument("--wait-timeout-minutes", type=int, default=180, help="Max wait minutes before failing")
    parser.add_argument(
        "--cache-only", action="store_true",
        help="Skip live DWD readiness check and render strictly from local cache (requires --date and --cycle)",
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

    ymd, cyc = resolve_icon_eu_cycle(
        args.date, args.cycle, args.max_fhr,
        auto_target=args.auto_target_cycle,
        auto_latest=args.auto_latest,
    )
    base_fhrs = default_icon_eu_fhrs(cyc)
    if args.max_fhr is not None:
        base_fhrs = [f for f in base_fhrs if f <= args.max_fhr]

    norm_view = "all" if args.view == "both" else args.view
    eu_base = list(base_fhrs) if norm_view in ("all", "europe_zoom") else []
    gr_base = list(base_fhrs) if norm_view in ("all", "greece_zoom", "north_greece_zoom") else []

    if args.only_fhrs:
        only_set = {int(x.strip()) for x in args.only_fhrs.split(",") if x.strip()}
        cyc_cap = cycle_max_fhr(cyc)
        only_valid = sorted(f for f in only_set if 0 <= f <= cyc_cap and (args.max_fhr is None or f <= args.max_fhr))
        eu_fhrs = only_valid if eu_base else []
        gr_fhrs = only_valid if gr_base else []
    else:
        eu_fhrs, gr_fhrs = eu_base, gr_base

    if not eu_fhrs and not gr_fhrs:
        raise ValueError("No forecast hours matched the requested --view / --only-fhrs / --cycle schedule.")

    check_fhr = max(eu_fhrs + gr_fhrs)
    include_prefectures = not args.no_prefectures

    logger.info("Initializing DWD ICON-EU (~6.5 km) projectors (%s) & 50m/10m Natural Earth assets...", args.view)
    projectors = build_projectors(args.view, include_prefectures=include_prefectures)
    logos = MapTemplateCache()

    run_cache_dir = args.out_root / "cache" / f"{ymd}_{cyc}z"
    explicit_run = bool(args.date and args.cycle)
    if args.cache_only:
        logger.info("Using --cache-only mode for %s_%sz (skipping live DWD readiness check).", ymd, cyc)
    elif explicit_run and _has_complete_local_caches(run_cache_dir, ymd, cyc, eu_fhrs, gr_fhrs):
        logger.info(
            "Using complete local v%d cache for %s_%sz (skipping live DWD readiness check).",
            CACHE_SCHEMA_VERSION, ymd, cyc,
        )
    elif args.wait:
        wait_for_icon_eu_cycle(ymd, cyc, check_fhr, args.poll_seconds, args.wait_timeout_minutes)
    elif not is_icon_eu_ready(ymd, cyc, check_fhr):
        raise FileNotFoundError(
            f"ICON-EU {ymd} {cyc}Z (f{check_fhr:03d}) is not ready on DWD Open Data yet; pass --wait to poll."
        )

    payload = process_icon_eu_run(
        projectors, logos, ymd, cyc, eu_fhrs, gr_fhrs, args.out_root,
        workers=max(1, int(args.workers)),
        img_format=args.format,
        only_slugs=only_slugs,
        skip_existing=args.skip_existing,
        view_arg=args.view,
        include_prefectures=include_prefectures,
        cache_only=args.cache_only,
    )
    write_icon_eu_manifest(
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
