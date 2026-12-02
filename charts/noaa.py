"""
charts/noaa.py - NOAA AIGFS / HGEFS fields from NOMADS (U.S. public domain), ported from the prototype's
generate_noaa_europe_gallery.py (2026-12-02).

HOW: each step's .idx lists the GRIB2 messages with their byte offsets; only the messages we draw are fetched with
HTTP Range requests (neighbouring ones in one request) - a few MB a step instead of whole files.
POLITENESS: NOMADS blocks clients that pass its per-minute hit limit (on the order of 120 a minute), and the build
downloads while the renderers work, so nothing else slows it down: REQUEST_GAP_S spaces EVERY request (idx and
ranges) to stay well under it. Never raise it past the limit, never work around a block (workspace rule).
"""

import threading
import time

import numpy as np
import requests

from .core import decode_grib_to_nh
from .sources import UA, noaa_url

REQUEST_GAP_S = 0.6            # s between two NOMADS requests = at most 100 a minute
TRIES = 5                      # attempts per request; waits 2.5, 5, 10, 20 s between them
TIMEOUT_S = 60

_session = requests.Session()
_session.headers.update({"User-Agent": UA})
_pace_lock = threading.Lock()
_last_request = [0.0]


def _pace() -> None:
    with _pace_lock:
        wait = _last_request[0] + REQUEST_GAP_S - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_request[0] = time.monotonic()


def _get(url: str, byte_range: tuple[int, int | None] | None = None) -> bytes:
    headers = {}
    if byte_range is not None:
        a, b = byte_range
        headers["Range"] = f"bytes={a}-{b}" if b is not None else f"bytes={a}-"
    err: Exception | None = None
    for attempt in range(TRIES):
        _pace()
        try:
            r = _session.get(url, headers=headers, timeout=TIMEOUT_S)
            if r.status_code in (200, 206):
                return r.content
            if r.status_code in (403, 404):
                raise FileNotFoundError(f"HTTP {r.status_code} at {url}")
            err = RuntimeError(f"HTTP {r.status_code} at {url}")
        except FileNotFoundError:
            raise
        except Exception as e:
            err = e
        if attempt < TRIES - 1:
            time.sleep(min(30.0, 2.5 * 2 ** attempt))
    raise err  # type: ignore[misc]


def _parse_idx(text: str) -> list[dict]:
    """NOMADS .idx lines 'n:offset:d=YYYYMMDDHH:VAR:LEVEL:FCST:' -> records with start / end (end None = to EOF)"""
    rows = []
    for line in text.splitlines():
        p = line.strip().split(":")
        if len(p) >= 6:
            rows.append({"start": int(p[1]), "var": p[3], "level": p[4], "fcst": p[5]})
    for i, rec in enumerate(rows):
        rec["end"] = rows[i + 1]["start"] - 1 if i + 1 < len(rows) else None
    return rows


def _select(records: list[dict], var: str, level: str, fcst: str | None) -> dict:
    """the FIRST match: AIGFS f006 lists APCP twice with the same text (the prototype's finding)"""
    for rec in records:
        if rec["var"] == var and rec["level"] == level and (fcst is None or rec["fcst"] == fcst):
            return rec
    raise KeyError(f"not in the .idx: {var} / {level} / {fcst}")


def _fetch(url: str, specs: list[tuple[str, str, str, str | None]]) -> dict[str, np.ndarray]:
    """{key: NH grid} for specs (key, var, level, fcst or None) from one GRIB2 file, contiguous records coalesced"""
    records = _parse_idx(_get(url + ".idx").decode("utf-8", "replace"))
    targets = sorted(((key, _select(records, v, lev, f)) for key, v, lev, f in specs), key=lambda kr: kr[1]["start"])
    groups: list[list[tuple[str, dict]]] = []
    for item in targets:
        prev = groups[-1][-1][1] if groups else None
        if prev is not None and prev["end"] is not None and item[1]["start"] == prev["end"] + 1:
            groups[-1].append(item)
        else:
            groups.append([item])
    out: dict[str, np.ndarray] = {}
    for group in groups:
        g0, g1 = group[0][1]["start"], group[-1][1]["end"]
        buf = _get(url, (g0, g1))
        for key, rec in group:
            a = rec["start"] - g0
            out[key] = decode_grib_to_nh(buf[a:(rec["end"] - g0) + 1] if rec["end"] is not None else buf[a:])
    return out


def fetch_step(model: str, ymd: str, cc: str, fhr: int) -> dict[str, np.ndarray]:
    """every field the model's charts need at `fhr`, in chart units (dam, hPa, deg C, m/s, mm per 6 h)"""
    apcp = f"{fhr - 6}-{fhr} hour acc fcst" if fhr >= 6 else None
    f: dict[str, np.ndarray] = {}
    if model == "aigfs":
        sfc = [("u10", "UGRD", "10 m above ground", None), ("v10", "VGRD", "10 m above ground", None),
               ("t2m", "TMP", "2 m above ground", None), ("prmsl", "PRMSL", "mean sea level", None)]
        if fhr >= 6:
            sfc.append(("apcp", "APCP", "surface", apcp))
        pres = [("z500", "HGT", "500 mb", None), ("t850", "TMP", "850 mb", None),
                ("u300", "UGRD", "300 mb", None), ("v300", "VGRD", "300 mb", None)]
        s = _fetch(noaa_url(model, ymd, cc, "sfc", fhr), sfc)
        p = _fetch(noaa_url(model, ymd, cc, "pres", fhr), pres)
        f["z500_dam"] = p["z500"] / 10.0
        f["mslp_hpa"] = s["prmsl"] / 100.0
        f["t850_c"] = p["t850"] - 273.15
        f["t2m_c"] = s["t2m"] - 273.15
        f["u10"], f["v10"], f["u300"], f["v300"] = s["u10"], s["v10"], p["u300"], p["v300"]
        if fhr >= 6:
            f["apcp_mm"] = np.clip(s["apcp"], 0.0, None)
    elif model == "hgefs":
        sfc = [("prmsl", "PRMSL", "mean sea level", None)]
        if fhr >= 6:
            sfc.append(("apcp", "APCP", "surface", apcp))
        s = _fetch(noaa_url(model, ymd, cc, "sfc.avg", fhr), sfc)
        pa = _fetch(noaa_url(model, ymd, cc, "pres.avg", fhr),
                    [("z500", "HGT", "500 mb", None), ("t850", "TMP", "850 mb", None)])
        ps = _fetch(noaa_url(model, ymd, cc, "pres.spr", fhr),
                    [("z500", "HGT", "500 mb", None), ("t850", "TMP", "850 mb", None)])
        f["z500_dam"] = pa["z500"] / 10.0
        f["mslp_hpa"] = s["prmsl"] / 100.0
        f["t850_c"] = pa["t850"] - 273.15
        f["z500_spr_dam"] = ps["z500"] / 10.0
        f["t850_spr_c"] = ps["t850"]           # a spread (std dev) in K IS deg C - never subtract 273.15
        if fhr >= 6:
            f["apcp_mm"] = np.clip(s["apcp"], 0.0, None)
    else:
        raise ValueError(f"not a NOAA model: {model}")
    return {k: np.asarray(v, dtype=np.float32) for k, v in f.items()}
