"""
charts/core.py - the drawing half of meteokav.gr's static model charts (wxcharts): projections, palettes, the
Meteokav chart frame and one renderer per chart type. The download half lives in noaa.py / ecmwf.py, the run
orchestration in build.py.

ORIGIN (2026-12-02): ported from the stand-alone prototype `Rework v2/wxcharts/meteokav_europe_maps/
meteokav_map_core.py` (a Linux cron gallery). The look - palettes, levels, frame, two views - is kept as it was;
what changed for meteokav:
  - PNG-256 output (owner 2026-12-02: "efficient about size, quality as close as possible"): every chart is drawn,
    then quantised to a 256-colour palette (median cut, no dither). Measured on the prototype's own maps: ~1.03 MB ->
    ~0.29 MB a chart (-72 %) with no visible change; a full run is ~1,900 charts, so this decides what the host stores.
    WebP was tried and lost (q75 ~0.26 MB but soft text, lossless ~0.55 MB).
  - Label clean-up: the prototype's contour numbers sat on top of each other, on the H / L marks, under the +NNNh
    pill and half outside the frame. Every number is now registered (style_contour_labels / fixed obstacles) and
    declutter_labels() keeps the most important ones that fit (save_chart runs it before the picture is made).
  - GRIB decoding through eccodes (same library as the meteokav-ecm9 pipeline of wxmodel) instead of pygrib.
  - The chart text stays ENGLISH on purpose (owner 2026-12-02: "static maps follow a universal look; Greek goes in the
    subpage's controls" - open for a later rethink).

Views (both drawn from ONE Northern-Hemisphere grid per step):
  1. `europe_zoom` (1600x1450 px): Lambert Conformal Conic on Europe / Mediterranean / Greece
     (lon_0=15E, lat_0=48N, lat_1=35N, lat_2=60N, 4 hPa isobars).
  2. `euro_atlantic` (1600x1180 px): wide North-Atlantic-Arctic-Europe polar stereographic (lon_0=6E, 5 hPa isobars).

Models: NOAA AIGFS + HGEFS (U.S. public domain), ECMWF AIFS Single + AIFS-ENS (open data, CC BY 4.0 - the footer of
every chart credits ECMWF and says the picture is ours).
"""

import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

import eccodes
import matplotlib
matplotlib.use("Agg")
from matplotlib.collections import LineCollection, PolyCollection
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
import numpy as np
from PIL import Image
from scipy.ndimage import (
    gaussian_filter,
    map_coordinates,
    maximum_filter,
    minimum_filter,
)

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
COASTLINE_PATH = ASSETS_DIR / "ne_50m_coastline.geojson"
BORDERS_PATH = ASSETS_DIR / "ne_50m_borders.geojson"
LAND_PATH = ASSETS_DIR / "ne_50m_land.geojson"
LOGO_PATH = ASSETS_DIR / "meteokav_logo.png"
SQLOGO_PATH = ASSETS_DIR / "meteokav_sqlogo.png"

# Output picture: a 256-colour palette PNG (see the header). Median cut keeps the palettes' flat colour steps exact;
# dither would only add noise to the flat fields (and bytes).
PNG_COLORS = 256

# Thumbnail beside every chart (2026-12-02, owner: thumbnails + a grid of all hours on the page): tNNN.webp next to
# fNNN.png, THUMB_W px wide (a grid tile is ~190 CSS px on desktop = ~380 device px on a sharp screen), made from the
# full-colour picture before the palette step. Measured on four chart types: 400 px / quality 70 = ~32 KB.
THUMB_W = 400
THUMB_QUALITY = 70

# Label clean-up (declutter_labels): px of air kept around every contour number, around fixed marks (H / L, pills,
# badges - their rounded boxes reach past the text itself) and inside the map frame.
LABEL_PAD_PX = 3
FIXED_PAD_PX = 7
EDGE_PAD_PX = 4

# The global 0.25 deg grid every model here delivers (1440 x 721 points); anything else is a format change upstream.
GRID_NI, GRID_NJ = 1440, 721

# Northern Hemisphere cache slice: 341 rows (+5.0N..+90.0N, south-to-north) x 1440 cols (-180.0..+179.75)
NH_ROW_START = 380
NH_LAT_MIN = 5.0
NH_N_ROWS = 341

# Version 1 (`europe_zoom`): Spherical Lambert Conformal Conic (LCC) centered on Europe (15E, 48N)
LCC_LON0_DEG = 15.0
LCC_LAT0_DEG = 48.0
LCC_LAT1_DEG = 35.0
LCC_LAT2_DEG = 60.0
EARTH_R_KM = 6371.0
LCC_X_MIN, LCC_X_MAX = -2650.0, 2550.0
LCC_Y_MIN, LCC_Y_MAX = -1950.0, 1950.0
LCC_GRID_NX = 800
LCC_GRID_NY = 600
LCC_FIG_W_IN = 8.00
LCC_FIG_H_IN = 7.25
FIG_DPI = 200  # europe_zoom -> 1600x1450 px; euro_atlantic -> 1600x1180 px

# Version 2 (`euro_atlantic`): Wide North Polar Stereographic centered at 6E (1600x1180 px)
PS_MAP_W = 768.0
PS_Y_BOTTOM = 6.0
PS_Y_TOP = 470.0
PS_LON0_DEG = 6.0
PS_X0 = 368.0
PS_Y0 = -15.0
PS_SCX = 872.0
PS_SCY = 872.0
PS_GRID_NX = 900
PS_GRID_NY = 560
PS_FIG_W_IN = 8.00
PS_FIG_H_IN = 5.90

VIEW_NAMES = ("europe_zoom", "euro_atlantic")

# ---------------------------------------------------------------------------
# Discrete Color Palettes & Levels (Custom Meteokav Synoptic Ramps)
# ---------------------------------------------------------------------------
Z500_LEVELS = np.arange(492, 620, 4, dtype=float)
Z500_TICKS = list(range(492, 616, 4))
Z500_COLORS = [
    "#2d004b", "#4a0072", "#6a0099", "#8510b5", "#5e17eb", "#3b28cc",
    "#1d4ed8", "#0264d6", "#0284c7", "#06a0dc", "#22bce8", "#5ce1e6",
    "#80f5d2", "#6ee7b7", "#4ade80", "#84cc16", "#bef264", "#facc15",
    "#fde047", "#fcd34d", "#fbbf24", "#f59e0b", "#f97316", "#ea580c",
    "#ef4444", "#dc2626", "#b91c1c", "#991b1b", "#7f1d1d", "#5c1111",
    "#360808",
]

T850_LEVELS = np.arange(-34, 38, 2, dtype=float)
T850_TICKS = list(range(-34, 36, 2))
T850_COLORS = [
    "#e2e8f0", "#cbd5e1", "#94a3b8", "#64748b", "#3b0764", "#581c87",
    "#7e22ce", "#9333ea", "#6d28d9", "#4338ca", "#1d4ed8", "#2563eb",
    "#0284c7", "#0ea5e9", "#38bdf8", "#67e8f9", "#a5f3fc",
    "#6ee7b7", "#34d399", "#4ade80", "#84cc16", "#bef264", "#fde047",
    "#facc15", "#fbbf24", "#f59e0b", "#fb923c", "#f97316", "#ea580c",
    "#ef4444", "#dc2626", "#b91c1c", "#991b1b", "#7f1d1d", "#450a0a",
]

T2M_LEVELS = np.arange(-30, 44, 2, dtype=float)
T2M_TICKS = list(range(-30, 44, 2))
T2M_COLORS = [
    "#b0b0b0", "#8d5b97", "#603070", "#400040", "#6e0082", "#9b00a8",
    "#4b2676", "#1d297a", "#0033a0", "#0050d8", "#0073ff", "#0099ff",
    "#33ccff", "#70e8ff", "#aef7ff",
    "#9ef79e", "#6ee86e", "#3fd43f", "#8be81e", "#d4f50a", "#ffff40",
    "#ffe033", "#ffbe1a", "#ff9900", "#ff7400", "#ff4d00", "#ff2600",
    "#e60000", "#b80000", "#8f0000", "#660000", "#470000", "#300018",
    "#4d0038", "#700058", "#94007a",
]

PRECIP_MAIN_LEVELS = [0.2, 0.5, 1, 2, 4, 7, 10, 15, 20, 30, 40, 55, 75, 100, 140]
PRECIP_MAIN_COLORS = [
    "#a8e6ff", "#5cc2ff", "#1e90ff", "#0055cc", "#00c853", "#64dd17",
    "#ffd600", "#ff9100", "#ff3d00", "#d50000", "#aa00ff", "#7b1fa2",
    "#4a0072", "#28003d",
]

PRECIP_ENS_LEVELS = [0.2, 0.5, 1, 2, 3.5, 5, 7, 10, 15, 20, 30, 45, 65]
PRECIP_ENS_COLORS = [
    "#a8e6ff", "#5cc2ff", "#1e90ff", "#0055cc", "#00c853", "#64dd17",
    "#ffd600", "#ff9100", "#ff3d00", "#d50000", "#aa00ff", "#6a0080",
]

PROB24H_LEVELS = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
PROB24H_COLORS = [
    "#bae6fd", "#38bdf8", "#0284c7", "#34d399", "#bef264",
    "#facc15", "#fb923c", "#ef4444", "#b91c1c", "#7e22ce",
]

WIND10M_LEVELS = [0, 12, 20, 29, 39, 50, 62, 75, 89, 103, 118, 135, 160]
WIND10M_COLORS = [
    "#e6f4ea", "#b7e4c7", "#74c69d", "#40916c", "#52b788", "#ffd166",
    "#fca311", "#f77f00", "#e63946", "#b5179e", "#7209b7", "#3a0ca3",
]

JET300_LEVELS = [90, 110, 130, 150, 175, 200, 225, 250, 280, 310, 350, 400]
JET300_COLORS = [
    "#7dd3fc", "#38bdf8", "#0284c7", "#0369a1", "#4ade80", "#facc15",
    "#fb923c", "#ef4444", "#dc2626", "#a855f7", "#6b21a8",
]

Z500_SPREAD_LEVELS = [0.8, 1.5, 2.5, 4, 6, 8, 10, 12.5, 15, 18, 21, 25, 32]
T850_SPREAD_LEVELS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.5, 8.0, 10.0, 12.0, 16.0]
SPREAD_COLORS = [
    "#fef9c3", "#fef08a", "#fde047", "#facc15", "#fb923c", "#f97316",
    "#ef4444", "#dc2626", "#b91c1c", "#9333ea", "#6b21a8", "#3b0764",
]

MODEL_META: dict[str, dict[str, Any]] = {
    "aigfs": {
        "is_ens": False,
        "subtitle_main": "NOAA AIGFS 0.25° · Main Run",
        "footer_tpl": "METEOKAV.GR  ·  Data: NOAA/NCEP AIGFS (0.25°, Public Domain) · Run: {run_txt} · Unofficial visualization",
    },
    "hgefs": {
        "is_ens": True,
        "subtitle_mean": "NOAA HGEFS 0.25° · Ens. Mean (62m)",
        "subtitle_spread": "NOAA HGEFS 0.25° · Ens. Spread (62m)",
        "footer_tpl": "METEOKAV.GR  ·  Data: NOAA/NCEP HGEFS (62 members, 0.25°, Public Domain) · Run: {run_txt} · Unofficial visualization",
    },
    "aifs-single": {
        "is_ens": False,
        "subtitle_main": "ECMWF AIFS Single v2 0.25° · Main Run",
        "footer_tpl": "METEOKAV.GR  ·  Based on ECMWF open data: AIFS Single v2 (0.25°, © ECMWF, CC BY 4.0) · Run: {run_txt} · Modified by Meteokav.gr",
    },
    "aifs-ens": {
        "is_ens": True,
        "subtitle_mean": "ECMWF AIFS-ENS v2 0.25° · Mean (51m)",
        "subtitle_spread": "ECMWF AIFS-ENS v2 0.25° · Spread (51m)",
        "subtitle_prob": "ECMWF AIFS-ENS v2 0.25° · Prob. (51m)",
        "footer_tpl": "METEOKAV.GR  ·  Based on ECMWF open data: AIFS-ENS v2 (51 members, 0.25°, © ECMWF, CC BY 4.0) · Run: {run_txt} · Modified by Meteokav.gr",
    },
}


# ---------------------------------------------------------------------------
# Global 0.25 deg GRIB2 Normalization Helper
# ---------------------------------------------------------------------------
def decode_grib_to_nh(msg_bytes: bytes) -> np.ndarray:
    """
    Decode a single global 0.25 deg GRIB2 message into a contiguous Northern-Hemisphere
    float32 array of shape (341, 1440):
      - Latitude index 0..340  -> +5.0 N .. +90.0 N (south-to-north)
      - Longitude index 0..1439 -> -180.0 .. +179.75 E

    Handles BOTH NOAA NOMADS (0..359.75E) and ECMWF Open Data (+90..-90N, -180..+179.75E).
    Missing points (a bitmap) become 0 - none of our fields has any over the hemisphere; the prototype did the same.
    """
    gid = eccodes.codes_new_from_message(msg_bytes)
    try:
        ni = int(eccodes.codes_get(gid, "Ni"))
        nj = int(eccodes.codes_get(gid, "Nj"))
        if (ni, nj) != (GRID_NI, GRID_NJ):
            raise ValueError(f"unexpected GRIB grid {ni}x{nj} (want {GRID_NI}x{GRID_NJ})")
        lat_first = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
        lon_first = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
        vals = eccodes.codes_get_values(gid)
        if int(eccodes.codes_get(gid, "bitmapPresent")):
            vals = np.where(vals == eccodes.codes_get(gid, "missingValue"), 0.0, vals)
    finally:
        eccodes.codes_release(gid)
    arr = np.asarray(vals, dtype=np.float32).reshape(nj, ni)

    if lat_first > 0.0:
        # Rows run +90N down to -90N: slice top NH rows (+90..+5N) and flip south-to-north
        nh = arr[:NH_N_ROWS, :][::-1, :]
    else:
        # Rows run -90N up to +90N: slice row 380..720 (+5N..+90N)
        nh = arr[NH_ROW_START:, :]

    # NOAA uses lon_first=0.0 (0..359.75) -> roll by cols//2 so col 0 is -180.0
    # ECMWF uses lon_first=-180.0 (or unsigned 180.0) -> already centered on 0E
    if abs(lon_first) < 1.0:
        nh = np.roll(nh, nh.shape[1] // 2, axis=1)

    return np.ascontiguousarray(nh, dtype=np.float32)


# ---------------------------------------------------------------------------
# Map Projectors (`europe_zoom` LCC & `euro_atlantic` Polar Stereographic)
# ---------------------------------------------------------------------------
class BaseEuropeProjector:
    """Shared Northern-Hemisphere reprojection and Natural Earth geometry loader."""

    view_name: str
    domain_badge: str
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    grid_nx: int
    grid_ny: int
    isobar_step: int
    quiver_stride_w10: int
    quiver_stride_jet: int
    hl_nbr: int
    hl_min_sep: float
    hl_prominence: float
    hl_margin_x: int
    hl_margin_y: int
    hl_dy_letter: float
    hl_dy_val: float
    x_1d: np.ndarray
    y_1d: np.ndarray
    xx: np.ndarray
    yy: np.ndarray
    lon_2d: np.ndarray
    lat_2d: np.ndarray
    row_nh: np.ndarray
    col_nh: np.ndarray
    rot_angle_rad: np.ndarray
    land_polys: list[np.ndarray]
    coast_segs: list[np.ndarray]
    border_segs: list[np.ndarray]
    graticule_segs: list[np.ndarray]

    def forward(self, lon_deg: np.ndarray, lat_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def _build_graticules(self, pad: float, jump_thresh: float) -> list[np.ndarray]:
        segs: list[np.ndarray] = []

        def _clip_split(x: np.ndarray, y: np.ndarray) -> None:
            in_box = (
                (x >= self.x_min - pad)
                & (x <= self.x_max + pad)
                & (y >= self.y_min - pad)
                & (y <= self.y_max + pad)
            )
            if not np.any(in_box):
                return
            jumps = np.hypot(np.diff(x), np.diff(y)) > jump_thresh
            if np.any(jumps):
                idxs = np.where(jumps)[0] + 1
                for sx, sy in zip(np.split(x, idxs), np.split(y, idxs)):
                    if len(sx) >= 2:
                        segs.append(np.column_stack([sx, sy]))
            else:
                segs.append(np.column_stack([x, y]))

        lon_samples = np.arange(-180.0, 180.5, 0.5)
        for lat_val in range(20, 85, 10):
            x, y = self.forward(lon_samples, np.full_like(lon_samples, float(lat_val)))
            _clip_split(x, y)

        lat_samples = np.arange(15.0, 88.5, 0.5)
        for lon_val in range(-160, 185, 20):
            x, y = self.forward(np.full_like(lat_samples, float(lon_val)), lat_samples)
            _clip_split(x, y)

        return segs

    def reproject(self, nh_arr: np.ndarray, order: int = 3, non_negative: bool = False) -> np.ndarray:
        padded = np.concatenate([nh_arr, nh_arr[:, :1]], axis=1)
        out = map_coordinates(padded, [self.row_nh, self.col_nh], order=order, mode="nearest")
        if non_negative:
            out = np.maximum(out, 0.0)
        return out.astype(np.float32)

    def rotate_vectors(self, u_field: np.ndarray, v_field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cos_t = np.cos(self.rot_angle_rad)
        sin_t = np.sin(self.rot_angle_rad)
        u_map = u_field * cos_t - v_field * sin_t
        v_map = u_field * sin_t + v_field * cos_t
        return u_map.astype(np.float32), v_map.astype(np.float32)

    def _load_lines(
        self, path: Path, pad: float, jump_thresh: float, lat_min_reject: float, lon_abs_reject: float | None,
    ) -> list[np.ndarray]:
        with open(path, "r", encoding="utf-8") as f:
            gj = json.load(f)
        segs: list[np.ndarray] = []
        for feat in gj["features"]:
            geom = feat.get("geometry")
            if not geom:
                continue
            gtype = geom["type"]
            lines = (
                [geom["coordinates"]]
                if gtype == "LineString"
                else (geom["coordinates"] if gtype == "MultiLineString" else [])
            )
            for coords in lines:
                arr = np.asarray(coords, dtype=np.float64)
                if arr.ndim != 2 or len(arr) < 2:
                    continue
                if arr[:, 1].max() < lat_min_reject:
                    continue
                if lon_abs_reject is not None and (arr[:, 0].min() > lon_abs_reject or arr[:, 0].max() < -lon_abs_reject):
                    continue
                x, y = self.forward(arr[:, 0], arr[:, 1])
                in_box = (
                    (x >= self.x_min - pad)
                    & (x <= self.x_max + pad)
                    & (y >= self.y_min - pad)
                    & (y <= self.y_max + pad)
                )
                if not np.any(in_box):
                    continue
                jumps = np.hypot(np.diff(x), np.diff(y)) > jump_thresh
                if np.any(jumps):
                    idxs = np.where(jumps)[0] + 1
                    for sx, sy in zip(np.split(x, idxs), np.split(y, idxs)):
                        if len(sx) >= 2:
                            segs.append(np.column_stack([sx, sy]))
                else:
                    segs.append(np.column_stack([x, y]))
        return segs

    def _load_polygons(
        self, path: Path, pad: float, jump_thresh: float, lat_min_reject: float, lon_abs_reject: float | None,
    ) -> list[np.ndarray]:
        with open(path, "r", encoding="utf-8") as f:
            gj = json.load(f)
        polys: list[np.ndarray] = []
        for feat in gj["features"]:
            geom = feat.get("geometry")
            if not geom:
                continue
            gtype = geom["type"]
            rings = (
                [geom["coordinates"][0]]
                if gtype == "Polygon"
                else ([p[0] for p in geom["coordinates"]] if gtype == "MultiPolygon" else [])
            )
            for ring in rings:
                arr = np.asarray(ring, dtype=np.float64)
                if arr.ndim != 2 or len(arr) < 3:
                    continue
                if arr[:, 1].max() < lat_min_reject:
                    continue
                if lon_abs_reject is not None and (arr[:, 0].min() > lon_abs_reject or arr[:, 0].max() < -lon_abs_reject):
                    continue
                x, y = self.forward(arr[:, 0], arr[:, 1])
                in_box = (
                    (x >= self.x_min - pad)
                    & (x <= self.x_max + pad)
                    & (y >= self.y_min - pad)
                    & (y <= self.y_max + pad)
                )
                if np.any(in_box) and np.hypot(np.diff(x), np.diff(y)).max() < jump_thresh:
                    polys.append(np.column_stack([x, y]))
        return polys


class EuropeLCCProjector(BaseEuropeProjector):
    """Version 1 (`europe_zoom`): Spherical Lambert Conformal Conic (15E, 48N)."""

    view_name = "europe_zoom"
    domain_badge = "EUROPE ZOOM"
    x_min, x_max = LCC_X_MIN, LCC_X_MAX
    y_min, y_max = LCC_Y_MIN, LCC_Y_MAX
    grid_nx, grid_ny = LCC_GRID_NX, LCC_GRID_NY
    isobar_step = 4
    quiver_stride_w10 = 26
    quiver_stride_jet = 28
    hl_nbr = 91
    hl_min_sep = 110.0
    hl_prominence = 1.5
    hl_margin_x = 30
    hl_margin_y = 24
    hl_dy_letter = 40.0
    hl_dy_val = -80.0

    def __init__(self) -> None:
        phi0 = math.radians(LCC_LAT0_DEG)
        phi1 = math.radians(LCC_LAT1_DEG)
        phi2 = math.radians(LCC_LAT2_DEG)
        self.lon0 = math.radians(LCC_LON0_DEG)

        self.n = math.log(math.cos(phi1) / math.cos(phi2)) / math.log(
            math.tan(math.pi / 4.0 + phi2 / 2.0) / math.tan(math.pi / 4.0 + phi1 / 2.0)
        )
        self.F = math.cos(phi1) * (math.tan(math.pi / 4.0 + phi1 / 2.0) ** self.n) / self.n
        self.rho0 = EARTH_R_KM * self.F / (math.tan(math.pi / 4.0 + phi0 / 2.0) ** self.n)

        self.x_1d = np.linspace(self.x_min, self.x_max, self.grid_nx)
        self.y_1d = np.linspace(self.y_min, self.y_max, self.grid_ny)
        self.xx, self.yy = np.meshgrid(self.x_1d, self.y_1d)

        lon_deg, lat_deg = self.inverse(self.xx, self.yy)
        self.lon_2d = lon_deg
        self.lat_2d = lat_deg

        self.row_nh = np.clip((lat_deg - NH_LAT_MIN) / 0.25, 0.0, float(NH_N_ROWS - 1))
        self.col_nh = np.clip((lon_deg + 180.0) / 0.25, 0.0, 1440.0)

        dlon_rad = (np.radians(lon_deg) - self.lon0 + math.pi) % (2.0 * math.pi) - math.pi
        self.rot_angle_rad = self.n * dlon_rad

        self.land_polys = self._load_polygons(LAND_PATH, pad=300.0, jump_thresh=1500.0, lat_min_reject=12.0, lon_abs_reject=105.0)
        self.coast_segs = self._load_lines(COASTLINE_PATH, pad=220.0, jump_thresh=650.0, lat_min_reject=15.0, lon_abs_reject=95.0)
        self.border_segs = self._load_lines(BORDERS_PATH, pad=220.0, jump_thresh=650.0, lat_min_reject=15.0, lon_abs_reject=95.0)
        self.graticule_segs = self._build_graticules(pad=120.0, jump_thresh=650.0)

    def forward(self, lon_deg: np.ndarray, lat_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lat_clip = np.clip(lat_deg, -85.0, 89.5)
        phi = np.radians(lat_clip)
        lam = np.radians(lon_deg)
        dlon = (lam - self.lon0 + math.pi) % (2.0 * math.pi) - math.pi
        rho = EARTH_R_KM * self.F / np.power(np.tan(math.pi / 4.0 + phi / 2.0), self.n)
        theta = self.n * dlon
        return rho * np.sin(theta), self.rho0 - rho * np.cos(theta)

    def inverse(self, x_km: np.ndarray, y_km: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rho = np.sign(self.n) * np.hypot(x_km, self.rho0 - y_km)
        theta = np.arctan2(x_km, self.rho0 - y_km)
        phi = 2.0 * np.arctan(np.power((EARTH_R_KM * self.F) / np.maximum(rho, 1e-6), 1.0 / self.n)) - (
            math.pi / 2.0
        )
        lam = self.lon0 + theta / self.n
        return (np.degrees(lam) + 180.0) % 360.0 - 180.0, np.degrees(phi)


class EuroAtlanticPSProjector(BaseEuropeProjector):
    """Version 2 (`euro_atlantic`): Wide North Polar Stereographic centered at 6E."""

    view_name = "euro_atlantic"
    domain_badge = "EURO-ATLANTIC"
    x_min, x_max = 0.0, PS_MAP_W
    y_min, y_max = PS_Y_BOTTOM, PS_Y_TOP
    grid_nx, grid_ny = PS_GRID_NX, PS_GRID_NY
    isobar_step = 5
    quiver_stride_w10 = 28
    quiver_stride_jet = 30
    hl_nbr = 85
    hl_min_sep = 105.0
    hl_prominence = 2.0
    hl_margin_x = 28
    hl_margin_y = 36
    hl_dy_letter = 8.5
    hl_dy_val = -13.5

    def __init__(self) -> None:
        self.lon0 = math.radians(PS_LON0_DEG)
        self.x_1d = np.linspace(self.x_min, self.x_max, self.grid_nx)
        self.y_1d = np.linspace(self.y_min, self.y_max, self.grid_ny)
        self.xx, self.yy = np.meshgrid(self.x_1d, self.y_1d)

        lon_deg, lat_deg = self.inverse(self.xx, self.yy)
        self.lon_2d = lon_deg
        self.lat_2d = lat_deg

        self.row_nh = np.clip((lat_deg - NH_LAT_MIN) / 0.25, 0.0, float(NH_N_ROWS - 1))
        self.col_nh = np.clip((lon_deg + 180.0) / 0.25, 0.0, 1440.0)

        self.rot_angle_rad = (np.radians(lon_deg) - self.lon0 + math.pi) % (2.0 * math.pi) - math.pi

        self.land_polys = self._load_polygons(LAND_PATH, pad=45.0, jump_thresh=180.0, lat_min_reject=8.0, lon_abs_reject=None)
        self.coast_segs = self._load_lines(COASTLINE_PATH, pad=35.0, jump_thresh=120.0, lat_min_reject=8.0, lon_abs_reject=None)
        self.border_segs = self._load_lines(BORDERS_PATH, pad=35.0, jump_thresh=120.0, lat_min_reject=8.0, lon_abs_reject=None)
        self.graticule_segs = self._build_graticules(pad=25.0, jump_thresh=120.0)

    def forward(self, lon_deg: np.ndarray, lat_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dlon = (np.radians(lon_deg) - self.lon0 + math.pi) % (2.0 * math.pi) - math.pi
        phi = np.radians(np.clip(lat_deg, 5.0, 89.95))
        r = np.cos(phi) / np.maximum(1.0 + np.sin(phi), 1e-6)
        x_ps = r * np.sin(dlon)
        y_ps = -r * np.cos(dlon)
        x_map = PS_X0 + PS_SCX * x_ps
        v_top = PS_Y0 - PS_SCY * y_ps
        return x_map, PS_Y_TOP - v_top

    def inverse(self, x_map: np.ndarray, y_map: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v_top = PS_Y_TOP - y_map
        x_ps = (x_map - PS_X0) / PS_SCX
        y_ps = (PS_Y0 - v_top) / PS_SCY
        r = np.hypot(x_ps, y_ps)
        phi = (math.pi / 2.0) - 2.0 * np.arctan(r)
        lam = self.lon0 + np.arctan2(x_ps, -y_ps)
        return (np.degrees(lam) + 180.0) % 360.0 - 180.0, np.degrees(phi)


def build_projectors(view_arg: str) -> dict[str, BaseEuropeProjector]:
    normalized = "europe_zoom" if view_arg == "europe" else view_arg
    projectors: dict[str, BaseEuropeProjector] = {}
    if normalized in ("both", "europe_zoom"):
        projectors["europe_zoom"] = EuropeLCCProjector()
    if normalized in ("both", "euro_atlantic"):
        projectors["euro_atlantic"] = EuroAtlanticPSProjector()
    if not projectors:
        raise ValueError(f"Unsupported view argument: {view_arg}")
    return projectors


# ---------------------------------------------------------------------------
# Field Reprojection
# ---------------------------------------------------------------------------
def project_step_fields(proj: BaseEuropeProjector, nh_fields: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Reproject any available NH fields onto `proj` and rotate winds to map grid."""
    fields: dict[str, np.ndarray] = {}
    for key in ("z500_dam", "mslp_hpa", "t850_c", "t2m_c"):
        if key in nh_fields:
            fields[key] = proj.reproject(nh_fields[key], order=3)

    for key in ("apcp_mm", "z500_spr_dam", "t850_spr_c", "prob_ge1_pct", "prob_ge10_pct", "prob_ge25_pct"):
        if key in nh_fields:
            arr = proj.reproject(nh_fields[key], order=1, non_negative=True)
            if key.startswith("prob_"):
                arr = np.clip(arr, 0.0, 100.0)
            fields[key] = arr

    if "u10" in nh_fields and "v10" in nh_fields:
        u10 = proj.reproject(nh_fields["u10"], order=3)
        v10 = proj.reproject(nh_fields["v10"], order=3)
        u10_r, v10_r = proj.rotate_vectors(u10, v10)
        fields["u10_map"] = u10_r
        fields["v10_map"] = v10_r
        fields["wspd10_kmh"] = np.hypot(u10_r, v10_r).astype(np.float32) * 3.6

    if "u300" in nh_fields and "v300" in nh_fields:
        u300 = proj.reproject(nh_fields["u300"], order=3)
        v300 = proj.reproject(nh_fields["v300"], order=3)
        u300_r, v300_r = proj.rotate_vectors(u300, v300)
        fields["u300_map"] = u300_r
        fields["v300_map"] = v300_r
        fields["wspd300_kmh"] = np.hypot(u300_r, v300_r).astype(np.float32) * 3.6

    return fields


# ---------------------------------------------------------------------------
# Logos, Overlays & Unified Meteokav.gr Map Chrome
# ---------------------------------------------------------------------------
def load_contrasted_logo(path: Path, neutral_gamma: float = 4.5) -> np.ndarray:
    im = Image.open(path).convert("RGBA")
    bbox = im.getbbox()
    if bbox:
        im = im.crop(bbox)
    arr = np.array(im, dtype=np.float32)
    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3:4]
    mx = rgb.max(axis=2)
    mn = rgb.min(axis=2)
    sat = np.where(mx > 0.0, (mx - mn) / np.maximum(mx, 1.0), 0.0)
    w_vivid = np.clip((sat - 0.35) / 0.15, 0.0, 1.0)[:, :, None]
    norm = np.clip(rgb / 255.0, 0.0, 1.0)
    dark_neutral = np.power(norm, neutral_gamma) * 255.0
    rich_vivid = np.power(norm, 1.15) * 255.0
    out_rgb = np.clip((1.0 - w_vivid) * dark_neutral + w_vivid * rich_vivid, 0.0, 255.0)
    return np.concatenate([out_rgb, alpha], axis=2).astype(np.uint8)


class MapTemplateCache:
    def __init__(self) -> None:
        self.sqlogo = np.array(Image.open(SQLOGO_PATH).convert("RGBA"))
        self.logo = load_contrasted_logo(LOGO_PATH)


def mark_fixed(ax, *texts) -> None:
    """Register texts that must stay (H / L marks, pills, badges): contour numbers make way for them."""
    if not hasattr(ax, "_mk_fixed"):
        ax._mk_fixed = []
    ax._mk_fixed.extend(texts)


def style_contour_labels(
    texts, color: str = "white", stroke_color: str = "black", fontsize: float = 7.8, priority: int = 1,
) -> None:
    """Style contour numbers and register them for declutter_labels(); a higher priority wins a clash
    (isobars 2, the 0 deg C line 3, everything else 1)."""
    stroke = [pe.withStroke(linewidth=2.3, foreground=stroke_color)]
    for t in texts:
        t.set_rotation(0)
        t.set_color(color)
        t.set_fontsize(fontsize)
        t.set_fontweight("bold")
        t.set_path_effects(stroke)
        t.set_zorder(11)
        ax = t.axes
        if ax is not None:
            if not hasattr(ax, "_mk_labels"):
                ax._mk_labels = []
            ax._mk_labels.append((priority, t))


def declutter_labels(fig: plt.Figure, ax: plt.Axes) -> None:
    """Remove the contour numbers that would collide. matplotlib places one number per line piece with no regard for
    its neighbours: round a deep low the 5 hPa numbers piled on each other, others sat on an H / L mark, under the
    +NNNh pill or half outside the frame (prototype, 2026-12-01 12Z). Greedy, by priority then by placement order: a
    number stays only when its padded box is fully inside the frame and touches no kept number and no fixed mark.
    The lines themselves are untouched (labels are drawn on top, not cut into the lines), so a dropped number leaves
    no gap."""
    labels = getattr(ax, "_mk_labels", [])
    if not labels:
        return
    ax.apply_aspect()                                   # the final axes box before any measuring
    r = fig.canvas.get_renderer()
    frame = ax.get_window_extent(r)
    inner = Bbox.from_extents(frame.x0 + EDGE_PAD_PX, frame.y0 + EDGE_PAD_PX,
                              frame.x1 - EDGE_PAD_PX, frame.y1 - EDGE_PAD_PX)

    def padded(t, pad):
        b = t.get_window_extent(r)
        return Bbox.from_extents(b.x0 - pad, b.y0 - pad, b.x1 + pad, b.y1 + pad)

    taken = [padded(t, FIXED_PAD_PX) for t in getattr(ax, "_mk_fixed", []) if t.get_visible()]
    for _, t in sorted(labels, key=lambda pt: -pt[0]):  # sorted() is stable: equal priorities keep their order
        b = padded(t, LABEL_PAD_PX)
        fits = inner.x0 <= b.x0 and b.x1 <= inner.x1 and inner.y0 <= b.y0 and b.y1 <= inner.y1
        if not fits or any(b.overlaps(o) for o in taken):
            t.remove()
            continue
        taken.append(b)


def thumb_path(out_path: Path) -> Path:
    """fNNN.png -> its thumbnail tNNN.webp in the same folder"""
    return out_path.with_name("t" + out_path.stem[1:] + ".webp")


def save_chart(fig: plt.Figure, ax: plt.Axes, out_path: Path) -> None:
    """Finish one chart: clean the labels, draw, quantise to PNG_COLORS and write it (see the header for why), plus
    its THUMB_W-wide WebP thumbnail from the full-colour picture."""
    declutter_labels(fig, ax)
    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    full = Image.fromarray(np.ascontiguousarray(rgb))
    pal = full.quantize(colors=PNG_COLORS, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pal.save(out_path, "PNG", optimize=True)
    th = full.resize((THUMB_W, round(full.height * THUMB_W / full.width)), Image.Resampling.LANCZOS)
    th.save(thumb_path(out_path), "WEBP", quality=THUMB_QUALITY, method=6)
    plt.close(fig)


def _find_centers(
    field: np.ndarray, kind: str, threshold: float, nbr: int, prominence: float,
    min_sep_cells: float, margin_x: int, margin_y: int, nx: int, ny: int,
) -> list[tuple[int, int, float]]:
    if kind == "max":
        loc = (maximum_filter(field, size=nbr) == field) & (field >= threshold)
        env = gaussian_filter(field, sigma=nbr / 2.0)
        prom_ok = (field - env) >= prominence
    else:
        loc = (minimum_filter(field, size=nbr) == field) & (field <= threshold)
        env = gaussian_filter(field, sigma=nbr / 2.0)
        prom_ok = (env - field) >= prominence
    ys, xs = np.where(loc & prom_ok)
    cands = [
        (iy, ix, float(field[iy, ix]))
        for iy, ix in zip(ys, xs)
        if margin_x <= ix < nx - margin_x and margin_y <= iy < ny - margin_y
    ]
    cands.sort(key=lambda c: -c[2] if kind == "max" else c[2])
    kept: list[tuple[int, int, float]] = []
    for c in cands:
        if all(math.hypot(c[0] - k[0], c[1] - k[1]) >= min_sep_cells for k in kept):
            kept.append(c)
    return kept


def draw_pressure_centers(ax, proj: BaseEuropeProjector, mslp_smooth: np.ndarray) -> None:
    det = gaussian_filter(mslp_smooth, sigma=6.0)
    stroke_w = [pe.withStroke(linewidth=2.6, foreground="white")]
    for kind, letter, c_main, c_val, thr in (
        ("max", "H", "#1d4ed8", "#1e3a8a", 1018.0),
        ("min", "L", "#dc2626", "#991b1b", 1010.0),
    ):
        centers = _find_centers(
            det, kind, thr, proj.hl_nbr, prominence=proj.hl_prominence,
            min_sep_cells=proj.hl_min_sep, margin_x=proj.hl_margin_x,
            margin_y=proj.hl_margin_y, nx=proj.grid_nx, ny=proj.grid_ny,
        )
        for iy, ix, _ in centers:
            x_pos = proj.x_1d[ix]
            y_pos = proj.y_1d[iy]
            val = int(round(float(mslp_smooth[iy, ix])))
            t_letter = ax.text(
                x_pos, y_pos + proj.hl_dy_letter, letter, color=c_main, fontsize=12.6, fontweight="bold",
                ha="center", va="center", path_effects=stroke_w, zorder=13,
            )
            t_val = ax.text(
                x_pos, y_pos + proj.hl_dy_val, f"{val}", color=c_val, fontsize=7.2, fontweight="bold",
                ha="center", va="center", path_effects=stroke_w,
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.82),
                zorder=13,
            )
            mark_fixed(ax, t_letter, t_val)


def add_land_sea_base(ax, proj: BaseEuropeProjector, sea_color: str = "#e8f1f8", land_color: str = "#f5f4ef") -> None:
    ax.set_facecolor(sea_color)
    pc = PolyCollection(proj.land_polys, facecolor=land_color, edgecolor="none", zorder=1)
    ax.add_collection(pc)


def add_coast_and_borders(ax, proj: BaseEuropeProjector, coast_lw: float = 0.88, border_lw: float = 0.60) -> None:
    ax.add_collection(
        LineCollection(
            proj.graticule_segs,
            colors="#334155",
            linewidths=0.55,
            linestyles=(0, (2, 3)),
            alpha=0.30,
            zorder=6,
        )
    )
    ax.add_collection(LineCollection(proj.border_segs, colors="#222222", linewidths=border_lw, zorder=8))
    ax.add_collection(LineCollection(proj.coast_segs, colors="#000000", linewidths=coast_lw, zorder=9))


def draw_meteokav_map_badges(ax, map_pill_text: str) -> None:
    """Render unmistakable Meteokav.gr corner watermark & forecast-step pill inside the map."""
    t_brand = ax.text(
        0.012, 0.022,
        "● METEOKAV.GR",
        transform=ax.transAxes,
        fontsize=9.2, fontweight="bold", color="white",
        ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#0f2942", edgecolor="#38bdf8", linewidth=0.95, alpha=0.88),
        zorder=15,
    )
    t_pill = ax.text(
        0.012, 0.976,
        map_pill_text,
        transform=ax.transAxes,
        fontsize=8.0, fontweight="bold", color="#f8fafc",
        ha="left", va="top",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#0f2942", edgecolor="#94a3b8", linewidth=0.75, alpha=0.84),
        zorder=15,
    )
    mark_fixed(ax, t_brand, t_pill)


def _draw_colorbar_boxes(
    ax_cb,
    colors: list[str],
    tick_labels: list[str],
    unit_label: str,
    bar_x0: float,
    bar_w: float,
    box_y0: float,
    box_h: float,
    tick_y: float,
    tick_fs_small: float,
    tick_fs_normal: float,
    unit_x: float,
    unit_y: float,
    unit_fs: float,
) -> None:
    n_boxes = len(colors)
    box_w = bar_w / n_boxes
    for i, hex_c in enumerate(colors):
        rect = mpatches.Rectangle(
            (bar_x0 + i * box_w, box_y0), box_w, box_h,
            facecolor=hex_c, edgecolor="#1e293b", linewidth=0.55,
        )
        ax_cb.add_patch(rect)

    n_ticks = len(tick_labels)
    if n_ticks == n_boxes + 1:
        for i, lbl in enumerate(tick_labels):
            ax_cb.text(
                bar_x0 + i * box_w, tick_y, lbl, fontsize=tick_fs_normal, fontweight="bold",
                color="#0f172a", ha="center", va="bottom",
            )
    else:
        step_skip = 2 if n_ticks > 32 else 1
        for i, lbl in enumerate(tick_labels):
            if i % step_skip != 0 and lbl != "0":
                continue
            ax_cb.text(
                bar_x0 + (i + 0.5) * box_w, tick_y, lbl,
                fontsize=tick_fs_small if n_ticks > 25 else tick_fs_normal,
                fontweight="bold", color="#0f172a", ha="center", va="bottom",
            )

    ax_cb.text(unit_x, unit_y, unit_label, fontsize=unit_fs, fontweight="bold", color="#0f2942", ha="left", va="center")


def create_branded_map_figure(
    proj: BaseEuropeProjector,
    logos: MapTemplateCache,
    title: str,
    subtitle: str,
    init_dt: dt.datetime,
    valid_pill_text: str,
    map_pill_text: str,
    footer_text: str,
    colors: list[str],
    tick_labels: list[str],
    unit_label: str,
) -> tuple[plt.Figure, plt.Axes]:
    """Unified Meteokav.gr figure chrome for `europe_zoom` (1600x1450) & `euro_atlantic` (1600x1180)."""
    plt.rcParams["font.family"] = "DejaVu Sans"
    is_ps = isinstance(proj, EuroAtlanticPSProjector)
    fig_w = PS_FIG_W_IN if is_ps else LCC_FIG_W_IN
    fig_h = PS_FIG_H_IN if is_ps else LCC_FIG_H_IN
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=FIG_DPI, facecolor="white")

    top_bar_in = 0.055
    header_in = 0.525
    gap_top_in = 0.025
    map_w_frac = 0.972
    map_w_in = map_w_frac * fig_w
    y_span = proj.y_max - proj.y_min
    x_span = proj.x_max - proj.x_min
    map_h_in = map_w_in * (y_span / x_span)
    bottom_in = fig_h - (top_bar_in + header_in + gap_top_in + map_h_in)

    # 1. Top Navy Accent Bar + Subtle Header Background
    bar_ax = fig.add_axes([0.0, 1.0 - (top_bar_in / fig_h), 1.0, top_bar_in / fig_h])
    bar_ax.set_facecolor("#0f2942")
    bar_ax.set_xticks([])
    bar_ax.set_yticks([])
    for spine in bar_ax.spines.values():
        spine.set_visible(False)

    hdr_y0 = (bottom_in + map_h_in + gap_top_in) / fig_h
    hdr_h = header_in / fig_h
    hdr_bg = fig.add_axes([0.0, hdr_y0, 1.0, hdr_h])
    hdr_bg.set_facecolor("#f8fafc")
    hdr_bg.set_xticks([])
    hdr_bg.set_yticks([])
    for spine in hdr_bg.spines.values():
        spine.set_visible(False)

    # Logos (MK square left, METEOKAV.GR wide right)
    sq_w_in = 0.40
    ax_sq = fig.add_axes([0.014, hdr_y0 + 0.06 / fig_h, sq_w_in / fig_w, sq_w_in / fig_h])
    ax_sq.imshow(logos.sqlogo, interpolation="bilinear")
    ax_sq.axis("off")

    ax_lg = fig.add_axes([0.802, hdr_y0 + 0.06 / fig_h, 0.184, 0.40 / fig_h])
    ax_lg.imshow(logos.logo, interpolation="bilinear")
    ax_lg.axis("off")

    # Header Row 1 (Title) & Row 2 (Domain Pill + Model/Run + Valid Pill)
    row1_y = hdr_y0 + 0.365 / fig_h
    row2_y = hdr_y0 + 0.145 / fig_h
    fig.text(0.072, row1_y, title, fontsize=11.0, fontweight="bold", color="#0f2942", ha="left", va="center")

    fig.text(
        0.072, row2_y, proj.domain_badge,
        fontsize=6.4, fontweight="bold", color="white", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#0f2942", edgecolor="none"),
    )
    run_str = init_dt.strftime("%d/%m %HZ")
    fig.text(
        0.184, row2_y, f"{subtitle}  |  Run: {run_str}",
        fontsize=6.7, color="#334e68", ha="left", va="center",
    )
    fig.text(
        0.790, row2_y, valid_pill_text,
        fontsize=6.8, fontweight="bold", color="#1e3a8a", ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#eff6ff", edgecolor="#93c5fd", linewidth=0.8),
    )

    div_ax = fig.add_axes([0.014, hdr_y0, 0.972, 0.002])
    div_ax.axhline(0.5, color="#cbd5e1", linewidth=1.1)
    div_ax.axis("off")

    # 2. Main Map Axes
    map_y0 = bottom_in / fig_h
    map_h_frac = map_h_in / fig_h
    ax = fig.add_axes([0.014, map_y0, map_w_frac, map_h_frac])
    ax.set_xlim(proj.x_min, proj.x_max)
    ax.set_ylim(proj.y_min, proj.y_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")
        spine.set_linewidth(0.95)

    draw_meteokav_map_badges(ax, map_pill_text)

    # 3. Colorbar Strip
    cb_h_in = 0.34
    cb_y0 = (bottom_in - cb_h_in - 0.03) / fig_h
    ax_cb = fig.add_axes([0.014, cb_y0, 0.972, cb_h_in / fig_h])
    ax_cb.set_xlim(0.0, 100.0)
    ax_cb.set_ylim(0.0, 10.0)
    ax_cb.axis("off")

    _draw_colorbar_boxes(
        ax_cb, colors, tick_labels, unit_label,
        bar_x0=0.0, bar_w=93.0, box_y0=1.2, box_h=4.3, tick_y=6.2,
        tick_fs_small=6.2, tick_fs_normal=6.5, unit_x=94.2, unit_y=3.3, unit_fs=7.6,
    )

    # 4. Branded Legal Footer
    fig.text(0.50, 0.11 / fig_h, footer_text, fontsize=6.4, fontweight="semibold", color="#334155", ha="center", va="center")
    return fig, ax


# ---------------------------------------------------------------------------
# Individual Map Renderers (Shared Across NOAA & ECMWF)
# ---------------------------------------------------------------------------
def _model_subtitle(model: str, role: str) -> str:
    meta = MODEL_META[model]
    if not meta["is_ens"]:
        return meta["subtitle_main"]
    return meta[f"subtitle_{role}"]


def _model_footer(model: str, init_dt: dt.datetime) -> str:
    run_txt = init_dt.strftime("%d/%m/%Y %H UTC")
    return MODEL_META[model]["footer_tpl"].format(run_txt=run_txt)


def _open_step_figure(
    proj: BaseEuropeProjector, logos: MapTemplateCache, title: str,
    model: str, role: str, init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int,
    colors: list[str], tick_labels: list[str], unit_label: str,
) -> tuple[plt.Figure, plt.Axes]:
    valid_pill = f"Valid: {valid_dt.strftime('%a %d %b %Y %HZ')} (+{fhr}h)"
    map_pill = f"+{fhr:03d}h · {valid_dt.strftime('%a %d %b %H:%M UTC')}"
    return create_branded_map_figure(
        proj, logos, title, _model_subtitle(model, role), init_dt,
        valid_pill, map_pill, _model_footer(model, init_dt),
        colors, tick_labels, unit_label,
    )


def render_z500_mslp(
    proj: BaseEuropeProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    model: str, init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path,
) -> None:
    is_ens = MODEL_META[model]["is_ens"]
    title = "500 hPa Geopotential (dam) & MSLP (hPa) — Ens. Mean" if is_ens else "500 hPa Geopotential (dam) & MSLP (hPa)"
    fig, ax = _open_step_figure(
        proj, logos, title, model, "mean" if is_ens else "main",
        init_dt, valid_dt, fhr, Z500_COLORS, [str(t) for t in Z500_TICKS], "dam",
    )
    cmap = mcolors.ListedColormap(Z500_COLORS)
    cmap.set_under(Z500_COLORS[0])
    cmap.set_over(Z500_COLORS[-1])
    norm = mcolors.BoundaryNorm(Z500_LEVELS, cmap.N)

    ax.contourf(proj.xx, proj.yy, fields["z500_dam"], levels=Z500_LEVELS, cmap=cmap, norm=norm, extend="both", zorder=2)

    mslp_s = gaussian_filter(fields["mslp_hpa"], sigma=1.35)
    isobars = np.arange(920, 1075, proj.isobar_step)
    cs = ax.contour(proj.xx, proj.yy, mslp_s, levels=isobars, colors="white", linewidths=1.55, linestyles="solid", zorder=10)
    cl = ax.clabel(cs, inline=False, fmt="%d", fontsize=7.2)
    style_contour_labels(cl, color="white", stroke_color="black", fontsize=7.2, priority=2)

    add_coast_and_borders(ax, proj)
    draw_pressure_centers(ax, proj, mslp_s)

    save_chart(fig, ax, out_path)


def render_t850(
    proj: BaseEuropeProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    model: str, init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path,
) -> None:
    is_ens = MODEL_META[model]["is_ens"]
    title = "850 hPa Temperature (°C) — Ens. Mean" if is_ens else "850 hPa Temperature (°C)"
    fig, ax = _open_step_figure(
        proj, logos, title, model, "mean" if is_ens else "main",
        init_dt, valid_dt, fhr, T850_COLORS, [str(t) for t in T850_TICKS], "°C",
    )
    cmap = mcolors.ListedColormap(T850_COLORS)
    cmap.set_under(T850_COLORS[0])
    cmap.set_over(T850_COLORS[-1])
    norm = mcolors.BoundaryNorm(T850_LEVELS, cmap.N)

    t850 = fields["t850_c"]
    ax.contourf(proj.xx, proj.yy, t850, levels=T850_LEVELS, cmap=cmap, norm=norm, extend="both", zorder=2)

    odd2 = [lvl for lvl in range(-34, 36, 2) if lvl % 4 != 0]
    ax.contour(proj.xx, proj.yy, t850, levels=odd2, colors="black", linewidths=0.48, linestyles="solid", zorder=6)

    lbl4 = [lvl for lvl in range(-36, 40, 4) if lvl != 0]
    cs4 = ax.contour(proj.xx, proj.yy, t850, levels=lbl4, colors="black", linewidths=0.82, linestyles="solid", zorder=7)
    cl4 = ax.clabel(cs4, inline=False, fmt="%d", fontsize=7.2)
    style_contour_labels(cl4, color="white", stroke_color="black", fontsize=7.2)

    cs0 = ax.contour(proj.xx, proj.yy, t850, levels=[0.0], colors="black", linewidths=2.2, linestyles="solid", zorder=10)
    cl0 = ax.clabel(cs0, inline=False, fmt="%d", fontsize=7.7)
    style_contour_labels(cl0, color="white", stroke_color="black", fontsize=7.7, priority=3)

    add_coast_and_borders(ax, proj)
    save_chart(fig, ax, out_path)


def render_precip6h(
    proj: BaseEuropeProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    model: str, init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path,
) -> None:
    is_ens = MODEL_META[model]["is_ens"]
    if is_ens:
        levels, colors = PRECIP_ENS_LEVELS, PRECIP_ENS_COLORS
        title = "6-Hour Precipitation Mean (mm/6h) & MSLP (hPa)" if "mslp_hpa" in fields else "6-Hour Precipitation Mean (mm/6h)"
    else:
        levels, colors = PRECIP_MAIN_LEVELS, PRECIP_MAIN_COLORS
        title = "6-Hour Precipitation (mm/6h) & MSLP (hPa)"

    fig, ax = _open_step_figure(
        proj, logos, title, model, "mean" if is_ens else "main",
        init_dt, valid_dt, fhr, colors, [str(v) for v in levels], "mm/6h",
    )
    add_land_sea_base(ax, proj)

    apcp = np.ma.masked_less(fields["apcp_mm"], levels[0])
    cmap = mcolors.ListedColormap(colors)
    cmap.set_over(colors[-1])
    norm = mcolors.BoundaryNorm(levels, cmap.N)
    ax.contourf(proj.xx, proj.yy, apcp, levels=levels, cmap=cmap, norm=norm, extend="max", alpha=0.88, zorder=4)

    if "mslp_hpa" in fields:
        mslp_s = gaussian_filter(fields["mslp_hpa"], sigma=1.35)
        isobars = np.arange(920, 1075, proj.isobar_step)
        cs = ax.contour(proj.xx, proj.yy, mslp_s, levels=isobars, colors="#1e293b", linewidths=1.15, linestyles="solid", zorder=10)
        cl = ax.clabel(cs, inline=False, fmt="%d", fontsize=6.9)
        style_contour_labels(cl, color="#0f172a", stroke_color="white", fontsize=6.9, priority=2)
        draw_pressure_centers(ax, proj, mslp_s)

    add_coast_and_borders(ax, proj)
    save_chart(fig, ax, out_path)


def render_precip24h_prob(
    proj: BaseEuropeProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    prob_key: str, threshold_mm: int,
    model: str, init_dt: dt.datetime, start_fhr: int, end_fhr: int, out_path: Path,
) -> None:
    start_dt = init_dt + dt.timedelta(hours=start_fhr)
    end_dt = init_dt + dt.timedelta(hours=end_fhr)
    title = f"24-Hour Precipitation Probability >= {threshold_mm} mm (%)"
    valid_pill = f"Win +{start_fhr:03d}–{end_fhr:03d}h · {end_dt.strftime('%d %b %Y %HZ')}"
    map_pill = f"+{start_fhr:03d}–{end_fhr:03d}h (24h) · >={threshold_mm} mm · {end_dt.strftime('%a %d %b %HZ')}"

    fig, ax = create_branded_map_figure(
        proj, logos, title, _model_subtitle(model, "prob"), init_dt,
        valid_pill, map_pill, _model_footer(model, init_dt),
        PROB24H_COLORS, [str(v) for v in PROB24H_LEVELS], "%",
    )
    add_land_sea_base(ax, proj, sea_color="#eaf2f8", land_color="#f7f7f5")

    prob = np.ma.masked_less(fields[prob_key], PROB24H_LEVELS[0])
    cmap = mcolors.ListedColormap(PROB24H_COLORS)
    cmap.set_over(PROB24H_COLORS[-1])
    norm = mcolors.BoundaryNorm(PROB24H_LEVELS, cmap.N)
    ax.contourf(proj.xx, proj.yy, prob, levels=PROB24H_LEVELS, cmap=cmap, norm=norm, extend="max", alpha=0.88, zorder=4)

    if "mslp_hpa" in fields:
        mslp_s = gaussian_filter(fields["mslp_hpa"], sigma=1.35)
        isobars = np.arange(920, 1075, proj.isobar_step)
        cs = ax.contour(proj.xx, proj.yy, mslp_s, levels=isobars, colors="#334155", linewidths=0.85, alpha=0.75, zorder=10)
        cl = ax.clabel(cs, inline=False, fmt="%d", fontsize=6.6)
        style_contour_labels(cl, color="#0f172a", stroke_color="white", fontsize=6.6, priority=2)

    # Put subtle window note bottom-right inside map for clarity
    t_win = ax.text(
        0.988, 0.022,
        f"24h Window: {start_dt.strftime('%d %b %HZ')} → {end_dt.strftime('%d %b %HZ')}",
        transform=ax.transAxes,
        fontsize=7.3, fontweight="semibold", color="#0f172a",
        ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#94a3b8", linewidth=0.7, alpha=0.84),
        zorder=15,
    )
    mark_fixed(ax, t_win)

    add_coast_and_borders(ax, proj)
    save_chart(fig, ax, out_path)


def render_t2m(
    proj: BaseEuropeProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    model: str, init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path,
) -> None:
    fig, ax = _open_step_figure(
        proj, logos, "2 m Air Temperature (°C)", model, "main",
        init_dt, valid_dt, fhr, T2M_COLORS, [str(t) for t in T2M_TICKS], "°C",
    )
    cmap = mcolors.ListedColormap(T2M_COLORS)
    cmap.set_under(T2M_COLORS[0])
    cmap.set_over(T2M_COLORS[-1])
    norm = mcolors.BoundaryNorm(T2M_LEVELS, cmap.N)

    t2m = fields["t2m_c"]
    ax.contourf(proj.xx, proj.yy, t2m, levels=T2M_LEVELS, cmap=cmap, norm=norm, extend="both", zorder=2)

    lbl4 = [lvl for lvl in range(-32, 44, 4) if lvl != 0]
    cs4 = ax.contour(proj.xx, proj.yy, t2m, levels=lbl4, colors="#111827", linewidths=0.72, linestyles="solid", zorder=7)
    cl4 = ax.clabel(cs4, inline=False, fmt="%d", fontsize=7.0)
    style_contour_labels(cl4, color="white", stroke_color="black", fontsize=7.0)

    cs0 = ax.contour(proj.xx, proj.yy, t2m, levels=[0.0], colors="black", linewidths=2.0, linestyles="solid", zorder=10)
    cl0 = ax.clabel(cs0, inline=False, fmt="%d", fontsize=7.6)
    style_contour_labels(cl0, color="white", stroke_color="black", fontsize=7.6, priority=3)

    add_coast_and_borders(ax, proj)
    save_chart(fig, ax, out_path)


def render_wind10m(
    proj: BaseEuropeProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    model: str, init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path,
) -> None:
    fig, ax = _open_step_figure(
        proj, logos, "10 m Wind Speed (km/h) & Direction", model, "main",
        init_dt, valid_dt, fhr, WIND10M_COLORS, [str(v) for v in WIND10M_LEVELS], "km/h",
    )
    cmap = mcolors.ListedColormap(WIND10M_COLORS)
    cmap.set_over(WIND10M_COLORS[-1])
    norm = mcolors.BoundaryNorm(WIND10M_LEVELS, cmap.N)

    wspd = fields["wspd10_kmh"]
    ax.contourf(proj.xx, proj.yy, wspd, levels=WIND10M_LEVELS, cmap=cmap, norm=norm, extend="max", zorder=2)

    stride = proj.quiver_stride_w10
    sub_x = proj.xx[14::stride, 14::stride]
    sub_y = proj.yy[14::stride, 14::stride]
    sub_u = fields["u10_map"][14::stride, 14::stride]
    sub_v = fields["v10_map"][14::stride, 14::stride]
    sub_s = wspd[14::stride, 14::stride]

    mask = sub_s >= 15.0
    if np.any(mask):
        mag = np.maximum(np.hypot(sub_u[mask], sub_v[mask]), 1e-4)
        ax.quiver(
            sub_x[mask], sub_y[mask], sub_u[mask] / mag, sub_v[mask] / mag,
            color="#0f172a", scale=35.0, width=0.0021, headwidth=3.8, headlength=4.5, alpha=0.82, zorder=10,
        )

    add_coast_and_borders(ax, proj)
    save_chart(fig, ax, out_path)


def render_jet300(
    proj: BaseEuropeProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    model: str, init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path,
) -> None:
    fig, ax = _open_step_figure(
        proj, logos, "300 hPa Jet Stream (km/h) & 500 hPa Geopotential (dam)", model, "main",
        init_dt, valid_dt, fhr, JET300_COLORS, [str(v) for v in JET300_LEVELS], "km/h",
    )
    add_land_sea_base(ax, proj)

    wspd300 = np.ma.masked_less(fields["wspd300_kmh"], JET300_LEVELS[0])
    cmap = mcolors.ListedColormap(JET300_COLORS)
    cmap.set_over(JET300_COLORS[-1])
    norm = mcolors.BoundaryNorm(JET300_LEVELS, cmap.N)
    ax.contourf(proj.xx, proj.yy, wspd300, levels=JET300_LEVELS, cmap=cmap, norm=norm, extend="max", alpha=0.90, zorder=4)

    z_lvls = np.arange(480, 624, 8)
    cs = ax.contour(proj.xx, proj.yy, fields["z500_dam"], levels=z_lvls, colors="#334155", linewidths=0.95, zorder=7)
    cl = ax.clabel(cs, inline=False, fmt="%d", fontsize=6.8)
    style_contour_labels(cl, color="#0f172a", stroke_color="white", fontsize=6.8)

    stride = proj.quiver_stride_jet
    sub_x = proj.xx[14::stride, 14::stride]
    sub_y = proj.yy[14::stride, 14::stride]
    sub_u = fields["u300_map"][14::stride, 14::stride]
    sub_v = fields["v300_map"][14::stride, 14::stride]
    sub_s = fields["wspd300_kmh"][14::stride, 14::stride]
    mask = sub_s >= 110.0
    if np.any(mask):
        mag = np.maximum(np.hypot(sub_u[mask], sub_v[mask]), 1e-4)
        ax.quiver(
            sub_x[mask], sub_y[mask], sub_u[mask] / mag, sub_v[mask] / mag,
            color="#0f172a", scale=34.0, width=0.0022, headwidth=3.8, headlength=4.5, alpha=0.85, zorder=10,
        )

    add_coast_and_borders(ax, proj)
    save_chart(fig, ax, out_path)


def render_z500_spread(
    proj: BaseEuropeProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    model: str, init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path,
) -> None:
    fig, ax = _open_step_figure(
        proj, logos, "500 hPa Geopotential Spread (dam) & Mean Contours", model, "spread",
        init_dt, valid_dt, fhr, SPREAD_COLORS, [str(v) for v in Z500_SPREAD_LEVELS], "dam",
    )
    add_land_sea_base(ax, proj, sea_color="#edf3f8", land_color="#f7f7f5")

    spr = np.ma.masked_less(fields["z500_spr_dam"], Z500_SPREAD_LEVELS[0])
    cmap = mcolors.ListedColormap(SPREAD_COLORS)
    cmap.set_over(SPREAD_COLORS[-1])
    norm = mcolors.BoundaryNorm(Z500_SPREAD_LEVELS, cmap.N)
    ax.contourf(proj.xx, proj.yy, spr, levels=Z500_SPREAD_LEVELS, cmap=cmap, norm=norm, extend="max", alpha=0.88, zorder=4)

    z_lvls = np.arange(480, 624, 6)
    cs = ax.contour(proj.xx, proj.yy, fields["z500_dam"], levels=z_lvls, colors="#1e293b", linewidths=1.0, zorder=10)
    cl = ax.clabel(cs, inline=False, fmt="%d", fontsize=7.0)
    style_contour_labels(cl, color="#0f172a", stroke_color="white", fontsize=7.0)

    add_coast_and_borders(ax, proj)
    save_chart(fig, ax, out_path)


def render_t850_spread(
    proj: BaseEuropeProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    model: str, init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path,
) -> None:
    fig, ax = _open_step_figure(
        proj, logos, "850 hPa Temperature Spread (°C) & Mean Isotherms", model, "spread",
        init_dt, valid_dt, fhr, SPREAD_COLORS, [str(v) for v in T850_SPREAD_LEVELS], "Δ°C",
    )
    add_land_sea_base(ax, proj, sea_color="#edf3f8", land_color="#f7f7f5")

    spr = np.ma.masked_less(fields["t850_spr_c"], T850_SPREAD_LEVELS[0])
    cmap = mcolors.ListedColormap(SPREAD_COLORS)
    cmap.set_over(SPREAD_COLORS[-1])
    norm = mcolors.BoundaryNorm(T850_SPREAD_LEVELS, cmap.N)
    ax.contourf(proj.xx, proj.yy, spr, levels=T850_SPREAD_LEVELS, cmap=cmap, norm=norm, extend="max", alpha=0.88, zorder=4)

    t_lvls = [lvl for lvl in range(-32, 36, 4) if lvl != 0]
    cs = ax.contour(proj.xx, proj.yy, fields["t850_c"], levels=t_lvls, colors="#334155", linewidths=0.85, linestyles="solid", zorder=10)
    cl = ax.clabel(cs, inline=False, fmt="%d", fontsize=6.8)
    style_contour_labels(cl, color="#0f172a", stroke_color="white", fontsize=6.8)

    cs0 = ax.contour(proj.xx, proj.yy, fields["t850_c"], levels=[0.0], colors="#0f172a", linewidths=1.65, zorder=10)
    cl0 = ax.clabel(cs0, inline=False, fmt="%d", fontsize=7.2)
    style_contour_labels(cl0, color="#0f172a", stroke_color="white", fontsize=7.2, priority=3)

    add_coast_and_borders(ax, proj)
    save_chart(fig, ax, out_path)

