#!/usr/bin/env python3
"""
DWD ICON-EU (~6.5 km) 0.0625 deg Regular Subgrids, Conformal Delaunay Remapper,
Map Projectors (`europe_zoom`, `greece_zoom`, `north_greece_zoom`), Schedule Helpers
& NaN-Safe Reprojection (`00Z`, `06Z`, `12Z`, `18Z`).
"""

import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.spatial import Delaunay

# ---------------------------------------------------------------------------
# Paths & ICON-EU Intermediate Regular Grid Constants (0.0625 deg ~ 6.9 km)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = BASE_DIR / "assets"

EU_COASTLINE_PATH = ASSETS_DIR / "ne_50m_coastline.geojson"
EU_BORDERS_PATH = ASSETS_DIR / "ne_50m_borders.geojson"
EU_LAND_PATH = ASSETS_DIR / "ne_50m_land.geojson"
EU_LAKES_PATH = ASSETS_DIR / "ne_50m_lakes.geojson"

GR_COASTLINE_PATH = ASSETS_DIR / "ne_10m_balkan_coastline.geojson"
GR_BORDERS_PATH = ASSETS_DIR / "ne_10m_balkan_borders.geojson"
GR_LAND_PATH = ASSETS_DIR / "ne_10m_balkan_land.geojson"
GR_LAKES_PATH = ASSETS_DIR / "ne_10m_balkan_lakes.geojson"
GR_RIVERS_PATH = ASSETS_DIR / "ne_10m_balkan_rivers.geojson"
GR_PREFECTURES_PATH = ASSETS_DIR / "greece_prefectures.geojson"

LOGO_PATH = ASSETS_DIR / "meteokav_logo.png"
SQLOGO_PATH = ASSETS_DIR / "meteokav_sqlogo.png"

DEFAULT_OUT_ROOT = BASE_DIR / "icon_eu_gallery"

ICON_DLAT = 0.0625
ICON_DLON = 0.0625
ICON_MESH_CELLS = 768608

# Europe Zoom window: lat 26.0..66.0N (641), lon -26.0..+62.5E (1417)
EU_LAT0 = 26.0
EU_LON0 = -26.0
EU_NY = 641
EU_NX = 1417

# Greece + Northern Greece window: lat 32.5..44.0N (185), lon +14.5..+33.0E (297)
GR_LAT0 = 32.5
GR_LON0 = 14.5
GR_NY = 185
GR_NX = 297

GR_IN_EU_R0 = int(round((GR_LAT0 - EU_LAT0) / ICON_DLAT))   # 104
GR_IN_EU_R1 = GR_IN_EU_R0 + GR_NY                             # 289
GR_IN_EU_C0 = int(round((GR_LON0 - EU_LON0) / ICON_DLON))   # 648
GR_IN_EU_C1 = GR_IN_EU_C0 + GR_NX                             # 945

SUBGRID_SPECS: dict[str, dict[str, float | int]] = {
    "eu": {"lat0": EU_LAT0, "lon0": EU_LON0, "ny": EU_NY, "nx": EU_NX},
    "gr": {"lat0": GR_LAT0, "lon0": GR_LON0, "ny": GR_NY, "nx": GR_NX},
}

EARTH_R_KM = 6371.0
FIG_W_IN = 8.00
FIG_H_IN = 7.25
FIG_DPI = 200  # 1600 x 1450 px

ALL_CYCLES = ("00", "06", "12", "18")
CYCLE_MAX_FHR: dict[str, int] = {
    "00": 120,
    "06": 120,
    "12": 120,
    "18": 120,
}


# ---------------------------------------------------------------------------
# Schedule, Window & Conformal Delaunay Mesh Remapping Helpers
# ---------------------------------------------------------------------------
def cycle_max_fhr(cyc: str) -> int:
    cyc_norm = f"{int(cyc):02d}"
    if cyc_norm not in CYCLE_MAX_FHR:
        raise ValueError(f"Unsupported ICON-EU cycle {cyc!r}; expected 00, 06, 12, or 18.")
    return CYCLE_MAX_FHR[cyc_norm]


def default_icon_eu_fhrs(cyc: str = "00") -> list[int]:
    """Uniform ICON-EU schedule across all 4 cycles & all 3 views: 1h 0..48h (49) + 3h 51..120h (24) = 73 steps."""
    max_f = cycle_max_fhr(cyc)
    fhrs = list(range(0, min(48, max_f) + 1, 1))
    if max_f > 48:
        fhrs.extend(range(51, max_f + 1, 3))
    return fhrs


def precip_period_for_fhr(fhr: int) -> int | None:
    if fhr <= 0:
        return None
    return 1 if fhr <= 48 else 3


def solar_window_for_fhr(fhr: int) -> int | None:
    if fhr <= 0:
        return None
    return 1 if fhr <= 48 else 3


def precip_period_for_view(view_name: str, fhr: int) -> int | None:
    del view_name
    return precip_period_for_fhr(fhr)


def default_europe_fhrs() -> list[int]:
    return default_icon_eu_fhrs("00")


def default_greece_fhrs() -> list[int]:
    return default_icon_eu_fhrs("00")


def kmh_to_beaufort(kmh: float) -> int:
    thresholds = [1, 6, 12, 20, 29, 39, 50, 62, 75, 89, 103, 118]
    for bf, thr in enumerate(thresholds):
        if kmh < thr:
            return bf
    return 12


def _ll_to_ps15(lon_deg: np.ndarray, lat_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project (lon, lat) onto conformal North Polar Stereographic plane centered at 15E."""
    lam = np.radians(np.asarray(lon_deg, dtype=np.float64) - 15.0)
    phi = np.radians(np.asarray(lat_deg, dtype=np.float64))
    r_ps = np.cos(phi) / np.maximum(1.0 + np.sin(phi), 1e-6)
    return r_ps * np.sin(lam), -r_ps * np.cos(lam)


class IconEuRemapper:
    """
    Precomputed conformal Delaunay barycentric remapper from the native ICON-EU
    unstructured icosahedral mesh (`CLON`, `CLAT`) onto a regular `0.0625 deg` subgrid (`eu` or `gr`).
    """

    def __init__(
        self,
        subgrid: str,
        verts: np.ndarray,
        weights: np.ndarray,
        outside: np.ndarray,
        ny: int,
        nx: int,
        n_cells: int,
    ) -> None:
        self.subgrid = subgrid
        self.verts = np.asarray(verts, dtype=np.int32)
        self.weights = np.asarray(weights, dtype=np.float32)
        self.outside = np.asarray(outside, dtype=bool)
        self.ny = int(ny)
        self.nx = int(nx)
        self.n_cells = int(n_cells)

    @classmethod
    def build(
        cls,
        clon_deg: np.ndarray,
        clat_deg: np.ndarray,
        subgrid: str = "eu",
        max_edge_km: float = 25.0,
    ) -> "IconEuRemapper":
        if subgrid not in SUBGRID_SPECS:
            raise ValueError(f"Unsupported ICON-EU subgrid {subgrid!r}; expected 'eu' or 'gr'.")
        sp = SUBGRID_SPECS[subgrid]
        ny, nx = int(sp["ny"]), int(sp["nx"])
        lats = float(sp["lat0"]) + np.arange(ny, dtype=np.float64) * ICON_DLAT
        lons = float(sp["lon0"]) + np.arange(nx, dtype=np.float64) * ICON_DLON
        lon2, lat2 = np.meshgrid(lons, lats)

        sx, sy = _ll_to_ps15(clon_deg, clat_deg)
        tri = Delaunay(np.column_stack([sx, sy]))

        qx, qy = _ll_to_ps15(lon2.ravel(), lat2.ravel())
        simplices = tri.find_simplex(np.column_stack([qx, qy]))
        valid = simplices >= 0

        verts = np.zeros((qx.size, 3), dtype=np.int32)
        weights = np.zeros((qx.size, 3), dtype=np.float32)
        outside = np.ones(qx.size, dtype=bool)

        if np.any(valid):
            sv = simplices[valid]
            v_cand = tri.simplices[sv]
            Tinv = tri.transform[sv, :2]
            delta = np.column_stack([qx[valid], qy[valid]]) - tri.transform[sv, 2]
            b01 = np.einsum("ijk,ik->ij", Tinv, delta)
            b2 = 1.0 - b01.sum(axis=1)

            v_pts = tri.points[v_cand]
            e01 = np.hypot(v_pts[:, 0, 0] - v_pts[:, 1, 0], v_pts[:, 0, 1] - v_pts[:, 1, 1])
            e12 = np.hypot(v_pts[:, 1, 0] - v_pts[:, 2, 0], v_pts[:, 1, 1] - v_pts[:, 2, 1])
            e20 = np.hypot(v_pts[:, 2, 0] - v_pts[:, 0, 0], v_pts[:, 2, 1] - v_pts[:, 0, 1])
            edge_km = np.maximum(np.maximum(e01, e12), e20) * (2.0 * EARTH_R_KM)
            ok_tri = edge_km <= float(max_edge_km)

            valid_idx = np.where(valid)[0]
            keep_idx = valid_idx[ok_tri]
            verts[keep_idx] = v_cand[ok_tri]
            weights[keep_idx, :2] = b01[ok_tri].astype(np.float32)
            weights[keep_idx, 2] = b2[ok_tri].astype(np.float32)
            outside[keep_idx] = False

        return cls(subgrid, verts, weights, outside, ny, nx, int(clon_deg.size))

    def save_npz(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            subgrid=np.array(self.subgrid),
            verts=self.verts,
            weights=self.weights,
            outside=self.outside,
            ny=np.int32(self.ny),
            nx=np.int32(self.nx),
            n_cells=np.int32(self.n_cells),
        )

    @classmethod
    def load_npz(cls, path: Path) -> "IconEuRemapper":
        with np.load(path, allow_pickle=False) as ld:
            return cls(
                subgrid=str(ld["subgrid"]),
                verts=ld["verts"],
                weights=ld["weights"],
                outside=ld["outside"],
                ny=int(ld["ny"]),
                nx=int(ld["nx"]),
                n_cells=int(ld["n_cells"]),
            )

    def remap(
        self,
        raw_1d: np.ndarray,
        nan_aware: bool = False,
        non_negative: bool = False,
    ) -> np.ndarray:
        vals = np.asarray(raw_1d, dtype=np.float32).ravel()
        if vals.size != self.n_cells:
            raise ValueError(f"Expected {self.n_cells} ICON-EU cells, got {vals.size}")
        v0 = vals[self.verts[:, 0]]
        v1 = vals[self.verts[:, 1]]
        v2 = vals[self.verts[:, 2]]
        w0 = self.weights[:, 0]
        w1 = self.weights[:, 1]
        w2 = self.weights[:, 2]

        if nan_aware or (not np.all(np.isfinite(vals))):
            f0 = np.isfinite(v0)
            f1 = np.isfinite(v1)
            f2 = np.isfinite(v2)
            ew0 = np.where(f0, w0, np.float32(0.0))
            ew1 = np.where(f1, w1, np.float32(0.0))
            ew2 = np.where(f2, w2, np.float32(0.0))
            wsum = ew0 + ew1 + ew2
            num = (
                np.where(f0, v0, np.float32(0.0)) * ew0
                + np.where(f1, v1, np.float32(0.0)) * ew1
                + np.where(f2, v2, np.float32(0.0)) * ew2
            )
            good = (~self.outside) & (wsum >= 0.5)
            out = np.where(good, num / np.maximum(wsum, np.float32(1e-6)), np.float32(np.nan))
        else:
            out = w0 * v0 + w1 * v1 + w2 * v2
            out[self.outside] = np.nan

        if non_negative:
            out = np.where(np.isnan(out), np.nan, np.maximum(out, np.float32(0.0)))
        return out.reshape(self.ny, self.nx).astype(np.float32)


# ---------------------------------------------------------------------------
# Projectors (`europe_zoom`, `greece_zoom`, `north_greece_zoom`)
# ---------------------------------------------------------------------------
class BaseIconEuProjector:
    view_name: str
    domain_badge: str
    subgrid_name: str  # "ea", "eu", or "gr"
    sub_lat0: float
    sub_lon0: float
    sub_ny: int
    sub_nx: int
    fig_w_in: float = FIG_W_IN
    fig_h_in: float = FIG_H_IN
    lon0_deg: float = 0.0
    lat0_deg: float = 0.0
    lat1_deg: float = 0.0
    lat2_deg: float = 0.0
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    grid_nx: int
    grid_ny: int
    dx_km: float
    dy_km: float
    dx_map_m: float
    dy_map_m: float
    map_scale_2d: np.ndarray
    mslp_major_step: int
    mslp_minor_step: int
    mslp_adaptive_1hpa: bool = False
    hl_nbr: int
    hl_min_sep: float
    hl_prominence: float
    hl_h_min: float
    hl_l_max: float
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
    row_sub: np.ndarray
    col_sub: np.ndarray
    rot_angle_rad: np.ndarray
    land_polys: list[np.ndarray]
    lake_polys: list[np.ndarray]
    river_segs: list[np.ndarray]
    prefecture_segs: list[np.ndarray]
    coast_segs: list[np.ndarray]
    border_segs: list[np.ndarray]
    graticule_segs: list[np.ndarray]

    def _init_lcc(
        self,
        coast_path: Path,
        border_path: Path,
        land_path: Path,
        lake_path: Path | None,
        river_path: Path | None,
        prefecture_path: Path | None,
        lon_range: tuple[float, float],
        lat_range: tuple[float, float],
        grat_lat_step: int,
        grat_lon_step: int,
        pad: float,
        jump_thresh: float,
    ) -> None:
        phi0 = math.radians(self.lat0_deg)
        phi1 = math.radians(self.lat1_deg)
        phi2 = math.radians(self.lat2_deg)
        self.lon0 = math.radians(self.lon0_deg)

        self.n = math.log(math.cos(phi1) / math.cos(phi2)) / math.log(
            math.tan(math.pi / 4.0 + phi2 / 2.0) / math.tan(math.pi / 4.0 + phi1 / 2.0)
        )
        self.F = math.cos(phi1) * (math.tan(math.pi / 4.0 + phi1 / 2.0) ** self.n) / self.n
        self.rho0 = EARTH_R_KM * self.F / (math.tan(math.pi / 4.0 + phi0 / 2.0) ** self.n)

        self.x_1d = np.linspace(self.x_min, self.x_max, self.grid_nx)
        self.y_1d = np.linspace(self.y_min, self.y_max, self.grid_ny)
        self.xx, self.yy = np.meshgrid(self.x_1d, self.y_1d)
        self.dx_km = (self.x_max - self.x_min) / float(self.grid_nx - 1)
        self.dy_km = (self.y_max - self.y_min) / float(self.grid_ny - 1)

        lon_deg, lat_deg = self.inverse(self.xx, self.yy)
        self.lon_2d = lon_deg
        self.lat_2d = lat_deg

        phi_2d = np.radians(lat_deg)
        rho_2d = EARTH_R_KM * self.F / np.power(np.tan(math.pi / 4.0 + phi_2d / 2.0), self.n)
        self.map_scale_2d = ((self.n * rho_2d) / (EARTH_R_KM * np.cos(phi_2d))).astype(np.float64)
        self.dx_map_m = self.dx_km * 1000.0
        self.dy_map_m = self.dy_km * 1000.0

        self.row_sub = np.clip((lat_deg - self.sub_lat0) / ICON_DLAT, 0.0, float(self.sub_ny - 1))
        self.col_sub = np.clip((lon_deg - self.sub_lon0) / ICON_DLON, 0.0, float(self.sub_nx - 1))

        dlon_rad = (np.radians(lon_deg) - self.lon0 + math.pi) % (2.0 * math.pi) - math.pi
        self.rot_angle_rad = self.n * dlon_rad

        self.land_polys, land_holes = self._load_polygons_with_holes(land_path, pad, jump_thresh, lon_range, lat_range)
        self.lake_polys = self._load_polygons(lake_path, pad, jump_thresh, lon_range, lat_range) if lake_path else []
        if land_holes:
            self.lake_polys.extend(land_holes)
        self.river_segs = self._load_lines(river_path, pad, jump_thresh, lon_range, lat_range) if river_path else []
        self.prefecture_segs = (
            self._load_polygon_outlines(prefecture_path, pad, jump_thresh, lon_range, lat_range)
            if (prefecture_path is not None and prefecture_path.exists())
            else []
        )
        self.coast_segs = self._load_lines(coast_path, pad, jump_thresh, lon_range, lat_range)
        self.border_segs = self._load_lines(border_path, pad, jump_thresh, lon_range, lat_range)
        self.graticule_segs = self._build_graticules(pad, jump_thresh, grat_lat_step, grat_lon_step)

    def smooth_for_contours(self, field: np.ndarray, smooth_km: float) -> np.ndarray:
        """Apply NaN-safe physical-scale Gaussian smoothing for contour-line curves."""
        sigma_y = max(0.75, smooth_km / self.dy_km)
        sigma_x = max(0.75, smooth_km / self.dx_km)
        arr = np.asarray(field, dtype=np.float32)
        if np.isnan(arr).any():
            valid = np.isfinite(arr)
            if not np.any(valid):
                return arr
            num = gaussian_filter(np.where(valid, arr, 0.0).astype(np.float32), sigma=(sigma_y, sigma_x))
            den = gaussian_filter(valid.astype(np.float32), sigma=(sigma_y, sigma_x))
            return np.where(valid & (den > 1e-4), num / np.maximum(den, np.float32(1e-4)), np.float32(np.nan)).astype(np.float32)
        return gaussian_filter(arr, sigma=(sigma_y, sigma_x))

    def smooth_masked_for_contours(
        self, field: np.ndarray, invalid_mask: np.ndarray, smooth_km: float,
    ) -> np.ndarray:
        """Nearest-neighbor fill masked (underground) cells before Gaussian smoothing, preserving outside-domain NaNs."""
        outside = (~np.isfinite(field)) & (~invalid_mask)
        bad = invalid_mask | ~np.isfinite(field)
        if np.any(bad) and not np.all(bad):
            _, idxs = distance_transform_edt(bad, return_distances=True, return_indices=True)
            filled = np.asarray(field[idxs[0], idxs[1]], dtype=np.float32)
            smoothed = self.smooth_for_contours(filled, smooth_km=smooth_km)
            if np.any(outside):
                return np.where(outside, np.float32(np.nan), smoothed).astype(np.float32)
            return smoothed
        return self.smooth_for_contours(np.nan_to_num(field, nan=0.0), smooth_km=smooth_km)

    @staticmethod
    def _edt_fill_nans(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        bad = ~np.isfinite(arr)
        if not np.any(bad):
            return arr, None
        if np.all(bad):
            return np.zeros_like(arr), bad
        _, idxs = distance_transform_edt(bad, return_distances=True, return_indices=True)
        return np.asarray(arr[idxs[0], idxs[1]], dtype=np.float64), bad

    def conformal_vorticity_1e5(
        self, u_map: np.ndarray, v_map: np.ndarray, smooth_km: float | None = None,
    ) -> np.ndarray:
        """Exact relative vorticity (10^-5 s^-1) on this conformal projection grid (NaN-safe)."""
        u64, bad_u = self._edt_fill_nans(np.asarray(u_map, dtype=np.float64))
        v64, bad_v = self._edt_fill_nans(np.asarray(v_map, dtype=np.float64))
        bad = (bad_u | bad_v) if (bad_u is not None and bad_v is not None) else (bad_u if bad_u is not None else bad_v)
        if smooth_km is not None and smooth_km > 0.0:
            sig = (max(0.75, smooth_km / self.dy_km), max(0.75, smooth_km / self.dx_km))
            u64 = gaussian_filter(u64, sigma=sig)
            v64 = gaussian_filter(v64, sigma=sig)
        m = self.map_scale_2d
        dv_dx = np.gradient(v64 / m, self.dx_map_m, axis=1)
        du_dy = np.gradient(u64 / m, self.dy_map_m, axis=0)
        zeta = (m * m) * (dv_dx - du_dy)
        out = (zeta * 1e5).astype(np.float32)
        if bad is not None:
            out = np.where(bad, np.nan, out).astype(np.float32)
        return out

    def conformal_abs_vort_advection_1e9(
        self, u_map: np.ndarray, v_map: np.ndarray, smooth_km: float,
    ) -> np.ndarray:
        """Exact QG horizontal advection of absolute vorticity `-V · grad(zeta + f)` (10^-9 s^-2)."""
        u64, bad_u = self._edt_fill_nans(np.asarray(u_map, dtype=np.float64))
        v64, bad_v = self._edt_fill_nans(np.asarray(v_map, dtype=np.float64))
        bad = (bad_u | bad_v) if (bad_u is not None and bad_v is not None) else (bad_u if bad_u is not None else bad_v)
        sig = (max(0.75, smooth_km / self.dy_km), max(0.75, smooth_km / self.dx_km))
        us = gaussian_filter(u64, sigma=sig)
        vs = gaussian_filter(v64, sigma=sig)
        m = self.map_scale_2d
        zeta = (m * m) * (
            np.gradient(vs / m, self.dx_map_m, axis=1) - np.gradient(us / m, self.dy_map_m, axis=0)
        )
        f_cor = 2.0 * 7.2921159e-5 * np.sin(np.radians(self.lat_2d))
        eta = zeta + f_cor
        adv = -m * (
            us * np.gradient(eta, self.dx_map_m, axis=1)
            + vs * np.gradient(eta, self.dy_map_m, axis=0)
        )
        out = (adv * 1e9).astype(np.float32)
        if bad is not None:
            out = np.where(bad, np.nan, out).astype(np.float32)
        return out

    def conformal_scalar_advection(
        self,
        u_map: np.ndarray,
        v_map: np.ndarray,
        scalar: np.ndarray,
        smooth_km: float | None = None,
    ) -> np.ndarray:
        """Exact horizontal advection `-V · grad(scalar)` (units/s) on this conformal grid (NaN-safe)."""
        u64, bad_u = self._edt_fill_nans(np.asarray(u_map, dtype=np.float64))
        v64, bad_v = self._edt_fill_nans(np.asarray(v_map, dtype=np.float64))
        s64, bad_s = self._edt_fill_nans(np.asarray(scalar, dtype=np.float64))
        bad = None
        for b in (bad_u, bad_v, bad_s):
            if b is not None:
                bad = b if bad is None else (bad | b)
        if smooth_km is not None and smooth_km > 0.0:
            sig = (max(0.75, smooth_km / self.dy_km), max(0.75, smooth_km / self.dx_km))
            u64 = gaussian_filter(u64, sigma=sig)
            v64 = gaussian_filter(v64, sigma=sig)
            s64 = gaussian_filter(s64, sigma=sig)
        m = self.map_scale_2d
        adv = -m * (
            u64 * np.gradient(s64, self.dx_map_m, axis=1)
            + v64 * np.gradient(s64, self.dy_map_m, axis=0)
        )
        out = adv.astype(np.float32)
        if bad is not None:
            out = np.where(bad, np.nan, out).astype(np.float32)
        return out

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
        phi = 2.0 * np.arctan(np.power((EARTH_R_KM * self.F) / np.maximum(rho, 1e-6), 1.0 / self.n)) - (math.pi / 2.0)
        lam = self.lon0 + theta / self.n
        return (np.degrees(lam) + 180.0) % 360.0 - 180.0, np.degrees(phi)

    def reproject(self, sub_arr: np.ndarray, order: int = 3, non_negative: bool = False) -> np.ndarray:
        arr = np.asarray(sub_arr, dtype=np.float32)
        coords = [self.row_sub, self.col_sub]
        if np.isnan(arr).any():
            finite = np.isfinite(arr)
            if not np.any(finite):
                return np.full((self.grid_ny, self.grid_nx), np.nan, dtype=np.float32)
            num = map_coordinates(np.where(finite, arr, 0.0).astype(np.float32), coords, order=1, mode="nearest")
            den = map_coordinates(finite.astype(np.float32), coords, order=1, mode="nearest")
            out = np.where(den >= 0.5, num / np.maximum(den, np.float32(1e-6)), np.float32(np.nan))
        else:
            out = map_coordinates(arr, coords, order=order, mode="nearest")
        if non_negative:
            out = np.where(np.isnan(out), np.nan, np.maximum(out, 0.0))
        return out.astype(np.float32)

    def rotate_vectors(self, u_field: np.ndarray, v_field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cos_t = np.cos(self.rot_angle_rad)
        sin_t = np.sin(self.rot_angle_rad)
        u_map = u_field * cos_t - v_field * sin_t
        v_map = u_field * sin_t + v_field * cos_t
        return u_map.astype(np.float32), v_map.astype(np.float32)

    def _split_projected_coords(
        self, arr: np.ndarray, pad: float, jump_thresh: float, lon_range: tuple[float, float], lat_range: tuple[float, float],
    ) -> list[np.ndarray]:
        if arr.ndim != 2 or len(arr) < 2:
            return []
        if arr[:, 1].max() < lat_range[0] or arr[:, 1].min() > lat_range[1]:
            return []
        if arr[:, 0].max() < lon_range[0] or arr[:, 0].min() > lon_range[1]:
            return []
        x, y = self.forward(arr[:, 0], arr[:, 1])
        in_box = (x >= self.x_min - pad) & (x <= self.x_max + pad) & (y >= self.y_min - pad) & (y <= self.y_max + pad)
        if not np.any(in_box):
            return []
        jumps = np.hypot(np.diff(x), np.diff(y)) > jump_thresh
        if np.any(jumps):
            idxs = np.where(jumps)[0] + 1
            return [np.column_stack([sx, sy]) for sx, sy in zip(np.split(x, idxs), np.split(y, idxs)) if len(sx) >= 2]
        return [np.column_stack([x, y])]

    def _build_graticules(self, pad: float, jump_thresh: float, lat_step: int, lon_step: int) -> list[np.ndarray]:
        segs: list[np.ndarray] = []

        def _clip_split(x: np.ndarray, y: np.ndarray) -> None:
            in_box = (
                (x >= self.x_min - pad) & (x <= self.x_max + pad)
                & (y >= self.y_min - pad) & (y <= self.y_max + pad)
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

        lon_samples = np.arange(-60.0, 80.5, 0.5)
        for lat_val in range(20, 82, lat_step):
            x, y = self.forward(lon_samples, np.full_like(lon_samples, float(lat_val)))
            _clip_split(x, y)

        lat_samples = np.arange(18.0, 82.5, 0.5)
        for lon_val in range(-60, 82, lon_step):
            x, y = self.forward(np.full_like(lat_samples, float(lon_val)), lat_samples)
            _clip_split(x, y)
        return segs

    def _load_lines(
        self, path: Path, pad: float, jump_thresh: float, lon_range: tuple[float, float], lat_range: tuple[float, float],
    ) -> list[np.ndarray]:
        gj = json.loads(path.read_text(encoding="utf-8"))
        segs: list[np.ndarray] = []
        for feat in gj["features"]:
            geom = feat.get("geometry")
            if not geom:
                continue
            gt = geom["type"]
            lines = [geom["coordinates"]] if gt == "LineString" else (geom["coordinates"] if gt == "MultiLineString" else [])
            for coords in lines:
                arr = np.asarray(coords, dtype=np.float64)
                segs.extend(self._split_projected_coords(arr, pad, jump_thresh, lon_range, lat_range))
        return segs

    def _load_polygon_outlines(
        self, path: Path, pad: float, jump_thresh: float, lon_range: tuple[float, float], lat_range: tuple[float, float],
    ) -> list[np.ndarray]:
        gj = json.loads(path.read_text(encoding="utf-8"))
        segs: list[np.ndarray] = []
        for feat in gj.get("features", []):
            geom = feat.get("geometry")
            if not geom:
                continue
            gt = geom["type"]
            rings = (
                [geom["coordinates"][0]]
                if gt == "Polygon"
                else ([p[0] for p in geom["coordinates"]] if gt == "MultiPolygon" else [])
            )
            for ring in rings:
                arr = np.asarray(ring, dtype=np.float64)
                segs.extend(self._split_projected_coords(arr, pad, jump_thresh, lon_range, lat_range))
        return segs

    def _project_polygon_ring(
        self, ring: list, pad: float, jump_thresh: float, lon_range: tuple[float, float], lat_range: tuple[float, float],
    ) -> np.ndarray | None:
        arr = np.asarray(ring, dtype=np.float64)
        if arr.ndim != 2 or len(arr) < 3:
            return None
        if arr[:, 1].max() < lat_range[0] or arr[:, 1].min() > lat_range[1]:
            return None
        if arr[:, 0].max() < lon_range[0] or arr[:, 0].min() > lon_range[1]:
            return None
        x, y = self.forward(arr[:, 0], arr[:, 1])
        in_box = (x >= self.x_min - pad) & (x <= self.x_max + pad) & (y >= self.y_min - pad) & (y <= self.y_max + pad)
        if np.any(in_box) and np.hypot(np.diff(x), np.diff(y)).max() < jump_thresh:
            return np.column_stack([x, y])
        return None

    def _load_polygons_with_holes(
        self, path: Path, pad: float, jump_thresh: float, lon_range: tuple[float, float], lat_range: tuple[float, float],
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Load exterior polygon rings and interior holes (e.g. Caspian Sea in Natural Earth land)."""
        gj = json.loads(path.read_text(encoding="utf-8"))
        polys: list[np.ndarray] = []
        holes: list[np.ndarray] = []
        for feat in gj["features"]:
            geom = feat.get("geometry")
            if not geom:
                continue
            gt = geom["type"]
            poly_list = (
                [geom["coordinates"]] if gt == "Polygon"
                else (geom["coordinates"] if gt == "MultiPolygon" else [])
            )
            for poly in poly_list:
                if not poly:
                    continue
                ext_p = self._project_polygon_ring(poly[0], pad, jump_thresh, lon_range, lat_range)
                if ext_p is not None:
                    polys.append(ext_p)
                for hole_ring in poly[1:]:
                    hole_p = self._project_polygon_ring(hole_ring, pad, jump_thresh, lon_range, lat_range)
                    if hole_p is not None:
                        holes.append(hole_p)
        return polys, holes

    def _load_polygons(
        self, path: Path, pad: float, jump_thresh: float, lon_range: tuple[float, float], lat_range: tuple[float, float],
    ) -> list[np.ndarray]:
        polys, _ = self._load_polygons_with_holes(path, pad, jump_thresh, lon_range, lat_range)
        return polys


class EuropeLCCProjector(BaseIconEuProjector):
    """Europe Zoom LCC (`europe_zoom`, 1600x1450 px, 2 hPa MSLP)."""

    view_name = "europe_zoom"
    domain_badge = "EUROPE ZOOM"
    subgrid_name = "eu"
    sub_lat0, sub_lon0 = EU_LAT0, EU_LON0
    sub_ny, sub_nx = EU_NY, EU_NX
    lon0_deg, lat0_deg, lat1_deg, lat2_deg = 15.0, 48.0, 35.0, 60.0
    x_min, x_max = -2650.0, 2550.0
    y_min, y_max = -1950.0, 1950.0
    grid_nx, grid_ny = 960, 720
    mslp_major_step = 4
    mslp_minor_step = 2
    mslp_adaptive_1hpa = False
    hl_nbr = 109
    hl_min_sep = 130.0
    hl_prominence = 1.5
    hl_h_min = 1018.0
    hl_l_max = 1012.0
    hl_margin_x = 36
    hl_margin_y = 28
    hl_dy_letter = 42.0
    hl_dy_val = -82.0

    def __init__(self, include_prefectures: bool = True) -> None:
        self._init_lcc(
            EU_COASTLINE_PATH, EU_BORDERS_PATH, EU_LAND_PATH,
            EU_LAKES_PATH if EU_LAKES_PATH.exists() else None, None, None,
            lon_range=(-95.0, 95.0), lat_range=(12.0, 82.0),
            grat_lat_step=10, grat_lon_step=20, pad=260.0, jump_thresh=1200.0,
        )


class GreeceLCCProjector(BaseIconEuProjector):
    """Greece High-Res Zoom LCC (`greece_zoom`, 1600x1450 px, 1 hPa MSLP, 1:10m vectors)."""

    view_name = "greece_zoom"
    domain_badge = "GREECE"
    subgrid_name = "gr"
    sub_lat0, sub_lon0 = GR_LAT0, GR_LON0
    sub_ny, sub_nx = GR_NY, GR_NX
    lon0_deg, lat0_deg, lat1_deg, lat2_deg = 23.7, 38.4, 35.0, 41.5
    x_min, x_max = -680.0, 680.0
    y_min, y_max = -525.0, 525.0
    grid_nx, grid_ny = 680, 525
    mslp_major_step = 2
    mslp_minor_step = 1
    mslp_adaptive_1hpa = False
    hl_nbr = 95
    hl_min_sep = 115.0
    hl_prominence = 0.8
    hl_h_min = 1015.0
    hl_l_max = 1014.0
    hl_margin_x = 30
    hl_margin_y = 24
    hl_dy_letter = 12.0
    hl_dy_val = -22.0

    def __init__(self, include_prefectures: bool = True) -> None:
        self._init_lcc(
            GR_COASTLINE_PATH, GR_BORDERS_PATH, GR_LAND_PATH, GR_LAKES_PATH, GR_RIVERS_PATH,
            GR_PREFECTURES_PATH if include_prefectures else None,
            lon_range=(12.0, 35.0), lat_range=(31.0, 46.0),
            grat_lat_step=2, grat_lon_step=2, pad=90.0, jump_thresh=400.0,
        )


class NorthGreeceLCCProjector(BaseIconEuProjector):
    """Northern Greece Kavala-Drama HD LCC (`north_greece_zoom`, 1600x1450 px, 1 hPa MSLP, 1:10m vectors)."""

    view_name = "north_greece_zoom"
    domain_badge = "N. GREECE · KAVALA-DRAMA"
    subgrid_name = "gr"
    sub_lat0, sub_lon0 = GR_LAT0, GR_LON0
    sub_ny, sub_nx = GR_NY, GR_NX
    lon0_deg, lat0_deg, lat1_deg, lat2_deg = 24.15, 40.95, 39.8, 42.0
    x_min, x_max = -264.0, 264.0
    y_min, y_max = -198.0, 198.0
    grid_nx, grid_ny = 560, 420
    mslp_major_step = 2
    mslp_minor_step = 1
    mslp_adaptive_1hpa = True
    hl_nbr = 95
    hl_min_sep = 110.0
    hl_prominence = 0.5
    hl_h_min = 1014.0
    hl_l_max = 1015.0
    hl_margin_x = 30
    hl_margin_y = 24
    hl_dy_letter = 9.0
    hl_dy_val = -14.0

    def __init__(self, include_prefectures: bool = True) -> None:
        self._init_lcc(
            GR_COASTLINE_PATH, GR_BORDERS_PATH, GR_LAND_PATH, GR_LAKES_PATH, GR_RIVERS_PATH,
            GR_PREFECTURES_PATH if include_prefectures else None,
            lon_range=(18.5, 29.0), lat_range=(37.5, 44.5),
            grat_lat_step=1, grat_lon_step=1, pad=55.0, jump_thresh=200.0,
        )


def build_projectors(view_arg: str, include_prefectures: bool = True) -> dict[str, BaseIconEuProjector]:
    normalized = "all" if view_arg == "both" else view_arg
    if normalized == "euro_atlantic":
        raise ValueError(
            "euro_atlantic is omitted for ICON-EU: native domain (~25-71N, -25..64E) covers only ~53.7% of Euro-Atlantic."
        )
    projectors: dict[str, BaseIconEuProjector] = {}
    if normalized in ("all", "europe_zoom"):
        projectors["europe_zoom"] = EuropeLCCProjector(include_prefectures=include_prefectures)
    if normalized in ("all", "greece_zoom"):
        projectors["greece_zoom"] = GreeceLCCProjector(include_prefectures=include_prefectures)
    if normalized in ("all", "north_greece_zoom"):
        projectors["north_greece_zoom"] = NorthGreeceLCCProjector(include_prefectures=include_prefectures)
    if not projectors:
        raise ValueError(f"Unsupported view argument: {view_arg}")
    return projectors


# ---------------------------------------------------------------------------
# Subgrid Field Reprojection
# ---------------------------------------------------------------------------
def _reproject_masked(
    proj: BaseIconEuProjector,
    sub_arr: np.ndarray,
    order: int = 1,
    non_negative: bool = False,
    clip_min: float | None = None,
    clip_max: float | None = None,
) -> np.ndarray:
    """Reproject a field containing NaNs cleanly using finite-weight normalized interpolation."""
    nan_m = ~np.isfinite(sub_arr)
    if np.all(nan_m):
        return np.full((proj.grid_ny, proj.grid_nx), np.nan, dtype=np.float32)

    out = proj.reproject(sub_arr, order=order, non_negative=non_negative)
    if clip_min is not None or clip_max is not None:
        out = np.where(
            np.isfinite(out),
            np.clip(out, clip_min if clip_min is not None else -np.inf, clip_max if clip_max is not None else np.inf),
            np.nan,
        )
    return out.astype(np.float32)


def _build_native_fill_indices(mask: np.ndarray) -> np.ndarray | None:
    """Return nearest-valid index map (`distance_transform_edt`) for a native subgrid mask, or None if trivial."""
    if not np.any(mask) or np.all(mask):
        return None
    _, idxs = distance_transform_edt(mask, return_distances=True, return_indices=True)
    return idxs


def _apply_native_fill(
    arr: np.ndarray, idxs: np.ndarray | None, outside_mask: np.ndarray | None = None,
) -> np.ndarray:
    if idxs is None:
        return arr
    filled = np.asarray(arr[idxs[0], idxs[1]], dtype=np.float32)
    if outside_mask is not None and np.any(outside_mask):
        return np.where(outside_mask, np.float32(np.nan), filled).astype(np.float32)
    return filled


def project_icon_fields(
    proj: BaseIconEuProjector,
    sub_fields: dict[str, np.ndarray],
    needed_keys: set[str] | frozenset[str] | None = None,
) -> dict[str, np.ndarray]:
    """Reproject requested native ICON-EU subgrid arrays (or all available when `needed_keys is None`)."""
    def _want(k: str) -> bool:
        return (k in sub_fields) and (needed_keys is None or k in needed_keys)

    dom_out_850: np.ndarray | None = None
    ug850_idxs: np.ndarray | None = None
    has_ug850 = _want("orog_m") and _want("z850_dam")
    if has_ug850:
        dom_out_850 = (~np.isfinite(sub_fields["orog_m"])) | (~np.isfinite(sub_fields["z850_dam"]))
        ug850_nat = (~dom_out_850) & (sub_fields["orog_m"] > (sub_fields["z850_dam"] * np.float32(10.0)))
        if np.any(ug850_nat):
            ug850_idxs = _build_native_fill_indices(ug850_nat | dom_out_850)

    dom_out_700: np.ndarray | None = None
    ug700_idxs: np.ndarray | None = None
    has_ug700 = _want("orog_m") and _want("z700_dam")
    if has_ug700:
        dom_out_700 = (~np.isfinite(sub_fields["orog_m"])) | (~np.isfinite(sub_fields["z700_dam"]))
        ug700_nat = (~dom_out_700) & (sub_fields["orog_m"] > (sub_fields["z700_dam"] * np.float32(10.0)))
        if np.any(ug700_nat):
            ug700_idxs = _build_native_fill_indices(ug700_nat | dom_out_700)

    fields: dict[str, np.ndarray] = {}
    for ref_k in (
        "orog_m", "mslp_hpa", "z500_dam", "z850_dam", "z925_dam", "t850_c", "t925_c",
        "t2m_c", "mlcape_jkg", "swe_mm", "u10", "u300", "u500", "u850", "u700",
        "u_mean_850_500", "shear01_u", "shear03_u", "shear06_u",
        "cloud_total_pct", "cloud_low_pct", "cloud_mid_pct", "cloud_high_pct",
        "fog_pct", "vis_km", "vis_dry_km", "lpi_con_max_jkg",
        "rh2m_pct", "rh500_pct", "rh_850_500_pct", "precip_mm", "accum_precip_mm",
        "precip_24h_mm", "solar_wm2", "gust6h_kmh", "zfreeze_m", "mslp_tend3h_hpa",
        "dswe_24h_mm", "thick_850_1000_m", "thick_925_1000_m",
    ):
        if ref_k in sub_fields:
            ref_arr = sub_fields[ref_k]
            if not np.all(np.isfinite(ref_arr)):
                fields["domain_valid"] = proj.reproject(np.isfinite(ref_arr).astype(np.float32), order=1)
            break

    if has_ug850:
        diff850 = (sub_fields["orog_m"].astype(np.float32) - sub_fields["z850_dam"].astype(np.float32) * np.float32(10.0))
        fields["below_850_m"] = proj.reproject(diff850, order=1)
    if has_ug700:
        diff700 = (sub_fields["orog_m"].astype(np.float32) - sub_fields["z700_dam"].astype(np.float32) * np.float32(10.0))
        fields["below_700_m"] = proj.reproject(diff700, order=1)

    for key in (
        "z500_dam", "z700_dam", "z850_dam", "z925_dam",
        "thick_850_1000_m", "thick_925_1000_m",
        "mslp_hpa", "t850_c", "t925_c", "t2m_c", "tw2m_c", "td2m_c",
        "theta_e850_c", "vort850_1e5", "vort700_1e5", "vort500_1e5",
        "lapse_700_500_ckm", "lapse_850_500_ckm",
        "tadv850_kh", "pva500_1e9", "mslp_tend3h_hpa",
    ):
        if _want(key):
            src = sub_fields[key]
            if key in ("theta_e850_c", "lapse_850_500_ckm", "vort850_1e5", "tadv850_kh") and ug850_idxs is not None:
                src = _apply_native_fill(src, ug850_idxs, dom_out_850)
            elif key in ("lapse_700_500_ckm", "vort700_1e5") and ug700_idxs is not None:
                src = _apply_native_fill(src, ug700_idxs, dom_out_700)
            fields[key] = proj.reproject(src, order=3)

    if has_ug850 and _want("t850_c"):
        fields["t850_free_c"] = (
            proj.reproject(_apply_native_fill(sub_fields["t850_c"], ug850_idxs, dom_out_850), order=3)
            if ug850_idxs is not None
            else fields["t850_c"]
        )

    if "tw2m_c" in fields and "t2m_c" in fields:
        fields["tw2m_c"] = np.minimum(fields["tw2m_c"], fields["t2m_c"]).astype(np.float32)
    if "td2m_c" in fields:
        if "tw2m_c" in fields:
            fields["td2m_c"] = np.minimum(fields["td2m_c"], fields["tw2m_c"]).astype(np.float32)
        elif "t2m_c" in fields:
            fields["td2m_c"] = np.minimum(fields["td2m_c"], fields["t2m_c"]).astype(np.float32)

    for key in ("precip_mm", "gust6h_kmh", "zfreeze_m", "zwbz_m", "mlcape_jkg"):
        if _want(key):
            fields[key] = proj.reproject(sub_fields[key], order=1, non_negative=True)

    if "zwbz_m" in fields and "zfreeze_m" in fields:
        fields["zwbz_m"] = np.minimum(fields["zwbz_m"], fields["zfreeze_m"]).astype(np.float32)

    if _want("orog_m"):
        fields["orog_m"] = proj.reproject(sub_fields["orog_m"], order=0, non_negative=True)

    for key in ("rh850_pct", "rh700_pct", "rh500_pct", "rh_850_500_pct"):
        if _want(key):
            src = sub_fields[key]
            if key == "rh850_pct" and ug850_idxs is not None:
                src = _apply_native_fill(src, ug850_idxs, dom_out_850)
            elif key == "rh700_pct" and ug700_idxs is not None:
                src = _apply_native_fill(src, ug700_idxs, dom_out_700)
            fields[key] = _reproject_masked(proj, src, order=3, clip_min=0.0, clip_max=100.0)

    for key in ("rh2m_pct", "cloud_total_pct", "cloud_low_pct", "cloud_mid_pct", "cloud_high_pct", "fog_pct"):
        if _want(key):
            fields[key] = _reproject_masked(proj, sub_fields[key], order=1, non_negative=True, clip_min=0.0, clip_max=100.0)

    for key in ("ww_fog_frac", "ww_rime_fog_frac"):
        if _want(key):
            fields[key] = _reproject_masked(proj, sub_fields[key], order=1, non_negative=True, clip_min=0.0, clip_max=1.0)

    if _want("vis_km"):
        fields["vis_km"] = _reproject_masked(proj, sub_fields["vis_km"], order=1, non_negative=True, clip_min=0.05, clip_max=50.0)
    elif _want("vis_dry_km"):
        fields["vis_km"] = _reproject_masked(proj, sub_fields["vis_dry_km"], order=1, non_negative=True, clip_min=0.05, clip_max=50.0)

    if _want("htop_con_km"):
        fields["htop_con_km"] = _reproject_masked(proj, sub_fields["htop_con_km"], order=1, non_negative=True)

    if _want("lpi_con_max_jkg"):
        fields["lpi_con_max_jkg"] = proj.reproject(sub_fields["lpi_con_max_jkg"], order=1, non_negative=True)

    for key in ("swe_mm", "solar_wm2", "accum_precip_mm", "precip_24h_mm"):
        if _want(key):
            fields[key] = proj.reproject(sub_fields[key], order=1, non_negative=True)

    if _want("dswe_24h_mm"):
        fields["dswe_24h_mm"] = proj.reproject(sub_fields["dswe_24h_mm"], order=1, non_negative=False)

    if _want("mlcin_jkg"):
        fields["mlcin_jkg"] = _reproject_masked(proj, sub_fields["mlcin_jkg"], order=1, clip_max=0.0)

    for key in ("vv850_cms", "vv700_cms", "vv500_cms"):
        if _want(key):
            src = sub_fields[key]
            if key == "vv850_cms" and ug850_idxs is not None:
                src = _apply_native_fill(src, ug850_idxs, dom_out_850)
            elif key == "vv700_cms" and ug700_idxs is not None:
                src = _apply_native_fill(src, ug700_idxs, dom_out_700)
            fields[key] = _reproject_masked(proj, src, order=1)

    vector_specs = (
        ("u10", "v10", "u10_map", "v10_map", "wspd10_kmh", 3.6),
        ("u300", "v300", "u300_map", "v300_map", "wspd300_kmh", 3.6),
        ("u500", "v500", "u500_map", "v500_map", "wspd500_kmh", 3.6),
        ("u700", "v700", "u700_map", "v700_map", "wspd700_kmh", 3.6),
        ("u850", "v850", "u850_map", "v850_map", "wspd850_kmh", 3.6),
        ("u_mean_850_500", "v_mean_850_500", "umean_850_500_map", "vmean_850_500_map", "wspd_mean_850_500_kmh", 3.6),
        ("shear01_u", "shear01_v", "ushear01_map", "vshear01_map", "shear01_ms", 1.0),
        ("shear03_u", "shear03_v", "ushear03_map", "vshear03_map", "shear03_ms", 1.0),
        ("shear06_u", "shear06_v", "ushear06_map", "vshear06_map", "shear06_ms", 1.0),
    )
    for uk, vk, umk, vmk, spk, scale in vector_specs:
        if _want(uk) and _want(vk):
            u_src, v_src = sub_fields[uk], sub_fields[vk]
            if uk == "u850" and ug850_idxs is not None:
                u_src = _apply_native_fill(u_src, ug850_idxs, dom_out_850)
                v_src = _apply_native_fill(v_src, ug850_idxs, dom_out_850)
            elif uk == "u700" and ug700_idxs is not None:
                u_src = _apply_native_fill(u_src, ug700_idxs, dom_out_700)
                v_src = _apply_native_fill(v_src, ug700_idxs, dom_out_700)
            up = proj.reproject(u_src, order=3)
            vp = proj.reproject(v_src, order=3)
            ur, vr = proj.rotate_vectors(up, vp)
            fields[umk] = ur
            fields[vmk] = vr
            fields[spk] = (np.hypot(ur, vr).astype(np.float32) * scale).astype(np.float32)

    return fields


BaseUkmoProjector = BaseIconEuProjector
project_ukmo_fields = project_icon_fields
