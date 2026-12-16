#!/usr/bin/env python3
"""
Unit & Synthetic End-to-End Tests for DWD ICON-EU (~6.5 km) Package & Pipeline.
"""

import datetime as dt
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from generate_icon_eu_gallery import (
    ALL_PL_LEVELS_HPA,
    FREEZE_LEVELS_HPA,
    VV_LEVELS_HPA,
    _fill_invalid_for_math,
    apply_precip_visibility_km,
    compute_6h_max_gust_kmh,
    compute_deaccum_solar_wm2,
    compute_dry_visibility_km,
    compute_freezing_level_m,
    compute_relative_vorticity_1e5,
    compute_shear_agl_uv,
    compute_vv_cms_masked,
    compute_wet_bulb_zero_m,
    q_from_t_rh,
)
from icon_eu import (
    ALL_CYCLES,
    ALL_SLUGS,
    EU_LAT0,
    EU_NX,
    EU_NY,
    GR_LAT0,
    GR_NX,
    GR_NY,
    RENDERER_REGISTRY,
    IconEuRemapper,
    MapTemplateCache,
    build_projectors,
    can_render_slug,
    default_icon_eu_fhrs,
    precip_period_for_fhr,
    project_icon_fields,
    render_topography,
    solar_window_for_fhr,
    write_icon_eu_manifest,
)


def _make_synthetic_subgrid(ny: int, nx: int, lat0: float, sw_nan_corner: bool = False) -> dict[str, np.ndarray]:
    y_norm = np.linspace(0.0, 1.0, ny, dtype=np.float32)[:, None]
    x_norm = np.linspace(0.0, 1.0, nx, dtype=np.float32)[None, :]
    xx_2d, yy_2d = np.broadcast_to(x_norm, (ny, nx)), np.broadcast_to(y_norm, (ny, nx))

    orog = (400.0 + 900.0 * np.exp(-((yy_2d - 0.55) ** 2 + (xx_2d - 0.50) ** 2) / 0.05)).astype(np.float32)
    orog = np.where((yy_2d < 0.25) & (xx_2d < 0.35), 0.0, orog).astype(np.float32)
    z500 = (560.0 - 20.0 * yy_2d + 6.0 * np.sin(2.0 * np.pi * xx_2d)).astype(np.float32)
    z700 = (302.0 - 10.0 * yy_2d + 3.0 * np.sin(2.0 * np.pi * xx_2d)).astype(np.float32)
    z850 = (146.0 - 6.0 * yy_2d + 2.0 * np.cos(2.0 * np.pi * xx_2d)).astype(np.float32)
    z925 = (76.0 - 4.0 * yy_2d + 1.5 * np.sin(2.0 * np.pi * xx_2d)).astype(np.float32)
    mslp = (1014.0 - 12.0 * np.exp(-((yy_2d - 0.45) ** 2 + (xx_2d - 0.45) ** 2) / 0.04) + 8.0 * yy_2d).astype(np.float32)
    t2m = (14.0 - 12.0 * yy_2d - 0.005 * orog + 3.0 * np.cos(2.0 * np.pi * xx_2d)).astype(np.float32)
    tw2m = (t2m - 2.5).astype(np.float32)
    td2m = (t2m - 4.5).astype(np.float32)
    u10 = (6.0 * np.cos(np.pi * yy_2d)).astype(np.float32)
    v10 = (5.0 * np.sin(2.0 * np.pi * xx_2d)).astype(np.float32)

    mlcin = np.where(xx_2d > 0.4, -45.0 - 80.0 * xx_2d, np.nan).astype(np.float32)
    vv700 = np.where(orog > 2800.0, np.nan, 4.0 * np.sin(2.0 * np.pi * xx_2d)).astype(np.float32)

    data: dict[str, np.ndarray] = {
        "orog_m": orog,
        "z500_dam": z500,
        "z700_dam": z700,
        "z850_dam": z850,
        "z925_dam": z925,
        "thick_850_1000_m": (1360.0 - 90.0 * yy_2d).astype(np.float32),
        "thick_925_1000_m": (660.0 - 45.0 * yy_2d).astype(np.float32),
        "mslp_hpa": mslp,
        "t850_c": (6.0 - 10.0 * yy_2d).astype(np.float32),
        "t925_c": (10.0 - 11.0 * yy_2d).astype(np.float32),
        "t2m_c": t2m,
        "tw2m_c": tw2m,
        "td2m_c": td2m,
        "rh2m_pct": (65.0 + 25.0 * np.sin(np.pi * yy_2d)).astype(np.float32),
        "u10": u10,
        "v10": v10,
        "gust6h_kmh": (35.0 + 40.0 * xx_2d).astype(np.float32),
        "u300": (28.0 * np.ones_like(xx_2d)).astype(np.float32),
        "v300": (12.0 * np.sin(2.0 * np.pi * xx_2d)).astype(np.float32),
        "u500": (18.0 * np.ones_like(xx_2d)).astype(np.float32),
        "v500": (8.0 * np.sin(2.0 * np.pi * xx_2d)).astype(np.float32),
        "u700": (12.0 * np.ones_like(xx_2d)).astype(np.float32),
        "v700": (5.0 * np.sin(2.0 * np.pi * xx_2d)).astype(np.float32),
        "u850": (9.0 * np.ones_like(xx_2d)).astype(np.float32),
        "v850": (4.0 * np.sin(2.0 * np.pi * xx_2d)).astype(np.float32),
        "zfreeze_m": np.clip(2600.0 - 1400.0 * yy_2d, 0.0, 5000.0).astype(np.float32),
        "zwbz_m": np.clip(2200.0 - 1400.0 * yy_2d, 0.0, 5000.0).astype(np.float32),
        "rh850_pct": (60.0 + 30.0 * xx_2d).astype(np.float32),
        "rh700_pct": (50.0 + 35.0 * yy_2d).astype(np.float32),
        "rh500_pct": (35.0 + 40.0 * xx_2d).astype(np.float32),
        "rh_850_500_pct": (50.0 + 30.0 * xx_2d).astype(np.float32),
        "mlcape_jkg": (800.0 * np.exp(-((yy_2d - 0.4) ** 2 + (xx_2d - 0.6) ** 2) / 0.08)).astype(np.float32),
        "mlcin_jkg": mlcin,
        "theta_e850_c": (36.0 - 18.0 * yy_2d + 6.0 * xx_2d).astype(np.float32),
        "vort850_1e5": (8.0 * np.cos(2.0 * np.pi * xx_2d)).astype(np.float32),
        "vort700_1e5": (10.0 * np.cos(2.0 * np.pi * xx_2d)).astype(np.float32),
        "vort500_1e5": (14.0 * np.cos(2.0 * np.pi * xx_2d)).astype(np.float32),
        "u_mean_850_500": (13.0 * np.ones_like(xx_2d)).astype(np.float32),
        "v_mean_850_500": (6.0 * np.sin(2.0 * np.pi * xx_2d)).astype(np.float32),
        "shear01_u": (7.0 * xx_2d).astype(np.float32),
        "shear01_v": (5.0 * yy_2d).astype(np.float32),
        "shear03_u": (12.0 * xx_2d).astype(np.float32),
        "shear03_v": (8.0 * yy_2d).astype(np.float32),
        "shear06_u": (18.0 * xx_2d).astype(np.float32),
        "shear06_v": (12.0 * yy_2d).astype(np.float32),
        "lapse_700_500_ckm": (5.5 + 2.5 * xx_2d).astype(np.float32),
        "lapse_850_500_ckm": (5.8 + 2.2 * xx_2d).astype(np.float32),
        "tadv850_kh": (1.8 * np.sin(2.0 * np.pi * xx_2d)).astype(np.float32),
        "pva500_1e9": (4.0 * np.sin(2.0 * np.pi * xx_2d)).astype(np.float32),
        "mslp_tend3h_hpa": (-4.5 * np.cos(2.0 * np.pi * xx_2d)).astype(np.float32),
        "cloud_total_pct": (80.0 * xx_2d).astype(np.float32),
        "cloud_low_pct": (60.0 * yy_2d).astype(np.float32),
        "cloud_mid_pct": (50.0 * xx_2d).astype(np.float32),
        "cloud_high_pct": (70.0 * yy_2d).astype(np.float32),
        "fog_pct": np.clip(95.0 * np.exp(-((yy_2d - 0.5) ** 2 + (xx_2d - 0.5) ** 2) / 0.03), 0.0, 100.0).astype(np.float32),
        "ww_fog_frac": np.where(((yy_2d - 0.5) ** 2 + (xx_2d - 0.5) ** 2) < 0.02, 1.0, 0.0).astype(np.float32),
        "ww_rime_fog_frac": np.where(((yy_2d - 0.52) ** 2 + (xx_2d - 0.52) ** 2) < 0.006, 1.0, 0.0).astype(np.float32),
        "vis_km": np.clip(0.35 + 28.0 * np.hypot(yy_2d - 0.5, xx_2d - 0.5), 0.1, 45.0).astype(np.float32),
        "htop_con_km": np.where(xx_2d > 0.45, 2.5 + 8.5 * yy_2d, np.nan).astype(np.float32),
        "lpi_con_max_jkg": (25.0 * np.exp(-((yy_2d - 0.45) ** 2 + (xx_2d - 0.60) ** 2) / 0.02)).astype(np.float32),
        "vv850_cms": (2.5 * np.sin(2.0 * np.pi * xx_2d)).astype(np.float32),
        "vv700_cms": vv700,
        "vv500_cms": (4.0 * np.sin(2.0 * np.pi * xx_2d)).astype(np.float32),
        "swe_mm": np.where(orog > 700.0, 25.0, 0.0).astype(np.float32),
        "dswe_24h_mm": np.where(orog > 700.0, 6.0, -1.0).astype(np.float32),
        "solar_wm2": (480.0 * (1.0 - 0.5 * xx_2d)).astype(np.float32),
        "precip_mm": (14.0 * np.exp(-((yy_2d - 0.4) ** 2 + (xx_2d - 0.5) ** 2) / 0.04)).astype(np.float32),
        "accum_precip_mm": (42.0 * np.exp(-((yy_2d - 0.4) ** 2 + (xx_2d - 0.5) ** 2) / 0.05)).astype(np.float32),
        "precip_24h_mm": (28.0 * np.exp(-((yy_2d - 0.4) ** 2 + (xx_2d - 0.5) ** 2) / 0.05)).astype(np.float32),
    }
    if sw_nan_corner:
        # Simulate ICON-EU SW ocean corner outside domain convex hull (SW europe_zoom starts near x=0.17)
        corner = (yy_2d < 0.16) & (xx_2d < 0.24)
        for k, arr in data.items():
            data[k] = np.where(corner, np.nan, arr).astype(np.float32)
    return data


class TestIconEuPackage(unittest.TestCase):
    def test_slug_inventory_and_ukmo_omissions(self) -> None:
        self.assertEqual(len(ALL_SLUGS), 56)
        self.assertEqual(len(RENDERER_REGISTRY), 55)
        self.assertNotIn("topography", RENDERER_REGISTRY)
        self.assertIn("topography", ALL_SLUGS)
        for added in ("fog", "visibility", "htop_con", "lpi_con_max"):
            self.assertIn(added, ALL_SLUGS)
            self.assertIn(added, RENDERER_REGISTRY)
        for omitted in ("convective_cloud", "cloud_below_1000ft"):
            self.assertNotIn(omitted, ALL_SLUGS)
            self.assertNotIn(omitted, RENDERER_REGISTRY)
        for slug in ALL_SLUGS:
            if slug != "topography":
                self.assertIn(slug, RENDERER_REGISTRY)

    def test_views_reject_euro_atlantic_and_match_ukmo_projections(self) -> None:
        with self.assertRaises(ValueError):
            build_projectors("euro_atlantic", include_prefectures=False)
        projs = build_projectors("all", include_prefectures=False)
        self.assertEqual(list(projs.keys()), ["europe_zoom", "greece_zoom", "north_greece_zoom"])
        self.assertEqual((projs["europe_zoom"].grid_nx, projs["europe_zoom"].grid_ny), (960, 720))
        self.assertEqual((projs["greece_zoom"].grid_nx, projs["greece_zoom"].grid_ny), (680, 525))
        self.assertEqual((projs["north_greece_zoom"].grid_nx, projs["north_greece_zoom"].grid_ny), (560, 420))
        self.assertEqual((projs["europe_zoom"].x_min, projs["europe_zoom"].x_max), (-2650.0, 2550.0))

    def test_four_cycle_schedule_and_windows(self) -> None:
        self.assertEqual(ALL_CYCLES, ("00", "06", "12", "18"))
        expected = list(range(0, 49, 1)) + list(range(51, 121, 3))
        self.assertEqual(len(expected), 73)
        for cyc in ALL_CYCLES:
            fhrs = default_icon_eu_fhrs(cyc)
            self.assertEqual(fhrs, expected)
        self.assertIsNone(precip_period_for_fhr(0))
        self.assertEqual(precip_period_for_fhr(1), 1)
        self.assertEqual(precip_period_for_fhr(48), 1)
        self.assertEqual(precip_period_for_fhr(51), 3)
        self.assertEqual(precip_period_for_fhr(120), 3)
        self.assertIsNone(solar_window_for_fhr(0))
        self.assertEqual(solar_window_for_fhr(1), 1)
        self.assertEqual(solar_window_for_fhr(48), 1)
        self.assertEqual(solar_window_for_fhr(51), 3)

    def test_remapper_roundtrip_and_cin_sentinel_isolation(self) -> None:
        lats, lons = np.meshgrid(np.linspace(34.0, 42.5, 45), np.linspace(16.0, 31.0, 60))
        clat = lats.ravel().astype(np.float32)
        clon = lons.ravel().astype(np.float32)
        rem = IconEuRemapper.build(clon, clat, "gr", max_edge_km=60.0)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "remap.npz"
            rem.save_npz(p)
            rem2 = IconEuRemapper.load_npz(p)
            self.assertEqual(rem2.ny, GR_NY)
            self.assertEqual(rem2.nx, GR_NX)

        # Outside hull at bottom-left corner (lat=32.5, lon=14.5) must be masked NaN
        ones_grid = rem2.remap(np.ones_like(clat), nan_aware=False)
        self.assertTrue(np.isnan(ones_grid[0, 0]))
        self.assertAlmostEqual(float(ones_grid[92, 148]), 1.0, places=4)

        # -999.9 sentinel converted to NaN before nan_aware=True remap must NEVER bleed positive/huge negative values
        cin_raw = np.where(clon > 23.0, 50.0, -999.9).astype(np.float32)
        cin_clean = np.where(cin_raw < -900.0, np.nan, -np.maximum(cin_raw, 0.0)).astype(np.float32)
        cin_grid = rem2.remap(cin_clean, nan_aware=True)
        fin = cin_grid[np.isfinite(cin_grid)]
        self.assertTrue(fin.size > 0)
        self.assertTrue(np.all(fin <= 0.0))
        self.assertTrue(np.all(fin >= -50.1))
        self.assertTrue(np.isnan(cin_grid[92, 40]))  # strictly No-LFC side (~17.0E)

        # HTOP_CON -500 m sentinel converted to NaN before nan_aware=True remap must never bleed negatives
        htop_raw = np.where(clon > 23.0, 6500.0, -500.0).astype(np.float32)
        htop_clean = np.where(htop_raw <= 0.0, np.nan, htop_raw / np.float32(1000.0)).astype(np.float32)
        htop_grid = rem2.remap(htop_clean, nan_aware=True)
        h_fin = htop_grid[np.isfinite(htop_grid)]
        self.assertTrue(h_fin.size > 0)
        self.assertTrue(np.all((h_fin >= 6.4) & (h_fin <= 6.6)))
        self.assertTrue(np.isnan(htop_grid[92, 40]))

        # Categorical WW fog mask converted before remap stays strictly in [0, 1]
        ww_raw = np.where(clon > 23.0, 48.0, 3.0).astype(np.float32)
        ww_fog_grid = np.clip(rem2.remap(np.where((ww_raw == 45.0) | (ww_raw == 48.0), 1.0, 0.0).astype(np.float32)), 0.0, 1.0)
        w_fin = ww_fog_grid[np.isfinite(ww_fog_grid)]
        self.assertTrue(np.all((w_fin >= 0.0) & (w_fin <= 1.0)))
        self.assertAlmostEqual(float(ww_fog_grid[92, 40]), 0.0, places=4)
        self.assertAlmostEqual(float(ww_fog_grid[92, 200]), 1.0, places=4)

    def test_physics_vv_shear_wbz_solar_gust_and_nan_safe_derivs(self) -> None:
        # 1) Hydrostatic VV from RH
        t_vv = np.full((3, 4, 4), 270.0, dtype=np.float32)
        rh_vv = np.full((3, 4, 4), 80.0, dtype=np.float32)
        omega = np.full((3, 4, 4), -1.0, dtype=np.float32)
        z_vv = np.stack([np.full((4, 4), 1500.0), np.full((4, 4), 3000.0), np.full((4, 4), 5600.0)]).astype(np.float32)
        orog = np.full((4, 4), 1800.0, dtype=np.float32)
        q = q_from_t_rh(t_vv[0], rh_vv[0], VV_LEVELS_HPA[0])
        self.assertTrue(np.all((q > 0.0) & (q < 0.02)))
        vv = compute_vv_cms_masked(omega, t_vv, rh_vv, z_vv, orog)
        self.assertTrue(np.all(np.isnan(vv[0])))  # 850 hPa at 1500m < 1800m terrain
        self.assertTrue(np.all(vv[1] > 0.0))       # omega < 0 => upward ascent w > 0

        # 2) Freezing level >= WBZ
        ny, nx = 6, 6
        z_f = np.stack([np.full((ny, nx), 8500.0 - 650.0 * k) for k in range(len(FREEZE_LEVELS_HPA))]).astype(np.float32)
        t_f = np.stack([np.full((ny, nx), 240.0 + 4.5 * k) for k in range(len(FREEZE_LEVELS_HPA))]).astype(np.float32)
        rh_f = np.full_like(t_f, 0.7)
        zf = compute_freezing_level_m(z_f, t_f, np.full((ny, nx), 12.0, dtype=np.float32), np.zeros((ny, nx), dtype=np.float32))
        zwbz, tw2 = compute_wet_bulb_zero_m(
            z_f, t_f, rh_f, np.full((ny, nx), 12.0, dtype=np.float32), np.full((ny, nx), 0.7, dtype=np.float32),
            np.full((ny, nx), 101325.0, dtype=np.float32), np.full((ny, nx), 1013.25, dtype=np.float32),
            np.zeros((ny, nx), dtype=np.float32), zfreeze_m=zf,
        )
        self.assertTrue(np.all(zwbz <= zf))
        self.assertTrue(np.all(tw2 <= 12.0))

        # 3) Shear anchored at 10 m
        z_all = np.stack([np.full((ny, nx), 9500.0 - 650.0 * k) for k in range(len(ALL_PL_LEVELS_HPA))]).astype(np.float32)
        u_all = np.stack([np.full((ny, nx), 30.0 - 2.0 * k) for k in range(len(ALL_PL_LEVELS_HPA))]).astype(np.float32)
        v_all = np.zeros_like(u_all)
        su, sv = compute_shear_agl_uv(z_all, u_all, v_all, np.full((ny, nx), 2.0, dtype=np.float32), np.zeros((ny, nx), dtype=np.float32), np.zeros((ny, nx), dtype=np.float32), 6000.0)
        self.assertTrue(np.all(su > 10.0))

        # 4) Solar de-accumulation: avg(0..51)=200, avg(0..48)=190 => (51*200 - 48*190)/3 = 360 W/m2
        sol = compute_deaccum_solar_wm2(np.array([[200.0]], dtype=np.float32), np.array([[190.0]], dtype=np.float32), 51, 48)
        self.assertAlmostEqual(float(sol[0, 0]), 360.0, places=3)
        sol_1h = compute_deaccum_solar_wm2(np.array([[250.0]], dtype=np.float32), np.array([[0.0]], dtype=np.float32), 1, 0)
        self.assertAlmostEqual(float(sol_1h[0, 0]), 250.0, places=3)

        # 5) 6h rolling max gust
        gusts = [np.array([[20.0 + i]], dtype=np.float32) for i in range(6)]
        self.assertAlmostEqual(float(compute_6h_max_gust_kmh(gusts)[0, 0]), 25.0, places=4)

        # 6) NaN-safe horizontal vorticity/advection with invalid corner
        u = np.full((12, 12), 10.0, dtype=np.float32)
        v = np.linspace(0.0, 5.0, 12, dtype=np.float32)[None, :] * np.ones((12, 1), dtype=np.float32)
        u[:2, :2] = np.nan
        v[:2, :2] = np.nan
        inv = ~np.isfinite(u)
        idx = distance_transform_edt(inv, return_distances=False, return_indices=True)
        vort = np.where(inv, np.nan, compute_relative_vorticity_1e5(_fill_invalid_for_math(u, inv, idx), _fill_invalid_for_math(v, inv, idx), 35.0))
        self.assertTrue(np.isnan(vort[0, 0]))
        self.assertTrue(np.all(np.isfinite(vort[3:, 3:])))

        # 7) Visibility physics: clear air > 25 km, dense QC fog < 0.5 km, snow reduces vis more than equal rain
        vis_clear = compute_dry_visibility_km(
            np.array([[0.0]], dtype=np.float32), np.array([[0.0]], dtype=np.float32),
            np.array([[0.0]], dtype=np.float32), np.array([[50.0]], dtype=np.float32),
            np.array([[15.0]], dtype=np.float32), np.array([[101325.0]], dtype=np.float32),
        )
        self.assertGreater(float(vis_clear[0, 0]), 25.0)
        vis_fog = compute_dry_visibility_km(
            np.array([[1.5e-4]], dtype=np.float32), np.array([[0.0]], dtype=np.float32),
            np.array([[100.0]], dtype=np.float32), np.array([[99.0]], dtype=np.float32),
            np.array([[5.0]], dtype=np.float32), np.array([[101325.0]], dtype=np.float32),
        )
        self.assertLess(float(vis_fog[0, 0]), 0.3)
        vis_rain = apply_precip_visibility_km(vis_clear, np.array([[5.0]], dtype=np.float32), np.array([[10.0]], dtype=np.float32))
        vis_snow = apply_precip_visibility_km(vis_clear, np.array([[5.0]], dtype=np.float32), np.array([[-2.0]], dtype=np.float32))
        self.assertLess(float(vis_rain[0, 0]), float(vis_clear[0, 0]))
        self.assertLess(float(vis_snow[0, 0]), float(vis_rain[0, 0]))
        self.assertLess(float(vis_snow[0, 0]), 1.0)

    def test_can_render_slug_and_render_all_56_greece_and_europe_with_nan_corner(self) -> None:
        projs = build_projectors("all", include_prefectures=False)
        logos = MapTemplateCache()
        init_dt = dt.datetime(2026, 12, 13, 0, tzinfo=dt.timezone.utc)
        valid_dt = init_dt + dt.timedelta(hours=24)

        gr_sub = _make_synthetic_subgrid(GR_NY, GR_NX, GR_LAT0, sw_nan_corner=False)
        eu_sub = _make_synthetic_subgrid(EU_NY, EU_NX, EU_LAT0, sw_nan_corner=True)

        self.assertFalse(can_render_slug("solar", projs["greece_zoom"], gr_sub, 0))
        self.assertTrue(can_render_slug("solar", projs["greece_zoom"], gr_sub, 1))
        self.assertFalse(can_render_slug("gust6h_max", projs["greece_zoom"], gr_sub, 5))
        self.assertTrue(can_render_slug("gust6h_max", projs["greece_zoom"], gr_sub, 6))
        self.assertTrue(can_render_slug("precip_24h", projs["greece_zoom"], gr_sub, 24))

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            for vname, sub in (("greece_zoom", gr_sub), ("europe_zoom", eu_sub)):
                proj = projs[vname]
                pf = project_icon_fields(proj, sub)
                topo_p = out_dir / vname / "topography_f000.png"
                render_topography(proj, logos, pf, init_dt, init_dt, 0, topo_p, img_format="png8")
                self.assertGreater(topo_p.stat().st_size, 1000)

                for slug, fn in RENDERER_REGISTRY.items():
                    self.assertTrue(can_render_slug(slug, proj, sub, 24), f"{slug} should be renderable at f24")
                    p_out = out_dir / vname / f"{slug}_f024.png"
                    fn(proj, logos, pf, init_dt, valid_dt, 24, p_out, "png8", None)
                    self.assertTrue(p_out.exists() and p_out.stat().st_size > 1000, f"Empty PNG for {vname}/{slug}")
                    if slug in ("z500_mslp", "mlcin"):
                        with Image.open(p_out) as im:
                            self.assertGreater(im.size[0], 500)

    def test_outside_domain_nan_isolation_and_700hpa_terrain(self) -> None:
        projs = build_projectors("all", include_prefectures=False)
        eu_sub = _make_synthetic_subgrid(EU_NY, EU_NX, EU_LAT0, sw_nan_corner=True)
        # Ensure high terrain intersects 700 hPa in interior while corner stays NaN
        eu_sub["z700_dam"] = np.where(np.isfinite(eu_sub["orog_m"]), 110.0, np.nan).astype(np.float32)
        pf_eu = project_icon_fields(projs["europe_zoom"], eu_sub)
        out_mask = ~np.isfinite(pf_eu["mslp_hpa"])
        self.assertTrue(np.any(out_mask))
        self.assertIn("domain_valid", pf_eu)
        self.assertTrue(np.all(pf_eu["domain_valid"][out_mask] < 0.5))

        for k in ("below_700_m", "rh700_pct", "u700_map", "v700_map", "vort700_1e5", "wspd700_kmh", "lapse_700_500_ckm"):
            self.assertTrue(np.all(np.isnan(pf_eu[k][out_mask])), f"{k} leaked into outside-hull pixels")

        z500_s = projs["europe_zoom"].smooth_for_contours(pf_eu["z500_dam"], 14.0)
        self.assertTrue(np.all(np.isnan(z500_s[out_mask])))

        below850 = np.isfinite(pf_eu["below_850_m"]) & (pf_eu["below_850_m"] >= 0.0)
        us = projs["europe_zoom"].smooth_masked_for_contours(pf_eu["u850_map"], below850, 24.0)
        vs = projs["europe_zoom"].smooth_masked_for_contours(pf_eu["v850_map"], below850, 24.0)
        vort850 = projs["europe_zoom"].conformal_vorticity_1e5(us, vs)
        tadv850 = projs["europe_zoom"].conformal_scalar_advection(us, vs, pf_eu["t850_free_c"])
        self.assertTrue(np.all(np.isnan(us[out_mask])))
        self.assertTrue(np.all(np.isnan(vort850[out_mask])))
        self.assertTrue(np.all(np.isnan(tadv850[out_mask])))

        gr_sub = _make_synthetic_subgrid(GR_NY, GR_NX, GR_LAT0, sw_nan_corner=False)
        pf_gr = project_icon_fields(projs["greece_zoom"], gr_sub)
        self.assertNotIn("domain_valid", pf_gr)

    def test_manifest_merge_and_rollback_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp)
            p_new = {
                "model": "icon_eu",
                "run_tag": "20261213_00z",
                "init_utc": "2026-12-13T00:00Z",
                "europe_max_fhr": 24,
                "greece_max_fhr": 24,
                "north_greece_max_fhr": 24,
                "views": {
                    "greece_zoom": {
                        "z500_mslp": [
                            {"fhr": 0, "valid_utc": "2026-12-13T00:00Z", "path": "20261213_00z/greece_zoom/icon_eu/z500_mslp/f000.png"},
                            {"fhr": 24, "valid_utc": "2026-12-14T00:00Z", "path": "20261213_00z/greece_zoom/icon_eu/z500_mslp/f024.png"},
                        ]
                    }
                },
            }
            write_icon_eu_manifest(out_root, "20261213_00z", p_new, update_latest=True)
            latest = json.loads((out_root / "latest_icon_eu.json").read_text(encoding="utf-8"))
            self.assertEqual(latest["run_tag"], "20261213_00z")
            self.assertEqual(latest["model"], "icon_eu")

            # Older run must not overwrite latest unless force_latest=True
            p_old = dict(p_new, run_tag="20261212_18z", init_utc="2026-12-12T18:00Z")
            write_icon_eu_manifest(out_root, "20261212_18z", p_old, update_latest=True, force_latest=False)
            latest2 = json.loads((out_root / "latest_icon_eu.json").read_text(encoding="utf-8"))
            self.assertEqual(latest2["run_tag"], "20261213_00z")

    def test_visual_consistency_unification(self) -> None:
        from unittest import mock
        import matplotlib.pyplot as plt
        from matplotlib.quiver import Quiver
        import icon_eu
        from icon_eu import palettes as ipal

        logos = MapTemplateCache()
        init_dt = dt.datetime(2026, 12, 13, 0, tzinfo=dt.timezone.utc)
        valid_dt = init_dt + dt.timedelta(hours=24)

        self.assertEqual(icon_eu.GreeceLCCProjector.domain_badge, "GREECE")
        self.assertEqual(len(ipal.GREECE_CITIES), 16)
        self.assertEqual(len(ipal.GREECE_MOUNTAINS), 10)
        self.assertEqual(len(ipal.EURO_ATLANTIC_CITIES), 29)

        eu = build_projectors("europe_zoom", include_prefectures=False)["europe_zoom"]
        self.assertGreater(len(eu.lake_polys), 0)

        gx = np.linspace(-1.0, 1.0, eu.grid_nx, dtype=np.float32)[None, :]
        gy = np.linspace(-1.0, 1.0, eu.grid_ny, dtype=np.float32)[:, None]
        wave = np.sin(3.0 * gx) * np.cos(2.5 * gy)
        fields_eu = {
            "t850_c": (2.0 + 12.0 * wave).astype(np.float32),
            "t2m_c": (4.0 + 14.0 * wave).astype(np.float32),
            "td2m_c": (6.0 + 14.0 * wave).astype(np.float32),
            "z500_dam": (552.0 + 16.0 * wave).astype(np.float32),
            "u300_map": np.full((eu.grid_ny, eu.grid_nx), 98.0, dtype=np.float32),
            "v300_map": np.zeros((eu.grid_ny, eu.grid_nx), dtype=np.float32),
            "wspd300_kmh": np.full((eu.grid_ny, eu.grid_nx), 98.0, dtype=np.float32),
            "u10_map": np.full((eu.grid_ny, eu.grid_nx), 15.0, dtype=np.float32),
            "v10_map": np.full((eu.grid_ny, eu.grid_nx), 5.0, dtype=np.float32),
            "wspd10_kmh": np.full((eu.grid_ny, eu.grid_nx), 15.8, dtype=np.float32),
            "vis_km": np.where(wave > 0.0, 0.4, 8.0).astype(np.float32),
        }

        captured: list[plt.Figure] = []
        with mock.patch("icon_eu.renderers.save_figure_atomic", side_effect=lambda f, *a, **k: captured.append(f)):
            icon_eu.render_t850(eu, logos, fields_eu, init_dt, valid_dt, 24, Path("/tmp/i_t850.png"))
            icon_eu.render_t2m(eu, logos, fields_eu, init_dt, valid_dt, 24, Path("/tmp/i_t2m.png"))
            icon_eu.render_jet300(eu, logos, fields_eu, init_dt, valid_dt, 24, Path("/tmp/i_jet.png"))
            icon_eu.render_wind10m(eu, logos, fields_eu, init_dt, valid_dt, 24, Path("/tmp/i_w10.png"))
            icon_eu.render_visibility(eu, logos, fields_eu, init_dt, valid_dt, 24, Path("/tmp/i_vis.png"))

        try:
            fig_t850, fig_t2m, fig_jet, fig_w10, fig_vis = captured
            for fig in (fig_t850, fig_t2m):
                map_ax = max(fig.axes, key=lambda a: len(a.collections))
                self.assertGreater(len([t for t in map_ax.texts if float(t.get_zorder()) == 12.0]), 0)
            jet_ax = max(fig_jet.axes, key=lambda a: len(a.collections))
            jet_z_lbls = [t for t in jet_ax.texts if float(t.get_zorder()) == 12.0]
            self.assertGreater(len(jet_z_lbls), 0)
            self.assertTrue(all(t.get_bbox_patch() is None for t in jet_z_lbls))
            self.assertEqual(len([c for c in jet_ax.collections if isinstance(c, Quiver)]), 0)
            self.assertTrue(any("≥ 110 km/h" in t.get_text() for t in fig_jet.texts))
            self.assertTrue(any("all non-calm winds" in t.get_text() for t in fig_w10.texts))
            vis_ax = max(fig_vis.axes, key=lambda a: len(a.collections))
            self.assertTrue(any(t.get_text() == "1 km" for t in vis_ax.texts))
        finally:
            for fig in captured:
                plt.close(fig)


if __name__ == "__main__":
    unittest.main()
