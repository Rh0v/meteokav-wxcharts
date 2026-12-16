#!/usr/bin/env python3
"""
Unit tests for the standalone ECMWF IFS 0.1 deg HD pipeline (`ecmwf_hd` + `generate_ecmwf_hd_gallery.py`).
Covers slug parity/omissions, 0.1 deg subgrid geometry, 4-cycle schedules, gust/solar windows,
scientific derivation formulas, synthetic rendering of all 51 slugs, and manifest safety.
"""

import datetime as dt
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import ecmwf_hd
import generate_ecmwf_hd_gallery as gen_hd


class TestEcmwfHdCatalogAndSchedules(unittest.TestCase):
    def test_slug_count_and_scientific_adaptations(self) -> None:
        self.assertEqual(len(ecmwf_hd.ALL_SLUGS), 52)
        self.assertEqual(len(set(ecmwf_hd.ALL_SLUGS)), 52)
        # 51 forecast slugs in RENDERER_REGISTRY + static `topography`
        self.assertEqual(len(ecmwf_hd.RENDERER_REGISTRY), 51)
        self.assertNotIn("topography", ecmwf_hd.RENDERER_REGISTRY)
        self.assertEqual(set(ecmwf_hd.ALL_SLUGS) - set(ecmwf_hd.RENDERER_REGISTRY.keys()), {"topography"})

        # Scientifically adapted slugs & native PWAT (`tcwv`)
        self.assertIn("mucape", ecmwf_hd.ALL_SLUGS)
        self.assertIn("gust10m", ecmwf_hd.ALL_SLUGS)
        self.assertIn("tcwv", ecmwf_hd.ALL_SLUGS)
        for ukmo_only in ("mlcape", "gust6h_max", "mlcin", "convective_cloud", "cloud_below_1000ft", "fog", "visibility"):
            self.assertNotIn(ukmo_only, ecmwf_hd.ALL_SLUGS)

    def test_four_cycle_schedules_and_native_cadence(self) -> None:
        self.assertEqual(ecmwf_hd.CYCLE_MAX_FHR, {"00": 360, "06": 144, "12": 360, "18": 144})
        for cyc in ("00", "12"):
            fhrs = ecmwf_hd.default_ecmwf_fhrs(cyc)
            self.assertEqual(len(fhrs), 81)
            self.assertEqual(fhrs[0], 0)
            self.assertEqual(fhrs[-1], 360)
            # No 1h steps: 0..120 every 3h, 126..360 every 6h
            self.assertEqual([fhrs[i + 1] - fhrs[i] for i in range(40)], [3] * 40)
            self.assertEqual([fhrs[i + 1] - fhrs[i] for i in range(40, 80)], [6] * 40)

        for cyc in ("06", "18"):
            fhrs = ecmwf_hd.default_ecmwf_fhrs(cyc)
            self.assertEqual(len(fhrs), 45)
            self.assertEqual(fhrs[0], 0)
            self.assertEqual(fhrs[-1], 144)
            self.assertEqual([fhrs[i + 1] - fhrs[i] for i in range(40)], [3] * 40)
            self.assertEqual([fhrs[i + 1] - fhrs[i] for i in range(40, 44)], [6] * 4)

    def test_gust_solar_precip_and_tendency_windows(self) -> None:
        self.assertIsNone(ecmwf_hd.gust_window_for_fhr(0))
        self.assertEqual(ecmwf_hd.gust_window_for_fhr(3), 1)
        self.assertEqual(ecmwf_hd.gust_window_for_fhr(90), 1)
        self.assertEqual(ecmwf_hd.gust_window_for_fhr(93), 3)
        self.assertEqual(ecmwf_hd.gust_window_for_fhr(120), 3)
        self.assertEqual(ecmwf_hd.gust_window_for_fhr(126), 6)
        self.assertEqual(ecmwf_hd.gust_window_for_fhr(144), 6)
        self.assertEqual(ecmwf_hd.gust_window_for_fhr(150), 6)
        self.assertEqual(ecmwf_hd.gust_window_for_fhr(360), 6)

        self.assertIsNone(ecmwf_hd.solar_window_for_fhr(0))
        self.assertEqual(ecmwf_hd.solar_window_for_fhr(3), 3)
        self.assertEqual(ecmwf_hd.solar_window_for_fhr(120), 3)
        self.assertEqual(ecmwf_hd.solar_window_for_fhr(126), 6)

        self.assertIsNone(ecmwf_hd.precip_period_for_fhr(0))
        self.assertEqual(ecmwf_hd.precip_period_for_fhr(120), 3)
        self.assertEqual(ecmwf_hd.precip_period_for_fhr(126), 6)

        # mslp_tend3h only valid 3..144h where 3h predecessor exists on ECMWF Open Data
        self.assertFalse(ecmwf_hd.can_render_slug("mslp_tend3h", None, {"mslp_tend3h_hpa": np.zeros((2, 2))}, 0))
        self.assertTrue(ecmwf_hd.can_render_slug("mslp_tend3h", None, {"mslp_tend3h_hpa": np.zeros((2, 2))}, 144))
        self.assertFalse(ecmwf_hd.can_render_slug("mslp_tend3h", None, {"mslp_tend3h_hpa": np.zeros((2, 2))}, 150))

    def test_subgrid_shapes_and_hierarchical_slicing(self) -> None:
        self.assertEqual((ecmwf_hd.EA_NY, ecmwf_hd.EA_NX), (751, 1951))
        self.assertEqual((ecmwf_hd.EU_NY, ecmwf_hd.EU_NX), (521, 1081))
        self.assertEqual((ecmwf_hd.GR_NY, ecmwf_hd.GR_NX), (161, 241))

        ea = np.arange(ecmwf_hd.EA_NY * ecmwf_hd.EA_NX, dtype=np.float32).reshape(ecmwf_hd.EA_NY, ecmwf_hd.EA_NX)
        eu = gen_hd._slice_ea_to_eu(ea)
        gr_from_ea = gen_hd._slice_ea_to_gr(ea)
        gr_from_eu = gen_hd._slice_eu_to_gr(eu)
        self.assertEqual(eu.shape, (ecmwf_hd.EU_NY, ecmwf_hd.EU_NX))
        self.assertEqual(gr_from_ea.shape, (ecmwf_hd.GR_NY, ecmwf_hd.GR_NX))
        np.testing.assert_array_equal(gr_from_ea, gr_from_eu)


class TestEcmwfHdPhysicsDerivations(unittest.TestCase):
    def test_magnus_rh_and_wet_bulb_thermodynamics(self) -> None:
        # Saturated: T == Td -> RH == 100%, Tw == T
        rh_sat = gen_hd.compute_rh_pct_from_t_td(np.array([[20.0]]), np.array([[20.0]]))
        self.assertAlmostEqual(float(rh_sat[0, 0]), 100.0, places=3)

        tw_sat = gen_hd.compute_wet_bulb_c(np.array([[293.15]]), np.array([[1.0]]), np.array([[101325.0]]))
        self.assertAlmostEqual(float(tw_sat[0, 0]), 20.0, places=2)

        # Dry air: Td <= Tw <= T2m
        rh_dry = gen_hd.compute_rh_pct_from_t_td(np.array([[25.0]]), np.array([[5.0]]))
        self.assertTrue(20.0 < float(rh_dry[0, 0]) < 35.0)
        tw_dry = gen_hd.compute_wet_bulb_c(
            np.array([[298.15]]), (rh_dry / 100.0).astype(np.float32), np.array([[101325.0]])
        )
        self.assertTrue(5.0 < float(tw_dry[0, 0]) < 25.0)

    def test_freezing_level_wbz_and_hydrostatic_vv(self) -> None:
        # 7 levels matching FREEZE_LEVELS_HPA = [400, 500, 600, 700, 850, 925, 1000]
        z_1d = np.array([7180, 5570, 4200, 3010, 1450, 760, 110], dtype=np.float32)
        z_m = np.broadcast_to(z_1d[:, None, None], (len(z_1d), 2, 2)).copy()
        # Column 0: standard 6.5 C/km from +15C -> 0C ~2308m; Column 1: sub-zero airmass -> 0m FL
        t_k = (273.15 + (15.0 - 0.0065 * z_m)).astype(np.float32)
        t_k[:, :, 1] = (270.0 - 0.004 * z_m[:, :, 1]).astype(np.float32)
        rh = np.full_like(t_k, 0.5)
        t2m_c = np.array([[14.3, -2.0], [14.3, -2.0]], dtype=np.float32)
        rh2m = np.full((2, 2), 0.5, dtype=np.float32)
        sp_pa = np.full((2, 2), 100500.0, dtype=np.float32)
        mslp_hpa = np.full((2, 2), 1013.0, dtype=np.float32)
        orog_m = np.array([[100.0, 400.0], [100.0, 400.0]], dtype=np.float32)

        zf = gen_hd.compute_freezing_level_m(z_m, t_k, t2m_c, orog_m)
        zwbz, tw2m = gen_hd.compute_wet_bulb_zero_m(z_m, t_k, rh, t2m_c, rh2m, sp_pa, mslp_hpa, orog_m, zf)
        self.assertTrue(2000.0 < float(zf[0, 0]) < 2600.0)
        self.assertEqual(float(zf[0, 1]), 0.0)  # Sub-zero mountain surface -> 0 m
        self.assertTrue(float(zwbz[0, 0]) <= float(zf[0, 0]))
        self.assertTrue(float(tw2m[0, 0]) < float(t2m_c[0, 0]))

        # Hydrostatic VV: upward motion (`w < 0` Pa/s) -> positive `w_cms`, NaN below terrain
        w_pas = np.full((3, 2, 2), -1.0, dtype=np.float32)  # VV_LEVELS_HPA = [500, 700, 850]
        t_vv = np.full((3, 2, 2), 270.0, dtype=np.float32)
        q_vv = np.full((3, 2, 2), 0.004, dtype=np.float32)
        z_vv = np.broadcast_to(np.array([5570.0, 3010.0, 1450.0], dtype=np.float32)[:, None, None], (3, 2, 2)).copy()
        vv = gen_hd.compute_vv_cms_masked(w_pas, t_vv, q_vv, z_vv, np.full((2, 2), 2000.0, dtype=np.float32))
        self.assertTrue(np.isnan(vv[2, 0, 0]))  # 850 hPa (1450 m) < 2000 m terrain -> NaN
        self.assertGreater(float(vv[1, 0, 0]), 0.0)  # upward motion -> positive cm/s

    def test_shear_agl_uv_anchor(self) -> None:
        z_1d = np.array([13500, 11800, 10400, 9160, 7180, 5570, 4200, 3010, 1450, 760, 110], dtype=np.float32)
        z_cube = np.broadcast_to(z_1d[:, None, None], (len(z_1d), 2, 2)).copy()
        u_cube = np.broadcast_to((z_1d / 1000.0)[:, None, None], (len(z_1d), 2, 2)).copy()
        v_cube = np.zeros_like(u_cube)
        u100 = np.full((2, 2), 0.1, dtype=np.float32)
        v100 = np.zeros((2, 2), dtype=np.float32)
        u10 = np.zeros((2, 2), dtype=np.float32)
        v10 = np.zeros((2, 2), dtype=np.float32)
        orog = np.full((2, 2), 100.0, dtype=np.float32)
        su, sv = gen_hd.compute_shear_agl_uv(z_cube, u_cube, v_cube, u100, v100, u10, v10, orog, target_agl_m=6000.0)
        # At 6100 m ASL, u ~= 6.1 m/s
        self.assertAlmostEqual(float(su[0, 0]), 6.1, delta=0.15)
        self.assertAlmostEqual(float(sv[0, 0]), 0.0, delta=0.05)


class TestEcmwfHdRenderingAndManifest(unittest.TestCase):
    def test_synthetic_render_all_52_slugs(self) -> None:
        proj = ecmwf_hd.build_projectors("greece_zoom", include_prefectures=False)["greece_zoom"]
        logos = ecmwf_hd.MapTemplateCache()
        ny, nx = proj.sub_ny, proj.sub_nx
        yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float32)
        wave = np.sin(xx / 18.0) * np.cos(yy / 15.0)

        sub: dict[str, np.ndarray] = {
            "z500_dam": 556.0 + 12.0 * wave,
            "z700_dam": 302.0 + 7.0 * wave,
            "z850_dam": 146.0 + 5.0 * wave,
            "z925_dam": 76.0 + 4.0 * wave,
            "thick_850_1000_m": 1330.0 + 40.0 * wave,
            "thick_925_1000_m": 650.0 + 25.0 * wave,
            "mslp_hpa": 1014.0 + 10.0 * wave,
            "t850_c": 4.0 + 6.0 * wave,
            "t925_c": 8.0 + 6.0 * wave,
            "t2m_c": 12.0 + 7.0 * wave,
            "tw2m_c": 9.0 + 5.0 * wave,
            "td2m_c": 6.0 + 4.0 * wave,
            "rh2m_pct": 65.0 + 20.0 * wave,
            "theta_e850_c": 28.0 + 8.0 * wave,
            "precip_mm": np.maximum(0.0, 12.0 * wave + 4.0),
            "accum_precip_mm": np.maximum(0.0, 28.0 * wave + 12.0),
            "precip_24h_mm": np.maximum(0.0, 18.0 * wave + 6.0),
            "swe_mm": np.maximum(0.0, 15.0 * wave + 3.0),
            "dswe_24h_mm": 6.0 * wave,
            "solar_wm2": np.maximum(0.0, 420.0 + 200.0 * wave),
            "gust10m_kmh": np.maximum(0.0, 48.0 + 22.0 * wave),
            "mucape_jkg": np.maximum(0.0, 650.0 + 500.0 * wave),
            "zfreeze_m": np.maximum(0.0, 2200.0 + 700.0 * wave),
            "zwbz_m": np.maximum(0.0, 1900.0 + 600.0 * wave),
            "orog_m": np.maximum(0.0, 800.0 * (1.0 + wave) * 0.5),
            "rh850_pct": np.clip(62.0 + 25.0 * wave, 0.0, 100.0),
            "rh700_pct": np.clip(55.0 + 25.0 * wave, 0.0, 100.0),
            "rh500_pct": np.clip(45.0 + 25.0 * wave, 0.0, 100.0),
            "rh_850_500_pct": np.clip(54.0 + 22.0 * wave, 0.0, 100.0),
            "tcwv_mm": np.clip(26.0 + 18.0 * wave, 2.0, 62.0),
            "cloud_total_pct": np.clip(50.0 + 40.0 * wave, 0.0, 100.0),
            "cloud_low_pct": np.clip(35.0 + 35.0 * wave, 0.0, 100.0),
            "cloud_mid_pct": np.clip(40.0 + 35.0 * wave, 0.0, 100.0),
            "cloud_high_pct": np.clip(45.0 + 40.0 * wave, 0.0, 100.0),
            "vort850_1e5": 4.0 * wave,
            "vort700_1e5": 5.0 * wave,
            "vort500_1e5": 6.0 * wave,
            "vv850_cms": 4.5 * wave,
            "vv700_cms": 6.0 * wave,
            "vv500_cms": 5.5 * wave,
            "lapse_700_500_ckm": -6.8 - 1.0 * wave,
            "lapse_850_500_ckm": -6.5 - 0.9 * wave,
            "tadv850_kh": 1.2 * wave,
            "pva500_1e9": 2.5 * wave,
            "mslp_tend3h_hpa": -3.5 * wave,
            "u10": 6.0 * np.cos(xx / 20.0),
            "v10": 4.0 * np.sin(yy / 20.0),
            "u300": 35.0 + 10.0 * wave,
            "v300": 8.0 * wave,
            "u500": 18.0 + 6.0 * wave,
            "v500": 5.0 * wave,
            "u700": 12.0 + 5.0 * wave,
            "v700": 4.0 * wave,
            "u850": 8.0 + 4.0 * wave,
            "v850": 3.0 * wave,
            "u_mean_850_500": 12.0 + 4.0 * wave,
            "v_mean_850_500": 4.0 * wave,
            "shear01_u": 8.0 + 4.0 * wave,
            "shear01_v": 4.0 * wave,
            "shear03_u": 14.0 + 5.0 * wave,
            "shear03_v": 6.0 * wave,
            "shear06_u": 22.0 + 7.0 * wave,
            "shear06_v": 8.0 * wave,
        }
        fields = ecmwf_hd.project_ecmwf_fields(proj, sub)
        stream_cache = ecmwf_hd.compute_streamline_cache(proj, fields, levels=("850", "700", "500", "mean_850_500"))
        init_dt = dt.datetime(2026, 12, 12, 0, 0)
        fhr = 24
        valid_dt = init_dt + dt.timedelta(hours=fhr)

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            for slug in ecmwf_hd.ALL_SLUGS:
                out_p = out_dir / f"{slug}.png"
                if slug == "topography":
                    ecmwf_hd.render_topography(proj, logos, fields, init_dt, valid_dt, 0, out_p, img_format="png8")
                else:
                    self.assertTrue(ecmwf_hd.can_render_slug(slug, proj, fields, fhr), f"{slug} not ready")
                    ecmwf_hd.RENDERER_REGISTRY[slug](proj, logos, fields, init_dt, valid_dt, fhr, out_p, "png8", stream_cache)
                self.assertTrue(out_p.exists() and out_p.stat().st_size > 10_000, f"Empty output for {slug}")
                self.assertEqual(out_p.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

        # Terrain-mask keys must be requested for vv850/vv700 and NaN guards must handle isolated NaNs cleanly
        self.assertIn("z850_dam", ecmwf_hd.SLUG_REQUIRED_SUB_KEYS["vv850"])
        self.assertIn("orog_m", ecmwf_hd.SLUG_REQUIRED_SUB_KEYS["vv850"])
        self.assertIn("z700_dam", ecmwf_hd.SLUG_REQUIRED_SUB_KEYS["vv700"])
        self.assertIn("orog_m", ecmwf_hd.SLUG_REQUIRED_SUB_KEYS["vv700"])

        sub_nan = {k: v.copy() for k, v in sub.items()}
        sub_nan["t2m_c"][0, 0] = np.nan
        sub_nan["mslp_hpa"][0, 0] = np.nan
        fields_nan = ecmwf_hd.project_ecmwf_fields(proj, sub_nan)
        with tempfile.TemporaryDirectory() as td_nan:
            p_nan = Path(td_nan) / "z500_nan.png"
            ecmwf_hd.render_z500_mslp(proj, logos, fields_nan, init_dt, valid_dt, fhr, p_nan, img_format="png8")
            self.assertEqual(p_nan.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_manifest_merge_and_rollback_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ecmwf_hd.write_ecmwf_hd_manifest(root, "20261212_12z", {
                "model": "ecmwf_hd", "run_tag": "20261212_12z", "init_utc": "2026-12-12 12:00Z",
                "greece_max_fhr": 24,
                "views": {"greece_zoom": {"t2m": [{"fhr": 24, "file": "f024.png"}]}},
            })
            # Incremental step merge for same run_tag
            ecmwf_hd.write_ecmwf_hd_manifest(root, "20261212_12z", {
                "model": "ecmwf_hd", "run_tag": "20261212_12z", "init_utc": "2026-12-12 12:00Z",
                "greece_max_fhr": 48,
                "views": {"greece_zoom": {"t2m": [{"fhr": 48, "file": "f048.png"}]}},
            })
            latest = json.loads((root / "latest_ecmwf_hd.json").read_text())
            self.assertEqual([x["fhr"] for x in latest["views"]["greece_zoom"]["t2m"]], [24, 48])

            # Older cycle must NOT overwrite latest_ecmwf_hd.json unless force_latest=True
            ecmwf_hd.write_ecmwf_hd_manifest(root, "20261212_06z", {
                "model": "ecmwf_hd", "run_tag": "20261212_06z", "init_utc": "2026-12-12 06:00Z",
                "greece_max_fhr": 24,
                "views": {"greece_zoom": {"t2m": [{"fhr": 24, "file": "f024.png"}]}},
            })
            latest_after = json.loads((root / "latest_ecmwf_hd.json").read_text())
            self.assertEqual(latest_after["run_tag"], "20261212_12z")

    def test_visual_consistency_unification(self) -> None:
        from unittest import mock
        import matplotlib.pyplot as plt
        from matplotlib.quiver import Quiver
        from PIL import Image
        from ecmwf_hd import palettes as epal

        logos = ecmwf_hd.MapTemplateCache()
        init_dt = dt.datetime(2026, 12, 12, 0, 0)
        valid_dt = init_dt + dt.timedelta(hours=24)

        self.assertEqual(ecmwf_hd.PS_FIG_H_IN, 6.05)
        self.assertEqual(ecmwf_hd.GreeceLCCProjector.domain_badge, "GREECE")
        self.assertEqual(len(epal.GREECE_CITIES), 16)
        self.assertEqual(len(epal.GREECE_MOUNTAINS), 10)
        self.assertEqual(len(epal.EURO_ATLANTIC_CITIES), 29)

        ea = ecmwf_hd.EuroAtlanticPSProjector(include_prefectures=False)
        eu = ecmwf_hd.EuropeLCCProjector(include_prefectures=False)
        self.assertGreater(len(ea.lake_polys), 0)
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
        }

        captured: list[plt.Figure] = []
        with mock.patch("ecmwf_hd.renderers.save_figure_atomic", side_effect=lambda f, *a, **k: captured.append(f)):
            ecmwf_hd.render_t850(eu, logos, fields_eu, init_dt, valid_dt, 24, Path("/tmp/e_t850.png"))
            ecmwf_hd.render_t2m(eu, logos, fields_eu, init_dt, valid_dt, 24, Path("/tmp/e_t2m.png"))
            ecmwf_hd.render_jet300(eu, logos, fields_eu, init_dt, valid_dt, 24, Path("/tmp/e_jet.png"))
            ecmwf_hd.render_wind10m(eu, logos, fields_eu, init_dt, valid_dt, 24, Path("/tmp/e_w10.png"))

        try:
            fig_t850, fig_t2m, fig_jet, fig_w10 = captured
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
        finally:
            for fig in captured:
                plt.close(fig)

        # Low has x crosshair + leader, High has 0 crosshairs/leaders
        fig_hl, ax_hl = ecmwf_hd.create_ecmwf_figure(
            eu, logos, "ECMWF HL", init_dt, valid_dt, 24,
            epal.Z500_COLORS, [str(t) for t in epal.Z500_TICKS], "dam",
        )
        try:
            ecmwf_hd.add_coast_and_borders(ax_hl, eu)
            bx, by = eu.forward(np.array([19.04, 2.35]), np.array([47.50, 48.86]))
            d2_l = (eu.xx - float(bx[0])) ** 2 + (eu.yy - float(by[0])) ** 2
            d2_h = (eu.xx - float(bx[1])) ** 2 + (eu.yy - float(by[1])) ** 2
            mslp_hl = (1012.0 - 26.0 * np.exp(-d2_l / (650.0 ** 2)) + 26.0 * np.exp(-d2_h / (650.0 ** 2))).astype(np.float32)
            ecmwf_hd.draw_pressure_centers(ax_hl, eu, mslp_hl, mslp_raw=mslp_hl)
            crosses = [ln for ln in ax_hl.lines if abs(float(ln.get_zorder()) - 12.8) < 1e-6]
            self.assertEqual(len(crosses), 1)
        finally:
            plt.close(fig_hl)

        with tempfile.TemporaryDirectory() as td:
            p_ea = Path(td) / "ea_t850.png"
            gx_ea = np.linspace(-1.0, 1.0, ea.grid_nx, dtype=np.float32)[None, :]
            gy_ea = np.linspace(-1.0, 1.0, ea.grid_ny, dtype=np.float32)[:, None]
            ecmwf_hd.render_t850(
                ea, logos, {"t850_c": (2.0 + 12.0 * np.sin(3.0 * gx_ea) * np.cos(2.0 * gy_ea)).astype(np.float32)},
                init_dt, valid_dt, 24, p_ea, img_format="png8",
            )
            with Image.open(p_ea) as im:
                self.assertEqual(im.size, (1600, 1210))


if __name__ == "__main__":
    unittest.main()
