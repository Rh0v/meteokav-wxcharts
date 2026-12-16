#!/usr/bin/env python3
"""Offline unit tests for the UKMO Global 10 km HD pipeline (`ukmo_hd` + `generate_ukmo_hd_gallery`)."""

import datetime as dt
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import h5py
import numpy as np

import generate_ukmo_hd_gallery as gen
import ukmo_hd
import ukmo_hd_map_core as facade
from ukmo_hd import palettes as pal


class TestPalettesAndRegistry(unittest.TestCase):
    def test_all_colorbars_edge_aligned(self) -> None:
        ramps = [
            ("Z500", pal.Z500_COLORS, pal.Z500_TICKS, pal.Z500_LEVELS),
            ("Z850", pal.Z850_COLORS, pal.Z850_TICKS, pal.Z850_LEVELS),
            ("Z925", pal.Z925_COLORS, pal.Z925_TICKS, pal.Z925_LEVELS),
            ("T850", pal.T850_COLORS, pal.T850_TICKS, pal.T850_LEVELS),
            ("T850_NG", pal.T850_NG_COLORS, [str(int(v)) for v in pal.T850_NG_LEVELS], pal.T850_NG_LEVELS),
            ("T2M", pal.T2M_COLORS, pal.T2M_TICKS, pal.T2M_LEVELS),
            ("T2M_NG", pal.T2M_NG_COLORS, [str(int(v)) for v in pal.T2M_NG_LEVELS], pal.T2M_NG_LEVELS),
            ("TD2M", pal.TD2M_COLORS, pal.TD2M_TICKS, pal.TD2M_LEVELS),
            ("TD2M_NG", pal.TD2M_NG_COLORS, [str(int(v)) for v in pal.TD2M_NG_LEVELS], pal.TD2M_NG_LEVELS),
            ("THICK_850_1000", pal.THICK_COLORS, pal.THICK_850_1000_TICKS, pal.THICK_850_1000_LEVELS),
            ("THICK_925_1000", pal.THICK_COLORS, pal.THICK_925_1000_TICKS, pal.THICK_925_1000_LEVELS),
            ("PRECIP_1h", pal.PRECIP_COLORS, pal.PRECIP_LEVELS_BY_PERIOD[1], pal.PRECIP_LEVELS_BY_PERIOD[1]),
            ("PRECIP_3h", pal.PRECIP_COLORS, pal.PRECIP_LEVELS_BY_PERIOD[3], pal.PRECIP_LEVELS_BY_PERIOD[3]),
            ("PRECIP_6h", pal.PRECIP_COLORS, pal.PRECIP_LEVELS_BY_PERIOD[6], pal.PRECIP_LEVELS_BY_PERIOD[6]),
            ("WIND10M", pal.WIND10M_COLORS, pal.WIND10M_LEVELS, pal.WIND10M_LEVELS),
            ("GUST", pal.GUST_COLORS, pal.GUST_LEVELS, pal.GUST_LEVELS),
            ("JET300", pal.JET300_COLORS, pal.JET300_LEVELS, pal.JET300_LEVELS),
            ("FREEZE", pal.FREEZE_COLORS, pal.FREEZE_LEVELS, pal.FREEZE_LEVELS),
            ("RH", pal.RH_COLORS, pal.RH_LEVELS, pal.RH_LEVELS),
            ("UPPER_850", pal.UPPER_WIND_COLORS, pal.UPPER_WIND_LEVELS[850], pal.UPPER_WIND_LEVELS[850]),
            ("UPPER_700", pal.UPPER_WIND_COLORS, pal.UPPER_WIND_LEVELS[700], pal.UPPER_WIND_LEVELS[700]),
            ("UPPER_500", pal.UPPER_WIND_COLORS, pal.UPPER_WIND_LEVELS[500], pal.UPPER_WIND_LEVELS[500]),
            ("UPPER_MEAN", pal.UPPER_WIND_COLORS, pal.UPPER_WIND_850_500_LEVELS, pal.UPPER_WIND_850_500_LEVELS),
            ("TOPO", pal.TOPO_COLORS, pal.TOPO_TICKS, pal.TOPO_LEVELS),
            ("THETA_E", pal.THETA_E_COLORS, pal.THETA_E_LEVELS, pal.THETA_E_LEVELS),
            ("SHEAR01", pal.SHEAR06_COLORS, pal.SHEAR01_LEVELS, pal.SHEAR01_LEVELS),
            ("SHEAR03", pal.SHEAR06_COLORS, pal.SHEAR03_LEVELS, pal.SHEAR03_LEVELS),
            ("SHEAR06", pal.SHEAR06_COLORS, pal.SHEAR06_LEVELS, pal.SHEAR06_LEVELS),
            ("LAPSE", pal.LAPSE_COLORS, pal.LAPSE_LEVELS, pal.LAPSE_LEVELS),
            ("MLCAPE", pal.MLCAPE_COLORS, pal.MLCAPE_LEVELS, pal.MLCAPE_LEVELS),
            ("VORT", pal.VORT_COLORS, pal.VORT_LEVELS, pal.VORT_LEVELS),
            ("TADV", pal.TADV_COLORS, pal.TADV_LEVELS, pal.TADV_LEVELS),
            ("PVA", pal.PVA_COLORS, pal.PVA_LEVELS, pal.PVA_LEVELS),
            ("TEND3H", pal.TEND3H_COLORS, pal.TEND3H_LEVELS, pal.TEND3H_LEVELS),
            ("DSWE", pal.DSWE_COLORS, pal.DSWE_LEVELS, pal.DSWE_LEVELS),
            ("CLOUD", pal.CLOUD_COLORS, pal.CLOUD_LEVELS, pal.CLOUD_LEVELS),
            ("FOG", pal.FOG_COLORS, pal.FOG_LEVELS, pal.FOG_LEVELS),
            ("VIS", pal.VIS_COLORS, pal.VIS_LEVELS, pal.VIS_LEVELS),
            ("MLCIN", pal.MLCIN_COLORS, pal.MLCIN_TICKS, pal.MLCIN_LEVELS),
            ("VV", pal.VV_COLORS, pal.VV_LEVELS, pal.VV_LEVELS),
            ("SWE", pal.SWE_COLORS, pal.SWE_LEVELS, pal.SWE_LEVELS),
            ("SOLAR", pal.SOLAR_COLORS, pal.SOLAR_LEVELS, pal.SOLAR_LEVELS),
            ("ACCUM", pal.PRECIP_COLORS, pal.ACCUM_PRECIP_LEVELS, pal.ACCUM_PRECIP_LEVELS),
            ("P24H", pal.PRECIP_COLORS, pal.PRECIP_24H_LEVELS, pal.PRECIP_24H_LEVELS),
        ]
        for name, cols, ticks, lvls in ramps:
            with self.subTest(ramp=name):
                self.assertEqual(len(lvls), len(cols) + 1)
                self.assertEqual(len(ticks), len(lvls))

    def test_slug_and_facade_compatibility(self) -> None:
        self.assertEqual(len(ukmo_hd.ALL_SLUGS), 56)
        self.assertEqual(set(ukmo_hd.ALL_SLUGS) - {"topography"}, set(ukmo_hd.RENDERER_REGISTRY.keys()))
        self.assertIs(facade.build_projectors, ukmo_hd.build_projectors)
        self.assertIs(facade.write_ukmo_manifest, ukmo_hd.write_ukmo_manifest)
        self.assertEqual(facade.ALL_SLUGS, ukmo_hd.ALL_SLUGS)


class TestThermodynamicsAndPhysics(unittest.TestCase):
    def test_bolton_theta_e_exact(self) -> None:
        for tc, rh in [(-20.0, 40.0), (0.0, 90.0), (15.0, 80.0), (30.0, 85.0)]:
            p_hpa = 850.0
            tk = tc + 273.15
            rh_f = rh / 100.0
            es = 6.112 * math.exp(17.67 * tc / (tc + 243.5))
            e = rh_f * es
            r = 0.62198 * e / (p_hpa - e)
            tl = 1.0 / (1.0 / (tk - 55.0) - math.log(rh_f) / 2840.0) + 55.0
            ref = tk * ((1000.0 / (p_hpa - e)) ** 0.2854) * ((tk / tl) ** (0.28 * r)) * math.exp(
                (3036.0 / tl - 1.78) * r * (1.0 + 0.448 * r)
            ) - 273.15
            got = float(gen.compute_theta_e_bolton_c(np.array([tc]), np.array([rh]), p_hpa=p_hpa)[0])
            self.assertAlmostEqual(got, ref, delta=1e-3)

    def test_wet_bulb_exact_isobaric_enthalpy(self) -> None:
        for p_hpa in (1000.0, 850.0, 500.0):
            for tc in (-20.0, 0.0, 15.0, 40.0):
                for rh in (0.05, 0.35, 0.75, 1.0):
                    tw_got = float(
                        gen.compute_wet_bulb_c(
                            np.array([tc + 273.15]), np.array([rh]), np.array([p_hpa * 100.0])
                        )[0]
                    )
                    es = 6.1094 * math.exp(17.625 * tc / (tc + 243.04))
                    e = rh * es
                    w = 0.62198 * e / (p_hpa - e)
                    lo, hi = -90.0, tc
                    for _ in range(65):
                        mid = 0.5 * (lo + hi)
                        esw = 6.1094 * math.exp(17.625 * mid / (mid + 243.04))
                        ws = 0.62198 * esw / max(p_hpa - esw, 1.0)
                        lv = 2.501e6 - 2370.0 * mid
                        lhs = (1005.0 + 1850.0 * w) * (tc - mid)
                        rhs = lv * (ws - w)
                        if rhs > lhs:
                            hi = mid
                        else:
                            lo = mid
                    tw_ref = 0.5 * (lo + hi)
                    self.assertAlmostEqual(tw_got, tw_ref, delta=1e-3)

                    esw_g = 6.1094 * math.exp(17.625 * tw_got / (tw_got + 243.04))
                    ws_g = 0.62198 * esw_g / max(p_hpa - esw_g, 1.0)
                    lv_g = 2.501e6 - 2370.0 * tw_got
                    enthalpy_res = abs(lv_g * (ws_g - w) - (1005.0 + 1850.0 * w) * (tc - tw_got))
                    self.assertLess(enthalpy_res, 1.0)

    def test_freezing_and_wbz_free_atm_and_const_w_rules(self) -> None:
        # 5 levels top-down: 400, 700, 850, 925, 1000 hPa (shaped (5, 1, 5))
        z_col = np.array([7000.0, 3000.0, 1450.0, 750.0, 180.0], dtype=np.float32)[:, None]
        z_m = np.repeat(z_col, 5, axis=1).reshape(5, 1, 5)

        # Case 0: Mountain above 0C (orog=1755m, t850=-0.6C, t925=+3.7C) -> continuous free-atm crossing 1352.33 m
        # Case 1: Deep cold column even at 0 m (orog=500m, t1000=-4.0C -> t0=-2.83C) -> 0.0 m
        # Case 2: Elevated warm nose above cold valley (orog=100m, t2m=-1C, t925=+2C, t850=-2C) -> upper 1100.0 m
        # Case 3: Subsurface 1000 hPa (orog=500m, z1000=180m, t1000=-0.39C -> t0=+0.78C) -> virtual 0m node -> 120.0 m
        # Case 4: High-pressure coast (orog=0m, t2m=+2C @ 1.5m, z1000=180m, t1000=-1C) -> 180 + (1/3)*(1.5-180) = 120.5 m
        t_c = np.array([
            [-35.0, -35.0, -35.0, -35.0, -35.0],
            [-10.0, -15.0, -10.0, -11.0, -10.0],
            [ -0.6,  -9.0,  -2.0,  -6.0,  -5.0],
            [ +3.7,  -6.5,  +2.0,  -3.0,  -3.0],
            [ +8.0,  -4.0,  +5.0, -0.39,  -1.0],
        ], dtype=np.float32).reshape(5, 1, 5)
        orog = np.array([[1755.0, 500.0, 100.0, 500.0, 0.0]], dtype=np.float32)
        t2m_c = np.array([[-9.6, -5.0, -1.0, -3.0, +2.0]], dtype=np.float32)

        zf = gen.compute_freezing_level_m(z_m, t_c + 273.15, t2m_c, orog)
        self.assertAlmostEqual(float(zf[0, 0]), 1352.33, delta=0.5)
        self.assertEqual(float(zf[0, 1]), 0.0)
        self.assertAlmostEqual(float(zf[0, 2]), 1100.0, delta=0.5)
        self.assertAlmostEqual(float(zf[0, 3]), 120.0, delta=0.5)
        self.assertAlmostEqual(float(zf[0, 4]), 120.5, delta=0.5)

        # Case 5: Deep low over warm open sea (MSLP < 1000 hPa, z1000 <= 0, t2m > 0C) -> interpolate to lowest >1.5m level
        z_low = np.array([7000.0, 3000.0, 1450.0, 600.0, -40.0], dtype=np.float32)[:, None, None]
        t_low_c = np.array([-35.0, -15.0, -8.0, -2.0, -0.5], dtype=np.float32)[:, None, None]
        orog_sea = np.array([[0.0]], dtype=np.float32)
        t2m_sea = np.array([[2.0]], dtype=np.float32)
        zf_low = gen.compute_freezing_level_m(z_low, t_low_c + 273.15, t2m_sea, orog_sea)
        self.assertAlmostEqual(float(zf_low[0, 0]), 300.75, delta=0.5)

        levels15 = np.asarray(gen.FREEZE_LEVELS_PA, dtype=np.float32)
        low15_p = [40000.0, 70000.0, 85000.0, 92500.0, 100000.0]
        z15_low = np.interp(levels15, low15_p, [7000.0, 3000.0, 1450.0, 600.0, -40.0]).astype(np.float32)[:, None, None]
        t15_low_k = np.interp(levels15, low15_p, [-35.0, -15.0, -8.0, -2.0, -0.5]).astype(np.float32)[:, None, None] + np.float32(273.15)
        rh15_low = np.full((len(levels15), 1, 1), 0.70, dtype=np.float32)
        zf15_low = gen.compute_freezing_level_m(z15_low, t15_low_k, t2m_sea, orog_sea)
        zwbz_low, tw2m_low = gen.compute_wet_bulb_zero_m(
            z15_low, t15_low_k, rh15_low, t2m_sea, np.array([[0.85]], dtype=np.float32),
            np.array([[995.0]], dtype=np.float32), orog_sea, zfreeze_m=zf15_low,
        )
        self.assertGreater(float(tw2m_low[0, 0]), 0.0)
        self.assertGreater(float(zwbz_low[0, 0]), 0.0)
        self.assertLessEqual(float(zwbz_low[0, 0]), float(zf15_low[0, 0]))

        # Case 6: Bomb low (MSLP < 975 hPa, z975 <= 0 and z1000 <= 0, t2m > 0C) -> defers to (1.5m, t2m)
        z_bomb = np.array([7000.0, 3000.0, 160.0, -50.0, -270.0], dtype=np.float32)[:, None, None]
        t_bomb_c = np.array([-35.0, -15.0, -1.0, -0.2, +1.5], dtype=np.float32)[:, None, None]
        zf_bomb = gen.compute_freezing_level_m(z_bomb, t_bomb_c + 273.15, np.array([[1.5]], np.float32), orog_sea)
        self.assertAlmostEqual(float(zf_bomb[0, 0]), 96.6, delta=0.5)

        # Verify subsurface const-w moisture conservation (Rila 2184m benchmark: 750hPa RH=48%, UKMO subsurface RH=69%)
        rila_p = [40000.0, 70000.0, 75000.0, 80000.0, 85000.0, 90000.0, 92500.0, 95000.0, 97500.0, 100000.0]
        rila_z = [7000.0,  3045.0,  2513.0,  2008.0,  1528.0,  1070.0,   849.0,   632.0,   420.0,   212.0]
        rila_t = [ -35.0,   -11.0,    -8.0,    -5.2,    -2.1,    +0.9,    +2.3,    +3.7,    +5.1,    +6.4]
        z15_col = np.interp(levels15, rila_p, rila_z).astype(np.float32)
        t15_col = np.interp(levels15, rila_p, rila_t).astype(np.float32)
        rh15_col = np.where(z15_col >= 2184.0, np.where(levels15 <= 70000.0, 0.22, 0.48), 0.69).astype(np.float32)

        z15 = z15_col[:, None, None]
        t15_k = t15_col[:, None, None] + np.float32(273.15)
        rh15 = rh15_col[:, None, None]
        orog_rila = np.array([[2184.0]], dtype=np.float32)
        t2m_rila = np.array([[-9.0]], dtype=np.float32)
        rh2m_rila = np.array([[0.70]], dtype=np.float32)
        mslp_rila = np.array([[1028.0]], dtype=np.float32)

        rh_cw, w_base = gen._compute_subsurface_const_w_rh(z15, t15_k, rh15, orog_rila, gen.FREEZE_LEVELS_PA)
        abv = z15_col >= 2184.0
        self.assertTrue(np.allclose(rh_cw[abv, 0, 0], rh15_col[abv], atol=1e-6))
        self.assertLess(float(rh_cw[-1, 0, 0]), 0.30)
        # Verify exact conservation of w_base across all subsurface levels
        tc_sub = t15_col[~abv]
        p_sub = levels15[~abv] / 100.0
        es_sub = 6.1094 * np.exp(17.625 * tc_sub / (tc_sub + 243.04))
        e_sub = rh_cw[~abv, 0, 0] * es_sub
        w_sub = 0.62198 * e_sub / (p_sub - e_sub)
        self.assertTrue(np.allclose(w_sub, float(w_base[0, 0]), atol=1e-6))

        zf_rila = gen.compute_freezing_level_m(z15, t15_k, t2m_rila, orog_rila)
        zwbz_cw, _ = gen.compute_wet_bulb_zero_m(z15, t15_k, rh15, t2m_rila, rh2m_rila, mslp_rila, orog_rila, zfreeze_m=zf_rila)
        tw_raw_cube = gen.compute_wet_bulb_c(t15_k, rh15, levels15[:, None, None])
        zwbz_raw = gen._scan_free_atm_zero_m(z15, tw_raw_cube, np.array([[-9.5]], np.float32), orog_rila, np.array([[4.5]]))
        self.assertTrue(0.0 <= float(zwbz_cw[0, 0]) <= float(zf_rila[0, 0]))
        self.assertGreater(float(zwbz_raw[0, 0]) - float(zwbz_cw[0, 0]), 400.0)

    def test_post_reprojection_screen_temp_ordering(self) -> None:
        proj = ukmo_hd.build_projectors("north_greece_zoom", include_prefectures=False)["north_greece_zoom"]
        ny, nx = ukmo_hd.GR_NY, ukmo_hd.GR_NX
        step = np.zeros((ny, nx), dtype=np.float32)
        step[:, nx // 2 :] = 12.0
        t2m = step.copy()
        tw2m = step.copy()
        td2m = step.copy()
        out = ukmo_hd.project_ukmo_fields(proj, {"t2m_c": t2m, "tw2m_c": tw2m, "td2m_c": td2m})
        self.assertTrue(np.all(out["tw2m_c"] <= out["t2m_c"]))
        self.assertTrue(np.all(out["td2m_c"] <= out["tw2m_c"]))

    def test_trapezoidal_rh_weights(self) -> None:
        _, w = gen.compute_trapezoidal_pressure_weights(gen.RH_850_500_LEVELS_PA, 50000.0, 85000.0)
        self.assertAlmostEqual(float(w.sum()), 1.0, places=9)
        self.assertAlmostEqual(float(w[0]), 1.0 / 14.0, places=9)
        self.assertAlmostEqual(float(w[-1]), 1.0 / 14.0, places=9)
        self.assertAlmostEqual(float(w[1]), 2.0 / 14.0, places=9)


class TestProjectorsAndReprojection(unittest.TestCase):
    def test_projector_coverage_and_rotation_accuracy(self) -> None:
        sub_bounds = {
            "ea": (ukmo_hd.EA_LON0, ukmo_hd.EA_LON0 + (ukmo_hd.EA_NX - 1) * ukmo_hd.UKMO_DLON,
                   ukmo_hd.EA_LAT0, ukmo_hd.EA_LAT0 + (ukmo_hd.EA_NY - 1) * ukmo_hd.UKMO_DLAT),
            "eu": (ukmo_hd.EU_LON0, ukmo_hd.EU_LON0 + (ukmo_hd.EU_NX - 1) * ukmo_hd.UKMO_DLON,
                   ukmo_hd.EU_LAT0, ukmo_hd.EU_LAT0 + (ukmo_hd.EU_NY - 1) * ukmo_hd.UKMO_DLAT),
            "gr": (ukmo_hd.GR_LON0, ukmo_hd.GR_LON0 + (ukmo_hd.GR_NX - 1) * ukmo_hd.UKMO_DLON,
                   ukmo_hd.GR_LAT0, ukmo_hd.GR_LAT0 + (ukmo_hd.GR_NY - 1) * ukmo_hd.UKMO_DLAT),
        }
        projs = ukmo_hd.build_projectors("all")
        for name, p in projs.items():
            sb = sub_bounds[p.subgrid_name]
            self.assertTrue(np.all(p.lon_2d >= sb[0]))
            self.assertTrue(np.all(p.lon_2d <= sb[1]))
            self.assertTrue(np.all(p.lat_2d >= sb[2]))
            self.assertTrue(np.all(p.lat_2d <= sb[3]))

            lons = np.array([22.0, 24.5, 26.0])
            lats = np.array([38.0, 40.5, 41.5])
            eps = 1e-4
            x0, y0 = p.forward(lons, lats)
            xe, ye = p.forward(lons + eps, lats)
            ex, ey = (xe - x0) / np.hypot(xe - x0, ye - y0), (ye - y0) / np.hypot(xe - x0, ye - y0)
            dlon = (np.radians(lons) - p.lon0 + math.pi) % (2 * math.pi) - math.pi
            ang = (p.n * dlon) if hasattr(p, "n") else dlon
            self.assertLess(float(np.max(np.hypot(ex - np.cos(ang), ey - np.sin(ang)))), 1e-5)

    def test_nearest_neighbor_reproject_masked_preserves_edge(self) -> None:
        proj = ukmo_hd.NorthGreeceLCCProjector(include_prefectures=False)
        arr = np.full((proj.sub_ny, proj.sub_nx), 80.0, dtype=np.float32)
        arr[100:150, 150:200] = np.nan
        out = ukmo_hd._reproject_masked(proj, arr, order=1, non_negative=True, clip_min=0.0, clip_max=100.0)
        fin = out[np.isfinite(out)]
        self.assertGreater(fin.size, 0)
        self.assertTrue(np.allclose(fin, 80.0, atol=1e-4))


class TestHDF5AndManifest(unittest.TestCase):
    def test_hdf5_filter_guard_handles_shuffle_fletcher_and_packing(self) -> None:
        ny, nx = ukmo_hd.GR_NY, ukmo_hd.GR_NX
        r0, r1 = ukmo_hd.GR_ROW_START, ukmo_hd.GR_ROW_END
        c0, c1 = ukmo_hd.GR_COL_START, ukmo_hd.GR_COL_END
        ref_sub = (np.arange(ny * nx, dtype=np.float32).reshape(ny, nx) / (ny * nx)) * 200.0 - 50.0

        with tempfile.TemporaryDirectory() as td:
            h5_path = Path(td) / "test_filters.nc"
            with h5py.File(h5_path, "w") as f:
                for ds_name, kw, scale, offset in [
                    ("plain_gzip", dict(compression="gzip", chunks=(128, 128)), None, None),
                    ("shuffled_gzip", dict(compression="gzip", shuffle=True, chunks=(128, 128)), None, None),
                    ("fletcher_gzip", dict(compression="gzip", fletcher32=True, chunks=(128, 128)), None, None),
                    ("packed_int16", dict(compression="gzip", chunks=(128, 128), dtype="i2"), 0.01, -10.0),
                ]:
                    ds = f.create_dataset(ds_name, shape=(1920, 2560), chunks=kw["chunks"],
                                          compression=kw["compression"],
                                          shuffle=kw.get("shuffle", False),
                                          fletcher32=kw.get("fletcher32", False),
                                          dtype=kw.get("dtype", "f4"))
                    if scale is not None:
                        ds.attrs["scale_factor"] = scale
                        ds.attrs["add_offset"] = offset
                        packed = np.round((ref_sub - offset) / scale).astype(np.int16)
                        ds[r0:r1, c0:c1] = packed
                    else:
                        ds[r0:r1, c0:c1] = ref_sub

            with h5py.File(h5_path, "r") as f:
                for ds_name, tol in [
                    ("plain_gzip", 1e-5),
                    ("shuffled_gzip", 1e-5),
                    ("fletcher_gzip", 1e-5),
                    ("packed_int16", 0.02),
                ]:
                    with self.subTest(ds_name=ds_name):
                        got = gen._read_h5_dataset_subgrid(f, None, None, ds_name, "gr")
                        self.assertEqual(got.shape, (ny, nx))
                        self.assertTrue(np.allclose(got, ref_sub, atol=tol))

    def test_manifest_rollback_guard_and_greece_max_fhr(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_root = Path(td)
            p_new = {
                "model": "ukmo_hd", "run_tag": "20261202_00z", "init_utc": "2026-12-02T00:00Z",
                "europe_max_fhr": 0, "euro_atlantic_max_fhr": 0, "greece_max_fhr": 0, "north_greece_max_fhr": 24,
                "views": {"north_greece_zoom": {"z500_mslp": [{"fhr": 0, "valid_utc": "2026-12-02T00:00Z", "path": "a.png"}]}},
            }
            ukmo_hd.write_ukmo_manifest(out_root, "20261202_00z", p_new)

            p_old = {
                "model": "ukmo_hd", "run_tag": "20261201_12z", "init_utc": "2026-12-01T12:00Z",
                "europe_max_fhr": 0, "euro_atlantic_max_fhr": 0, "greece_max_fhr": 0, "north_greece_max_fhr": 24,
                "views": {"north_greece_zoom": {"z500_mslp": [{"fhr": 0, "valid_utc": "2026-12-01T12:00Z", "path": "b.png"}]}},
            }
            ukmo_hd.write_ukmo_manifest(out_root, "20261201_12z", p_old, force_latest=False)
            latest = json.loads((out_root / "latest_ukmo_hd.json").read_text(encoding="utf-8"))
            self.assertEqual(latest["run_tag"], "20261202_00z")

            ukmo_hd.write_ukmo_manifest(out_root, "20261201_12z", p_old, force_latest=True)
            latest2 = json.loads((out_root / "latest_ukmo_hd.json").read_text(encoding="utf-8"))
            self.assertEqual(latest2["run_tag"], "20261201_12z")

    def test_greece_max_fhr_zero_when_only_north_greece_active(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_root = Path(td)
            projs = ukmo_hd.build_projectors("north_greece_zoom", include_prefectures=False)
            logos = mock.MagicMock()
            fake_orog = np.zeros((ukmo_hd.GR_NY, ukmo_hd.GR_NX), dtype=np.float32)
            with (
                mock.patch.object(gen, "fetch_orography_gr", return_value=fake_orog),
                mock.patch.object(gen, "_render_static_topography_views", return_value=1),
                mock.patch.object(gen, "fetch_multi_step_subgrids", return_value=(None, None, {})),
                mock.patch.object(gen, "_execute_step_render_job", return_value=(0, {}, 0)),
            ):
                payload = gen.process_ukmo_run(
                    projs, logos, "20261202", "00",
                    eu_fhrs=[], gr_fhrs=[0, 24], out_root=out_root, ea_fhrs=[], workers=1,
                )
            self.assertEqual(payload["greece_max_fhr"], 0)
            self.assertEqual(payload["north_greece_max_fhr"], 24)

    def test_bbox_patch_extent_without_canvas_draw(self) -> None:
        import matplotlib.pyplot as plt
        from ukmo_hd.chrome import _get_agg_renderer

        fig = plt.figure(figsize=(4, 3), dpi=100)
        ax = fig.add_axes([0.1, 0.1, 0.8, 0.8])
        ax.set_xlim(0.0, 100.0)
        ax.set_ylim(0.0, 100.0)
        t = ax.text(
            50.0, 50.0, "1037",
            fontsize=7.8, fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88),
        )
        renderer = _get_agg_renderer(fig, ax)
        patch = t.get_bbox_patch()
        self.assertIsNotNone(patch)
        t.update_bbox_position_size(renderer)
        bb = patch.get_window_extent(renderer)
        self.assertGreater(bb.width, 5.0)
        self.assertGreater(bb.height, 5.0)
        plt.close(fig)

    def test_streamline_darts_cover_full_domain(self) -> None:
        import matplotlib.pyplot as plt
        from matplotlib.collections import PolyCollection
        from ukmo_hd.chrome import _draw_streamlines

        proj = ukmo_hd.NorthGreeceLCCProjector(include_prefectures=False)
        u_map = np.full((proj.grid_ny, proj.grid_nx), 3.0, dtype=np.float32)
        v_map = np.full((proj.grid_ny, proj.grid_nx), -10.0, dtype=np.float32)

        fig = plt.figure(figsize=(6, 5), dpi=100)
        ax = fig.add_axes([0.05, 0.05, 0.9, 0.9])
        ax.set_xlim(proj.x_min, proj.x_max)
        ax.set_ylim(proj.y_min, proj.y_max)

        _draw_streamlines(ax, proj, u_map, v_map, arrow_spacing_px=68.0, min_arrow_sep_px=23.0)

        polys = [c for c in ax.collections if isinstance(c, PolyCollection)]
        self.assertEqual(len(polys), 1)
        paths = polys[0].get_paths()
        self.assertGreater(len(paths), 50)

        verts = np.vstack([p.vertices for p in paths])
        self.assertTrue(np.all(verts[:, 0] >= proj.x_min))
        self.assertTrue(np.all(verts[:, 0] <= proj.x_max))
        self.assertTrue(np.all(verts[:, 1] >= proj.y_min))
        self.assertTrue(np.all(verts[:, 1] <= proj.y_max))

        centroids = np.array([p.vertices.mean(axis=0) for p in paths])
        cx, cy = centroids[:, 0], centroids[:, 1]
        x_span = proj.x_max - proj.x_min
        y_span = proj.y_max - proj.y_min

        self.assertGreater(np.sum(cy > proj.y_max - 0.08 * y_span), 0)
        self.assertGreater(np.sum(cy < proj.y_min + 0.08 * y_span), 0)
        self.assertGreater(np.sum(cx < proj.x_min + 0.08 * x_span), 0)
        self.assertGreater(np.sum(cx > proj.x_max - 0.08 * x_span), 0)

        mid_x = (cx > proj.x_min + 0.25 * x_span) & (cx < proj.x_max - 0.25 * x_span)
        self.assertGreaterEqual(int(np.sum(mid_x & (cy > proj.y_max - 0.08 * y_span))), 5)
        self.assertGreaterEqual(int(np.sum(mid_x & (cy < proj.y_min + 0.08 * y_span))), 5)
        plt.close(fig)

    def test_thickness_has_no_snow_references_and_clean_subtitles(self) -> None:
        from types import SimpleNamespace
        import matplotlib.pyplot as plt
        from ukmo_hd.chrome import _get_agg_renderer

        proj = ukmo_hd.NorthGreeceLCCProjector(include_prefectures=False)
        logos = SimpleNamespace(
            sqlogo=np.zeros((16, 16, 4), dtype=np.uint8),
            logo=np.zeros((16, 64, 4), dtype=np.uint8),
        )
        t850 = np.linspace(1250.0, 1380.0, proj.grid_ny * proj.grid_nx, dtype=np.float32).reshape(proj.grid_ny, proj.grid_nx)
        t925 = np.linspace(590.0, 670.0, proj.grid_ny * proj.grid_nx, dtype=np.float32).reshape(proj.grid_ny, proj.grid_nx)
        fields = {"thick_850_1000_m": t850, "thick_925_1000_m": t925}
        init_dt = dt.datetime(2026, 12, 2, 0, tzinfo=dt.timezone.utc)

        captured_figs = []
        with mock.patch("ukmo_hd.renderers.save_figure_atomic", side_effect=lambda fig, *a, **kw: captured_figs.append(fig)):
            ukmo_hd.render_thick_850_1000(proj, logos, fields, init_dt, init_dt, 24, Path("/tmp/t850.png"))
            ukmo_hd.render_thick_925_1000(proj, logos, fields, init_dt, init_dt, 24, Path("/tmp/t925.png"))

        try:
            self.assertEqual(len(captured_figs), 2)
            for fig in captured_figs:
                texts = " | ".join(t.get_text() for t in fig.texts)
                low = texts.lower()
                self.assertNotIn("snow", low)
                self.assertNotIn("sleet", low)
                self.assertNotIn("1300", low)
                self.assertNotIn("625", low)
                renderer = _get_agg_renderer(fig, fig.axes[0])
                for txt in fig.texts[:2]:
                    bb = txt.get_window_extent(renderer).transformed(fig.transFigure.inverted())
                    self.assertLess(bb.x1, 0.790)
        finally:
            for fig in captured_figs:
                plt.close(fig)

        guide_path = Path(__file__).resolve().parent.parent / "PARAMETERS_GUIDE.md"
        if guide_path.is_file():
            guide_text = guide_path.read_text(encoding="utf-8")
            for slug in ("thick_850_1000", "thick_925_1000"):
                block = guide_text.split(f"### `{slug}`")[1].split("\n### ")[0].lower()
                for banned in ("snow", "χιον", "sleet", "1300", "625"):
                    self.assertNotIn(banned, block)

    def test_precip_mslp_is_pure_precip_without_snow_overlay(self) -> None:
        from types import SimpleNamespace
        import matplotlib.pyplot as plt
        from matplotlib.contour import QuadContourSet
        from ukmo_hd.chrome import _get_agg_renderer

        proj = ukmo_hd.NorthGreeceLCCProjector(include_prefectures=False)
        logos = SimpleNamespace(
            sqlogo=np.zeros((16, 16, 4), dtype=np.uint8),
            logo=np.zeros((16, 64, 4), dtype=np.uint8),
        )
        precip = np.full((proj.grid_ny, proj.grid_nx), 5.0, dtype=np.float32)
        tw2m = np.linspace(-2.0, 3.0, proj.grid_ny * proj.grid_nx, dtype=np.float32).reshape(proj.grid_ny, proj.grid_nx)
        mslp = np.full((proj.grid_ny, proj.grid_nx), 1016.0, dtype=np.float32)
        fields = {"precip_mm": precip, "tw2m_c": tw2m, "mslp_hpa": mslp}
        init_dt = dt.datetime(2026, 12, 2, 0, tzinfo=dt.timezone.utc)

        captured_figs = []
        with mock.patch("ukmo_hd.renderers.save_figure_atomic", side_effect=lambda fig, *a, **kw: captured_figs.append(fig)):
            ukmo_hd.render_precip_mslp(proj, logos, fields, 1, init_dt, init_dt, 24, Path("/tmp/pr1.png"))
            ukmo_hd.render_precip_mslp(proj, logos, fields, 6, init_dt, init_dt, 78, Path("/tmp/pr6.png"))

        try:
            self.assertEqual(len(captured_figs), 2)
            for fig in captured_figs:
                ax = max(fig.axes, key=lambda a: len(a.collections))
                hatched_sets = [
                    c for c in ax.collections
                    if isinstance(c, QuadContourSet) and any(h is not None for h in (getattr(c, "hatches", None) or ()))
                ]
                self.assertEqual(len(hatched_sets), 0)
                self.assertIsNone(ax.get_legend())
                renderer = _get_agg_renderer(fig, ax)
                for txt in fig.texts[:2]:
                    low = txt.get_text().lower()
                    for banned in ("snow", "sleet", "tw"):
                        self.assertNotIn(banned, low)
                    bb = txt.get_window_extent(renderer).transformed(fig.transFigure.inverted())
                    self.assertLess(bb.x1, 0.790)
        finally:
            for fig in captured_figs:
                plt.close(fig)

        guide_path = Path(__file__).resolve().parent.parent / "PARAMETERS_GUIDE.md"
        if guide_path.is_file():
            guide_text = guide_path.read_text(encoding="utf-8")
            precip_block = guide_text.split("### `precip_mslp`")[1].split("\n### ")[0].lower()
            for banned in ("hatch", "stipple", "sleet", "tw 1.5"):
                self.assertNotIn(banned, precip_block)

    def test_conformal_vorticity_solid_body_and_no_polar_blowup(self) -> None:
        omega = 7.2921159e-5
        r_m = ukmo_hd.EARTH_R_KM * 1000.0
        for cls in (ukmo_hd.EuroAtlanticPSProjector, ukmo_hd.EuropeLCCProjector):
            with self.subTest(proj=cls.__name__):
                proj = cls(include_prefectures=False)
                phi = np.radians(proj.lat_2d)
                # Solid-body rotation: u = U0 cos(phi), v = 0 => zeta = 2 U0 sin(phi) / R
                u0 = 20.0
                um, vm = proj.rotate_vectors(u0 * np.cos(phi), np.zeros_like(phi))
                zeta = proj.conformal_vorticity_1e5(um, vm).astype(np.float64) * 1e-5
                z_exact = 2.0 * u0 * np.sin(phi) / r_m
                rel_err = np.max(np.abs(zeta[3:-3, 3:-3] - z_exact[3:-3, 3:-3])) / np.max(np.abs(z_exact))
                self.assertLess(rel_err, 5e-4)

                # Pure zonal solid-body flow has zero planetary & relative vorticity advection
                pva_zonal = proj.conformal_abs_vort_advection_1e9(um, vm, smooth_km=40.0)
                self.assertTrue(np.all(np.isfinite(pva_zonal)))
                self.assertLess(float(np.max(np.abs(pva_zonal[20:-20, 20:-20]))), 0.25)

                # Pure meridional uniform wind v = 20 m/s produces negative planetary beta-advection -2*omega*v*cos(phi)/R
                um_m, vm_m = proj.rotate_vectors(np.zeros_like(phi), np.full_like(phi, 20.0))
                pva_merid = proj.conformal_abs_vort_advection_1e9(um_m, vm_m, smooth_km=20.0)
                mid = (proj.lat_2d > 40.0) & (proj.lat_2d < 55.0)
                mid[:25, :] = mid[-25:, :] = mid[:, :25] = mid[:, -25:] = False
                beta_expected = (-2.0 * omega * 20.0 * np.cos(phi[mid]) / r_m) * 1e9
                self.assertLess(float(np.median(np.abs(pva_merid[mid] - beta_expected))), 0.15)

    def test_above_ground_trapezoidal_weights_exclude_subsurface(self) -> None:
        levels_pa = [50000.0, 60000.0, 70000.0, 80000.0, 85000.0]
        # 2x2 grid: (0,0) lowland (all above), (0,1) mountain 2500 m (800 & 850 underground),
        # (1,0) high peak 4800 m (only 500 above), (1,1) extreme 6000 m (all below -> fallback to 500)
        z_vals = np.array([5500.0, 4200.0, 3000.0, 1900.0, 1450.0], dtype=np.float32)[:, None, None]
        z_cube = np.broadcast_to(z_vals, (5, 2, 2)).copy()
        orog = np.array([[100.0, 2500.0], [4800.0, 6000.0]], dtype=np.float32)

        rh = np.array([40.0, 60.0, 80.0, 9999.0, 9999.0], dtype=np.float32)[:, None, None]
        rh = np.broadcast_to(rh, (5, 2, 2)).copy()
        rh[3, 0, 0] = 50.0
        rh[4, 0, 0] = 50.0

        got = gen.compute_mass_weighted_mean_scalar(rh, levels_pa, 50000.0, 85000.0, z_cube=z_cube, orog_m=orog)
        # (0,1): only 500, 600, 700 hPa valid (equal 100 hPa steps => weights 0.25, 0.5, 0.25) -> 60.0
        self.assertAlmostEqual(float(got[0, 1]), 60.0, places=4)
        # (1,0) and (1,1): fallback to highest level (500 hPa = 40.0)
        self.assertAlmostEqual(float(got[1, 0]), 40.0, places=4)
        self.assertAlmostEqual(float(got[1, 1]), 40.0, places=4)

        u_m, v_m = gen.compute_mass_weighted_mean_wind(rh, -rh, levels_pa, 50000.0, 85000.0, z_cube=z_cube, orog_m=orog)
        self.assertAlmostEqual(float(u_m[0, 1]), 60.0, places=4)
        self.assertAlmostEqual(float(v_m[0, 1]), -60.0, places=4)

    def test_wind10m_monotonic_greens_and_wcag_contrast(self) -> None:
        import matplotlib.colors as mcolors
        from ukmo_hd.chrome import _wcag_contrast_text_color

        def _lum(hx: str) -> float:
            r, g, b = mcolors.to_rgb(hx)
            return 0.299 * r + 0.587 * g + 0.114 * b

        green_lums = [_lum(c) for c in pal.WIND10M_COLORS[:5]]
        self.assertEqual(green_lums, sorted(green_lums, reverse=True))
        self.assertEqual(len(pal.RH_COLORS), 11)
        self.assertEqual(_wcag_contrast_text_color("#fca311"), "#0f172a")
        self.assertEqual(_wcag_contrast_text_color("#fb923c"), "#0f172a")
        self.assertEqual(_wcag_contrast_text_color("#e63946"), "white")
        self.assertEqual(_wcag_contrast_text_color("#7209b7"), "white")

    def test_gust6h_max_subtitle_never_contradicts_peak(self) -> None:
        from types import SimpleNamespace
        import matplotlib.pyplot as plt

        proj = ukmo_hd.NorthGreeceLCCProjector(include_prefectures=False)
        logos = SimpleNamespace(
            sqlogo=np.zeros((16, 16, 4), dtype=np.uint8),
            logo=np.zeros((16, 64, 4), dtype=np.uint8),
        )
        init_dt = dt.datetime(2026, 12, 2, 0, tzinfo=dt.timezone.utc)

        # Case 1: tiny 64 km/h spike damped below 62 by 12.5 km Gaussian smoothing
        g1 = np.full((proj.grid_ny, proj.grid_nx), 35.0, dtype=np.float32)
        g1[proj.grid_ny // 2, proj.grid_nx // 2] = 64.0
        # Case 2: whole domain > 62, crossing 89
        g2 = np.linspace(70.0, 96.0, proj.grid_ny * proj.grid_nx, dtype=np.float32).reshape(proj.grid_ny, proj.grid_nx)

        figs = []
        with mock.patch("ukmo_hd.renderers.save_figure_atomic", side_effect=lambda f, *a, **kw: figs.append(f)):
            ukmo_hd.render_gust6h_max(proj, logos, {"gust6h_kmh": g1}, init_dt, init_dt, 78, Path("/tmp/g1.png"))
            ukmo_hd.render_gust6h_max(proj, logos, {"gust6h_kmh": g2}, init_dt, init_dt, 78, Path("/tmp/g2.png"))
        try:
            sub1 = figs[0].texts[1].get_text().lower()
            sub2 = figs[1].texts[1].get_text().lower()
            self.assertNotIn("not reached", sub1)
            self.assertIn("62", sub1)
            self.assertIn("89", sub2)
        finally:
            for f in figs:
                plt.close(f)

    def test_caspian_sea_hole_loaded_in_lake_polys(self) -> None:
        for cls in (ukmo_hd.EuropeLCCProjector, ukmo_hd.EuroAtlanticPSProjector):
            with self.subTest(proj=cls.__name__):
                proj = cls(include_prefectures=False)
                self.assertGreaterEqual(len(proj.lake_polys), 1)

    def test_http_range_200_vs_206_and_lru_eviction(self) -> None:
        payload = bytes((i * 37 + 13) % 256 for i in range(4096))

        class _FakeResp:
            def __init__(self, status_code: int, content: bytes, headers: dict[str, str] | None = None) -> None:
                self.status_code = status_code
                self.content = content
                self.headers = headers or {}

        # Server ignores Range and replies 200 OK with full entity starting at byte 0
        sess_200 = mock.MagicMock()
        sess_200.get.return_value = _FakeResp(200, payload)
        chunks = gen._coalesce_and_fetch_chunks(
            sess_200, "https://example.test/f.nc",
            [((0, 0, 0), 1000, 128), ((0, 0, 1), 1200, 64)],
        )
        self.assertEqual(chunks[(0, 0, 0)], payload[1000:1128])
        self.assertEqual(chunks[(0, 0, 1)], payload[1200:1264])

        # PagedHttpRangeFile handles 200 OK slicing & enforces max_pages LRU bound
        rf = gen.PagedHttpRangeFile(sess_200, "https://example.test/f.nc", page_size=256, max_pages=3)
        for off in (0, 256, 512, 1024, 2048, 3072):
            rf.seek(off)
            self.assertEqual(rf.read(50), payload[off : off + 50])
            self.assertLessEqual(len(rf._pages), 3)

        # Truncated 206 triggers retry and succeeds on valid 206
        calls = {"n": 0}

        def _fake_get(_url: str, headers: dict[str, str], timeout: int = 45) -> _FakeResp:
            calls["n"] += 1
            rng = headers["Range"].split("=")[1]
            s_i, e_i = (int(x) for x in rng.split("-"))
            if calls["n"] == 1:
                return _FakeResp(206, payload[s_i : s_i + 10], {"Content-Range": f"bytes {s_i}-{e_i}/{len(payload)}"})
            return _FakeResp(206, payload[s_i : e_i + 1], {"Content-Range": f"bytes {s_i}-{e_i}/{len(payload)}"})

        sess_retry = mock.MagicMock()
        sess_retry.get.side_effect = _fake_get
        with mock.patch.object(gen.time, "sleep"):
            got_c = gen._coalesce_and_fetch_chunks(sess_retry, "https://example.test/r.nc", [((0, 0, 0), 500, 100)])
        self.assertEqual(got_c[(0, 0, 0)], payload[500:600])
        self.assertEqual(calls["n"], 2)

    def test_precip_accumulator_batching_and_3h_collapse_exact(self) -> None:
        def _fake_fetch(_ymd: str, _cyc: str, step: int, _pt: str, subgrid: str, _cdir: Path) -> np.ndarray:
            sp = gen.SUBGRID_SPECS[subgrid]
            return np.full((sp["ny"], sp["nx"]), float(step), dtype=np.float32)

        with tempfile.TemporaryDirectory() as td, mock.patch.object(gen, "_fetch_raw_precip_subgrid", side_effect=_fake_fetch):
            acc = gen.PrecipAccumulator("20261202", "00", Path(td), ea_max_fhr=27, eu_max_fhr=27, gr_max_fhr=27)
            # Non-multiple-of-3 Greece rolling 24h window [1, 25] -> sum(2..25) = 324.0
            gr_24_at_25 = acc.get_window_precip("gr", 1, 25)
            self.assertAlmostEqual(float(gr_24_at_25[0, 0]), float(sum(range(2, 26))), places=3)
            # 1h Greece window [24, 25] -> 25.0
            self.assertAlmostEqual(float(acc.get_window_precip("gr", 24, 25)[0, 0]), 25.0, places=3)
            # 1h Greece window [23, 24] from collapsed triplet -> 24.0
            self.assertAlmostEqual(float(acc.get_window_precip("gr", 23, 24)[0, 0]), 24.0, places=3)
            # Confirm ea triplets collapsed (at f025: 2 leading 1h + 7 collapsed 3h + 1 trailing 1h = 10 vs 24 raw)
            self.assertLessEqual(len(acc._recent), 10)
            # Aligned EA 3h [24, 27] -> 25+26+27 = 78.0 and 24h [3, 27] -> sum(4..27)
            self.assertAlmostEqual(float(acc.get_window_precip("ea", 24, 27)[0, 0]), 78.0, places=3)
            self.assertAlmostEqual(float(acc.get_window_precip("ea", 3, 27)[0, 0]), float(sum(range(4, 28))), places=3)
            # At aligned f027, rolling 24h window holds exactly 8 collapsed 3h buckets (instead of 24 hourly)
            self.assertEqual(len(acc._recent), 8)

    def test_manifest_recovers_from_corrupt_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_root = Path(td)
            mpath = out_root / "20261202_00z" / "manifest.json"
            mpath.parent.mkdir(parents=True, exist_ok=True)
            mpath.write_text("{corrupt json", encoding="utf-8")
            payload = {
                "model": "ukmo_hd", "run_tag": "20261202_00z", "init_utc": "2026-12-02T00:00Z",
                "europe_max_fhr": 0, "euro_atlantic_max_fhr": 0, "greece_max_fhr": 0, "north_greece_max_fhr": 6,
                "views": {"north_greece_zoom": {"z500_mslp": [{"fhr": 6, "valid_utc": "2026-12-02T06:00Z", "path": "a.png"}]}},
            }
            ukmo_hd.write_ukmo_manifest(out_root, "20261202_00z", payload)
            doc = json.loads(mpath.read_text(encoding="utf-8"))
            self.assertEqual(doc["run_tag"], "20261202_00z")

    def test_all_56_slugs_render_with_declared_keys_and_no_logo_overlap(self) -> None:
        from types import SimpleNamespace
        import matplotlib.pyplot as plt
        from ukmo_hd.chrome import _get_agg_renderer

        self.assertEqual(set(ukmo_hd.SLUG_REQUIRED_SUB_KEYS.keys()), set(ukmo_hd.ALL_SLUGS))
        proj = ukmo_hd.NorthGreeceLCCProjector(include_prefectures=False)
        logos = SimpleNamespace(
            sqlogo=np.zeros((16, 16, 4), dtype=np.uint8),
            logo=np.zeros((16, 64, 4), dtype=np.uint8),
        )
        ny, nx = ukmo_hd.GR_NY, ukmo_hd.GR_NX
        grad = np.linspace(0.0, 1.0, ny * nx, dtype=np.float32).reshape(ny, nx)
        sub_all: dict[str, np.ndarray] = {
            "z500_dam": 530.0 + 40.0 * grad,
            "z850_dam": 140.0 + 18.0 * grad,
            "z925_dam": 70.0 + 15.0 * grad,
            "thick_850_1000_m": 1260.0 + 120.0 * grad,
            "thick_925_1000_m": 600.0 + 60.0 * grad,
            "mslp_hpa": 1005.0 + 25.0 * grad,
            "precip_mm": 0.2 + 8.0 * grad,
            "accum_precip_mm": 1.0 + 30.0 * grad,
            "precip_24h_mm": 1.0 + 20.0 * grad,
            "t850_c": -6.0 + 16.0 * grad,
            "t925_c": -4.0 + 16.0 * grad,
            "t2m_c": -2.0 + 18.0 * grad,
            "tw2m_c": -3.0 + 15.0 * grad,
            "td2m_c": -5.0 + 14.0 * grad,
            "rh2m_pct": 25.0 + 70.0 * grad,
            "theta_e850_c": 10.0 + 30.0 * grad,
            "u10": -5.0 + 15.0 * grad, "v10": -4.0 + 12.0 * grad,
            "u300": 25.0 + 30.0 * grad, "v300": -10.0 + 20.0 * grad,
            "u500": 10.0 + 20.0 * grad, "v500": -8.0 + 16.0 * grad,
            "u700": 5.0 + 15.0 * grad, "v700": -6.0 + 12.0 * grad,
            "u850": 2.0 + 12.0 * grad, "v850": -5.0 + 10.0 * grad,
            "u_mean_850_500": 6.0 + 16.0 * grad, "v_mean_850_500": -6.0 + 12.0 * grad,
            "shear01_u": 2.0 + 10.0 * grad, "shear01_v": -2.0 + 8.0 * grad,
            "shear03_u": 4.0 + 14.0 * grad, "shear03_v": -4.0 + 10.0 * grad,
            "shear06_u": 6.0 + 20.0 * grad, "shear06_v": -5.0 + 12.0 * grad,
            "gust6h_kmh": 20.0 + 75.0 * grad,
            "zfreeze_m": 200.0 + 2500.0 * grad,
            "zwbz_m": 100.0 + 2000.0 * grad,
            "rh850_pct": 20.0 + 75.0 * grad,
            "rh700_pct": 20.0 + 75.0 * grad,
            "rh500_pct": 20.0 + 75.0 * grad,
            "rh_850_500_pct": 20.0 + 75.0 * grad,
            "mlcape_jkg": 50.0 + 800.0 * grad,
            "mlcin_jkg": -180.0 * grad,
            "vort850_1e5": -8.0 + 16.0 * grad,
            "vort700_1e5": -8.0 + 16.0 * grad,
            "vort500_1e5": -8.0 + 16.0 * grad,
            "orog_m": 2000.0 * (grad > 0.92).astype(np.float32),
            "cloud_total_pct": 100.0 * grad,
            "cloud_low_pct": 100.0 * grad,
            "cloud_mid_pct": 100.0 * grad,
            "cloud_high_pct": 100.0 * grad,
            "cloud_conv_pct": 100.0 * grad,
            "cloud_below1000ft_pct": np.where(grad > 0.85, np.nan, 100.0 * grad).astype(np.float32),
            "fog_pct": 100.0 * grad,
            "vis_km": 0.3 + 25.0 * grad,
            "vv850_cms": np.where(grad > 0.92, np.nan, -15.0 + 30.0 * grad).astype(np.float32),
            "vv700_cms": np.where(grad > 0.96, np.nan, -15.0 + 30.0 * grad).astype(np.float32),
            "vv500_cms": -15.0 + 30.0 * grad,
            "swe_mm": 50.0 * grad,
            "dswe_24h_mm": -10.0 + 20.0 * grad,
            "solar_wm2": 600.0 * grad,
            "lapse_700_500_ckm": 4.5 + 4.0 * grad,
            "lapse_850_500_ckm": 4.5 + 4.0 * grad,
            "tadv850_kh": -2.5 + 5.0 * grad,
            "pva500_1e9": -12.0 + 24.0 * grad,
            "mslp_tend3h_hpa": -4.0 + 8.0 * grad,
        }
        init_dt = dt.datetime(2026, 12, 2, 0, tzinfo=dt.timezone.utc)
        empty_sc = {tag: ([], []) for tag in ("850", "700", "500", "mean_850_500")}

        for slug in ukmo_hd.ALL_SLUGS:
            with self.subTest(slug=slug):
                req = ukmo_hd.required_subgrid_keys_for_slugs([slug])
                pf = ukmo_hd.project_ukmo_fields(proj, sub_all, needed_keys=req)
                figs: list = []
                with mock.patch("ukmo_hd.renderers.save_figure_atomic", side_effect=lambda f, *a, **kw: figs.append(f)):
                    if slug == "topography":
                        ukmo_hd.render_topography(proj, logos, pf, init_dt, init_dt, 0, Path("/tmp/topo.png"))
                    else:
                        ukmo_hd.RENDERER_REGISTRY[slug](proj, logos, pf, init_dt, init_dt, 24, Path(f"/tmp/{slug}.png"), "png8", empty_sc)
                self.assertEqual(len(figs), 1)
                fig = figs[0]
                try:
                    ax = max(fig.axes, key=lambda a: len(a.collections))
                    renderer = _get_agg_renderer(fig, ax)
                    # Check title and optional subtitle (skip domain badge / run metadata / Valid pill / footer)
                    for txt in fig.texts[:2]:
                        t_str = txt.get_text()
                        if t_str == proj.domain_badge:
                            continue
                        bb = txt.get_window_extent(renderer).transformed(fig.transFigure.inverted())
                        self.assertLessEqual(bb.x1, 0.791, msg=f"{slug} header text overflow: {t_str!r} x1={bb.x1:.4f}")
                finally:
                    plt.close(fig)

    def test_native_terrain_prefill_blocks_subsurface_leak_and_conformal_scalar_adv(self) -> None:
        proj = ukmo_hd.NorthGreeceLCCProjector(include_prefectures=False)
        ny, nx = ukmo_hd.GR_NY, ukmo_hd.GR_NX
        z850 = np.full((ny, nx), 150.0, dtype=np.float32)  # 1500 m ASL
        orog = np.full((ny, nx), 200.0, dtype=np.float32)
        orog[110:122, 165:177] = 2400.0  # Mountain piercing 850 hPa inside N. Greece domain
        te_nat = np.full((ny, nx), 14.0, dtype=np.float32)
        te_nat[110:122, 165:177] = 99.0  # Extreme fake subsurface theta-e spike
        t850_nat = np.full((ny, nx), -2.0, dtype=np.float32)
        t850_nat[110:122, 165:177] = 25.0  # Fake subsurface T850 spike
        vv700 = np.zeros((ny, nx), dtype=np.float32)
        vv700[112:118, 168:174] = np.nan
        rh700 = np.full((ny, nx), 45.0, dtype=np.float32)
        rh700[112:118, 168:174] = 100.0

        pf = ukmo_hd.project_ukmo_fields(proj, {
            "orog_m": orog, "z850_dam": z850, "theta_e850_c": te_nat,
            "t850_c": t850_nat, "vv700_cms": vv700, "rh700_pct": rh700,
        })
        # Zero leakage of the +99 C underground theta-e or 100% rh700 spike anywhere on projected grid
        self.assertTrue(np.allclose(pf["theta_e850_c"], 14.0, atol=1e-3))
        self.assertTrue(np.allclose(pf["rh700_pct"], 45.0, atol=1e-3))
        # t850_free_c is clean free-atm (-2 C), while classic t850_c remains unmasked/untouched
        self.assertTrue(np.allclose(pf["t850_free_c"], -2.0, atol=1e-3))
        self.assertGreater(float(pf["t850_c"].max()), 20.0)
        self.assertTrue(np.any(pf["below_850_m"] >= 0.0))
        self.assertTrue(np.any(pf["below_700_frac"] >= 0.5))

        # Analytical conformal scalar advection check: T = c * lat_rad, pure northward flow v = 10 m/s
        r_m = ukmo_hd.EARTH_R_KM * 1000.0
        for cls in (ukmo_hd.EuroAtlanticPSProjector, ukmo_hd.EuropeLCCProjector):
            p = cls(include_prefectures=False)
            t_field = -30.0 * np.radians(p.lat_2d)  # dT/dy_earth = -30 / R
            um, vm = p.rotate_vectors(np.zeros_like(p.lat_2d), np.full_like(p.lat_2d, 10.0))
            adv = p.conformal_scalar_advection(um, vm, t_field)
            expected = 10.0 * (30.0 / r_m)  # warm advection (+): -v * (-30/R)
            rel_err = np.max(np.abs(adv[4:-4, 4:-4] - expected)) / expected
            self.assertLess(rel_err, 5e-4)

    def test_contour_closure_clabels_hl_and_spot_collision_free(self) -> None:
        from types import SimpleNamespace
        import matplotlib.pyplot as plt
        from ukmo_hd.chrome import _boxes_overlap, _get_agg_renderer, _text_window_box

        logos = SimpleNamespace(
            sqlogo=np.zeros((16, 16, 4), dtype=np.uint8),
            logo=np.zeros((16, 64, 4), dtype=np.uint8),
        )
        init_dt = dt.datetime(2026, 12, 2, 0, tzinfo=dt.timezone.utc)

        # 1. Box-pill + %g 5-char contour labels with inline=True passed: paths intact & zero label overlap
        eu = ukmo_hd.EuropeLCCProjector(include_prefectures=False)
        fig, ax = ukmo_hd.create_ukmo_figure(
            eu, logos, "UKMO Closure Test", init_dt, init_dt, 24,
            pal.Z850_COLORS, pal.Z850_TICKS, "dam",
        )
        try:
            r_km = np.hypot(eu.xx, eu.yy)
            z_field = 148.5 - 12.0 * np.exp(-(r_km / 600.0) ** 2)
            cs = ax.contour(eu.xx, eu.yy, z_field, levels=np.arange(138.5, 149.5, 1.0), colors="#0f172a", linewidths=1.2, zorder=8)
            before_paths = [(p.vertices.copy(), None if p.codes is None else p.codes.copy()) for p in cs._paths]
            texts = ukmo_hd._place_clean_clabels(
                ax, eu, cs, fmt="%g", fontsize=7.8, color="#0f172a", stroke_color="white",
                inline=True, inline_spacing=4.0, min_tot_px=65.0, min_sep_px=58.0, same_seg_sep_px=150.0,
                max_per_seg=2, box_pill=True, zorder=13, char_count=4,
            )
            self.assertGreater(len(texts), 4)
            for (bv, bc), p in zip(before_paths, cs._paths):
                self.assertTrue(np.array_equal(bv, p.vertices))
                if bc is None:
                    self.assertIsNone(p.codes)
                else:
                    self.assertTrue(np.array_equal(bc, p.codes))
            ax_bb = ax.bbox
            for path in cs._paths:
                for comp in path._iter_connected_components():
                    v = comp.vertices
                    if len(v) < 2:
                        continue
                    closed = (comp.codes is not None and comp.codes[-1] == 79) or np.allclose(v[0], v[-1])
                    if not closed:
                        for px, py in ax.transData.transform(v[[0, -1]]):
                            self.assertFalse(
                                (ax_bb.x0 + 3.0 < px < ax_bb.x1 - 3.0) and (ax_bb.y0 + 3.0 < py < ax_bb.y1 - 3.0),
                            )
            renderer = _get_agg_renderer(fig, ax)
            px_per_pt = fig.dpi / 72.0
            boxes = [_text_window_box(t, renderer, px_per_pt, pad_px=0.0) for t in texts]
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    self.assertFalse(_boxes_overlap(boxes[i], boxes[j]), f"Clabel overlap: {texts[i].get_text()} vs {texts[j].get_text()}")
        finally:
            plt.close(fig)

        # 2. Synthetic High placed directly on Budapest must nudge clear of Budapest label
        fig_hl, ax_hl = ukmo_hd.create_ukmo_figure(
            eu, logos, "UKMO HL Nudge", init_dt, init_dt, 24,
            pal.Z500_COLORS, [str(t) for t in pal.Z500_TICKS], "dam",
        )
        try:
            ukmo_hd.add_coast_and_borders(ax_hl, eu)
            bx, by = eu.forward(np.array([19.04]), np.array([47.50]))
            d2 = (eu.xx - float(bx[0])) ** 2 + (eu.yy - float(by[0])) ** 2
            mslp_h = (1012.0 + 28.0 * np.exp(-d2 / (650.0 ** 2))).astype(np.float32)
            ukmo_hd.draw_pressure_centers(ax_hl, eu, mslp_h, mslp_raw=mslp_h)
            renderer = _get_agg_renderer(fig_hl, ax_hl)
            px_per_pt = fig_hl.dpi / 72.0
            bud_boxes = [_text_window_box(t, renderer, px_per_pt, pad_px=0.0) for t in ax_hl.texts if t.get_text() == "Budapest"]
            hl_texts = [t for t in ax_hl.texts if t.get_zorder() == 13]
            self.assertEqual(len(bud_boxes), 1)
            self.assertGreaterEqual(len(hl_texts), 2)
            for t in hl_texts:
                self.assertFalse(_boxes_overlap(_text_window_box(t, renderer, px_per_pt, pad_px=0.0), bud_boxes[0]))
        finally:
            plt.close(fig_hl)

        # 3. Greece draw_spot_values produces zero stroke-halo overlaps with 0°C clabels, cities, badges, and spots
        gr = ukmo_hd.GreeceLCCProjector(include_prefectures=False)
        t850_gr = (-4.0 + 10.0 * (gr.yy - gr.y_min) / (gr.y_max - gr.y_min) + 2.0 * np.sin(gr.xx / 250.0)).astype(np.float32)
        figs_sp: list = []
        with mock.patch("ukmo_hd.renderers.save_figure_atomic", side_effect=lambda f, *a, **kw: figs_sp.append(f)):
            ukmo_hd.render_t850(gr, logos, {"t850_c": t850_gr}, init_dt, init_dt, 24, Path("/tmp/gr_t850.png"))
        fig_sp = figs_sp[0]
        try:
            ax_sp = max(fig_sp.axes, key=lambda a: len(a.collections))
            renderer = _get_agg_renderer(fig_sp, ax_sp)
            px_per_pt = fig_sp.dpi / 72.0
            txt_boxes = [
                (t.get_text(), t.get_zorder(), _text_window_box(t, renderer, px_per_pt, pad_px=0.0))
                for t in ax_sp.texts if t.get_visible() and t.get_text()
            ]
            self.assertTrue(any(z == 13 for _, z, _ in txt_boxes))
            for i in range(len(txt_boxes)):
                t1, z1, b1 = txt_boxes[i]
                for j in range(i + 1, len(txt_boxes)):
                    t2, z2, b2 = txt_boxes[j]
                    if z1 == 13 or z2 == 13:
                        self.assertFalse(_boxes_overlap(b1, b2), f"Spot overlap: {t1} (z={z1}) vs {t2} (z={z2})")
        finally:
            plt.close(fig_sp)

    def test_resolve_ukmo_cycle_rejects_partial_date_or_cycle(self) -> None:
        with self.assertRaises(ValueError):
            gen.resolve_ukmo_cycle(mock.MagicMock(), "20261202", None, 24, False)
        with self.assertRaises(ValueError):
            gen.resolve_ukmo_cycle(mock.MagicMock(), None, "06", 24, False)

    def test_vort_and_tadv_fallback_without_wind_map_keys(self) -> None:
        import matplotlib.pyplot as plt
        from types import SimpleNamespace

        proj = ukmo_hd.NorthGreeceLCCProjector(include_prefectures=False)
        logos = SimpleNamespace(
            sqlogo=np.zeros((16, 16, 4), dtype=np.uint8),
            logo=np.zeros((16, 64, 4), dtype=np.uint8),
        )
        init_dt = dt.datetime(2026, 12, 2, 0, tzinfo=dt.timezone.utc)
        zeros = np.zeros((proj.grid_ny, proj.grid_nx), dtype=np.float32)
        captured: list = []
        with mock.patch("ukmo_hd.renderers.save_figure_atomic", side_effect=lambda f, *a, **kw: captured.append(f)):
            ukmo_hd.render_vort_map(proj, logos, {"vort500_1e5": zeros}, 500, init_dt, init_dt, 0, Path("/tmp/v500.png"))
            ukmo_hd.render_tadv_850(proj, logos, {"tadv850_kh": zeros, "t850_c": zeros}, init_dt, init_dt, 0, Path("/tmp/ta850.png"))
        self.assertEqual(len(captured), 2)
        for fig in captured:
            plt.close(fig)

    def test_mslp_hl_exact_pin_isobar_consistency_and_smart_clabels(self) -> None:
        from types import SimpleNamespace
        import matplotlib.pyplot as plt
        from scipy.interpolate import RegularGridInterpolator
        from ukmo_hd.chrome import (
            _boxes_overlap,
            _consistent_hl_value,
            _display_gradient_mag,
            _get_agg_renderer,
            _text_window_box,
        )

        # 1. Isobar-consistent integer rounding prevents false exterior values for step >= 2
        self.assertEqual(_consistent_hl_value(1034.6, "max", 5), 1034)
        self.assertEqual(_consistent_hl_value(965.4, "min", 5), 966)
        self.assertEqual(_consistent_hl_value(1010.2, "min", 2), 1011)
        self.assertEqual(_consistent_hl_value(1033.98, "max", 2), 1033)
        self.assertEqual(_consistent_hl_value(1012.1, "min", 1), 1012)

        logos = SimpleNamespace(
            sqlogo=np.zeros((16, 16, 4), dtype=np.uint8),
            logo=np.zeros((16, 64, 4), dtype=np.uint8),
        )
        init_dt = dt.datetime(2026, 12, 2, 0, tzinfo=dt.timezone.utc)
        eu = ukmo_hd.EuropeLCCProjector(include_prefectures=False)

        # 2a. High centered right on Budapest: clean H + value without crosshair or leader line
        fig_h, ax_h = ukmo_hd.create_ukmo_figure(
            eu, logos, "UKMO High Pin Test", init_dt, init_dt, 24,
            pal.Z500_COLORS, [str(t) for t in pal.Z500_TICKS], "dam",
        )
        try:
            ukmo_hd.add_coast_and_borders(ax_h, eu)
            bx, by = eu.forward(np.array([19.04]), np.array([47.50]))
            bx0, by0 = float(bx[0]), float(by[0])
            d2 = (eu.xx - bx0) ** 2 + (eu.yy - by0) ** 2
            mslp_h = (1012.0 + 28.0 * np.exp(-d2 / (650.0 ** 2))).astype(np.float32)
            ukmo_hd.draw_pressure_centers(ax_h, eu, mslp_h, mslp_raw=mslp_h)

            crosses_h = [ln for ln in ax_h.lines if abs(float(ln.get_zorder()) - 12.8) < 1e-6]
            leaders_h = [ln for ln in ax_h.lines if abs(float(ln.get_zorder()) - 12.6) < 1e-6]
            self.assertEqual(len(crosses_h), 0)
            self.assertEqual(len(leaders_h), 0)
            renderer_h = _get_agg_renderer(fig_h, ax_h)
            px_per_pt_h = fig_h.dpi / 72.0
            bud_bb_h = [_text_window_box(t, renderer_h, px_per_pt_h, pad_px=0.0) for t in ax_h.texts if t.get_text() == "Budapest"][0]
            hl_texts_h = [t for t in ax_h.texts if t.get_zorder() == 13]
            self.assertEqual(len(hl_texts_h), 2)
            self.assertEqual(hl_texts_h[0].get_text(), "H")
            for t in hl_texts_h:
                self.assertFalse(_boxes_overlap(_text_window_box(t, renderer_h, px_per_pt_h, pad_px=0.0), bud_bb_h))
        finally:
            plt.close(fig_h)

        # 2b. Low centered right on Budapest: exact red x cross pin, hairline leader, compact nudge inside core
        fig_hl, ax_hl = ukmo_hd.create_ukmo_figure(
            eu, logos, "UKMO Low Pin Test", init_dt, init_dt, 24,
            pal.Z500_COLORS, [str(t) for t in pal.Z500_TICKS], "dam",
        )
        try:
            ukmo_hd.add_coast_and_borders(ax_hl, eu)
            bx, by = eu.forward(np.array([19.04]), np.array([47.50]))
            bx0, by0 = float(bx[0]), float(by[0])
            d2 = (eu.xx - bx0) ** 2 + (eu.yy - by0) ** 2
            mslp_l = (1012.0 - 28.0 * np.exp(-d2 / (650.0 ** 2))).astype(np.float32)
            ukmo_hd.draw_pressure_centers(ax_hl, eu, mslp_l, mslp_raw=mslp_l)

            crosses = [ln for ln in ax_hl.lines if abs(float(ln.get_zorder()) - 12.8) < 1e-6]
            leaders = [ln for ln in ax_hl.lines if abs(float(ln.get_zorder()) - 12.6) < 1e-6]
            self.assertEqual(len(crosses), 1)
            self.assertEqual(len(leaders), 1)
            cx_d, cy_d = float(crosses[0].get_xdata()[0]), float(crosses[0].get_ydata()[0])
            self.assertLess(math.hypot(cx_d - bx0, cy_d - by0), 0.5 * eu.dx_km)

            renderer = _get_agg_renderer(fig_hl, ax_hl)
            px_per_pt = fig_hl.dpi / 72.0
            bud_bb = [_text_window_box(t, renderer, px_per_pt, pad_px=0.0) for t in ax_hl.texts if t.get_text() == "Budapest"][0]
            hl_texts = [t for t in ax_hl.texts if t.get_zorder() == 13]
            self.assertEqual(len(hl_texts), 2)
            self.assertEqual(hl_texts[0].get_text(), "L")
            cross_px = ax_hl.transData.transform((cx_d, cy_d))
            interp_m = RegularGridInterpolator((eu.y_1d, eu.x_1d), mslp_l, bounds_error=False, fill_value=np.nan)
            for t in hl_texts:
                self.assertFalse(_boxes_overlap(_text_window_box(t, renderer, px_per_pt, pad_px=0.0), bud_bb))
            lx_p, ly_p = ax_hl.transData.transform(hl_texts[0].get_position())
            vx_p, vy_p = ax_hl.transData.transform(hl_texts[1].get_position())
            mid_px = (0.5 * (lx_p + vx_p), 0.5 * (ly_p + vy_p))
            mid_xd, mid_yd = ax_hl.transData.inverted().transform(mid_px)
            self.assertLessEqual(float(interp_m([[mid_yd, mid_xd]])[0]), 988.0)
            self.assertLess(math.hypot(mid_px[0] - cross_px[0], mid_px[1] - cross_px[1]), 65.0)
        finally:
            plt.close(fig_hl)

        # 3. Smart clabels: skip tiny <120 px loop, enforce >=180 px same-level separation, zero overlap & exact curve fit
        fig_c, ax_c = ukmo_hd.create_ukmo_figure(
            eu, logos, "UKMO Smart Clabel Test", init_dt, init_dt, 24,
            pal.Z500_COLORS, [str(t) for t in pal.Z500_TICKS], "dam",
        )
        try:
            r_km = np.hypot(eu.xx, eu.yy)
            p_field = (1008.0 + 20.10 * np.exp(-(r_km / 680.0) ** 2)).astype(np.float32)
            cs = ax_c.contour(eu.xx, eu.yy, p_field, levels=[1012.0, 1016.0, 1020.0, 1024.0, 1028.0], colors="black", linewidths=1.2)
            before_paths = [(p.vertices.copy(), None if p.codes is None else p.codes.copy()) for p in cs._paths]
            _get_agg_renderer(fig_c, ax_c)
            grad_p = _display_gradient_mag(ax_c, eu, p_field)
            texts = ukmo_hd._place_clean_clabels(
                ax_c, eu, cs, fmt="%d", fontsize=7.8, color="white", stroke_color="black",
                min_tot_px=65.0, min_sep_px=58.0, same_seg_sep_px=200.0, max_per_seg=2,
                stroke_lw=2.8, zorder=12, smart_place=True, min_closed_px=120.0,
                same_level_sep_px=180.0, grad_field=grad_p, contour_step=4.0, exact_badges=True,
            )
            self.assertGreater(len(texts), 3)
            for (bv, bc), p in zip(before_paths, cs._paths):
                self.assertTrue(np.array_equal(bv, p.vertices))
                self.assertTrue((bc is None and p.codes is None) or np.array_equal(bc, p.codes))
            self.assertNotIn("1028", [t.get_text() for t in texts])

            renderer = _get_agg_renderer(fig_c, ax_c)
            px_per_pt = fig_c.dpi / 72.0
            interp_p = RegularGridInterpolator((eu.y_1d, eu.x_1d), p_field, bounds_error=False, fill_value=np.nan)
            by_lvl: dict[str, list[tuple[float, float]]] = {}
            boxes = []
            for t in texts:
                xd, yd = t.get_position()
                lev = float(t.get_text())
                self.assertLess(abs(float(interp_p([[yd, xd]])[0]) - lev), 0.05)
                px_pt = ax_c.transData.transform((xd, yd))
                for ox, oy in by_lvl.get(t.get_text(), ()):
                    self.assertGreaterEqual(math.hypot(px_pt[0] - ox, px_pt[1] - oy), 180.0)
                by_lvl.setdefault(t.get_text(), []).append((float(px_pt[0]), float(px_pt[1])))
                boxes.append(_text_window_box(t, renderer, px_per_pt, pad_px=0.0))
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    self.assertFalse(_boxes_overlap(boxes[i], boxes[j]))
        finally:
            plt.close(fig_c)

    def test_visual_consistency_unification(self) -> None:
        import matplotlib.pyplot as plt
        from matplotlib.quiver import Quiver
        from PIL import Image

        logos = ukmo_hd.MapTemplateCache()
        init_dt = dt.datetime(2026, 12, 2, 0, tzinfo=dt.timezone.utc)
        valid_dt = init_dt + dt.timedelta(hours=24)

        self.assertEqual(ukmo_hd.PS_FIG_H_IN, 6.05)
        self.assertEqual(ukmo_hd.GreeceLCCProjector.domain_badge, "GREECE")
        self.assertEqual(len(pal.GREECE_CITIES), 16)
        self.assertEqual(len(pal.GREECE_MOUNTAINS), 10)
        self.assertEqual(len(pal.EURO_ATLANTIC_CITIES), 29)

        ea = ukmo_hd.EuroAtlanticPSProjector(include_prefectures=False)
        eu = ukmo_hd.EuropeLCCProjector(include_prefectures=False)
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
            "vis_km": np.where(wave > 0.0, 0.4, 8.0).astype(np.float32),
            "vv500_cms": (6.0 * wave).astype(np.float32),
        }

        captured: list[plt.Figure] = []
        with mock.patch("ukmo_hd.renderers.save_figure_atomic", side_effect=lambda f, *a, **k: captured.append(f)):
            ukmo_hd.render_t850(eu, logos, fields_eu, init_dt, valid_dt, 24, Path("/tmp/u_t850.png"))
            ukmo_hd.render_t2m(eu, logos, fields_eu, init_dt, valid_dt, 24, Path("/tmp/u_t2m.png"))
            ukmo_hd.render_td2m(eu, logos, fields_eu, init_dt, valid_dt, 24, Path("/tmp/u_td2m.png"))
            ukmo_hd.render_jet300(eu, logos, fields_eu, init_dt, valid_dt, 24, Path("/tmp/u_jet.png"))
            ukmo_hd.render_wind10m(eu, logos, fields_eu, init_dt, valid_dt, 24, Path("/tmp/u_w10.png"))
            ukmo_hd.render_visibility(eu, logos, fields_eu, init_dt, valid_dt, 24, Path("/tmp/u_vis.png"))
            ukmo_hd.render_vertical_velocity(eu, logos, fields_eu, 500, init_dt, valid_dt, 24, Path("/tmp/u_vv500.png"))

        try:
            fig_t850, fig_t2m, fig_td2m, fig_jet, fig_w10, fig_vis, fig_vv = captured
            for fig in (fig_t850, fig_t2m, fig_td2m):
                map_ax = max(fig.axes, key=lambda a: len(a.collections))
                self.assertGreater(len([t for t in map_ax.texts if float(t.get_zorder()) == 12.0]), 0)
            td_texts = [t.get_text() for t in max(fig_td2m.axes, key=lambda a: len(a.collections)).texts if float(t.get_zorder()) == 12.0]
            self.assertIn("16°", td_texts)

            jet_ax = max(fig_jet.axes, key=lambda a: len(a.collections))
            jet_z_lbls = [t for t in jet_ax.texts if float(t.get_zorder()) == 12.0]
            self.assertGreater(len(jet_z_lbls), 0)
            self.assertTrue(all(t.get_bbox_patch() is None for t in jet_z_lbls))
            self.assertEqual(len([c for c in jet_ax.collections if isinstance(c, Quiver)]), 0)
            self.assertTrue(any("≥ 110 km/h" in t.get_text() for t in fig_jet.texts))

            self.assertTrue(any("all non-calm winds" in t.get_text() for t in fig_w10.texts))
            vis_ax = max(fig_vis.axes, key=lambda a: len(a.collections))
            self.assertTrue(any(t.get_text() == "1 km" for t in vis_ax.texts))
            self.assertFalse(any("below terrain" in t.get_text() for t in fig_vv.texts))
            self.assertFalse(any(t.get_text() == "Terrain" for ax_i in fig_vv.axes for t in ax_i.texts))
        finally:
            for fig in captured:
                plt.close(fig)

        with tempfile.TemporaryDirectory() as td:
            p_ea = Path(td) / "ea_t850.png"
            gx_ea = np.linspace(-1.0, 1.0, ea.grid_nx, dtype=np.float32)[None, :]
            gy_ea = np.linspace(-1.0, 1.0, ea.grid_ny, dtype=np.float32)[:, None]
            ukmo_hd.render_t850(
                ea, logos, {"t850_c": (2.0 + 12.0 * np.sin(3.0 * gx_ea) * np.cos(2.0 * gy_ea)).astype(np.float32)},
                init_dt, valid_dt, 24, p_ea, img_format="png8",
            )
            with Image.open(p_ea) as im:
                self.assertEqual(im.size, (1600, 1210))


if __name__ == "__main__":
    unittest.main()
