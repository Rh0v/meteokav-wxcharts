#!/usr/bin/env python3
"""Offline unit & integration tests for the Meteokav.gr Europe Maps pipeline (`europe_maps` + NOAA/ECMWF generators)."""

import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

import europe_maps as em
import generate_ecmwf_europe_gallery as gen_ecmwf
import generate_noaa_europe_gallery as gen_noaa
import meteokav_map_core as facade


def _wcag_lum(hex_c: str) -> float:
    r, g, b = mcolors.to_rgb(hex_c)
    lin = lambda c: c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def _rec709_y(hex_c: str) -> float:
    r, g, b = mcolors.to_rgb(hex_c)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


class TestPalettesAndRegistry(unittest.TestCase):
    def test_all_colorbars_edge_aligned(self) -> None:
        ramps = [
            ("Z500", em.Z500_COLORS, em.Z500_TICKS, em.Z500_LEVELS),
            ("T850", em.T850_COLORS, em.T850_TICKS, em.T850_LEVELS),
            ("T500", em.T500_COLORS, em.T500_TICKS, em.T500_LEVELS),
            ("T2M", em.T2M_COLORS, em.T2M_TICKS, em.T2M_LEVELS),
            ("T10", em.T10_COLORS, em.T10_TICKS, em.T10_LEVELS),
            ("PRECIP_MAIN", em.PRECIP_MAIN_COLORS, em.PRECIP_MAIN_LEVELS, em.PRECIP_MAIN_LEVELS),
            ("PRECIP_ENS", em.PRECIP_ENS_COLORS, em.PRECIP_ENS_LEVELS, em.PRECIP_ENS_LEVELS),
            ("PRECIP_24H_MAIN", em.PRECIP_MAIN_COLORS, em.PRECIP_24H_MAIN_LEVELS, em.PRECIP_24H_MAIN_LEVELS),
            ("PRECIP_24H_ENS", em.PRECIP_ENS_COLORS, em.PRECIP_24H_ENS_LEVELS, em.PRECIP_24H_ENS_LEVELS),
            ("ACCUM_PRECIP_MAIN", em.PRECIP_MAIN_COLORS, em.ACCUM_PRECIP_MAIN_LEVELS, em.ACCUM_PRECIP_MAIN_LEVELS),
            ("ACCUM_PRECIP_ENS", em.PRECIP_ENS_COLORS, em.ACCUM_PRECIP_ENS_LEVELS, em.ACCUM_PRECIP_ENS_LEVELS),
            ("SNOW_6H_MAIN", em.SNOW_COLORS, em.SNOW_6H_MAIN_LEVELS, em.SNOW_6H_MAIN_LEVELS),
            ("SNOW_6H_ENS", em.SNOW_COLORS, em.SNOW_6H_ENS_LEVELS, em.SNOW_6H_ENS_LEVELS),
            ("SNOW_24H_MAIN", em.SNOW_COLORS, em.SNOW_24H_MAIN_LEVELS, em.SNOW_24H_MAIN_LEVELS),
            ("SNOW_24H_ENS", em.SNOW_COLORS, em.SNOW_24H_ENS_LEVELS, em.SNOW_24H_ENS_LEVELS),
            ("ACCUM_SNOW_MAIN", em.SNOW_COLORS, em.ACCUM_SNOW_MAIN_LEVELS, em.ACCUM_SNOW_MAIN_LEVELS),
            ("ACCUM_SNOW_ENS", em.SNOW_COLORS, em.ACCUM_SNOW_ENS_LEVELS, em.ACCUM_SNOW_ENS_LEVELS),
            ("PROB24H", em.PROB24H_COLORS, em.PROB24H_LEVELS, em.PROB24H_LEVELS),
            ("WIND_PROB", em.WIND_PROB_COLORS, em.PROB24H_LEVELS, em.PROB24H_LEVELS),
            ("FROST_PROB", em.FROST_PROB_COLORS, em.PROB24H_LEVELS, em.PROB24H_LEVELS),
            ("WIND10M", em.WIND10M_COLORS, em.WIND10M_LEVELS, em.WIND10M_LEVELS),
            ("JET300", em.JET300_COLORS, em.JET300_LEVELS, em.JET300_LEVELS),
            ("Z500_SPREAD", em.SPREAD_COLORS, em.Z500_SPREAD_LEVELS, em.Z500_SPREAD_LEVELS),
            ("T850_SPREAD", em.SPREAD_COLORS, em.T850_SPREAD_LEVELS, em.T850_SPREAD_LEVELS),
            ("MSLP_SPREAD", em.SPREAD_COLORS, em.MSLP_SPREAD_LEVELS, em.MSLP_SPREAD_LEVELS),
            ("TEMP_ANOM", em.ANOM_DIV_COLORS, em.TEMP_ANOM_LEVELS, em.TEMP_ANOM_LEVELS),
            ("Z500_ANOM", em.ANOM_DIV_COLORS, em.Z500_ANOM_LEVELS, em.Z500_ANOM_LEVELS),
        ]
        for name, cols, ticks, lvls in ramps:
            with self.subTest(ramp=name):
                self.assertEqual(len(lvls), len(cols) + 1)
                self.assertEqual(len(ticks), len(lvls))

    def test_multi_hue_ramps_strictly_monotonic_luminance(self) -> None:
        palettes = {
            "PROB24H_COLORS": em.PROB24H_COLORS,
            "WIND_PROB_COLORS": em.WIND_PROB_COLORS,
            "FROST_PROB_COLORS": em.FROST_PROB_COLORS,
            "SPREAD_COLORS": em.SPREAD_COLORS,
            "SNOW_COLORS": em.SNOW_COLORS,
        }
        for name, cols in palettes.items():
            with self.subTest(palette=name):
                wcag = [_wcag_lum(c) for c in cols]
                rec = [_rec709_y(c) for c in cols]
                self.assertTrue(all(wcag[i] > wcag[i + 1] for i in range(len(wcag) - 1)), f"{name} WCAG non-monotonic: {wcag}")
                self.assertTrue(all(rec[i] > rec[i + 1] for i in range(len(rec) - 1)), f"{name} Rec709 non-monotonic: {rec}")

    def test_wind10m_colors_monotonic_luminance_in_greens(self) -> None:
        lums = [sum(mcolors.to_rgb(c)) for c in em.WIND10M_COLORS[:5]]
        self.assertEqual(lums, sorted(lums, reverse=True))
        self.assertEqual(len(em.WIND10M_BF_NOTES), 10)

    def test_facade_slug_counts_and_registry_consistency(self) -> None:
        self.assertIs(facade.build_projectors, em.build_projectors)
        self.assertIs(facade.write_manifests, em.write_manifests)
        self.assertIs(facade.render_z500_mslp, em.render_z500_mslp)
        self.assertIs(facade.render_snow24h, em.render_snow24h)
        self.assertEqual(em.MODEL_MAX_FHR, {"aigfs": 384, "hgefs": 240, "aifs-single": 360, "aifs-ens": 360})

        self.assertEqual(len(em.AIGFS_SLUGS), 9)
        self.assertEqual(len(em.HGEFS_SLUGS), 10)
        self.assertEqual(len(em.AIFS_SINGLE_SLUGS), 16)
        self.assertEqual(len(em.AIFS_ENS_EP_SLUGS), 13)
        self.assertEqual(len(em.AIFS_ENS_PRECIP_TP_SLUGS), 3)
        self.assertEqual(len(em.AIFS_ENS_SNOW_SF_SLUGS), 3)
        self.assertEqual(len(em.AIFS_ENS_TP_SLUGS), 6)
        self.assertEqual(len(em.AIFS_ENS_ALL_SLUGS), 19)
        total_series = (
            len(em.AIGFS_SLUGS) + len(em.HGEFS_SLUGS) + len(em.AIFS_SINGLE_SLUGS) + len(em.AIFS_ENS_ALL_SLUGS)
        )
        self.assertEqual(total_series, 54)

        self.assertEqual({s.slug for s in em.AIGFS_SPECS}, set(em.AIGFS_SLUGS))
        self.assertEqual({s.slug for s in em.HGEFS_SPECS}, set(em.HGEFS_SLUGS))
        self.assertEqual({s.slug for s in em.AIFS_SINGLE_SPECS}, set(em.AIFS_SINGLE_SLUGS))
        self.assertEqual({s.slug for s in em.AIFS_ENS_SPECS}, set(em.AIFS_ENS_ALL_SLUGS))

        polar_keys = em.required_proj_keys_for_view(em.AIFS_SINGLE_SPECS, 24, is_polar=True)
        reg_keys = em.required_proj_keys_for_view(em.AIFS_SINGLE_SPECS, 24, is_polar=False)
        self.assertEqual(polar_keys, {"t10_c", "z10_dam", "u10hpa_map", "v10hpa_map", "wspd10hpa_kmh"})
        self.assertFalse({"t10_c", "z10_dam", "u10hpa_map", "v10hpa_map", "wspd10hpa_kmh"} & reg_keys)

        all_slugs = set(em.AIGFS_SLUGS) | set(em.HGEFS_SLUGS) | set(em.AIFS_SINGLE_SLUGS) | set(em.AIFS_ENS_ALL_SLUGS)
        for excluded in ("thick_500_1000", "freezing_level", "theta_e850", "t500_spread", "t2m_spread"):
            self.assertNotIn(excluded, all_slugs)

        self.assertEqual(
            em.PROB_THRESHOLDS,
            [("tpg1", "ge1mm", 1), ("tpg10", "ge10mm", 10), ("tpg25", "ge25mm", 25), ("tpg50", "ge50mm", 50)],
        )
        self.assertEqual(
            em.WIND_PROB_THRESHOLDS,
            [("10spg10", "ge10ms", 36, "10 m/s"), ("10spg15", "ge15ms", 54, "15 m/s")],
        )

    def test_place_and_mountain_lists_populated_all_views(self) -> None:
        self.assertGreaterEqual(len(em.EURO_ATLANTIC_CITIES), 14)
        self.assertGreaterEqual(len(em.EURO_ATLANTIC_MOUNTAINS), 6)
        self.assertGreaterEqual(len(em.EUROPE_CITIES), 19)
        self.assertGreaterEqual(len(em.EUROPE_MOUNTAINS), 8)
        self.assertGreaterEqual(len(em.GREECE_CITIES), 12)
        self.assertGreaterEqual(len(em.GREECE_MOUNTAINS), 7)
        self.assertGreaterEqual(len(em.ARCTIC_POLAR_CITIES), 6)
        self.assertGreaterEqual(len(em.ARCTIC_POLAR_MOUNTAINS), 2)
        for name, *_ in em.GREECE_CITIES + em.GREECE_MOUNTAINS:
            self.assertTrue(any("\u0370" <= ch <= "\u03ff" for ch in name), f"Expected Greek name, got {name!r}")


class TestClimatologyAndIoUtils(unittest.TestCase):
    def test_era5_climatology_1990_2019_full_res_and_leap_alignment(self) -> None:
        clim = em.get_era5_climatology()
        self.assertEqual(clim.period, "1990-2019")
        self.assertEqual(clim.t850_a0.shape, (4, em.NH_N_ROWS, 1440))
        self.assertEqual(clim.t2m_a0.shape, (4, em.NH_N_ROWS, 1440))
        self.assertEqual(clim.z500_a0.shape, (4, 171, 720))
        self.assertEqual(clim.t850_a0.dtype, np.float32)
        self.assertEqual(clim.t2m_a0.dtype, np.float32)
        self.assertIn("1990", em.CLIM_PERIOD_LABEL)
        self.assertIn("2019", em.CLIM_PERIOD_LABEL)
        self.assertNotIn("2020", em.CLIM_PERIOD_LABEL)

        # Leap vs non-leap calendar alignment on Mar 1 and smooth Dec 31 -> Jan 1
        mar_leap = dt.datetime(2024, 3, 1, 12, tzinfo=dt.timezone.utc)
        mar_nonleap = dt.datetime(2025, 3, 1, 12, tzinfo=dt.timezone.utc)
        dec31 = dt.datetime(2025, 12, 31, 12, tzinfo=dt.timezone.utc)
        jan01 = dt.datetime(2026, 1, 1, 12, tzinfo=dt.timezone.utc)
        t_leap = clim.get_clim_nh("t850_c", mar_leap)
        t_non = clim.get_clim_nh("t850_c", mar_nonleap)
        self.assertAlmostEqual(float(np.abs(t_leap - t_non).max()), 0.0, places=5)
        self.assertLess(float(np.abs(clim.get_clim_nh("t2m_c", dec31) - clim.get_clim_nh("t2m_c", jan01)).max()), 0.45)

        jan_dt = dt.datetime(2026, 1, 15, 12, tzinfo=dt.timezone.utc)
        jul_dt = dt.datetime(2026, 7, 15, 12, tzinfo=dt.timezone.utc)
        for var in ("z500_dam", "t850_c", "t2m_c"):
            with self.subTest(var=var):
                arr_jan = clim.get_clim_nh(var, jan_dt)
                arr_jul = clim.get_clim_nh(var, jul_dt)
                self.assertEqual(arr_jan.shape, (em.NH_N_ROWS, 1440))
                self.assertTrue(np.all(np.isfinite(arr_jan)))
                self.assertGreater(float(arr_jul[140:221].mean()), float(arr_jan[140:221].mean()))

    def test_extract_range_slice_200_vs_206_and_grib_guards(self) -> None:
        fake_msg1 = b"GRIB" + b"\x01" * 10 + b"7777"  # bytes 0..17
        fake_msg2 = b"GRIB" + b"\x02" * 12 + b"7777"  # bytes 18..37
        full_file = b"\x00" * 100 + fake_msg1 + fake_msg2

        # 206 Partial Content relative to g_start=100
        sliced_206 = em.extract_range_slice(206, fake_msg1 + fake_msg2, 100, 137, 118, 137, verify_grib=True)
        self.assertEqual(sliced_206, fake_msg2)

        # 200 OK full file ignoring Range header
        sliced_200 = em.extract_range_slice(200, full_file, 100, 137, 118, 137, verify_grib=True)
        self.assertEqual(sliced_200, fake_msg2)

        with self.assertRaises(RuntimeError):
            em.extract_range_slice(206, fake_msg1[:5], 100, 117, 100, 117, verify_grib=True)
        with self.assertRaises(RuntimeError):
            em.extract_range_slice(206, b"NOGRIB" + b"\x00" * 12, 100, 117, 100, 117, verify_grib=True)

    def test_clean_model_cache_isolates_sibling_models(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cdir = root / "cache" / "20261205_12z"
            cdir.mkdir(parents=True)
            (cdir / "nh_hgefs_20261205_12z_f024.npz").write_bytes(b"hgefs")
            (cdir / "nh_hgefs_acc_20261205_12z_f024.npz").write_bytes(b"acc")
            (cdir / "nh_aifs-ens_ep_20261205_12z_f024.npz").write_bytes(b"ep")

            n_del = em.clean_model_cache(root, "20261205_12z", "hgefs")
            self.assertEqual(n_del, 2)
            self.assertTrue((cdir / "nh_aifs-ens_ep_20261205_12z_f024.npz").exists())

            n_del2 = em.clean_model_cache(root, "20261205_12z", "aifs-ens")
            self.assertEqual(n_del2, 1)
            self.assertFalse(cdir.exists())


class TestProjectorsPhysicsAndRendering(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.projectors = em.build_projectors("all")
        cls.arctic = em.build_arctic_projector()
        cls.logos = em.MapTemplateCache()

    def test_all_four_projectors_and_50m_lakes_loaded(self) -> None:
        self.assertEqual(set(self.projectors.keys()), {"europe_zoom", "euro_atlantic", "greece_zoom"})
        for vname, proj in list(self.projectors.items()) + [("arctic_polar", self.arctic)]:
            with self.subTest(view=vname):
                self.assertGreater(len(proj.land_polys), 0)
                self.assertGreater(len(proj.lake_polys), 0)
                self.assertGreater(len(proj.coast_segs), 0)
                self.assertGreater(len(proj.border_segs), 0)
        # ne_50m_lakes adds numerous lakes beyond the single Caspian Sea hole
        self.assertGreater(len(self.projectors["europe_zoom"].lake_polys), 10)
        self.assertGreater(len(self.projectors["euro_atlantic"].lake_polys), 10)
        self.assertGreater(len(self.arctic.lake_polys), 10)
        gr = self.projectors["greece_zoom"]
        self.assertGreater(len(gr.river_segs), 0)
        self.assertGreater(len(gr.prefecture_segs), 0)

    def test_smooth_for_contours_scales_physically(self) -> None:
        eu = self.projectors["europe_zoom"]
        arr = np.zeros((eu.grid_ny, eu.grid_nx), dtype=np.float32)
        arr[eu.grid_ny // 2, eu.grid_nx // 2] = 100.0
        sm = eu.smooth_for_contours(arr, smooth_km=24.0)
        self.assertLess(float(sm.max()), 5.0)
        self.assertAlmostEqual(float(sm.sum()), 100.0, delta=0.1)

    def test_periodic_antimeridian_wrap_and_cartesian_cross_polar_winds(self) -> None:
        lons = np.linspace(-180.0, 179.75, 1440)
        nh_wave = (np.sin(np.radians(lons * 4.0))[None, :] * np.ones((em.NH_N_ROWS, 1))).astype(np.float32)
        out_wave = self.arctic.reproject(nh_wave, order=3)
        truth = np.sin(np.radians(self.arctic.lon_2d * 4.0))
        near_seam = (np.abs(np.abs(self.arctic.lon_2d) - 180.0) < 0.75) & self.arctic.disc_mask
        self.assertLess(float(np.abs(out_wave[near_seam] - truth[near_seam]).max()), 1e-4)

        # Uniform 40 m/s cross-polar jet oriented along PS axis (u_ps=0, v_ps=40) -> R^T gives (+40*sin, +40*cos)
        u_geo = (40.0 * self.arctic._nh_sin).astype(np.float32) * np.ones((em.NH_N_ROWS, 1), dtype=np.float32)
        v_geo = (40.0 * self.arctic._nh_cos).astype(np.float32) * np.ones((em.NH_N_ROWS, 1), dtype=np.float32)
        u_m, v_m = self.arctic.project_wind(u_geo, v_geo, order=3)
        near_pole = (self.arctic.lat_2d >= 88.0) & self.arctic.disc_mask
        self.assertAlmostEqual(float(np.abs(u_m[near_pole]).max()), 0.0, places=2)
        self.assertAlmostEqual(float(v_m[near_pole].min()), 40.0, places=2)

        # Quantitative LCC rotate_vectors check at central meridian lon0 (rot == 0 -> unchanged)
        u0 = np.ones((4, 4), dtype=np.float32) * 10.0
        v0 = np.zeros((4, 4), dtype=np.float32)
        eu = self.projectors["europe_zoom"]
        ur, vr = eu.rotate_vectors(np.full_like(eu.xx, 10.0, dtype=np.float32), np.zeros_like(eu.xx, dtype=np.float32))
        c_row, c_col = np.unravel_index(np.argmin(np.abs(eu.lon_2d - em.LCC_LON0_DEG) + np.abs(eu.lat_2d - em.LCC_LAT0_DEG)), eu.xx.shape)
        self.assertAlmostEqual(float(ur[c_row, c_col]), 10.0, places=1)
        self.assertAlmostEqual(float(vr[c_row, c_col]), 0.0, places=1)
        del u0, v0

    def test_decode_grib_to_nh_orientations_and_masked_nan_policy(self) -> None:
        class _FakeGrib(dict):
            def __init__(self, vals: np.ndarray, lat0: float, lon0: float) -> None:
                super().__init__(latitudeOfFirstGridPointInDegrees=lat0, longitudeOfFirstGridPointInDegrees=lon0)
                self.values = vals

        noaa_raw = np.zeros((721, 1440), dtype=np.float32)
        noaa_raw[400, 0] = 42.0
        with mock.patch("europe_maps.grid.pygrib.fromstring", return_value=_FakeGrib(noaa_raw, -90.0, 0.0)):
            nh_noaa = em.decode_grib_to_nh(b"fake")
        self.assertEqual(nh_noaa.shape, (341, 1440))
        self.assertEqual(float(nh_noaa[20, 720]), 42.0)

        ec_raw = np.zeros((721, 1440), dtype=np.float32)
        ec_raw[320, 720] = 99.0
        with mock.patch("europe_maps.grid.pygrib.fromstring", return_value=_FakeGrib(ec_raw, 90.0, -180.0)):
            nh_ec = em.decode_grib_to_nh(b"fake")
        self.assertEqual(float(nh_ec[20, 720]), 99.0)

        masked = np.ma.masked_array(np.ones((721, 1440), dtype=np.float32) * 280.0, mask=np.zeros((721, 1440), dtype=bool))
        masked.mask[420, 720] = True
        with mock.patch("europe_maps.grid.pygrib.fromstring", return_value=_FakeGrib(masked, -90.0, 0.0)):
            nh_nan = em.decode_grib_to_nh(b"fake")
            nh_zero = em.decode_grib_to_nh(b"fake", fill_value=0.0)
        self.assertTrue(np.isnan(nh_nan[40, 0]))
        self.assertEqual(float(nh_zero[40, 0]), 0.0)
        # Reproject with NaN cell must NOT flood grid
        out_eu = self.projectors["europe_zoom"].reproject(nh_nan, order=3)
        self.assertTrue(np.isfinite(out_eu).mean() > 0.99)

    def test_chrome_header_footer_and_colorbar_non_overlap_all_views(self) -> None:
        init_dt = dt.datetime(2026, 12, 5, 12, tzinfo=dt.timezone.utc)
        all_projs = list(self.projectors.values()) + [self.arctic]
        for proj in all_projs:
            with self.subTest(view=proj.view_name):
                fig, ax = em.create_branded_map_figure(
                    proj, self.logos,
                    "500 hPa Geopotential Anomaly (dam) — Very Long Stress Test Title",
                    em.MODEL_META["aifs-ens"]["subtitle_prob"],
                    init_dt,
                    "Valid: Wed 20 Dec 2026 12Z (+360h)",
                    "+360h · Wed 20 Dec 12:00 UTC",
                    em.MODEL_META["aifs-ens"]["footer_tpl"].format(run_txt="05/12/2026 12 UTC") + " · " + em.CLIM_FOOTER_ATTR,
                    em.ANOM_DIV_COLORS, [f"{v:+d}" for v in em.Z500_ANOM_LEVELS], "mm SWE",
                    detail_subtitle="Snowfall Water Equivalent (1 mm SWE ≈ 1 cm @ 10:1 ratio) · Contours: Mean Z500",
                    extend="both",
                )
                try:
                    r = fig.canvas.get_renderer()
                    inv = fig.transFigure.inverted()
                    title_t, sub_t, badge_t, vpill_t, meta_t, foot_t = fig.texts[:6]
                    badge_t.update_bbox_position_size(r)
                    vpill_t.update_bbox_position_size(r)
                    self.assertLessEqual(title_t.get_window_extent(r).transformed(inv).x1, 0.795)
                    self.assertLessEqual(sub_t.get_window_extent(r).transformed(inv).x1, 0.795)
                    b_x1 = badge_t.get_bbox_patch().get_window_extent(r).transformed(inv).x1
                    v_x0 = vpill_t.get_bbox_patch().get_window_extent(r).transformed(inv).x0
                    m_bb = meta_t.get_window_extent(r).transformed(inv)
                    f_bb = foot_t.get_window_extent(r).transformed(inv)
                    self.assertGreater(m_bb.x0, b_x1 + 0.005)
                    self.assertLess(m_bb.x1, v_x0 - 0.005)
                    self.assertGreaterEqual(f_bb.x0, 0.008)
                    self.assertLessEqual(f_bb.x1, 0.992)
                    # ax_cb is fig.axes[-1]
                    cb_bb = fig.axes[-1].get_position()
                    self.assertGreater(cb_bb.y0 * proj.fig_h_in, 0.19)
                finally:
                    plt.close(fig)

    def test_pure_precip_and_snow_have_no_mslp_or_spot_numbers_on_greece(self) -> None:
        ny, nx = em.NH_N_ROWS, 1440
        lats = np.linspace(5.0, 90.0, ny)[:, None]
        lons = np.linspace(-180.0, 179.75, nx)[None, :]
        nh = {
            "mslp_hpa": (1012.0 + 14.0 * np.sin(np.radians(lons * 3.0))).astype(np.float32),
            "precip24h_mm": np.maximum(0.0, 35.0 * np.sin(np.radians(lons * 4.0)) * np.cos(np.radians(lats))).astype(np.float32),
            "accum_precip_mm": np.maximum(0.0, 75.0 * np.sin(np.radians(lons * 3.0)) * np.cos(np.radians(lats))).astype(np.float32),
            "snow6h_mm": np.maximum(0.0, 14.0 * np.sin(np.radians(lons * 4.0)) * np.cos(np.radians(lats))).astype(np.float32),
            "snow24h_mm": np.maximum(0.0, 32.0 * np.sin(np.radians(lons * 4.0)) * np.cos(np.radians(lats))).astype(np.float32),
            "accum_snow_mm": np.maximum(0.0, 68.0 * np.sin(np.radians(lons * 4.0)) * np.cos(np.radians(lats))).astype(np.float32),
        }
        gr = self.projectors["greece_zoom"]
        pf = em.project_step_fields(gr, nh)
        init_dt = dt.datetime(2026, 12, 5, 12, tzinfo=dt.timezone.utc)
        valid_dt = init_dt + dt.timedelta(hours=24)

        def _capture_ax(render_fn):
            captured = []
            with mock.patch("europe_maps.renderers.save_figure_atomic", side_effect=lambda fig, *a, **k: (captured.append((fig, fig.axes[4])), plt.close(fig))):
                render_fn()
            return captured[0]

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for name, call in [
                ("precip24h", lambda: em.render_precip24h(gr, self.logos, pf, "aigfs", init_dt, valid_dt, 24, tmp / "p24.png")),
                ("accum_precip", lambda: em.render_accum_precip(gr, self.logos, pf, "aigfs", init_dt, valid_dt, 24, tmp / "pacc.png")),
                ("snow6h", lambda: em.render_snow6h(gr, self.logos, pf, "aifs-single", init_dt, valid_dt, 24, tmp / "s6.png")),
                ("snow24h", lambda: em.render_snow24h(gr, self.logos, pf, "aifs-single", init_dt, valid_dt, 24, tmp / "s24.png")),
                ("accum_snow", lambda: em.render_accum_snow(gr, self.logos, pf, "aifs-single", init_dt, valid_dt, 24, tmp / "sacc.png")),
            ]:
                with self.subTest(renderer=name):
                    # Verify fig_ax has only 1 filled contour collection + land/lake polys (no H/L or numeric spot text!)
                    seen_texts = []
                    with mock.patch(
                        "europe_maps.renderers.save_figure_atomic",
                        side_effect=lambda fig, *a, **k: (seen_texts.extend(t.get_text() for t in fig.axes[4].texts), plt.close(fig)),
                    ):
                        call()
                    # No purely numeric spot labels or H/L pressure markers
                    self.assertFalse(any(t.strip().isdigit() or t.strip() in ("H", "L") for t in seen_texts), f"Unexpected numeric/HL text in {name}: {seen_texts}")

    def test_synthetic_render_all_renderers_all_views_png8(self) -> None:
        ny, nx = em.NH_N_ROWS, 1440
        lats = np.linspace(5.0, 90.0, ny)[:, None]
        lons = np.linspace(-180.0, 179.75, nx)[None, :]
        nh_fields = {
            "z500_dam": (556.0 + 18.0 * np.cos(np.radians(lats)) * np.sin(np.radians(lons * 2.0))).astype(np.float32),
            "mslp_hpa": (1014.0 + 18.0 * np.sin(np.radians(lons * 3.0)) * np.cos(np.radians(lats))).astype(np.float32),
            "t850_c": (2.0 + 12.0 * np.cos(np.radians(lats - 20.0)) + 4.0 * np.sin(np.radians(lons * 2.0))).astype(np.float32),
            "t500_c": (-24.0 + 10.0 * np.cos(np.radians(lats - 25.0)) + 3.0 * np.sin(np.radians(lons * 2.0))).astype(np.float32),
            "t2m_c": (6.0 + 14.0 * np.cos(np.radians(lats - 25.0)) + 3.0 * np.cos(np.radians(lons * 3.0))).astype(np.float32),
            "apcp_mm": np.maximum(0.0, 12.0 * np.sin(np.radians(lons * 4.0)) * np.sin(np.radians(lats * 2.0))).astype(np.float32),
            "precip24h_mm": np.maximum(0.0, 38.0 * np.sin(np.radians(lons * 3.0)) * np.cos(np.radians(lats))).astype(np.float32),
            "accum_precip_mm": np.maximum(0.0, 85.0 * np.sin(np.radians(lons * 2.0)) * np.cos(np.radians(lats - 10.0))).astype(np.float32),
            "snow6h_mm": np.maximum(0.0, 14.0 * np.sin(np.radians(lons * 4.0)) * np.cos(np.radians(lats))).astype(np.float32),
            "snow24h_mm": np.maximum(0.0, 34.0 * np.sin(np.radians(lons * 3.0)) * np.cos(np.radians(lats))).astype(np.float32),
            "accum_snow_mm": np.maximum(0.0, 90.0 * np.sin(np.radians(lons * 2.0)) * np.cos(np.radians(lats - 10.0))).astype(np.float32),
            "u10": (6.0 * np.sin(np.radians(lats * 3.0)) + 0.5).astype(np.float32),
            "v10": (4.0 * np.cos(np.radians(lons * 2.0)) + 0.5).astype(np.float32),
            "u300": (35.0 + 12.0 * np.cos(np.radians((lats - 48.0) * 3.0))).astype(np.float32),
            "v300": (10.0 * np.sin(np.radians(lons * 3.0))).astype(np.float32),
            "z500_spr_dam": (2.0 + 6.0 * np.abs(np.sin(np.radians(lons * 2.0)))).astype(np.float32),
            "t850_spr_c": (1.0 + 3.5 * np.abs(np.cos(np.radians(lons * 2.0)))).astype(np.float32),
            "mslp_spr_hpa": (1.0 + 5.0 * np.abs(np.sin(np.radians(lons * 3.0)))).astype(np.float32),
            "prob_ge1_pct": np.clip(55.0 + 48.0 * np.sin(np.radians(lons * 3.0)), 0.0, 100.0).astype(np.float32),
            "prob_ge50_pct": np.clip(35.0 + 35.0 * np.cos(np.radians(lons * 2.0)), 0.0, 100.0).astype(np.float32),
            "prob_frost_pct": np.clip(50.0 + 52.0 * np.cos(np.radians(lats * 2.0)), 0.0, 100.0).astype(np.float32),
            "prob_w10_10_pct": np.clip(52.0 + 50.0 * np.cos(np.radians(lons * 2.0)), 0.0, 100.0).astype(np.float32),
            "z500_anom_dam": (14.0 * np.sin(np.radians(lons * 2.0)) * np.cos(np.radians(lats - 50.0))).astype(np.float32),
            "t850_anom_c": (7.0 * np.cos(np.radians(lons * 2.0)) * np.cos(np.radians(lats - 45.0))).astype(np.float32),
            "t2m_anom_c": (6.0 * np.sin(np.radians(lons * 3.0)) * np.cos(np.radians(lats - 45.0))).astype(np.float32),
        }
        nh_polar = {
            "t10_c": (-62.0 + 18.0 * np.cos(np.radians(lats - 35.0)) + 8.0 * np.sin(np.radians(lons * 2.0))).astype(np.float32),
            "z10_dam": (3060.0 - 190.0 * np.sin(np.radians(lats)) + 55.0 * np.cos(np.radians(lons * 2.0))).astype(np.float32),
            "u10hpa": (52.0 * np.sin(np.radians(np.maximum(0.0, lats - 20.0) * 2.5))).astype(np.float32),
            "v10hpa": (12.0 * np.sin(np.radians(lons * 2.0))).astype(np.float32),
        }
        init_dt = dt.datetime(2026, 12, 5, 12, tzinfo=dt.timezone.utc)
        valid_dt = init_dt + dt.timedelta(hours=24)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for vname, proj in self.projectors.items():
                pf = em.project_step_fields(proj, nh_fields)
                pf["wspd10_kmh"][:5, :5] = 0.2
                pf["wspd10_kmh"][10:30, 10:30] = 6.0
                outs = [
                    tmp / vname / "z500.png",
                    tmp / vname / "t850.png",
                    tmp / vname / "t500.png",
                    tmp / vname / "precip6h.png",
                    tmp / vname / "precip24h.png",
                    tmp / vname / "accum_precip.png",
                    tmp / vname / "snow6h.png",
                    tmp / vname / "snow24h.png",
                    tmp / vname / "accum_snow.png",
                    tmp / vname / "prob24h.png",
                    tmp / vname / "prob24h_ge50.png",
                    tmp / vname / "t2m.png",
                    tmp / vname / "t2m_mean.png",
                    tmp / vname / "wind10m.png",
                    tmp / vname / "jet300.png",
                    tmp / vname / "z500_spr.png",
                    tmp / vname / "t850_spr.png",
                    tmp / vname / "mslp_spr.png",
                    tmp / vname / "frost_prob.png",
                    tmp / vname / "wind10m_prob.png",
                    tmp / vname / "z500_anom.png",
                    tmp / vname / "t850_anom.png",
                    tmp / vname / "t2m_anom.png",
                ]
                em.render_z500_mslp(proj, self.logos, pf, "aigfs", init_dt, valid_dt, 24, outs[0], img_format="png8")
                em.render_t850(proj, self.logos, pf, "aigfs", init_dt, valid_dt, 24, outs[1], img_format="png8")
                em.render_t500(proj, self.logos, pf, "aigfs", init_dt, valid_dt, 24, outs[2], img_format="png8")
                em.render_precip6h(proj, self.logos, pf, "aigfs", init_dt, valid_dt, 24, outs[3], img_format="png8")
                em.render_precip24h(proj, self.logos, pf, "aigfs", init_dt, valid_dt, 24, outs[4], img_format="png8")
                em.render_accum_precip(proj, self.logos, pf, "aigfs", init_dt, valid_dt, 24, outs[5], img_format="png8")
                em.render_snow6h(proj, self.logos, pf, "aifs-single", init_dt, valid_dt, 24, outs[6], img_format="png8")
                em.render_snow24h(proj, self.logos, pf, "aifs-ens", init_dt, valid_dt, 24, outs[7], img_format="png8")
                em.render_accum_snow(proj, self.logos, pf, "aifs-single", init_dt, valid_dt, 24, outs[8], img_format="png8")
                em.render_precip24h_prob(proj, self.logos, pf, "prob_ge1_pct", 1, "aifs-ens", init_dt, 0, 24, outs[9], img_format="png8")
                em.render_precip24h_prob(proj, self.logos, pf, "prob_ge50_pct", 50, "aifs-ens", init_dt, 0, 24, outs[10], img_format="png8")
                em.render_t2m(proj, self.logos, pf, "aigfs", init_dt, valid_dt, 24, outs[11], img_format="png8")
                em.render_t2m(proj, self.logos, pf, "aifs-ens", init_dt, valid_dt, 24, outs[12], img_format="png8")
                em.render_wind10m(proj, self.logos, pf, "aigfs", init_dt, valid_dt, 24, outs[13], img_format="png8")
                em.render_jet300(proj, self.logos, pf, "aigfs", init_dt, valid_dt, 24, outs[14], img_format="png8")
                em.render_z500_spread(proj, self.logos, pf, "hgefs", init_dt, valid_dt, 24, outs[15], img_format="png8")
                em.render_t850_spread(proj, self.logos, pf, "aifs-ens", init_dt, valid_dt, 24, outs[16], img_format="png8")
                em.render_mslp_spread(proj, self.logos, pf, "aifs-ens", init_dt, valid_dt, 24, outs[17], img_format="png8")
                em.render_frost_prob(proj, self.logos, pf, "aifs-ens", init_dt, valid_dt, 24, outs[18], img_format="png8")
                em.render_wind10m_prob(proj, self.logos, pf, "prob_w10_10_pct", 36, "10 m/s", "aifs-ens", init_dt, valid_dt, 24, outs[19], img_format="png8")
                em.render_z500_anom(proj, self.logos, pf, "aifs-single", init_dt, valid_dt, 24, outs[20], img_format="png8")
                em.render_temp_anom(proj, self.logos, pf, "850", "aifs-single", init_dt, valid_dt, 24, outs[21], img_format="png8")
                em.render_temp_anom(proj, self.logos, pf, "2m", "aifs-ens", init_dt, valid_dt, 24, outs[22], img_format="png8")
                for p in outs:
                    self.assertTrue(p.exists() and p.stat().st_size > 10_000, f"Missing/tiny render {p}")

            polar_keys = em.required_proj_keys_for_view(em.AIFS_SINGLE_SPECS, 24, is_polar=True)
            pf_arctic = em.project_step_fields(self.arctic, nh_polar, keys=polar_keys)
            self.assertIn("_ssw_u60_ms", pf_arctic)
            self.assertIn("_ssw_tcap_c", pf_arctic)
            polar_out = tmp / "arctic_polar" / "polar_vortex_10hpa.png"
            em.render_polar_vortex_10hpa(
                self.arctic, self.logos, pf_arctic, "aifs-single", init_dt, valid_dt, 24, polar_out, img_format="png8",
            )
            self.assertTrue(polar_out.exists() and polar_out.stat().st_size > 10_000, f"Missing/tiny render {polar_out}")

    def test_contour_closure_and_collision_free_clabels_and_hl(self) -> None:
        from matplotlib.contour import QuadContourSet
        from europe_maps.chrome import _boxes_overlap, _get_agg_renderer, _text_window_box

        init_dt = dt.datetime(2026, 12, 5, 12, tzinfo=dt.timezone.utc)
        valid_dt = init_dt + dt.timedelta(hours=24)

        # 1. Closed concentric contours + small ~75 px loop: inline=True must never break/open paths,
        #    and tight 4-digit contour labels must have zero pairwise stroke-halo overlaps.
        eu = self.projectors["europe_zoom"]
        fig, ax = em.create_branded_map_figure(
            eu, self.logos, "Closure & Clabel Test", em.MODEL_META["aifs-single"]["subtitle_main"],
            init_dt, "Valid", "Map", "Footer", em.Z500_COLORS, [str(t) for t in em.Z500_TICKS], "dam",
        )
        try:
            r_km = np.hypot(eu.xx, eu.yy)
            mslp_field = 1044.0 - 50.0 * np.exp(-(r_km / 650.0) ** 2) + 6.0 * np.exp(-((eu.xx - 900.0) ** 2 + (eu.yy - 500.0) ** 2) / (110.0 ** 2))
            cs = ax.contour(eu.xx, eu.yy, mslp_field, levels=np.arange(1000, 1044, 4), colors="white", linewidths=1.45, zorder=10)
            before_paths = [(p.vertices.copy(), None if p.codes is None else p.codes.copy()) for p in cs._paths]
            texts = em._place_clean_clabels(
                ax, eu, cs, fmt="%d", fontsize=7.5, color="white", stroke_color="black",
                inline=True, inline_spacing=3.0, min_tot_px=65.0, min_sep_px=58.0, same_seg_sep_px=160.0,
                max_per_seg=2, stroke_lw=2.6, zorder=12, char_count=4,
            )
            self.assertGreater(len(texts), 5)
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
                                f"Unexpected interior open contour endpoint at ({px:.1f}, {py:.1f})",
                            )
            renderer = _get_agg_renderer(fig, ax)
            px_per_pt = fig.dpi / 72.0
            boxes = [_text_window_box(t, renderer, px_per_pt, pad_px=0.0) for t in texts]
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    self.assertFalse(_boxes_overlap(boxes[i], boxes[j]), f"Clabel overlap: {texts[i].get_text()} vs {texts[j].get_text()}")
        finally:
            plt.close(fig)

        # 2. Polar vortex Z10 contours: all corners inside r <= 1.0 disc and zero interior open endpoints
        ny, nx = em.NH_N_ROWS, 1440
        lats = np.linspace(5.0, 90.0, ny)[:, None]
        lons = np.linspace(-180.0, 179.75, nx)[None, :]
        nh_polar = {
            "t10_c": (-62.0 + 18.0 * np.cos(np.radians(lats - 35.0)) + 8.0 * np.sin(np.radians(lons * 2.0))).astype(np.float32),
            "z10_dam": (3060.0 - 190.0 * np.sin(np.radians(lats)) + 55.0 * np.cos(np.radians(lons * 2.0))).astype(np.float32),
            "u10hpa": (52.0 * np.sin(np.radians(np.maximum(0.0, lats - 20.0) * 2.5))).astype(np.float32),
            "v10hpa": (12.0 * np.sin(np.radians(lons * 2.0))).astype(np.float32),
        }
        pf_arctic = em.project_step_fields(self.arctic, nh_polar, keys={"t10_c", "z10_dam", "u10hpa_map", "v10hpa_map", "wspd10hpa_kmh"})
        polar_figs: list = []
        with mock.patch("europe_maps.renderers.save_figure_atomic", side_effect=lambda fig, *a, **k: polar_figs.append(fig)):
            em.render_polar_vortex_10hpa(
                self.arctic, self.logos, pf_arctic, "aifs-single", init_dt, valid_dt, 24, Path("/tmp/polar_test.png"),
            )
        fig_p = polar_figs[0]
        try:
            ax_p = max(fig_p.axes, key=lambda a: len(a.collections))
            renderer = _get_agg_renderer(fig_p, ax_p)
            px_per_pt = fig_p.dpi / 72.0
            inv_p = ax_p.transData.inverted()
            for t in ax_p.texts:
                if t.get_zorder() == 12:
                    bx0, bx1, by0, by1 = _text_window_box(t, renderer, px_per_pt, pad_px=0.0)
                    for cx, cy in inv_p.transform([(bx0, by0), (bx0, by1), (bx1, by0), (bx1, by1)]):
                        self.assertLessEqual(float(np.hypot(cx, cy)), 1.0, f"Polar clabel {t.get_text()} clipped by disc")
            for c in ax_p.collections:
                if isinstance(c, QuadContourSet) and not c.filled:
                    for path in c._paths:
                        for comp in path._iter_connected_components():
                            v = comp.vertices
                            if len(v) < 2:
                                continue
                            closed = (comp.codes is not None and comp.codes[-1] == 79) or np.allclose(v[0], v[-1])
                            if not closed:
                                for xd, yd in v[[0, -1]]:
                                    self.assertGreaterEqual(float(np.hypot(xd, yd)), 0.995)
        finally:
            plt.close(fig_p)

        # 3. Synthetic High placed directly on Madrid must nudge clear of Madrid label
        fig_hl, ax_hl = em.create_branded_map_figure(
            eu, self.logos, "HL Nudge Test", em.MODEL_META["aifs-single"]["subtitle_main"],
            init_dt, "Valid", "Map", "Footer", em.Z500_COLORS, [str(t) for t in em.Z500_TICKS], "dam",
        )
        try:
            em.add_coast_and_borders(ax_hl, eu)
            mx, my = eu.forward(np.array([-3.70]), np.array([40.42]))
            d2 = (eu.xx - float(mx[0])) ** 2 + (eu.yy - float(my[0])) ** 2
            mslp_h = (1012.0 + 30.0 * np.exp(-d2 / (450.0 ** 2))).astype(np.float32)
            em.draw_pressure_centers(ax_hl, eu, mslp_h, mslp_raw=mslp_h)
            renderer = _get_agg_renderer(fig_hl, ax_hl)
            px_per_pt = fig_hl.dpi / 72.0
            madrid_boxes = [_text_window_box(t, renderer, px_per_pt, pad_px=0.0) for t in ax_hl.texts if t.get_text() == "Madrid"]
            hl_texts = [t for t in ax_hl.texts if t.get_zorder() == 13]
            self.assertEqual(len(madrid_boxes), 1)
            self.assertGreaterEqual(len(hl_texts), 2)
            for t in hl_texts:
                hb = _text_window_box(t, renderer, px_per_pt, pad_px=0.0)
                self.assertFalse(_boxes_overlap(hb, madrid_boxes[0]), f"H/L {t.get_text()} overlapped Madrid")
        finally:
            plt.close(fig_hl)


class TestGeneratorsAndManifests(unittest.TestCase):
    def test_select_cumulative_apcp_record_and_load_step_f24_f48(self) -> None:
        cases = [
            (6, "0-6 hour acc fcst"),
            (12, "0-12 hour acc fcst"),
            (24, "0-1 day acc fcst"),
            (30, "0-30 hour acc fcst"),
            (120, "0-5 day acc fcst"),
            (384, "0-16 day acc fcst"),
        ]
        for fhr, fcst_str in cases:
            with self.subTest(fhr=fhr):
                recs = [
                    SimpleNamespace(var="TMP", level="2 m above ground", fcst=f"{fhr} hour fcst", offset=100, end=200),
                    SimpleNamespace(var="APCP", level="surface", fcst=f"{fhr-6}-{fhr} hour acc fcst", offset=300, end=400),
                    SimpleNamespace(var="APCP", level="surface", fcst=fcst_str, offset=500, end=600),
                ]
                chosen = gen_noaa.select_cumulative_apcp_record(recs, fhr)
                self.assertEqual(chosen.offset, 500)

        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            ny, nx = em.NH_N_ROWS, 1440
            f24 = cdir / "nh_aigfs_20261205_12z_f024.npz"
            f48 = cdir / "nh_aigfs_20261205_12z_f048.npz"
            np.savez(f24, apcp_cum_mm=np.full((ny, nx), 10.0, dtype=np.float32))
            np.savez(f48, apcp_cum_mm=np.full((ny, nx), 27.5, dtype=np.float32))

            nh24 = gen_noaa._load_step_nh_for_render(f24, "aigfs", "20261205", "12", 24, cdir, None)
            nh48 = gen_noaa._load_step_nh_for_render(f48, "aigfs", "20261205", "12", 48, cdir, None)
            self.assertAlmostEqual(float(nh24["precip24h_mm"][0, 0]), 10.0, places=4)
            self.assertAlmostEqual(float(nh48["precip24h_mm"][0, 0]), 17.5, places=4)

    def test_parse_ecmwf_index_multistream_and_252h_and_2tl273(self) -> None:
        idx_jsonl = "\n".join([
            json.dumps({"param": "2tl273", "levtype": "sfc", "type": "ep", "step": "120-240", "_offset": 0, "_length": 50}),
            json.dumps({"param": "2tl273", "levtype": "sfc", "type": "ep", "step": "24", "_offset": 50, "_length": 60}),
            # Second concatenated stream where _offset resets to 0
            json.dumps({"param": "tpg1", "levtype": "sfc", "type": "ep", "step": "228-252", "_offset": 0, "_length": 80}),
        ])
        recs = gen_ecmwf.parse_ecmwf_index(idx_jsonl)
        self.assertEqual(recs[0]["_true_offset"], 0)
        self.assertEqual(recs[1]["_true_offset"], 50)
        self.assertEqual(recs[2]["_true_offset"], 110)

        r_24 = gen_ecmwf.select_ecmwf_record(recs, "2tl273", levtype="sfc", rec_type="ep", step="24")
        self.assertEqual(r_24["step"], "24")
        r_252 = gen_ecmwf.select_ecmwf_record(recs, "tpg1", levtype="sfc", rec_type="ep", step="228-252")
        self.assertEqual(r_252["_true_offset"], 110)
        with self.assertRaises(KeyError):
            gen_ecmwf.select_ecmwf_record(recs, "2tl273", levtype="sfc", rec_type="ep", step="120")

    def test_ecmwf_readiness_checks_ep_and_cf_pf(self) -> None:
        calls: list[str] = []

        def _fake_exists(rel: str) -> bool:
            calls.append(rel)
            return "360h-enfo-ep" not in rel

        with mock.patch("generate_ecmwf_europe_gallery.ecmwf_exists", side_effect=_fake_exists):
            ok_240 = gen_ecmwf.is_ecmwf_ready("aifs-ens", "20261205", "00", 240, "ep")
            ok_360 = gen_ecmwf.is_ecmwf_ready("aifs-ens", "20261205", "00", 360, "ep")
            ok_tp = gen_ecmwf.is_ecmwf_ready("aifs-ens", "20261205", "00", 24, "sf")
        self.assertTrue(ok_240)
        self.assertFalse(ok_360)
        self.assertTrue(ok_tp)
        self.assertTrue(any("enfo-cf.index" in c for c in calls))
        self.assertTrue(any("enfo-pf.index" in c for c in calls))

    def test_single_step_workers2_lazy_init_and_ep_tp_refresh(self) -> None:
        ny, nx = em.NH_N_ROWS, 1440
        with tempfile.TemporaryDirectory() as td:
            out_root = Path(td)
            run_tag = "20261205_00z"
            cache_dir = out_root / "cache" / run_tag
            cache_dir.mkdir(parents=True)

            np.savez(
                cache_dir / f"nh_aifs-ens_ep_{run_tag}_f006.npz",
                z500_dam=np.full((ny, nx), 556.0, dtype=np.float32),
                mslp_hpa=np.full((ny, nx), 1015.0, dtype=np.float32),
                t850_c=np.full((ny, nx), 4.0, dtype=np.float32),
                z500_spr_dam=np.full((ny, nx), 2.0, dtype=np.float32),
                t850_spr_c=np.full((ny, nx), 1.5, dtype=np.float32),
            )
            np.savez(
                cache_dir / f"nh_aifs-ens_tp_{run_tag}_f006.npz",
                tp_cum_mean_mm=np.full((ny, nx), 3.0, dtype=np.float32),
            )
            np.savez(
                cache_dir / f"nh_aigfs_{run_tag}_f006.npz",
                z500_dam=np.full((ny, nx), 556.0, dtype=np.float32),
                mslp_hpa=np.full((ny, nx), 1015.0, dtype=np.float32),
            )
            np.savez(
                cache_dir / f"nh_aifs-single_{run_tag}_f006.npz",
                t10_c=np.full((ny, nx), -60.0, dtype=np.float32),
                z10_dam=np.full((ny, nx), 3000.0, dtype=np.float32),
                u10hpa=np.full((ny, nx), 40.0, dtype=np.float32),
                v10hpa=np.zeros((ny, nx), dtype=np.float32),
            )

            payload_ep = gen_ecmwf.process_aifs_ens(
                None, None, "20261205", "00", [6], 6, "ep", out_root,
                view_arg="greece_zoom", workers=2, img_format="png8", cache_only=True,
                only_slugs=["precip6h_mean"],
            )
            self.assertTrue((out_root / run_tag / "greece_zoom" / "aifs-ens" / "precip6h_mean" / "f006.png").exists())
            self.assertEqual(len(payload_ep["views"]["greece_zoom"]["precip6h_mean"]), 1)

            payload_noaa = gen_noaa.process_model(
                mock.MagicMock(), None, None, "aigfs", "20261205", "00", [6], out_root,
                view_arg="greece_zoom", workers=2, img_format="png8", only_slugs=["z500_mslp"], cache_only=True,
            )
            self.assertTrue((out_root / run_tag / "greece_zoom" / "aigfs" / "z500_mslp" / "f006.png").exists())
            self.assertEqual(len(payload_noaa["views"]["greece_zoom"]["z500_mslp"]), 1)

            payload_single = gen_ecmwf.process_aifs_single(
                None, None, None, "20261205", "00", [6], out_root,
                view_arg="arctic_polar", workers=2, img_format="png8", only_slugs=["polar_vortex_10hpa"], cache_only=True,
            )
            self.assertTrue((out_root / run_tag / "arctic_polar" / "aifs-single" / "polar_vortex_10hpa" / "f006.png").exists())
            self.assertEqual(len(payload_single["views"]["arctic_polar"]["polar_vortex_10hpa"]), 1)

    def test_manifest_incremental_merge_prob_thresholds_and_pruning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_root = Path(td)
            p_ep = {
                "model": "aifs-ens",
                "run_tag": "20261205_18z",
                "init_utc": "2026-12-05T18:00Z",
                "max_fhr": 360,
                "views": {
                    "europe_zoom": {
                        "wind10m_prob": {
                            "thresholds": {
                                "ge10ms": [{"fhr": 24, "valid_utc": "2026-12-06T18:00Z", "path": "w10_24.png"}],
                                "ge15ms": [{"fhr": 12, "valid_utc": "2026-12-06T06:00Z", "path": "w15_12.png"}],
                            }
                        },
                        "precip24h_prob": {
                            "thresholds": {
                                "ge1mm": [{"end_fhr": 24, "start_fhr": 0, "path": "p1_24.png"}],
                                "ge50mm": [{"end_fhr": 24, "start_fhr": 0, "path": "p50_24.png"}],
                            }
                        },
                    }
                },
            }
            p_tp = {
                "model": "aifs-ens",
                "run_tag": "20261205_18z",
                "init_utc": "2026-12-05T18:00Z",
                "max_fhr": 360,
                "views": {
                    "europe_zoom": {
                        "wind10m_prob": {
                            "thresholds": {
                                "ge10ms": [{"fhr": 12, "valid_utc": "2026-12-06T06:00Z", "path": "w10_12.png"}],
                            }
                        },
                        "precip24h_prob": {
                            "thresholds": {
                                "ge50mm": [{"end_fhr": 48, "start_fhr": 24, "path": "p50_48.png"}],
                            }
                        },
                    }
                },
            }
            em.write_manifests(out_root, "20261205_18z", p_ep)
            em.write_manifests(out_root, "20261205_18z", p_tp)
            latest_ens = json.loads((out_root / "latest_aifs-ens.json").read_text(encoding="utf-8"))
            w10_fhrs = [x["fhr"] for x in latest_ens["views"]["europe_zoom"]["wind10m_prob"]["thresholds"]["ge10ms"]]
            p50_end_fhrs = [x["end_fhr"] for x in latest_ens["views"]["europe_zoom"]["precip24h_prob"]["thresholds"]["ge50mm"]]
            self.assertEqual(w10_fhrs, [12, 24])
            self.assertEqual(p50_end_fhrs, [24, 48])

            p_new = {
                "model": "aigfs",
                "run_tag": "20261205_18z",
                "init_utc": "2026-12-05T18:00Z",
                "max_fhr": 384,
                "views": {"europe_zoom": {"z500_mslp": [{"fhr": 0, "valid_utc": "2026-12-05T18:00Z", "path": "a.png"}]}},
            }
            p_old = {
                "model": "aigfs",
                "run_tag": "20261205_12z",
                "init_utc": "2026-12-05T12:00Z",
                "max_fhr": 384,
                "views": {"europe_zoom": {"z500_mslp": [{"fhr": 0, "valid_utc": "2026-12-05T12:00Z", "path": "b.png"}]}},
            }
            em.write_manifests(out_root, "20261205_18z", p_new)
            em.write_manifests(out_root, "20261205_12z", p_old)

            latest = json.loads((out_root / "latest_aigfs.json").read_text(encoding="utf-8"))
            self.assertEqual(latest["run_tag"], "20261205_18z")

            for rt in ("20261204_00z", "20261204_06z", "20261204_12z", "20261204_18z", "20261205_00z"):
                (out_root / rt).mkdir(parents=True, exist_ok=True)
                (out_root / "cache" / rt).mkdir(parents=True, exist_ok=True)
            em.prune_old_runs(out_root, keep_runs=3)
            kept = sorted(d.name for d in out_root.iterdir() if d.is_dir() and d.name != "cache")
            self.assertEqual(kept, ["20261205_00z", "20261205_12z", "20261205_18z"])

    def test_clean_model_cache_subprefix_isolates_aifs_ens_parts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cdir = root / "cache" / "20261206_12z"
            cdir.mkdir(parents=True)
            ep_f = cdir / "nh_aifs-ens_ep_20261206_12z_f024.npz"
            tp_f = cdir / "nh_aifs-ens_tp_20261206_12z_f024.npz"
            sf_f = cdir / "nh_aifs-ens_sf_20261206_12z_f024.npz"
            for f in (ep_f, tp_f, sf_f):
                f.write_bytes(b"data")

            self.assertEqual(em.clean_model_cache(root, "20261206_12z", "aifs-ens", subprefix="ep"), 1)
            self.assertFalse(ep_f.exists())
            self.assertTrue(tp_f.exists() and sf_f.exists())

            self.assertEqual(em.clean_model_cache(root, "20261206_12z", "aifs-ens", subprefix="tp"), 1)
            self.assertFalse(tp_f.exists())
            self.assertTrue(sf_f.exists())

            self.assertEqual(em.clean_model_cache(root, "20261206_12z", "aifs-ens"), 1)
            self.assertFalse(cdir.exists())

    def test_write_manifests_skips_empty_payload(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_root = Path(td)
            p_real = {
                "model": "aifs-ens",
                "run_tag": "20261206_06z",
                "init_utc": "2026-12-06T06:00Z",
                "max_fhr": 24,
                "views": {"europe_zoom": {"z500_mslp_mean": [{"fhr": 24, "valid_utc": "2026-12-07T06:00Z", "path": "a.png"}]}},
            }
            em.write_manifests(out_root, "20261206_06z", p_real)
            p_empty_views = {
                "model": "aifs-ens",
                "run_tag": "20261206_12z",
                "init_utc": "2026-12-06T12:00Z",
                "max_fhr": 24,
                "views": {},
            }
            p_empty_lists = {
                "model": "aifs-ens",
                "run_tag": "20261206_12z",
                "init_utc": "2026-12-06T12:00Z",
                "max_fhr": 24,
                "views": {"europe_zoom": {"z500_mslp_mean": []}},
            }
            em.write_manifests(out_root, "20261206_12z", p_empty_views)
            em.write_manifests(out_root, "20261206_12z", p_empty_lists)
            latest = json.loads((out_root / "latest_aifs-ens.json").read_text(encoding="utf-8"))
            self.assertEqual(latest["run_tag"], "20261206_06z")
            self.assertFalse((out_root / "20261206_12z" / "manifest.json").exists())

    def test_static_place_labels_no_overlap_all_views(self) -> None:
        from europe_maps.chrome import _box_overlap_area, _text_window_box

        logos = em.MapTemplateCache()
        now = dt.datetime(2026, 12, 6, 12, tzinfo=dt.timezone.utc)
        for vname in ("europe_zoom", "euro_atlantic", "greece_zoom", "arctic_polar"):
            proj = em.build_arctic_projector() if vname == "arctic_polar" else em.build_projectors(vname)[vname]
            fig, ax = em.create_branded_map_figure(
                proj, logos, "T", "S", now, "V", "M", "F",
                em.T2M_COLORS, [str(v) for v in em.T2M_LEVELS], "°C",
            )
            em.add_coast_and_borders(ax, proj)
            fig.canvas.draw()
            rend = fig.canvas.get_renderer()
            ppp = fig.dpi / 72.0
            items = [(t.get_text(), _text_window_box(t, rend, ppp, pad_px=0.0)) for t in ax.texts if t.get_zorder() == 14]
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    area = _box_overlap_area(items[i][1], items[j][1])
                    self.assertEqual(area, 0.0, f"{vname}: static labels overlap {items[i][0]} vs {items[j][0]}")
            if vname == "euro_atlantic":
                cairo_bb = next(bb for lbl, bb in items if lbl == "Cairo")
                pill = ax.text(
                    0.988, 0.011, "24h Window: 06 Dec 12Z → 07 Dec 12Z",
                    transform=ax.transAxes, fontsize=6.9, fontweight="semibold",
                    ha="right", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.19", facecolor="white", edgecolor="#94a3b8", linewidth=0.75),
                )
                pill_bb = _text_window_box(pill, rend, ppp, pad_px=0.0)
                self.assertEqual(_box_overlap_area(cairo_bb, pill_bb), 0.0)
                px, py = proj.forward(np.array([31.24]), np.array([30.04]))
                cx, cy = ax.transData.transform((float(px[0]), float(py[0])))
                self.assertGreater(cy - pill_bb[3], 8.0)
            plt.close(fig)

    def test_only_slugs_zero_key_step_no_crash(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            self.assertTrue(gen_noaa._has_complete_local_caches(cdir, "aigfs", "20261206", "12", [0], {"precip6h_mslp"}))
            self.assertEqual(
                gen_noaa._load_step_nh_for_render(cdir / "missing.npz", "aigfs", "20261206", "12", 0, cdir, None),
                {},
            )
            self.assertTrue(gen_ecmwf._has_complete_aifs_single_cache(cdir, "20261206", "12", [0], {"precip6h_mslp"}))
            self.assertEqual(
                gen_ecmwf._load_aifs_single_step_nh("20261206", "12", dt.datetime(2026, 12, 6, 12, tzinfo=dt.timezone.utc), 0, cdir, {"precip6h_mslp"}),
                {},
            )
            self.assertTrue(gen_ecmwf._has_complete_aifs_ens_cache(cdir, "20261206", "12", [0], "ep", {"frost_prob"}))
            self.assertIn("mslp_hpa", gen_ecmwf._required_aifs_ens_ep_keys(24, {"precip6h_mean"}))

    def test_visual_consistency_greece_spots_hl_cross_and_jet110(self) -> None:
        from matplotlib.quiver import Quiver

        logos = em.MapTemplateCache()
        now = dt.datetime(2026, 12, 6, 12, tzinfo=dt.timezone.utc)
        valid_dt = now + dt.timedelta(hours=24)
        projs = em.build_projectors("all", include_prefectures=False)
        gr = projs["greece_zoom"]
        eu = projs["europe_zoom"]

        gx = np.linspace(-1.0, 1.0, gr.grid_nx, dtype=np.float32)[None, :]
        gy = np.linspace(-1.0, 1.0, gr.grid_ny, dtype=np.float32)[:, None]
        wave = np.sin(3.0 * gx) * np.cos(2.5 * gy)
        fields_gr = {
            "t850_c": (2.0 + 8.0 * wave).astype(np.float32),
            "t850_spr_c": (1.5 + 2.0 * np.abs(wave)).astype(np.float32),
            "t2m_c": (10.0 + 7.0 * wave).astype(np.float32),
            "apcp_mm": np.full((gr.grid_ny, gr.grid_nx), 6.4, dtype=np.float32),
            "mslp_hpa": (1014.0 + 4.0 * wave).astype(np.float32),
            "u10_map": np.full((gr.grid_ny, gr.grid_nx), 14.0, dtype=np.float32),
            "v10_map": np.full((gr.grid_ny, gr.grid_nx), 6.0, dtype=np.float32),
            "wspd10_kmh": np.full((gr.grid_ny, gr.grid_nx), 15.2, dtype=np.float32),
        }
        gx_eu = np.linspace(-1.0, 1.0, eu.grid_nx, dtype=np.float32)[None, :]
        gy_eu = np.linspace(-1.0, 1.0, eu.grid_ny, dtype=np.float32)[:, None]
        fields_eu_jet = {
            "z500_dam": (552.0 + 12.0 * np.sin(2.5 * gx_eu) * np.cos(1.8 * gy_eu)).astype(np.float32),
            "u300_map": np.full((eu.grid_ny, eu.grid_nx), 98.0, dtype=np.float32),
            "v300_map": np.zeros((eu.grid_ny, eu.grid_nx), dtype=np.float32),
            "wspd300_kmh": np.full((eu.grid_ny, eu.grid_nx), 98.0, dtype=np.float32),
        }

        captured: list[plt.Figure] = []
        with mock.patch("europe_maps.renderers.save_figure_atomic", side_effect=lambda f, *a, **k: captured.append(f)):
            em.render_t850(gr, logos, fields_gr, "aifs-single", now, valid_dt, 24, Path("/tmp/em_t850.png"))
            em.render_t2m(gr, logos, fields_gr, "aifs-single", now, valid_dt, 24, Path("/tmp/em_t2m.png"))
            em.render_precip6h(gr, logos, fields_gr, "aifs-single", now, valid_dt, 24, Path("/tmp/em_p6h.png"))
            em.render_wind10m(gr, logos, fields_gr, "aifs-single", now, valid_dt, 24, Path("/tmp/em_w10.png"))
            em.render_t850_spread(gr, logos, fields_gr, "aifs-ens", now, valid_dt, 24, Path("/tmp/em_spr.png"))
            em.render_jet300(eu, logos, fields_eu_jet, "aifs-single", now, valid_dt, 24, Path("/tmp/em_jet.png"))

        try:
            for fig in captured[:4]:
                map_ax = max(fig.axes, key=lambda a: len(a.collections))
                self.assertGreater(len([t for t in map_ax.texts if float(t.get_zorder()) == 13.0]), 5)
            spr_ax = max(captured[4].axes, key=lambda a: len(a.collections))
            self.assertGreater(len([t for t in spr_ax.texts if float(t.get_zorder()) == 12.0]), 0)
            jet_ax = max(captured[5].axes, key=lambda a: len(a.collections))
            self.assertEqual(len([c for c in jet_ax.collections if isinstance(c, Quiver)]), 0)
            self.assertTrue(any("≥ 110 km/h" in t.get_text() for t in captured[5].texts))
        finally:
            for fig in captured:
                plt.close(fig)

        # Low gets x crosshair + leader, High does not
        fig_hl, ax_hl = em.create_branded_map_figure(
            eu, logos, "EM HL", em.MODEL_META["aifs-single"]["subtitle_main"],
            now, "Valid", "Map", "Footer", em.Z500_COLORS, [str(t) for t in em.Z500_TICKS], "dam",
        )
        try:
            em.add_coast_and_borders(ax_hl, eu)
            bx, by = eu.forward(np.array([19.04, 2.35]), np.array([47.50, 48.86]))
            d2_l = (eu.xx - float(bx[0])) ** 2 + (eu.yy - float(by[0])) ** 2
            d2_h = (eu.xx - float(bx[1])) ** 2 + (eu.yy - float(by[1])) ** 2
            mslp_hl = (1012.0 - 26.0 * np.exp(-d2_l / (650.0 ** 2)) + 26.0 * np.exp(-d2_h / (650.0 ** 2))).astype(np.float32)
            em.draw_pressure_centers(ax_hl, eu, mslp_hl, mslp_raw=mslp_hl)
            crosses = [ln for ln in ax_hl.lines if abs(float(ln.get_zorder()) - 12.8) < 1e-6]
            self.assertEqual(len(crosses), 1)
        finally:
            plt.close(fig_hl)


if __name__ == "__main__":
    unittest.main()
