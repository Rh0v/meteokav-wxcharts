#!/usr/bin/env python3
"""
Unit tests for the standalone ECMWF IFS-ENS 0.25 deg 51-member pipeline
(`ecmwf_ens` + `generate_ecmwf_ens_gallery.py`).
Covers 19 ensemble parameter families, 4-cycle schedules, WCAG contrast,
51-member ddof=0 spread/probability math, ERA5 leap-safe climatology,
synthetic rendering of all 19 families (23 series), and manifest rollback/pruning.
"""

import datetime as dt
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from unittest import mock

import ecmwf_ens
from generate_ecmwf_ens_gallery import (
    _convert_ep_field,
    _parse_fhrs,
    _save_npz_atomic,
    _tp51_npz_path,
    fetch_step_nh_fields,
    parse_args,
)


class TestEcmwfEnsCatalogAndMath(unittest.TestCase):
    def test_exact_projector_and_palette_parity_with_europe_maps(self) -> None:
        projs = ecmwf_ens.build_projectors("all", include_prefectures=False)
        self.assertEqual(tuple(projs.keys()), ("europe_zoom", "euro_atlantic", "greece_zoom"))

        eu = projs["europe_zoom"]
        self.assertEqual((eu.x_min, eu.x_max, eu.y_min, eu.y_max), (-2650.0, 2550.0, -1950.0, 1950.0))
        self.assertEqual((eu.grid_nx, eu.grid_ny), (960, 720))

        ea = projs["euro_atlantic"]
        self.assertEqual((ea.x_min, ea.x_max, ea.y_min, ea.y_max), (0.0, 768.0, 6.0, 470.0))
        self.assertEqual((ea.grid_nx, ea.grid_ny), (900, 560))
        self.assertEqual((ea.fig_w_in, ea.fig_h_in), (8.00, 6.05))
        self.assertGreater(float(ea.lon_2d.min()), -90.0)
        self.assertLess(float(ea.lon_2d.max()), 100.0)

        gr = projs["greece_zoom"]
        self.assertEqual((gr.x_min, gr.x_max, gr.y_min, gr.y_max), (-680.0, 680.0, -525.0, 525.0))
        self.assertEqual((gr.grid_nx, gr.grid_ny), (680, 525))

        from ecmwf_ens import palettes as epal
        self.assertEqual(float(epal.Z500_LEVELS[0]), 492.0)
        self.assertEqual(float(epal.T850_LEVELS[0]), -34.0)
        self.assertEqual(float(epal.T2M_LEVELS[0]), -30.0)
        self.assertEqual(len(epal.WIND_PROB_COLORS), 10)

    def test_19_specs_and_four_cycle_schedules(self) -> None:
        self.assertEqual(len(ecmwf_ens.IFS_ENS_SLUGS), 19)
        self.assertEqual(len(ecmwf_ens.IFS_ENS_SPECS), 19)
        self.assertEqual(len(ecmwf_ens.RENDERER_REGISTRY), 19)
        self.assertEqual(ecmwf_ens.CYCLE_MAX_FHR, {"00": 360, "06": 144, "12": 360, "18": 144})

        # Exact 6-hourly cadence matching AIFS-ENS within cycle horizon
        for cyc in ("00", "12"):
            fhrs = ecmwf_ens.default_fhrs_for_cycle(cyc)
            self.assertEqual(len(fhrs), 61)
            self.assertEqual(fhrs, list(range(0, 361, 6)))
        for cyc in ("06", "18"):
            fhrs = ecmwf_ens.default_fhrs_for_cycle(cyc)
            self.assertEqual(len(fhrs), 25)
            self.assertEqual(fhrs, list(range(0, 145, 6)))

        # 12-hourly probability gates
        p24 = ecmwf_ens.SPEC_BY_SLUG["precip24h_prob"]
        frost = ecmwf_ens.SPEC_BY_SLUG["frost_prob"]
        self.assertFalse(p24.applies("europe_zoom", 18, cycle="06"))
        self.assertTrue(p24.applies("europe_zoom", 24, cycle="06"))
        self.assertFalse(p24.applies("europe_zoom", 30, cycle="06"))
        self.assertFalse(p24.applies("europe_zoom", 156, cycle="06"))
        self.assertTrue(frost.applies("greece_zoom", 12, cycle="18"))
        self.assertFalse(frost.applies("greece_zoom", 18, cycle="18"))

    def test_wcag_contrast_text_color(self) -> None:
        self.assertEqual(ecmwf_ens.wcag_contrast_text_color("#ffffff"), "#0f172a")
        self.assertEqual(ecmwf_ens.wcag_contrast_text_color("#fef9c3"), "#0f172a")
        self.assertEqual(ecmwf_ens.wcag_contrast_text_color("#1e1b4b"), "white")
        self.assertEqual(ecmwf_ens.wcag_contrast_text_color("#0f2942"), "white")

    def test_51_member_ddof0_spread_and_probabilities(self) -> None:
        rng = np.random.default_rng(42)
        members = rng.normal(loc=5520.0, scale=45.0, size=(51, 4, 4)).astype(np.float64)
        mean_dam = (members / 10.0).mean(axis=0)
        spr_dam = (members / 10.0).std(axis=0, ddof=0)

        # Streaming float64 second-moment identity matches numpy ddof=0
        s1 = np.sum(members * 0.1, axis=0)
        s2 = np.sum((members * 0.1) ** 2, axis=0)
        m_stream = s1 / 51.0
        s_stream = np.sqrt(np.maximum(0.0, (s2 / 51.0) - m_stream * m_stream))
        np.testing.assert_allclose(m_stream, mean_dam, atol=1e-5)
        np.testing.assert_allclose(s_stream, spr_dam, atol=1e-4)

        # Probability exceedance in [0, 100]% and tp m->mm conversion (* 1000)
        tp_m = np.full((51, 2, 2), 0.012, dtype=np.float32)  # 12 mm
        tp_m[:10] = 0.0005  # 0.5 mm
        tp_mm = tp_m * 1000.0
        prob_ge1 = 100.0 * np.mean(tp_mm >= 1.0, axis=0)
        prob_ge10 = 100.0 * np.mean(tp_mm >= 10.0, axis=0)
        self.assertAlmostEqual(float(prob_ge1[0, 0]), 100.0 * 41.0 / 51.0, places=4)
        self.assertAlmostEqual(float(prob_ge10[0, 0]), 100.0 * 41.0 / 51.0, places=4)

    def test_era5_climatology_leap_safe_and_anomalies(self) -> None:
        clim = ecmwf_ens.ERA5NHClimatology()
        # Leap day must resolve cleanly without ValueError
        leap_c = clim.get_nh_climatology(dt.datetime(2024, 2, 29, 12, 0))
        self.assertEqual(leap_c["z500_dam"].shape, (ecmwf_ens.NH_N_ROWS, ecmwf_ens.NH_N_COLS))
        fake_nh = {
            "z500_dam": leap_c["z500_dam"] + 8.0,
            "t850_c": leap_c["t850_c"] - 3.5,
            "t2m_c": leap_c["t2m_c"] + 2.0,
        }
        anom = clim.compute_nh_anomalies(fake_nh, dt.datetime(2024, 2, 29, 12, 0))
        self.assertAlmostEqual(float(np.mean(anom["z500_anom_dam"])), 8.0, places=4)
        self.assertAlmostEqual(float(np.mean(anom["t850_anom_c"])), -3.5, places=4)
        self.assertAlmostEqual(float(np.mean(anom["t2m_anom_c"])), 2.0, places=4)


class TestEcmwfEnsRenderingAndManifest(unittest.TestCase):
    def test_synthetic_render_all_19_families(self) -> None:
        proj = ecmwf_ens.build_projectors("greece_zoom", include_prefectures=False)["greece_zoom"]
        logos = ecmwf_ens.MapTemplateCache()
        lat2d = np.linspace(ecmwf_ens.NH_LAT_MIN, ecmwf_ens.NH_LAT_MAX, ecmwf_ens.NH_N_ROWS, dtype=np.float32)[:, None]
        lon2d = np.linspace(-180.0, 179.75, ecmwf_ens.NH_N_COLS, dtype=np.float32)[None, :]
        wave = np.sin(np.radians(lon2d * 6.0)) * np.cos(np.radians(lat2d * 4.0))

        nh: dict[str, np.ndarray] = {
            "z500_dam": (554.0 + 14.0 * wave).astype(np.float32),
            "mslp_hpa": (1014.0 + 12.0 * wave).astype(np.float32),
            "t500_c": (-24.0 + 8.0 * wave).astype(np.float32),
            "t850_c": (3.0 + 7.0 * wave).astype(np.float32),
            "t2m_c": (10.0 + 8.0 * wave).astype(np.float32),
            "apcp_mm": np.maximum(0.0, 10.0 * wave + 3.0).astype(np.float32),
            "precip24h_mm": np.maximum(0.0, 22.0 * wave + 8.0).astype(np.float32),
            "accum_precip_mm": np.maximum(0.0, 30.0 * wave + 12.0).astype(np.float32),
            "snow6h_mm": np.maximum(0.0, 4.0 * wave + 1.0).astype(np.float32),
            "snow24h_mm": np.maximum(0.0, 9.0 * wave + 3.0).astype(np.float32),
            "accum_snow_mm": np.maximum(0.0, 14.0 * wave + 5.0).astype(np.float32),
            "z500_spr_dam": (3.0 + 4.0 * np.abs(wave)).astype(np.float32),
            "t850_spr_c": (1.2 + 2.5 * np.abs(wave)).astype(np.float32),
            "mslp_spr_hpa": (2.0 + 3.5 * np.abs(wave)).astype(np.float32),
            "prob_ge1_pct": np.clip(45.0 + 45.0 * wave, 0.0, 100.0).astype(np.float32),
            "prob_ge10_pct": np.clip(30.0 + 40.0 * wave, 0.0, 100.0).astype(np.float32),
            "prob_ge25_pct": np.clip(18.0 + 35.0 * wave, 0.0, 100.0).astype(np.float32),
            "prob_ge50_pct": np.clip(8.0 + 25.0 * wave, 0.0, 100.0).astype(np.float32),
            "prob_frost_pct": np.clip(40.0 - 40.0 * wave, 0.0, 100.0).astype(np.float32),
            "prob_w10_10_pct": np.clip(50.0 + 45.0 * wave, 0.0, 100.0).astype(np.float32),
            "prob_w10_15_pct": np.clip(25.0 + 40.0 * wave, 0.0, 100.0).astype(np.float32),
            "z500_anom_dam": (10.0 * wave).astype(np.float32),
            "t850_anom_c": (6.0 * wave).astype(np.float32),
            "t2m_anom_c": (5.5 * wave).astype(np.float32),
        }
        fields = ecmwf_ens.project_step_fields(proj, nh)
        init_dt = dt.datetime(2026, 12, 12, 6, 0)
        fhr = 24
        valid_dt = init_dt + dt.timedelta(hours=fhr)

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            rendered = 0
            for sp in ecmwf_ens.IFS_ENS_SPECS:
                self.assertTrue(sp.applies(proj.view_name, fhr, cycle="06"))
                if sp.kind == "precip_prob":
                    for pkey, thr_slug, thr_mm in ecmwf_ens.PROB_PRECIP_THRESHOLDS:
                        p = out_dir / f"{sp.slug}_{thr_slug}.png"
                        sp.renderer(proj, logos, fields, pkey, thr_mm, "ifs-ens", init_dt, 0, fhr, p, img_format="png8")
                        self.assertEqual(p.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
                        rendered += 1
                elif sp.kind == "wind_prob":
                    for wkey, thr_slug, thr_kmh, thr_ms_lbl in ecmwf_ens.PROB_WIND10_THRESHOLDS:
                        p = out_dir / f"{sp.slug}_{thr_slug}.png"
                        sp.renderer(proj, logos, fields, wkey, thr_kmh, thr_ms_lbl, "ifs-ens", init_dt, valid_dt, fhr, p, img_format="png8")
                        self.assertEqual(p.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
                        rendered += 1
                else:
                    p = out_dir / f"{sp.slug}.png"
                    sp.renderer(proj, logos, fields, "ifs-ens", init_dt, valid_dt, fhr, p, img_format="png8")
                    self.assertEqual(p.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
                    rendered += 1
            self.assertEqual(rendered, 23)  # 17 single + 4 precip_prob + 2 wind_prob

    def test_manifest_merge_rollback_and_prune(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ecmwf_ens.write_manifests(root, "20261212_12z", {
                "model": "ifs-ens", "run_tag": "20261212_12z", "init_utc": "2026-12-12T12:00Z", "max_fhr": 24,
                "views": {"europe_zoom": {"precip24h_prob": {"thresholds": {"precip24h_prob_gt1": [{"fhr": 24, "start_fhr": 0, "end_fhr": 24, "path": "20261212_12z/a.png"}]}}}},
            })
            # Incremental append on same run
            ecmwf_ens.write_manifests(root, "20261212_12z", {
                "model": "ifs-ens", "run_tag": "20261212_12z", "init_utc": "2026-12-12T12:00Z", "max_fhr": 48,
                "views": {"europe_zoom": {"precip24h_prob": {"thresholds": {"precip24h_prob_gt1": [{"fhr": 36, "start_fhr": 12, "end_fhr": 36, "path": "20261212_12z/b.png"}]}}}},
            })
            latest = json.loads((root / "latest_ifs-ens.json").read_text())
            self.assertEqual(latest["init_utc"], "2026-12-12T12:00Z")
            self.assertEqual([x["end_fhr"] for x in latest["views"]["europe_zoom"]["precip24h_prob"]["thresholds"]["precip24h_prob_gt1"]], [24, 36])
            self.assertEqual(latest["views"]["europe_zoom"]["precip24h_prob"]["thresholds"]["precip24h_prob_gt1"][0]["path"], "20261212_12z/a.png")

            # Older cycle must NOT overwrite latest_ifs-ens.json
            ecmwf_ens.write_manifests(root, "20261212_06z", {
                "model": "ifs-ens", "run_tag": "20261212_06z", "init_utc": "2026-12-12T06:00Z", "max_fhr": 24,
                "views": {"europe_zoom": {"t2m_mean": [{"fhr": 24, "path": "20261212_06z/c.png"}]}},
            })
            self.assertEqual(json.loads((root / "latest_ifs-ens.json").read_text())["run_tag"], "20261212_12z")

            # Prune keep_runs=1 removes older 20261212_06z directory
            (root / "20261212_00z").mkdir(exist_ok=True)
            ecmwf_ens.prune_old_runs(root, keep_runs=1)
            self.assertFalse((root / "20261212_00z").exists())
            self.assertFalse((root / "20261212_06z").exists())
            self.assertTrue((root / "20261212_12z").exists())

    def test_convert_ep_field_and_06z_tp51_cache_guard(self) -> None:
        raw = np.array([[1000.0, 2000.0]], dtype=np.float32)
        np.testing.assert_allclose(_convert_ep_field("z500_dam", raw), [[100.0, 200.0]], atol=1e-4)
        np.testing.assert_allclose(_convert_ep_field("z500_spr_dam", raw), [[100.0, 200.0]], atol=1e-4)
        np.testing.assert_allclose(_convert_ep_field("t850_c", np.array([[273.15]], dtype=np.float32)), [[0.0]], atol=1e-4)
        np.testing.assert_allclose(_convert_ep_field("t850_spr_c", np.array([[2.5]], dtype=np.float32)), [[2.5]], atol=1e-4)
        np.testing.assert_allclose(_convert_ep_field("mslp_hpa", np.array([[101325.0]], dtype=np.float32)), [[1013.25]], atol=1e-3)
        np.testing.assert_allclose(_convert_ep_field("mslp_spr_hpa", np.array([[250.0]], dtype=np.float32)), [[2.5]], atol=1e-3)
        np.testing.assert_allclose(_convert_ep_field("prob_ge1_pct", np.array([[42.0]], dtype=np.float32)), [[42.0]], atol=1e-4)

        shape = (ecmwf_ens.NH_N_ROWS, ecmwf_ens.NH_N_COLS)
        fake_mean = np.full(shape, 1.5, dtype=np.float32)
        fake_cube = np.ones((2, *shape), dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            # Pre-seed partial step cache with tp_cum_mean_mm present, missing t2m_c so fetch runs
            _save_npz_atomic(cdir / "nh_ifs-ens_20261212_06z_f012.npz", {"tp_cum_mean_mm": fake_mean})
            with mock.patch("generate_ecmwf_ens_gallery._probe_with_mirrors", return_value=("http://x", [])), \
                 mock.patch("generate_ecmwf_ens_gallery._accumulate_t2m_and_frost", return_value=(fake_mean, fake_mean)), \
                 mock.patch("generate_ecmwf_ens_gallery._accumulate_precip_mm", return_value=(fake_mean, fake_cube)) as m_tp:
                out = fetch_step_nh_fields(
                    "20261212", "06", 12,
                    {"t2m_c", "tp_cum_mean_mm", "prob_ge1_pct"},
                    cdir,
                )
            m_tp.assert_called_once()
            self.assertIn("t2m_c", out)
            self.assertTrue(_tp51_npz_path(cdir, "20261212", "06", 12).exists())

    def test_cli_out_root_alias_and_max_fhr(self) -> None:
        args_root = parse_args(["--out-root", "/tmp/x", "--max-fhr", "24"])
        self.assertEqual(args_root.out_dir, Path("/tmp/x"))
        self.assertEqual(args_root.max_fhr, 24)

        args_dir = parse_args(["--out-dir", "/tmp/y"])
        self.assertEqual(args_dir.out_dir, Path("/tmp/y"))
        self.assertIsNone(args_dir.max_fhr)

        self.assertEqual(_parse_fhrs(None, "00", max_fhr=24), [0, 6, 12, 18, 24])
        self.assertEqual(_parse_fhrs("0-48", "06", max_fhr=18), [0, 6, 12, 18])

    def test_visual_consistency_greece_spots_and_clabels(self) -> None:
        import matplotlib.pyplot as plt
        from ecmwf_ens import renderers as ens_ren

        logos = ecmwf_ens.MapTemplateCache()
        gr = ecmwf_ens.build_projectors("greece_zoom", include_prefectures=False)["greece_zoom"]
        init_dt = dt.datetime(2026, 12, 12, 6, 0)
        valid_dt = init_dt + dt.timedelta(hours=24)

        gx = np.linspace(-1.0, 1.0, gr.grid_nx, dtype=np.float32)[None, :]
        gy = np.linspace(-1.0, 1.0, gr.grid_ny, dtype=np.float32)[:, None]
        wave = np.sin(3.0 * gx) * np.cos(2.5 * gy)
        fields_gr = {
            "t850_c": (2.0 + 8.0 * wave).astype(np.float32),
            "t850_spr_c": (1.5 + 2.0 * np.abs(wave)).astype(np.float32),
            "t2m_c": (10.0 + 7.0 * wave).astype(np.float32),
            "apcp_mm": np.full((gr.grid_ny, gr.grid_nx), 6.4, dtype=np.float32),
            "mslp_hpa": (1014.0 + 4.0 * wave).astype(np.float32),
        }

        captured: list[plt.Figure] = []
        with mock.patch("ecmwf_ens.renderers.save_figure_atomic", side_effect=lambda f, *a, **k: captured.append(f)):
            ens_ren.render_t850(gr, logos, fields_gr, "ifs-ens", init_dt, valid_dt, 24, Path("/tmp/ens_t850.png"))
            ens_ren.render_t2m(gr, logos, fields_gr, "ifs-ens", init_dt, valid_dt, 24, Path("/tmp/ens_t2m.png"))
            ens_ren.render_precip6h(gr, logos, fields_gr, "ifs-ens", init_dt, valid_dt, 24, Path("/tmp/ens_p6h.png"))
            ens_ren.render_t850_spread(gr, logos, fields_gr, "ifs-ens", init_dt, valid_dt, 24, Path("/tmp/ens_spr.png"))

        try:
            for fig in captured[:3]:
                map_ax = max(fig.axes, key=lambda a: len(a.collections))
                self.assertGreater(len([t for t in map_ax.texts if float(t.get_zorder()) == 13.0]), 5)
            spr_ax = max(captured[3].axes, key=lambda a: len(a.collections))
            self.assertGreater(len([t for t in spr_ax.texts if float(t.get_zorder()) == 12.0]), 0)
        finally:
            for fig in captured:
                plt.close(fig)


if __name__ == "__main__":
    unittest.main()
