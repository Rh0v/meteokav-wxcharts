# Meteokav.gr Visual Consistency Patch

Incremental delta patch aligning visual presentation across the five published weather map pipelines while preserving parameter slugs, JSON manifest schemas, CLI flags, `extra_parameters.zip` parameters (`tcwv`, `fog`, `visibility`, `htop_con`, `lpi_con_max`), and model-native contour smoothing.

> **Excluded:** `weathernext3/` and `tests/test_weathernext3.py` are intentionally excluded and untouched.

---

## Summary of Visual Changes

1. **Isotherm, Threshold & Greece Spot Labels**
   - **`t850` & `t925` (`ukmo_hd`, `ecmwf_hd`, `icon_eu`):** Added minor 2 °C + major 4 °C + bold 0 °C isotherm contours on `euro_atlantic` and `europe_zoom`, with labeled `0°C` and 4 °C contours using collision-aware `smart_place`.
   - **`t2m`, `tw2m`, `td2m` (`ukmo_hd`, `ecmwf_hd`, `icon_eu`):** Added `0°C` and 4 °C isotherm labels on `euro_atlantic` and `europe_zoom`, plus dashed crimson `16°` boundary labels on `td2m` across all views.
   - **Threshold Labels (`ukmo_hd`, `ecmwf_hd`, `icon_eu`):** Removed the Greece/North-Greece-only gate so `0°C` surface line on freezing/wet-bulb-zero maps, `15/20 m/s` storm shear lines, and `1 km` visibility fog limits label on wider domains too.
   - **Greece Spot Values & Spread Contours (`europe_maps`, `ecmwf_ens`):** Added HD-aligned `draw_spot_values` grid values on `greece_zoom` for `t850`, `t2m`, `precip6h` (and `wind10m` in `europe_maps`), and enabled mean T850 contour labels on `t850_spread` for `greece_zoom`. Pure precip/snow (`precip24h`, `accum_precip`, `snow6h`, `snow24h`, `accum_snow`) remain without spot numbers.

2. **Euro-Atlantic Canvas Dimensions**
   - Updated `PS_FIG_H_IN = 6.05` (`1600×1210` px at 200 DPI) in `ukmo_hd/grid.py` and `ecmwf_hd/grid.py` to match `europe_maps` and `ecmwf_ens`.

3. **European Lake Polygons**
   - Bundled `assets/ne_50m_lakes.geojson` and loaded lake polygons on `europe_zoom` and `euro_atlantic` in `ukmo_hd`, `ecmwf_hd`, and `icon_eu`.

4. **Cities & Mountains Consistency**
   - Standardized 29 English cities + mountain ranges (`EURO_ATLANTIC_MOUNTAINS` / `EUROPE_MOUNTAINS`) across `euro_atlantic` and `europe_zoom` with corner-badge overlap guards across all suites.
   - Standardized 16 Greek cities + 10 Greek mountains in Greek (`GREECE_CITIES` + `GREECE_MOUNTAINS`) across `greece_zoom` in all 5 suites.
   - Kept `north_greece_zoom` unchanged (26 dots-only places).

5. **Header Badges, Title, Footer, Domain Badge & Colorbar**
   - Unified Row-2 dynamic metadata placement (`badge_x1 + 0.013` with auto-shrink against the Valid pill), `10.5 pt` title, and `6.2 pt` auto-shrinking footer across `ukmo_hd`, `ecmwf_hd`, and `icon_eu`.
   - Unified `GreeceLCCProjector.domain_badge` to `"GREECE"` across `ukmo_hd`, `ecmwf_hd`, and `icon_eu`.
   - Aligned HD colorbar `right_reserve` (`8.4` when `mask_swatch is None and len(unit_label) >= 6`) and explicit `"0"` tick protection.

6. **Pressure Center Markers & Smart Contour Labels**
   - Red `×` crosshair pins and leader lines are drawn **only for barometric Lows (`L`)** across all 5 suites; Highs (`H`) omit crosshairs and leader lines and use compact `14.5 * dpi_scale` vertical spacing while keeping isobar-consistent values and sub-grid extremum refinement.
   - Enabled `smart_place=True` and `exact_badges=True` across all `_place_clean_clabels` calls in all 5 suites (preserving `arctic_polar` disc clipping and `draw_z10_centers`).

7. **Jet Stream (`jet300`) & 10 m Wind (`wind10m`)**
   - **`jet300` (all suites):** Shading starts at `≥ 90 km/h`; white-outlined directional arrows (`pivot="middle"`, `edgecolor="white"`, `linewidth=0.28`, `alpha=0.88`) are plotted for **`≥ 110 km/h`**; subtitle/badge aligned (`Arrows: 300 hPa Jet ≥ 110 km/h`, `Peak 300 hPa Jet:`); white pill boxes removed on `jet300` Z500 contour labels in favor of bold white-stroked `#0f172a` text (`box_pill=True` retained on all other HD upper-air maps).
   - **`wind10m` (`ukmo_hd`, `ecmwf_hd`, `icon_eu`):** Added `"Directional arrows shown for all non-calm winds (≥ 1 km/h)"` subtitle and aligned Greece spot/arrow grid offsets across suites.

8. **UKMO Specific Visual Alignments (9a & 9b)**
   - **Log-space visibility smoothing (`ukmo_hd.render_visibility`):** Switched to NaN-guarded log-space Gaussian smoothing (`4.5 km` Greece/NG, `6.5 km` wider) for the `1 km` dashed WMO fog limit contour.
   - **Terrain mask gating (`ukmo_hd.render_vertical_velocity`):** Switched to `_shade_smooth_terrain_mask` and gated `"· Grey: below terrain"` + `"Terrain"` swatch on actual terrain intersection (`has_terr`), omitting terrain legends on `vv500`.

---

## Included Files

### Required Asset
- `assets/ne_50m_lakes.geojson`

### Modified Package Files (20 `.py` files)
- `europe_maps/__init__.py`
- `europe_maps/chrome.py`
- `europe_maps/renderers.py`
- `ecmwf_ens/chrome.py`
- `ecmwf_ens/renderers.py`
- `ukmo_hd/__init__.py`
- `ukmo_hd/grid.py`
- `ukmo_hd/palettes.py`
- `ukmo_hd/chrome.py`
- `ukmo_hd/renderers.py`
- `ecmwf_hd/__init__.py`
- `ecmwf_hd/grid.py`
- `ecmwf_hd/palettes.py`
- `ecmwf_hd/chrome.py`
- `ecmwf_hd/renderers.py`
- `icon_eu/__init__.py`
- `icon_eu/grid.py`
- `icon_eu/palettes.py`
- `icon_eu/chrome.py`
- `icon_eu/renderers.py`

### Updated Test Files (5 `.py` files)
- `tests/test_europe.py`
- `tests/test_ecmwf_ens.py`
- `tests/test_ukmo.py`
- `tests/test_ecmwf_hd.py`
- `tests/test_icon_eu.py`

### Verification Sample PNGs (`samples/`)
- 36 regenerated sample PNGs rendered from cached model fields across `europe_maps/`, `ecmwf_ens/`, `ukmo_hd/`, `ecmwf_hd/`, and `icon_eu/` (`1600×1210` on all `euro_atlantic` views; `1600×1450` on all `europe_zoom` and `greece_zoom` views).

---

## How to Apply Over the Existing Repository

1. Unzip `visual_consistency_patch.zip` into a temporary directory and copy `assets/` and the 5 package folders + `tests/` over the repository root (note: skip copying `samples/` if you do not want sample PNGs inside the code tree):

```bash
unzip visual_consistency_patch.zip -d /tmp/vpatch
cp -r /tmp/vpatch/visual_consistency_patch/{assets,europe_maps,ecmwf_ens,ukmo_hd,ecmwf_hd,icon_eu,tests} /path/to/satelliteimages/
cp /tmp/vpatch/visual_consistency_patch/VISUAL_CONSISTENCY_PATCH.md /path/to/satelliteimages/
```

2. Run the 5-suite offline test suite to verify the installation:

```bash
cd /path/to/satelliteimages
.venv/bin/python -m unittest tests/test_europe.py tests/test_ecmwf_ens.py tests/test_ukmo.py tests/test_ecmwf_hd.py tests/test_icon_eu.py
```

Expected result: `Ran 86 tests ... OK`.
