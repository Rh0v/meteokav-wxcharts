# Meteokav.gr DWD ICON-EU (~6.5 km) Weather Map Pipeline

Standalone production pipeline producing high-resolution **DWD ICON-EU** weather maps (`00Z`, `06Z`, `12Z`, `18Z` cycles out to **`+120h`**) visually harmonized with `ukmo_hd`, with strictly documented, scientifically justified adaptations where ICON-EU domain geometry or parameter definitions differ from UKMO.

---

## 1. Upstream Data Source & Remapping
- **Source**: DWD Open Data `https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p` (CC BY 4.0, uncompressed GRIB2).
- **Synoptic Cycle Filtering**: Strictly selects synoptic `00Z`, `06Z`, `12Z`, `18Z` runs (`+120h` horizon), ignoring short intermediate `03Z/09Z/15Z/21Z` runs.
- **Native Geometry & Remapping**: Native `768,608`-cell unstructured icosahedral mesh (`CLAT` / `CLON`, median neighbor spacing `5.13 km`) is remapped once per field via conformal stereographic Delaunay barycentric interpolation (`IconEuRemapper`, `max_edge_km=25.0`, cached under `cache/icon_eu_remap_{eu,gr}.npz`) onto `0.0625°` (`~6.9 km`) intermediate grids (`eu`: `641×1417`, `gr`: `185×297`). When both Europe and Greece views run, `eu` is remapped once and `gr` is sliced directly in RAM (`[104:289, 648:945]`).

---

## 2. Temporal Schedule & Map Views

### Uniform 4-Run Schedule (`73` forecast steps + static `topography`)
All 4 synoptic cycles (**`00Z`, `06Z`, `12Z`, `18Z`**) across all views render:
- **0h to 48h**: every **1 hour** (`0, 1, 2, …, 48` — `49` steps)
- **51h to 120h**: every **3 hours** (`51, 54, 57, …, 120` — `24` steps)

*(Note: After `+78h`, DWD steps standard parameters every 3h, while `VMAX_10M` remains hourly up to `+120h`, allowing exact 6h rolling wind gusts at every 3h step.)*

### Map Views (`3` instead of UKMO's `4`)
| View | Projection / Pixel Size | Coverage inside ICON-EU | Status |
| :--- | :--- | :--- | :--- |
| `europe_zoom` | LCC (`960×720`, `-2650..2550` km) | **98.69%** (`1.31%` NW Atlantic ocean NaN) | **Included** |
| `greece_zoom` | LCC (`680×525`) | **100.00%** | **Included** |
| `north_greece_zoom` | LCC (`560×420`) | **100.00%** | **Included** |
| `euro_atlantic` | North Polar Stereographic (`900×560`) | **53.68%** | **Omitted** (scientifically invalid to render a nearly half-blank hemisphere) |

On `europe_zoom`, `_shade_outside_domain` masks the tiny NW Atlantic outside-hull corner (`50.6–60.6°N`, `33.4–25.2°W`) in soft slate (`#e8ecf1`) with a dashed boundary (`#64748b`), and all contour smoothers, map badges, `mslp_s` spans, H/L extremum scanners, and spatial derivatives isolate outside-domain `NaN`s without bleeding or warnings.

---

## 3. Parameters (`52` Total = `51` Forecast + Static `topography`)
Compared to `ukmo_hd` (`56` parameters):

### 4 Omitted UKMO-Only Parameters
- `convective_cloud`, `cloud_below_1000ft`, `fog`, `visibility` — not published in DWD ICON-EU Open Data `v1/m/icon-eu/p` without uncalibrated heuristic approximations.

### Scientifically Justified Adaptations in Included Parameters
1. **Screen Height (`t2m`, `tw2m`, `td2m`, `rh2m`)**: Derived from ICON-EU **2 m AGL** (`T_2M`, `TD_2M`, `RELHUM_2M`) instead of UKMO's 1.5 m screen height; map titles/subtitles label `2 m AGL`.
2. **Mixed-Layer Instability (`mlcape`, `mlcin`)**: Uses native DWD **`CAPE_ML` & `CIN_ML`** (lowest 50 hPa mixed layer instead of UKMO's 0–500 m). DWD's `-999.9` "no LFC" sentinel in `CIN_ML` is converted to `NaN` and inverted to negative J/kg **before** Delaunay barycentric remapping (`nan_aware=True`) so sentinel values never bleed across active convective boundaries.
3. **Downward Solar Flux (`solar`)**: `ASWDIR_S + ASWDIFD_S` are published by DWD as cumulative run-mean averages over `(0, t]` (`W/m²`). Exact interval-mean flux is de-accumulated via `(t * sw_avg(t) - prev * sw_avg(prev)) / (t - prev)` for the `1h` window (`1..48h`) and `3h` window (`51..120h`), enabled for `fhr >= 1`.
4. **6-Hour Maximum Wind Gust (`gust6h_max`)**: Exact rolling maximum over 6 consecutive hourly `VMAX_10M` (`PT{h:03d}H00M`) files (`fhr-5..fhr`) converted from `m/s` to `km/h`, using lightweight per-hour aux caches so adjacent steps avoid re-downloading overlapping hours.
5. **10 m-Anchored Dense-Level Bulk Shear (`shear_0_1km`, `shear_0_3km`, `shear_0_6km`)**: ICON-EU has no 100 m wind stream, so `compute_shear_agl_uv` anchors at `(HSURF + 10 m, U_10M, V_10M)` and interpolates vertically across 14 ICON-EU pressure levels (`1000, 950, 925, 900, 875, 850, 825, 800, 775, 700, 600, 500, 400, 300 hPa`), benefiting from 25 hPa boundary-layer spacing up to 775 hPa.
6. **Hydrostatic Vertical Velocity (`vv850`, `vv700`, `vv500`) & Wet-Bulb Zero (`wet_bulb_zero`)**: ICON-EU does not provide pressure-level `QV` (`v1/p`), so virtual temperature uses specific humidity `q_from_t_rh(T, RELHUM, P)` (Alduchov & Eskridge, 1996) for hydrostatic `ω -> w (cm/s)` conversion (masked below `HSURF`), and `wet_bulb_zero` uses native `PS` and `RELHUM_2M` over `1000..400 hPa`.
7. **Mass-Weighted 850–500 hPa Means (`wind_850_500`, `rh_850_500`)**: Hydrostatic trapezoidal integration over ICON-EU levels `[850, 825, 800, 775, 700, 600, 500]` hPa above local terrain.

---

## 4. Setup & CLI Usage
```bash
bash setup_icon_eu_venv.sh

# Auto-detect newest complete 120h synoptic run (single worker recommended on <4 GiB RAM hosts)
MALLOC_ARENA_MAX=2 .venv/bin/python3 generate_icon_eu_gallery.py --auto-latest --view all --workers 1

# Explicit run / smoke test
MALLOC_ARENA_MAX=2 .venv/bin/python3 generate_icon_eu_gallery.py \
  --cycle 06 --view greece_zoom --only-fhrs 0,6,51 --format png8 --workers 1
```
