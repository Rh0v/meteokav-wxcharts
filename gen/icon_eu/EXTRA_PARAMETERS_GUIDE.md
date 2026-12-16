# Extra Parameters Guide (ICON-EU & ECMWF IFS 0.1°)

This guide documents **only the 5 newly added parameters** packaged in `extra_parameters.zip`:
- **DWD ICON-EU (~6.5 km)** — 4 parameters (`visibility`, `fog`, `htop_con`, `lpi_con_max`), bringing ICON-EU from 52 to **56 total parameters**.
- **ECMWF IFS HRES 0.1°** — 1 parameter (`tcwv`), bringing ECMWF IFS 0.1° from 51 to **52 total parameters**.

All 5 maps follow the exact same Meteokav.gr layout, projections, logos, colorbars, fonts, coastline/prefecture layers, and atomic PNG-8 output as the existing UKMO, ICON-EU, and ECMWF-HD galleries.

---

## Summary Table

| Slug | Model | Views | Steps | Units | Source Fields |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `visibility` | `icon_eu` | `europe_zoom`, `greece_zoom`, `north_greece_zoom` | `0–120 h` (`1 h` to `48 h`, `3 h` to `120 h`) | `km` | `QC` (lvl 74), `QI` (lvl 74), `CLC` (lvl 74), `RELHUM_2M`, `T_2M`, `PS`, `TOT_PREC` |
| `fog` | `icon_eu` | `europe_zoom`, `greece_zoom`, `north_greece_zoom` | `0–120 h` (`1 h` to `48 h`, `3 h` to `120 h`) | `%` | `CLC` (lvl 74), `WW` (`45`, `48`) |
| `htop_con` | `icon_eu` | `europe_zoom`, `greece_zoom`, `north_greece_zoom` | `0–120 h` (`1 h` to `48 h`, `3 h` to `120 h`) | `km MSL` | `HTOP_CON` (native) |
| `lpi_con_max` | `icon_eu` | `europe_zoom`, `greece_zoom`, `north_greece_zoom` | `0–120 h` (`0 h` analysis, `1 h` max `1–48 h`, `3 h` max `51–120 h`) | `J/kg` | `LPI_CON_MAX` (native) |
| `tcwv` | `ecmwf_hd` | `europe_zoom`, `euro_atlantic`, `greece_zoom`, `north_greece_zoom` | `0–360 h` (`00/12Z`), `0–144 h` (`06/18Z`) | `mm` | `tcwv` (native, `sfc`) |

---

## 1. DWD ICON-EU (~6.5 km) Extra Parameters

### 1.1 `visibility` — Surface Horizontal Visibility (`km`)
- **Physical derivation**: Computed from Koschmieder's law ($\text{Vis} = -\ln(0.02)/\beta_{\text{ext}} = 3.912/\beta_{\text{ext}}$, clamped to `[0.05, 50.0]` km) combining four extinction terms:
  1. **Resolved cloud liquid water (`QC`, model level 74, ~10 m AGL) & cloud ice (`QI`, level 74)** via Stoelinga & Warner (1999):
     $$\beta_{\text{cl}} = 144.7 \cdot \text{LWC}^{0.88}, \qquad \beta_{\text{ci}} = 163.9 \cdot \text{IWC}$$
     with $\text{LWC} = 1000\,\rho\,QC_{74}$ and $\text{IWC} = 1000\,\rho\,QI_{74}$ ($\text{g/m}^3$), where $\rho = P_s / (R_d T_{2\text{m}})$.
  2. **Subgrid fog floor (`CLC`, level 74)**: Accounts for ICON-EU's statistical subgrid cloud scheme when `CLC_74 > 0` without resolved grid-mean `QC_74`, using $\text{LWC}_{\text{sub}} = 0.025\,(CLC_{74}/100)^{1.5}$ and $\beta_{\text{fog}} = \max(\beta_{\text{cl}}, \beta_{\text{sub}})$ so resolved droplets are never double-counted.
  3. **Clear-air Rayleigh + hygroscopic aerosol haze (`RELHUM_2M`)** via Kasten (1969) / Hänel (1976):
     $$\beta_{\text{haze}} = 0.013 + 0.065\,(1 - \min(\text{RH}_{2\text{m}}, 0.99))^{-2/3}$$
  4. **Precipitation extinction** (for `fhr >= 1`, from step precipitation rate $R$ in `mm/h` partitioned smoothly into rain vs. snow using screen wet-bulb temperature $T_{w,2\text{m}}$):
     $$f_{\text{snow}} = \text{clip}\!\left(\frac{1.0 - T_{w,2\text{m}}}{1.5},\,0,\,1\right), \quad \beta_{\text{rain}} = 0.33\,R_{\text{rain}}^{0.63}, \quad \beta_{\text{snow}} = 1.70\,R_{\text{snow}}^{0.75}$$
- **Visual consistency**: Uses the exact UKMO `VIS_LEVELS` (`0, 0.2, 0.5, 1, 2, 4, 7, 10, 15, 20, 30 km`), `VIS_COLORS`, white `>30 km` overflow, dashed `#7f1d1d` **`1.0 km` WMO fog contour** (smoothed in log-visibility space so narrow valley fog pockets are not washed out by surrounding clear ridges, and labeled `"1 km"` on Greece and Northern Greece views), and `Min Vis / Mean` summary badge.
- **Limitations**: Captures fog, mist, haze, rain, and snow only; does not include Saharan dust or wildfire smoke aerosols.

### 1.2 `fog` — Surface Fog Fraction (`%`)
- **Data & sentinel handling**:
  - Shaded field: ICON-EU **`CLC` at model level 74 (~10 m AGL, `0–100%`)**, masked below `5%`.
  - Contour overlays from native DWD **`WW`** (WMO Significant Weather): Because `WW` is a categorical integer code, binary masks for fog (`WW == 45` or `48`) and freezing/rime fog (`WW == 48`) are extracted on the native icosahedral mesh **before** Delaunay barycentric remapping, preventing invalid intermediate codes.
- **Visual consistency**: Uses the exact UKMO `FOG_LEVELS` (`5, 10, 20, ..., 100%`), `FOG_COLORS`, and light land/sea base (`#e0eef8` / `#f5f3ec`), with a dashed dark-violet contour (`#581c87`) at `WW` fog (`45`/`48`) and a crisp cyan contour (`#0284c7`, white halo) whenever smoothed freezing fog (`WW == 48`) is present on the map (subtitle and badge flag freezing fog only when that contour is drawn).

### 1.3 `htop_con` — Convective Cloud Top Height (`km MSL`)
- **Data & sentinel handling**: Native DWD **`HTOP_CON`** (*Height of Convective Cloud Top above MSL*, published in meters). ICON-EU writes `-500.0 m` where no convective cloud exists; all values `<= 0` are converted to `NaN` and converted to `km` **before** `nan_aware=True` Delaunay remapping so the sentinel never bleeds across convective boundaries.
- **Visual design**: Discrete scale `1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14 km` (`extend="max"`, deep purple `>14 km`). Areas with no convection (`NaN` or `< 1 km`) remain cleanly unshaded over the standard land/sea base. Summary badge reports `Max Cloud Top` and percentage of in-domain area `>= 8 km`.

### 1.4 `lpi_con_max` — Lightning Potential Index (`J/kg`)
- **Data**: Native DWD **`LPI_CON_MAX`** (*Maximum Lightning Potential Index from convection scheme*, `J/kg`), measuring updraft kinetic energy inside the mixed-phase charging zone (`0 °C` to `-20 °C`).
- **Time window**: Matches ICON-EU's native step cadence and updates the map title automatically:
  - `fhr == 0`: analysis (`stepRange=0m`)
  - `1 <= fhr <= 48`: preceding **1-hour maximum**
  - `51 <= fhr <= 120`: preceding **3-hour maximum**
- **Visual design**: Discrete scale `0.5, 1, 2, 4, 7, 10, 15, 20, 30, 45, 60 J/kg` (`extend="max"`, deep purple `>60 J/kg`), masked `< 0.5 J/kg` over the standard land/sea base. Summary badge reports `Max LPI` and area `>= 5 J/kg`.
- **Practical guide**: `1–5 J/kg` isolated lightning / weak storms; `5–15 J/kg` active thunderstorms; `>20–30 J/kg` intense electrical activity.

---

## 2. ECMWF IFS HRES 0.1° Extra Parameter

### 2.1 `tcwv` — Total Column Water Vapour / Precipitable Water (`mm`)
- **Data**: Native ECMWF Open Data `tcwv` (`levtype=sfc`, `kg m⁻²`, numerically equal to `mm` of liquid water equivalent), fetched inside the existing coalesced surface byte-range request at all forecast steps (`0–360 h` on `00/12Z`, `0–144 h` on `06/18Z`).
- **Visual design**: Full-domain smooth shaded scale `4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 45, 50, 55, 65 mm` (`extend="both"`, dry warm-cream `<4 mm` to deep plum `>65 mm`), overlaid with labeled thin contours every `10 mm` (`10..60 mm`) and a bold dashed purple contour at **`35 mm`** highlighting rich Mediterranean/atmospheric-river moisture plumes.
- **Practical guide (Greece / Mediterranean)**: `<15 mm` dry/cold airmass; `20–30 mm` typical synoptic moisture; `>=35–45 mm` high moisture transport supporting heavy orographic/convective rainfall.

---

## 3. Cache Schema, Deployment & CLI Usage

- Both pipelines bump `CACHE_SCHEMA_VERSION` from `1` to **`2`** so any older step `.npz` caches without the new keys are refreshed automatically.
- Manifest output paths follow the standard pattern:
  - ICON-EU: `<run_tag>/<view>/icon_eu/{visibility,fog,htop_con,lpi_con_max}/f<FFF>.png`
  - ECMWF IFS 0.1°: `<run_tag>/<view>/ecmwf_hd/tcwv/f<FFF>.png`
- Targeted CLI examples (render only the new parameters):

```bash
# DWD ICON-EU — 4 extra parameters across all 3 views
MALLOC_ARENA_MAX=2 .venv/bin/python3 generate_icon_eu_gallery.py \
  --auto-latest --view all --only-fhrs 0,12,24 \
  --only-slugs visibility,fog,htop_con,lpi_con_max --format png8 --workers 1

# ECMWF IFS 0.1° — TCWV / PWAT across all 4 views
MALLOC_ARENA_MAX=2 .venv/bin/python3 generate_ecmwf_hd_gallery.py \
  --auto-latest --view all --only-fhrs 0,12,24 \
  --only-slugs tcwv --format png8 --workers 1
```
