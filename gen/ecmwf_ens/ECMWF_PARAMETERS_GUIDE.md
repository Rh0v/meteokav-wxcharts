# ECMWF Differences & Parameter Reference Guide

This guide documents only the parameter definitions, units, and scientific adaptations where **`ecmwf_hd`** (ECMWF IFS 0.1° HD) and **`ecmwf_ens`** (ECMWF IFS-ENS 0.25° 51-member) differ from `UKMO_HD_PIPELINE.md` / `EUROPE_GALLERY_PIPELINE.md` / `PARAMETERS_GUIDE.md`.

---

## 1. ECMWF IFS 0.1° HD (`ecmwf_hd`) vs. UKMO 10 km HD

### 1.1 Omitted UKMO-Only Parameters (5)
Not published on ECMWF Open Data (`ifs/0p1/oper`):
- `mlcin` (Mixed-Layer Convective Inhibition)
- `convective_cloud`
- `cloud_below_1000ft`
- `fog` (surface visibility / fog fraction diagnostic)
- `visibility`

### 1.2 Adapted & Renamed Parameters
| Slug | Unit | Scientific Definition in `ecmwf_hd` | Difference vs. UKMO HD |
| :--- | :---: | :--- | :--- |
| **`mucape`** | `J/kg` | Most-Unstable CAPE (`mucape`) from native ECMWF Open Data (`sfc`). | Replaces `mlcape` (ECMWF Open Data does not expose MLCAPE). Represents peak parcel instability in the lowest 350 hPa. |
| **`gust10m`** | `km/h` | Maximum 10 m wind gust over native ECMWF window (`1h` max for `3–90h` via `10fg`; `3h` max for `93–120h` via `10fg3`; `6h` max composite `max(10fg3[t-3], 10fg3[t])` for `126–144h`; `6h` max for `150–360h` via `10fg`). | Replaces fixed `gust6h_max`. Badge & header display exact interval (`1h`, `3h`, or `6h`). |
| **`solar`** | `W/m²` | Interval-mean Downward Shortwave Radiation Flux ($\Delta \text{ssrd} / \Delta t$). | $\Delta t = 3\text{h}$ (`10,800 s`) for `3–120h`; $\Delta t = 6\text{h}$ (`21,600 s`) for `126–360h`. |
| **`precip_mslp`** | `mm / hPa` | Total precipitation (`tp × 1000`) over preceding step interval + Mean Sea Level Pressure (`msl / 100`). | Interval is **3h** up to `120h` and **6h** from `126h` onward (no 1h steps). |
| **`mslp_tend3h`** | `hPa / 3h` | 3-hour sea-level pressure tendency (`mslp[t] - mslp[t-3]`). | Produced strictly for **`3 <= fhr <= 144`** where 3-hourly Open Data steps exist (`150–360h` is 6-hourly only). |
| **`vv850/700/500`** | `cm/s` | Vertical velocity converted from pressure velocity $\omega$ (`Pa/s`) via $w = -\omega R_d T_v / (p g) \times 100$ using moist virtual temperature $T_v$. | Grid cells where pressure-level geopotential `gh < orog_m` are masked **`NaN`** (smooth grey below-terrain mask at 850/700 hPa; none at 500 hPa). |
| **`shear_0_1km` / `0_3km` / `0_6km`** | `m/s` | Bulk wind shear magnitude & vectors interpolated above local topography (`orog_m + z_AGL`). | Anchored to ECMWF native **`100 m` AGL (`100u`, `100v`)** wind level before subtracting `10 m` wind. |

### 1.3 Temporal Schedule Decision (`greece_zoom` & `north_greece_zoom`)
All 4 daily runs (`00Z`, `06Z`, `12Z`, `18Z`) share a **unified native step cadence** across all 4 domains (`0..120h` every 3h; `126..360h` every 6h on `00Z/12Z`, `126..144h` every 6h on `06Z/18Z`). Because ECMWF Open Data omits 1h forecasts, 1-hourly Greek maps are **not** synthesized by linear time interpolation—preserving physical integrity for convective rainfall peaks, radiation, and wind gusts.

---

## 2. ECMWF IFS-ENS 0.25° (`ecmwf_ens`) vs. `aifs-ens`

All **19 parameter families** (`23` chart series including thresholds) match `aifs-ens` identically across `europe_zoom`, `euro_atlantic`, and `greece_zoom`:

| Group | Slugs | IFS-ENS Scientific Notes |
| :--- | :--- | :--- |
| **Ensemble Mean** | `z500_mslp_mean`, `t500_mean`, `t850_mean`, `t2m_mean`, `precip6h_mean`, `precip24h_mean`, `accum_precip_mean`, `snow6h_mean`, `snow24h_mean`, `accum_snow_mean` | Equal-weight 51-member mean (`1 oper-fc + 50 enfo-ef pf`). `z500` from `gh / 10` (dam); `tp`/`sf` from `m * 1000` (mm). |
| **Ensemble Spread** | `z500_spread`, `t850_spread`, `mslp_spread` | Exact `ddof=0` population standard deviation across 51 members (`es` on `00/12Z`, streamed on `06/18Z`). `t850_spread` is in Δ°C. |
| **Exceedance Probabilities** | `precip24h_prob` (`≥1, ≥10, ≥25, ≥50 mm`), `frost_prob` (`T2m < 0°C`), `wind10m_prob` (`≥10, ≥15 m/s`) | **12-hourly** cadence (`≥12h` for frost/wind, `≥24h` for 24h precip). On `00/12Z`, `precip24h_prob` uses `tpg*` from `enfo-ep`; `frost_prob`, `wind10m_prob`, and all `06/18Z` probabilities are evaluated directly over all 51 raw members. |
| **ERA5 Climate Anomalies** | `z500_anom_mean`, `t850_anom_mean`, `t2m_anom_mean` | Departure of IFS-ENS 51-member mean from **C3S ERA5 `1990–2019`** smoothed daily NH climatology (leap-safe DOY interpolation). |
