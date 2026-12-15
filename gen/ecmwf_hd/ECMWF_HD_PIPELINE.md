# ECMWF IFS 0.1° HD Deterministic Pipeline (`ecmwf_hd`)

> Standalone 4-view synoptic & regional weather map generator mirroring the UKMO Global 10 km HD pipeline for **ECMWF IFS HRES (`ifs/0p1/oper`)** across **all 4 daily runs (`00Z`, `06Z`, `12Z`, `18Z`)**.

## 1. Scientific Decisions & Differences vs. UKMO HD (`ukmo_hd`)

### 1.1 Forecast Schedule & Step Resolution
| Cycle | Forecast Steps (Native ECMWF Open Data) | Total Steps | Why No 1-Hourly Greek Steps? |
| :--- | :--- | :---: | :--- |
| **`00Z` / `12Z`** | `0..120h` every **3h** (41 steps) + `126..360h` every **6h** (40 steps) | **81** | ECMWF Open Data (`ifs/0p1/oper`) does **not** publish 1-hourly steps (`1h/2h/4h/5h...` return `404`). Rather than fabricately interpolating hourly precipitation, convective gusts, or radiative fluxes from 3-hourly fields, **all 4 views (`europe_zoom`, `euro_atlantic`, `greece_zoom`, `north_greece_zoom`)** use the exact native **3h (`0..120h`) + 6h (`126..360h`)** schedule. |
| **`06Z` / `18Z`** | `0..120h` every **3h** (41 steps) + `126..144h` every **6h** (4 steps) | **45** | Short synoptic runs terminate at `+144h` in ECMWF Open Data; `+126..144h` transition seamlessly to 6-hourly steps to maintain uniform European & Greek cadence. |

### 1.2 Parameter Parity: 51 Maps vs. 56 UKMO Maps
Five UKMO-only parameters are **intentionally omitted** because they are not published in ECMWF `ifs/0p1/oper` Open Data and cannot be reliably reconstructed from coarse pressure levels:
- Omitted (5): `mlcin`, `convective_cloud`, `cloud_below_1000ft`, `fog`, `visibility`.

Key scientific adaptations among the **51 generated parameters** (50 forecast + static 0.1° `topography`):
1. **`mucape` (replaces `mlcape`)**: Uses native ECMWF `mucape` (J/kg, most-unstable parcel CAPE).
2. **`gust10m` (replaces fixed `gust6h_max`)**: Adapts dynamically to ECMWF's native max wind-gust parameter schedule across horizons:
   - `3..90h`: native `10fg` (**1-hour max** gust ending at valid time).
   - `93..120h`: native `10fg3` (**3-hour max** gust).
   - `126..144h` (6h steps): `max(10fg3[fhr-3], 10fg3[fhr])` (**exact 6-hour max** composite).
   - `150..360h`: native `10fg` (**6-hour max** gust).
3. **Accumulated Precipitation & Snow Water Equivalent (`tp`, `sf`, `sd`)**: IFS publishes cumulative water equivalent in **meters (`m`)** rather than `kg/m²` (= mm); all values are converted by `× 1000.0` into **mm**. Precipitation differences (`precip_mslp`) use 3h intervals up to `120h` and 6h intervals from `126h` onward; `precip_24h` and `dswe_24h` use exact 24h cumulative deltas (`fhr - 24`).
4. **`solar` (Downward Shortwave Irradiance, W/m²)**: Computed from cumulative `ssrd` (`J/m²`) differences divided by the native step interval (**3h = 10,800 s** for `3..120h`; **6h = 21,600 s** for `126..360h`).
5. **Vertical Velocity (`vv850`, `vv700`, `vv500` in cm/s)**: Hydrostatically converts pressure velocity `ω` (`w` in Pa/s) using moist virtual temperature $T_v = T(1 + 0.608 q)$ via $w = -\omega \cdot R_d T_v / (p g) \times 100$, masked `NaN` wherever pressure-level geopotential lies below 0.1° model orography (`z_pl < orog_m`).
6. **Pressure-Level Relative Humidity (`r`)**: IFS Open Data GRIB2 already provides `r` in `%` (`0..100`), clamped to `[0, 100]` without `× 100` scaling. Total/Low/Mid/High cloud (`tcc/lcc/mcc/hcc`) arrive as `(0–1)` fractions and are scaled `× 100` to `%`.
7. **Bulk Wind Shear (`shear_0_1km`, `shear_0_3km`, `shear_0_6km`)**: Interpolated linearly vs. geometric height above local orography (`orog_m + target_agl_m`), anchored at ECMWF native `100 m` AGL wind (`100u`, `100v`), minus `10 m` wind (`10u`, `10v`).
8. **`mslp_tend3h` (`hPa/3h`)**: Computed strictly for `3 <= fhr <= 144` where consecutive 3-hourly predecessor steps exist on Open Data.

## 2. Mirror Fallback, Low-RAM Design & CLI Usage
- **Mirrors**: Automatic failover across Google Cloud Storage (`storage.googleapis.com/ecmwf-open-data`), ECMWF (`data.ecmwf.int/forecasts`), and AWS S3 (`ecmwf-forecasts.s3.eu-central-1.amazonaws.com`).
- **Bandwidth & Memory Optimization**: Downloads only required fields via coalesced HTTP byte ranges (`max_gap_bytes`) and slices down to `ea` (`751×1951`, 15–90°N / 90°W–105°E), `eu` (`521×1081`), or `gr` (`161×241`). Use `--workers 1` on `<= 2 GiB` available-RAM hosts (`--workers 2` on `>= 4 GiB` available RAM).

```bash
# Quick test on specific steps
.venv/bin/python3 generate_ecmwf_hd_gallery.py --date 20261212 --cycle 00 --view all --only-fhrs 0,6,24 --format png8 --workers 1

# Production auto-target crontab example (UTC; 00/12Z ready ~T+9h40m, 06/18Z ready ~T+8h30m):
# 45 09,21 * * * cd /path/to/meteokav_ecmwf_hd_maps && .venv/bin/python3 generate_ecmwf_hd_gallery.py --auto-target-cycle --wait --wait-timeout-minutes 45 --workers 1 --clean-cache
# 35 02,14 * * * cd /path/to/meteokav_ecmwf_hd_maps && .venv/bin/python3 generate_ecmwf_hd_gallery.py --auto-target-cycle --wait --wait-timeout-minutes 45 --workers 1 --clean-cache
```

**Data Attribution**: ECMWF IFS 0.1° Open Data under **CC BY 4.0** (`Copyright © ECMWF`). Charts: **Meteokav.gr**.
