# ECMWF IFS-ENS 0.25° 51-Member Ensemble Pipeline (`ecmwf_ens`)

> Standalone 51-member ensemble gallery generator (`model = "ifs-ens"`) across **all 4 daily cycles (`00Z`, `06Z`, `12Z`, `18Z`)** and **3 regional views (`europe_zoom`, `euro_atlantic`, `greece_zoom`)**, mirroring all **19 AIFS-ENS ensemble parameter families** (23 output series) at the exact **6-hourly / 12-hourly cadence**.

## 1. Cycle Horizons & Ensemble Structure

| Cycle | Ensemble Members | Horizon & Cadence | Product Construction Path |
| :--- | :--- | :--- | :--- |
| **`00Z` / `12Z`** | **51** (`1 oper-fc` control + `50 enfo-ef pf`) | `0..360h` every **6h** (61 steps); Probabilities every **12h** (`>=12h` frost/wind; `>=24h` precip) | **Hybrid**: uses `240h-enfo-ep` & `360h-enfo-ep` for `z500/t500/t850/msl` mean/spread and `tpg1/10/25/50` 24h precip probs; streams 51 members (`oper-fc + enfo-ef`) for `2t` (mean & `<0°C` frost prob), `10u/10v` (`>10, >15 m/s` prob), `tp`, and `sf`. |
| **`06Z` / `18Z`** | **51** (`1 oper-fc` control + `50 enfo-ef pf`) | `0..144h` every **6h** (25 steps); Probabilities every **12h** | **Full 51-Member Streaming**: `enfo-ep` files do not exist on `06Z`/`18Z`, so `z500`, `t500`, `t850`, `msl`, `2t`, `10u/10v`, `tp`, and `sf` are all accumulated in float64 directly from `1 oper-fc + 50 enfo-ef pf`. |

## 2. Key Technical Differences vs. `aifs-ens` (`europe_maps`)

1. **No `-cf` file in `ifs/0p25/enfo`**: Unlike AIFS-ENS, IFS-ENS distributes its 51st unperturbed member in `ifs/0p25/oper/...-oper-fc` alongside the 50 perturbed `type=pf` members in `ifs/0p25/enfo/...-enfo-ef`. Both are combined cleanly (`1 + 50 = 51` equal-weight members).
2. **`enfo-ep` Layout & Missing Probability Fields**: On `00Z`/`12Z`, IFS `enfo-ep` only exists as two aggregate multi-step files (`240h-enfo-ep`, `360h-enfo-ep`) and **lacks** `2t`, `2tl273` (`frost_prob`), `10spg10` and `10spg15` (`wind10m_prob`), `tp`, and `sf`. Those fields are therefore computed across all 51 raw members (`oper-fc + enfo-ef`).
3. **Exact `ddof=0` Spread & Units**:
   - Population standard deviation (`ddof=0`, float64 streaming $\sqrt{\mathbb{E}[X^2] - \mathbb{E}[X]^2}$) matches ECMWF's native `es` definition.
   - `t850_spread` is in **ΔK = Δ°C** (never subtract `273.15` from a spread field).
   - Geopotential height is published as **`gh` (`gpm`)** (`/ 10.0` → `dam`) rather than `z` (`m²/s²`).
   - Cumulative precipitation `tp` and snowfall `sf` are in **`m` / `m SWE`** (`× 1000.0` → `mm`).
4. **06Z / 18Z 24h Precipitation Probabilities (`tp51`)**: At 12-hourly steps (`12, 24, ..., 144h`), 51-member cumulative `tp` slices (`51 × 341 × 1440`) are saved temporarily (`nh_ifs-ens_tp51_*.npz`) to evaluate exact 24h exceedance `tp(fhr) - tp(fhr-24) >= {1, 10, 25, 50} mm`, and automatically deleted once consumed (`fhr + 24`).
5. **Interleaved Byte-Range Fetching**: Inside `enfo-ef`, records are grouped member-by-member (~80 MB apart per variable). Range coalescing uses a strict `max_gap_bytes = 262144` (256 KB) cap with concurrent HTTP/HTTPS worker threads so 50 members of a surface variable download in ~20–32 MB instead of 900 MB.

## 3. CLI & Cron Automation

```bash
# Manual run (use --workers 1 on <=2 GiB available-RAM servers; --workers 2 on >=4 GiB RAM)
.venv/bin/python3 generate_ecmwf_ens_gallery.py --date 20261212 --cycle 00 --view all --only-fhrs 0,24 --format png8 --workers 1

# Scheduled 4-cycle production crontab (UTC)
# 50 09,21 * * * cd /path/to/meteokav_ecmwf_ens_maps && .venv/bin/python3 generate_ecmwf_ens_gallery.py --auto-target-cycle --cycles 00,12 --wait 45 --workers 1 --clean-cache
# 40 02,14 * * * cd /path/to/meteokav_ecmwf_ens_maps && .venv/bin/python3 generate_ecmwf_ens_gallery.py --auto-target-cycle --cycles 06,18 --wait 45 --workers 1 --clean-cache
```

**Data Attribution**: ECMWF IFS-ENS Open Data (**CC BY 4.0**) and C3S ERA5 `1990–2019` Reanalysis Climatology (for `z500_anom_mean`, `t850_anom_mean`, `t2m_anom_mean`). Charts: **Meteokav.gr**.
