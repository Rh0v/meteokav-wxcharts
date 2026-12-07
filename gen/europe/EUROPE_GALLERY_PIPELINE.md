# Αυτοματοποιημένο Σύστημα 54 Στατικών Χαρτών Ευρώπης, Ελλάδας & Αρκτικού Στροβίλου — NOAA & ECMWF (`Meteokav.gr`)

Αυτό το έγγραφο περιγράφει το πλήρες τεχνικό, μετεωρολογικό, οπτικό και νομικό πλαίσιο του αυτοματοποιημένου συστήματος παραγωγής στατικών `.png` / `.webp` χαρτών για το **Meteokav.gr**, με **\$0.00 κόστος δεδομένων** και **100% νομική συμμόρφωση** για ιστοσελίδα με διαφημίσεις (**Google Ads**).

---

## 1. Σύνοψη Αρχιτεκτονικής (54 Σειρές Χαρτών × 3 Περιφερειακές Προβολές + Αρκτικός Δίσκος)

Το σύστημα βασίζεται στο αρθρωτό πακέτο [`europe_maps/`](europe_maps/__init__.py) (`palettes.py`, `grid.py`, `climatology.py`, `chrome.py`, `renderers.py`, `manifest.py`, `io_utils.py`, `registry.py`, με facade συμβατότητας [`meteokav_map_core.py`](meteokav_map_core.py)) και σε δύο ανεξάρτητα scripts εκτέλεσης που τρέχουν **και τους 4 ημερήσιους κύκλους (`00Z`, `06Z`, `12Z`, `18Z`)** σε **πλήρη χρονικό ορίζοντα**:

1. **NOAA Pipeline — [generate_noaa_europe_gallery.py](generate_noaa_europe_gallery.py)** (**19 χάρτες**, U.S. Public Domain):
   * **NOAA AIGFS (`Main Run`, 0.25°):** **9 χάρτες** (`f000`–`f384`, ανά 6 ώρες, 65 βήματα / 16 ημέρες).
   * **NOAA HGEFS (`Ensembles 62 μελών`, 0.25°):** **10 χάρτες** (`f000`–`f240`, μέσος όρος & διασπορά, 41 βήματα / 10 ημέρες, με χρήση `sfc.spr` για `MSLP Spread`).
2. **ECMWF Pipeline — [generate_ecmwf_europe_gallery.py](generate_ecmwf_europe_gallery.py)** (**35 χάρτες**, `CC BY 4.0` + `ERA5 1990–2019` Copernicus C3S):
   * **ECMWF AIFS Single v2 (`Main Run`, 0.25°):** **16 χάρτες** (`0h`–`360h`, ανά 6 ώρες, 61 βήματα / 15 ημέρες), συμπεριλαμβανομένων **3 χαρτών χιονόπτωσης (`snow6h`, `snow24h`, `accum_snow` σε mm SWE)**, του **`polar_vortex_10hpa`** στον αποκλειστικό κυκλικό δίσκο `arctic_polar` και των **3 ανωμαλιών ERA5 `1990–2019`**.
   * **ECMWF AIFS-ENS v2 (`Ensembles 51 μελών`, 0.25°):** **19 χάρτες** (`0h`–`360h`, 61 βήματα / 15 ημέρες), συνδυάζοντας τα συγκεντρωτικά αρχεία `240h-enfo-ep.grib2` + `360h-enfo-ep.grib2` (Mean, Spread, 3 ανωμαλίες ERA5 `1990–2019`, 51-member ensemble πιθανότητες παγετού `T2m < 0 °C`, ανέμου `>10 / >15 m/s` & 24ώρου υετού `≥1 / ≥10 / ≥25 / ≥50 mm`) και byte-range streaming **μόνο των `tp` & `sf`** των 51 μελών (`-cf` + 50 `-pf`) για `6h`, `24h` & συνολικό υετό / χιονόπτωση SWE.

---

## 2. Τρεις Περιφερειακές Προβολές + Αποκλειστικός Αρκτικός Δίσκος (`arctic_polar`)

Από **μία μόνο λήψη δεδομένων** ανά χρονικό βήμα (κοινή cache Βορείου Ημισφαιρίου `+5°N..+90°N` σε `nh_*.npz`, με `--clean-cache` απομονωμένο ανά μοντέλο `nh_<model>_*.npz`), παράγονται:

| Έκδοση (Slug CLI) | Τίτλος UI (`Meteokav.gr`) | Ανάλυση | Προβολή, Γεωγραφία & Τοπωνύμια | Ισοβαρείς & Ρόλος |
| :--- | :--- | :---: | :--- | :--- |
| **`europe_zoom`** | **Ευρώπη (Zoom)**<br>*`EUROPE ZOOM`* | `1600 × 1450 px` | **Lambert Conformal Conic (LCC)** (`15°E, 48°N`, `960 × 720` grid)<br>`1:50m` ακτές/σύνορα/λίμνες (`ne_50m_lakes.geojson`) · **29 πόλεις & 11 οροσειρές** (Αγγλικά) | Ανά **2 hPa** *(4 hPa κύριες + 2 hPa λεπτές + H/L)* |
| **`euro_atlantic`** | **Ευρώπη & Β. Ατλαντικός**<br>*`EURO-ATLANTIC`* | `1600 × 1210 px` | **North Polar Stereographic** (`6°E`, Καρτεσιανή παρεμβολή ανέμου)<br>`1:50m` ακτές/σύνορα/λίμνες · **29 πόλεις & 10 οροσειρές** (Αγγλικά) | Ανά **5 hPa** *(ισοβαρείς 5 hPa + H/L)* |
| **`greece_zoom`** | **Ελλάδα**<br>*`GREECE`* | `1600 × 1450 px` | **Lambert Conformal Conic (LCC)** (`23.7°E, 38.4°N`, `1360 × 1050 km`)<br>**`1:10m`** ακτές/νησιά/λίμνες/ποτάμια + όρια νομών + **16 πόλεις & 10 βουνά στα Ελληνικά** · *Τιμές Max από πλέγμα ~0.25° (~25 km), όχι τοπικό σταθμό* | Ανά **1 hPa** *(2 hPa κύριες + 1 hPa λεπτές + H/L + σύνοψη κάτω δεξιά)* |
| **`arctic_polar`** | **Αρκτικός Στρόβιλος (10 hPa)**<br>*`ARCTIC POLAR`* | `1600 × 1820 px` | **Κυκλικός North Polar Disc (`20°N–90°N`)** (`6°E` κάτω, Καρτεσιανοί άνεμοι πόλου)<br>Αποκλειστικά για `aifs-single/polar_vortex_10hpa` · **12 πόλεις & 4 οροσειρές** + δακτύλιος WMO `60°N` (`ū60°N`, `T̄cap`) & κέντρα `L`/`H` | Ισοϋψείς `Z10` ανά **32 dam** + 3 κλίμακες ανέμου (`≥30/90/160 km/h`) |

### Κλιματολογία Ανωμαλιών ERA5 (`1990–2019` — ΟΧΙ `1991–2020`) & Παλέτες Πιθανοτήτων
* Οι χάρτες ανωμαλιών (`z500_anom`, `t850_anom`, `t2m_anom` στο `aifs-single` & `*_mean` στο `aifs-ens`) υπολογίζονται **αποκλειστικά για τα μοντέλα ECMWF AIFS** έναντι της επίσημης 6ωρης κλιματολογίας **ERA5 `1990–2019`** (WeatherBench2 `1990-2019_6h_1440x721.zarr`, ταιριάζοντας ακριβώς με το ERA5 training reference του AIFS και την 6ωρη ημερήσια κύμανση `00/06/12/18Z`).
* Το στατικό offline αρχείο `assets/era5_clim_1990_2019_nh.npz` παράγεται από το [`build_era5_1990_2019_clim.py`](build_era5_1990_2019_clim.py) πάνω σε **όλες τις 366 ημέρες** με `T850` & `T2m` σε πλήρη ανάλυση **`0.25°`** (`Z500` σε `0.5°` centered filter), `float32` μέσους όρους, 5 ετήσιες αρμονικές και **ευθυγράμμιση φάσης δίσεκτων/μη-δίσεκτων ετών (`effective_doy_366`)**.
* Οι χάρτες πιθανοτήτων & χιονόπτωσης χρησιμοποιούν ξεχωριστές **πολυ-αποχρωματικές μονοτονικές διαβαθμίσεις (strictly decreasing luminance)**: `YlGnBu → Indigo` (υετός), `YlOrRd → Maroon` (άνεμος), `BuPu → Aubergine` (παγετός), `Ice Cyan → Violet → Wine` (χιονόπτωση `mm SWE`).

---

## 3. Αναλυτικός Πίνακας των 19 Χαρτών NOAA (NOMADS `.idx`)

### Α. NOAA AIGFS (Main Run — 9 Χάρτες, `f000`–`f384`)
* **Πηγή:** `https://nomads.ncep.noaa.gov/pub/data/nccf/com/aigfs/prod/aigfs.YYYYMMDD/CC/model/atmos/grib2/`

| # | Slug Χάρτη | Πεδία GRIB2 (`.idx`) | Μετατροπή & Οπτικοποίηση | Βήματα |
| :-: | :--- | :--- | :--- | :---: |
| **1** | `aigfs/z500_mslp` | `pres`: `HGT:500 mb` · `sfc`: `PRMSL` | `HGT / 10` → dam · `PRMSL / 100` → hPa (ισοβαρείς `2/5/1 hPa` + `H`/`L`) | `f000`–`f384` |
| **2** | `aigfs/t500` | `pres`: `TMP:500 mb`, `HGT:500 mb` | `TMP - 273.15` → °C · ισοϋψείς `Z500` (`4/2 dam`) + διακεκομμένη `-30 °C` | `f000`–`f384` |
| **3** | `aigfs/t850` | `pres`: `TMP:850 mb` | `TMP - 273.15` → °C · εξομαλυμένες ισόθερμες `2/4 °C` & έντονη `0 °C` | `f000`–`f384` |
| **4** | `aigfs/t2m` | `sfc`: `TMP:2 m above ground` | `TMP - 273.15` → °C · εξομαλυμένες ισόθερμες `2/4 °C` & έντονη `0 °C` | `f000`–`f384` |
| **5** | `aigfs/precip6h_mslp` | `sfc`: `APCP` (`{h-6}-{h} hour acc`), `PRMSL` | **mm/6h** (μάσκα `< 0.2`) + ισοβαρείς `MSLP` | `f006`–`f384` |
| **6** | `aigfs/precip24h` | `sfc`: 2η εγγραφή `APCP` (`0-fhr`) | **mm/24h** (`cum(t) − cum(t−24h)`, μάσκα `< 0.5`, **ΧΩΡΙΣ MSLP**) | `f024`–`f384` |
| **7** | `aigfs/accum_precip` | `sfc`: 2η εγγραφή `APCP` (`0-fhr`) | Συνολικός υετός `0→fhr` (**mm**, μάσκα `< 0.5`, **ΧΩΡΙΣ MSLP**) | `f006`–`f384` |
| **8** | `aigfs/wind10m` | `sfc`: `UGRD`, `VGRD` (10 m) | $\sqrt{u^2+v^2} \times 3.6$ → **km/h** + βέλη `≥ 1 km/h` + κλίμακα Beaufort | `f000`–`f384` |
| **9** | `aigfs/jet300` | `pres`: `UGRD`, `VGRD` (300 mb) + `HGT:500 mb` | $\sqrt{u^2+v^2} \times 3.6$ → **km/h** (`≥90`) + ισοϋψείς `Z500` + βέλη (`≥90`) | `f000`–`f384` |

### Β. NOAA HGEFS (62 Μέλη — 10 Χάρτες, `f000`–`f240`)
* **Πηγή:** `https://nomads.ncep.noaa.gov/pub/data/nccf/com/hgefs/prod/hgefs.YYYYMMDD/CC/ensstat/products/atmos/grib2/`

| # | Slug Χάρτη | Πεδία GRIB2 (`.idx`) | Μετατροπή & Οπτικοποίηση | Βήματα |
| :-: | :--- | :--- | :--- | :---: |
| **1** | `hgefs/z500_mslp_mean` | `pres.avg`: `HGT` 500 · `sfc.avg`: `PRMSL` | Ίδια παλέτα (`dam`) & ισοβαρείς με `AIGFS #1` | `f000`–`f240` |
| **2** | `hgefs/t500_mean` | `pres.avg`: `TMP` 500, `HGT` 500 | `TMP - 273.15` → °C · ισοϋψείς `Z500` & διακεκομμένη `-30 °C` | `f000`–`f240` |
| **3** | `hgefs/t850_mean` | `pres.avg`: `TMP` 850 | `TMP - 273.15` → °C · ίδια παλέτα με `AIGFS #3` | `f000`–`f240` |
| **4** | `hgefs/t2m_mean` | `sfc.avg`: `TMP` 2 m | `TMP - 273.15` → °C · ίδια παλέτα με `AIGFS #4` | `f000`–`f240` |
| **5** | `hgefs/precip6h_mean` | `sfc.avg`: `APCP`, `PRMSL` | Ευαίσθητη παλέτα ensemble (`0.2..65 mm/6h`) + `MSLP Mean` | `f006`–`f240` |
| **6** | `hgefs/precip24h_mean` | Άθροισμα 4 × 6h `APCP` (`sfc.avg`) | Κυλιόμενος 24ωρος μέσος υετός (`0.5..130 mm/24h`, **ΧΩΡΙΣ MSLP**) | `f024`–`f240` |
| **7** | `hgefs/accum_precip_mean` | Άθροισμα `6..fhr` `APCP` (`sfc.avg`) | Συνολικός μέσος υετός `0→fhr` (`0.5..300 mm`, **ΧΩΡΙΣ MSLP**) | `f006`–`f240` |
| **8** | `hgefs/z500_spread` | `pres.spr`: `HGT` 500 (+ `pres.avg` `HGT`) | `HGT_spr / 10` → dam + εξομαλυμένες ισοϋψείς `Z500 Mean` | `f000`–`f240` |
| **9** | `hgefs/t850_spread` | `pres.spr`: `TMP` 850 (+ `pres.avg` `TMP`) | **ΧΩΡΙΣ `-273.15`** (ήδη **Δ°C**) + εξομαλυμένες ισόθερμες `T850 Mean` | `f000`–`f240` |
| **10** | `hgefs/mslp_spread` | `sfc.spr`: `PRMSL` (+ `sfc.avg` `PRMSL`) | `PRMSL_spr / 100` → hPa + εξομαλυμένες ισοβαρείς `MSLP Mean` | `f000`–`f240` |

---

## 4. Αναλυτικός Πίνακας των 35 Χαρτών ECMWF (Open Data Byte-Range `.index`)

### Γ. ECMWF AIFS Single v2 (Main Run — 16 Χάρτες, `0h`–`360h`)

| # | Slug Χάρτη | Πεδία (`aifs-single`) | Μετατροπή & Σημείωση | Βήματα / Προβολές |
| :-: | :--- | :--- | :--- | :---: |
| **1** | `aifs-single/z500_mslp` | `z` (500, `pl`) · `msl` (`sfc`) | **`z / 98.0665`** → dam · `msl / 100` → hPa | `0h`–`360h` · 3 views |
| **2** | `aifs-single/t500` | `t` (500, `pl`) + `z` (500) | `t - 273.15` → °C + ισοϋψείς `Z500` & `-30 °C` | `0h`–`360h` · 3 views |
| **3** | `aifs-single/t850` | `t` (850, `pl`) | `t - 273.15` → °C · εξομαλυμένες ισόθερμες & `0 °C` | `0h`–`360h` · 3 views |
| **4** | `aifs-single/t2m` | `2t` (`sfc`) | `2t - 273.15` → °C | `0h`–`360h` · 3 views |
| **5** | `aifs-single/precip6h_mslp` | `tp`, `msl` (`sfc`) | **`tp(t) - tp(t-6h)`** (`mm/6h`) + `MSLP` | `6h`–`360h` · 3 views |
| **6** | `aifs-single/precip24h` | `tp` (`sfc`) | **`tp(t) - tp(t-24h)`** (`mm/24h`, **ΧΩΡΙΣ MSLP**) | `24h`–`360h` · 3 views |
| **7** | `aifs-single/accum_precip` | `tp` (`sfc`) | Συνολικό `tp(t)` (`mm`, **ΧΩΡΙΣ MSLP**) | `6h`–`360h` · 3 views |
| **8** | `aifs-single/snow6h` | `sf` (`sfc`) | **`sf(t) - sf(t-6h)`** (`mm SWE/6h`, **ΧΩΡΙΣ MSLP**) | `6h`–`360h` · 3 views |
| **9** | `aifs-single/snow24h` | `sf` (`sfc`) | **`sf(t) - sf(t-24h)`** (`mm SWE/24h`, **ΧΩΡΙΣ MSLP**) | `24h`–`360h` · 3 views |
| **10** | `aifs-single/accum_snow` | `sf` (`sfc`) | Συνολικό `sf(t)` (`mm SWE`, **ΧΩΡΙΣ MSLP**) | `6h`–`360h` · 3 views |
| **11** | `aifs-single/wind10m` | `10u`, `10v` (`sfc`) | **km/h** + βέλη `≥ 1 km/h` + Beaufort | `0h`–`360h` · 3 views |
| **12** | `aifs-single/jet300` | `u`, `v` (300, `pl`) + `z` (500) | **km/h** (`≥90`) + ισοϋψείς `Z500` + βέλη | `0h`–`360h` · 3 views |
| **13** | `aifs-single/polar_vortex_10hpa` | `t`, `z`, `u`, `v` (`10 hPa`, `pl`) | Δίσκος **`arctic_polar`** + `ū60°N` / `T̄cap` SSW & 3 κλίμακες ανέμου | `0h`–`360h` · `arctic_polar` |
| **14** | `aifs-single/z500_anom` | `z500 − ERA5(1990–2019)` | Ανωμαλία `Δdam` ±36 + ισοϋψείς `Z500` | `0h`–`360h` · 3 views |
| **15** | `aifs-single/t850_anom` | `t850 − ERA5(1990–2019)` | Ανωμαλία `Δ°C` ±16 (`0.25°` ERA5) + `0 °C` | `0h`–`360h` · 3 views |
| **16** | `aifs-single/t2m_anom` | `t2m − ERA5(1990–2019)` | Ανωμαλία `Δ°C` ±16 + διακεκομμένη `0 °C` | `0h`–`360h` · 3 views |

### Δ. ECMWF AIFS-ENS v2 (51 Μέλη: `1 cf + 50 pf` — 19 Χάρτες, `0h`–`360h`)

| # | Slug Χάρτη | Πηγή & Πεδία (`aifs-ens`) | Μετατροπή & Σημείωση | Βήματα |
| :-: | :--- | :--- | :--- | :---: |
| **1** | `aifs-ens/z500_mslp_mean` | `-ep` (`em`: `z` 500, `msl`) | `z / 98.0665` → dam · `msl / 100` → hPa | `0h`–`360h` |
| **2** | `aifs-ens/t500_mean` | `-ep` (`em`: `t` 500, `z` 500) | `t - 273.15` → °C + ισοϋψείς `Z500` & `-30 °C` | `0h`–`360h` |
| **3** | `aifs-ens/t850_mean` | `-ep` (`em`: `t` 850) | `t - 273.15` → °C | `0h`–`360h` |
| **4** | `aifs-ens/t2m_mean` | `-ep` (`em`: `2t`) | `2t - 273.15` → °C | `0h`–`360h` |
| **5** | `aifs-ens/precip6h_mean` | `-cf` + 50 `-pf` (`tp`) | $\overline{TP}(t) - \overline{TP}(t-6h)$ (`mm/6h`) + `MSLP Mean` | `6h`–`360h` |
| **6** | `aifs-ens/precip24h_mean` | `-cf` + 50 `-pf` (`tp`) | $\overline{TP}(t) - \overline{TP}(t-24h)$ (`mm/24h`, **ΧΩΡΙΣ MSLP**) | `24h`–`360h` |
| **7** | `aifs-ens/accum_precip_mean` | `-cf` + 50 `-pf` (`tp`) | Συνολικό $\overline{TP}(t)$ (`mm`, **ΧΩΡΙΣ MSLP**) | `6h`–`360h` |
| **8** | `aifs-ens/snow6h_mean` | `-cf` + 50 `-pf` (`sf`) | $\overline{SF}(t) - \overline{SF}(t-6h)$ (`mm SWE/6h`, **ΧΩΡΙΣ MSLP**) | `6h`–`360h` |
| **9** | `aifs-ens/snow24h_mean` | `-cf` + 50 `-pf` (`sf`) | $\overline{SF}(t) - \overline{SF}(t-24h)$ (`mm SWE/24h`, **ΧΩΡΙΣ MSLP**) | `24h`–`360h` |
| **10** | `aifs-ens/accum_snow_mean` | `-cf` + 50 `-pf` (`sf`) | Συνολικό $\overline{SF}(t)$ (`mm SWE`, **ΧΩΡΙΣ MSLP**) | `6h`–`360h` |
| **11** | `aifs-ens/precip24h_prob` | `-ep` (`ep`: `tpg1/10/25/50`) | Υποφάκελοι `ge1mm`, `ge10mm`, `ge25mm`, **`ge50mm`** | `24h`–`360h` / 12h |
| **12** | `aifs-ens/frost_prob` | `-ep` (`ep`: `2tl273`) | 51-member πιθανότητα `T2m < 0 °C` (`%`, μάσκα `< 5%`) | `12h`–`360h` / 12h |
| **13** | `aifs-ens/wind10m_prob` | `-ep` (`ep`: `10spg10`, `10spg15`) | Υποφάκελοι **`ge10ms`** (`>36 km/h`), **`ge15ms`** (`>54 km/h`) | `12h`–`360h` / 12h |
| **14** | `aifs-ens/z500_spread` | `-ep` (`es`: `z` 500) + `em` `z` 500 | `z_spr / 98.0665` → dam + ισοϋψείς `Z500 Mean` | `0h`–`360h` |
| **15** | `aifs-ens/t850_spread` | `-ep` (`es`: `t` 850) + `em` `t` 850 | **ΧΩΡΙΣ `-273.15`** (`Δ°C`) + ισόθερμες `T850 Mean` | `0h`–`360h` |
| **16** | `aifs-ens/mslp_spread` | `-ep` (`es`: `msl`) + `em` `msl` | `msl_spr / 100` → hPa + ισοβαρείς `MSLP Mean` | `0h`–`360h` |
| **17** | `aifs-ens/z500_anom_mean` | `z500_em − ERA5(1990–2019)` | Ανωμαλία `Δdam` ±36 + ισοϋψείς `Z500 Mean` | `0h`–`360h` |
| **18** | `aifs-ens/t850_anom_mean` | `t850_em − ERA5(1990–2019)` | Ανωμαλία `Δ°C` ±16 (`0.25°` ERA5) + `0 °C` | `0h`–`360h` |
| **19** | `aifs-ens/t2m_anom_mean` | `t2m_em − ERA5(1990–2019)` | Ανωμαλία `Δ°C` ±16 + διακεκομμένη `0 °C` | `0h`–`360h` |

---

## 5. Δομή Φακέλων Εξόδου & `manifest.json`

```text
europe_gallery/
  latest_aigfs.json
  latest_hgefs.json
  latest_aifs-single.json
  latest_aifs-ens.json
  20261206_12z/
    manifest.json
    europe_zoom/    (aigfs, hgefs, aifs-single, aifs-ens)
    euro_atlantic/  (aigfs, hgefs, aifs-single, aifs-ens)
    greece_zoom/    (aigfs, hgefs, aifs-single, aifs-ens)
    arctic_polar/   (aifs-single/polar_vortex_10hpa)
```

---

## 6. Εγκατάσταση & Αυτοματοποίηση (`cron` UTC — Όλοι οι 4 Κύκλοι)

```bash
./setup_venv.sh
.venv/bin/python3 generate_noaa_europe_gallery.py --auto-latest --model both --view all --format png8
.venv/bin/python3 generate_ecmwf_europe_gallery.py --auto-latest --model both --view all --format png8
# Προαιρετικά WebP για ~30-45% μικρότερο CDN bandwidth (36.9k χάρτες/ημέρα) & --clean-cache ασφαλές ανά μοντέλο:
# .venv/bin/python3 generate_ecmwf_europe_gallery.py --auto-latest --model both --view all --format webp --clean-cache
```

```cron
CRON_TZ=UTC

# 1. NOAA AIGFS 0..384h (T+4h20m μετά το 00/06/12/18 UTC — περιθώριο 5' από offset_h=4.25)
20 4,10,16,22 * * * /path/to/.venv/bin/python3 /path/to/generate_noaa_europe_gallery.py --model aigfs --auto-target-cycle --view all --format png8 --clean-cache --keep-runs 8 --wait --poll-seconds 180 --wait-timeout-minutes 90 >> /path/to/europe_gallery/cron_aigfs.log 2>&1

# 2. ECMWF AIFS Single v2 0..360h (T+5h40m μετά το cycle — περιλαμβάνει & arctic_polar)
40 5,11,17,23 * * * /path/to/.venv/bin/python3 /path/to/generate_ecmwf_europe_gallery.py --model aifs-single --auto-target-cycle --view all --format png8 --clean-cache --keep-runs 8 --wait --poll-seconds 180 --wait-timeout-minutes 90 >> /path/to/europe_gallery/cron_aifs_single.log 2>&1

# 3. NOAA HGEFS 62-member Ensembles 0..240h (T+6h40m μετά το cycle)
40 6,12,18,0 * * * /path/to/.venv/bin/python3 /path/to/generate_noaa_europe_gallery.py --model hgefs --auto-target-cycle --view all --format png8 --clean-cache --keep-runs 8 --wait --poll-seconds 180 --wait-timeout-minutes 90 >> /path/to/europe_gallery/cron_hgefs.log 2>&1

# 4. ECMWF AIFS-ENS 51-member tp/sf stream 6..360h (T+7h50m)
50 7,13,19,1 * * * /path/to/.venv/bin/python3 /path/to/generate_ecmwf_europe_gallery.py --model aifs-ens --ens-part tp --auto-target-cycle --view all --format png8 --wait --poll-seconds 180 --wait-timeout-minutes 90 >> /path/to/europe_gallery/cron_aifs_ens_tp.log 2>&1

# 5. ECMWF AIFS-ENS -ep.grib2 (0..360h & ανανέωση MSLP στο precip6h_mean, T+8h20m· καθαρίζει μόνο ep cache)
20 8,14,20,2 * * * /path/to/.venv/bin/python3 /path/to/generate_ecmwf_europe_gallery.py --model aifs-ens --ens-part ep --auto-target-cycle --view all --format png8 --clean-cache --keep-runs 8 --wait --poll-seconds 180 --wait-timeout-minutes 90 >> /path/to/europe_gallery/cron_aifs_ens_ep.log 2>&1
```

---

## 7. Νομική Συμμόρφωση: Τι Μπαίνει στον Χάρτη vs στην Ιστοσελίδα

Όλα τα δεδομένα είναι **100% νόμιμα για εμπορική χρήση (Google Ads)** με **\$0.00 κόστος**:
* **NOAA (`AIGFS` / `HGEFS`):** U.S. Government Public Domain (`17 U.S.C. § 105`).
* **ECMWF (`AIFS Single v2` / `AIFS-ENS v2`):** **[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)** (`© ECMWF`).
* **Κλιματολογία Ανωμαλιών (`ERA5 1990–2019`):** Copernicus Climate Change Service (C3S) Licence via WeatherBench2 (χωρίς εμπορικό περιορισμό, με αναφορά `Clim: ERA5 1990–2019 (Copernicus C3S)` στους χάρτες ανωμαλιών).
* **Natural Earth (`50m` & `10m`):** `CC0 Public Domain`.

### Α. Εντός κάθε Χάρτη (Υποσέλιδο 1 Γραμμής — Χωρίς Λογότυπα NOAA/ECMWF)
* **AIGFS:** `METEOKAV.GR  ·  Data: NOAA/NCEP AIGFS (0.25°, Public Domain) · Run: DD/MM/YYYY HH UTC · Unofficial visualization`
* **HGEFS:** `METEOKAV.GR  ·  Data: NOAA/NCEP HGEFS (62 members, 0.25°, Public Domain) · Run: DD/MM/YYYY HH UTC · Unofficial visualization`
* **AIFS Single:** `METEOKAV.GR  ·  Based on ECMWF open data: AIFS Single v2 (0.25°, © ECMWF, CC BY 4.0) · Run: DD/MM/YYYY HH UTC · Modified by Meteokav.gr` *(+ ` · Clim: ERA5 1990–2019 (Copernicus C3S)` στις ανωμαλίες)*
* **AIFS-ENS:** `METEOKAV.GR  ·  Based on ECMWF open data: AIFS-ENS v2 (51 members, 0.25°, © ECMWF, CC BY 4.0) · Run: DD/MM/YYYY HH UTC · Modified by Meteokav.gr` *(+ ` · Clim: ERA5 1990–2019 (Copernicus C3S)` στις ανωμαλίες)*

### Β. Στην Ιστοσελίδα (`Meteokav.gr` HTML Footer κάτω από τον Viewer)
> **Πηγές Δεδομένων, Άδειες & Αποποίηση Ευθύνης:** Οι μετεωρολογικοί χάρτες Ευρώπης, Β. Ατλαντικού, Ελλάδας & Αρκτικού Στροβίλου παράγονται αυτοματοποιημένα από το **Meteokav.gr** με βάση: (1) δημόσια δεδομένα της NOAA/NCEP (*AIGFS 0.25°* & *HGEFS Ensemble 62 μελών 0.25°*, U.S. Public Domain), (2) ανοιχτά δεδομένα του **ECMWF** (*AIFS Single v2 0.25°* & *AIFS-ENS v2 Ensemble 51 μελών 0.25°*, Copyright © ECMWF, άδεια [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), και (3) για τους χάρτες ανωμαλιών AIFS, την κλιματολογία αναφοράς **ERA5 1990–2019** (Copernicus Climate Change Service / C3S via WeatherBench2). Τα διανυσματικά σύνορα προέρχονται από το Natural Earth (CC0). Η παρούσα απεικόνιση δεν αποτελεί επίσημο προϊόν ούτε συνεπάγεται έγκριση ή χορηγία από NOAA, NWS, ECMWF ή Copernicus. Για επίσημες προειδοποιήσεις και προστασία ζωής/περιουσίας απευθυνθείτε αποκλειστικά στην **ΕΜΥ** και την **Πολιτική Προστασία (112)**.
