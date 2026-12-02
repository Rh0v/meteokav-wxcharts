# meteokav-wxcharts

Static weather-model charts (PNG) for the charts page of [meteokav.gr](https://www.meteokav.gr), built by GitHub
Actions from open model data:

| Model | Source | Charts |
| --- | --- | --- |
| NOAA AIGFS (main run) | NOMADS, U.S. public domain | 500 hPa + MSLP, 850 hPa temperature, 6 h rain + MSLP, 2 m temperature, 10 m wind, 300 hPa jet |
| NOAA HGEFS (62-member ensemble) | NOMADS, U.S. public domain | mean 500 hPa + MSLP, mean 850 hPa temperature, mean 6 h rain, 500 hPa / 850 hPa spread |
| ECMWF AIFS Single (main run) | ECMWF open data, CC BY 4.0 | as AIGFS |
| ECMWF AIFS-ENS (51 members) | ECMWF open data, CC BY 4.0 | as HGEFS + 24 h rain probability (≥ 1 / 10 / 25 mm) |

Every chart comes in two views (Europe close-up, Euro-Atlantic), every 6 hours from +0 to +240 h, as a 256-colour PNG.

- `charts/check.py` (standard library only): which models have a complete run newer than the one published.
- `charts/build.py`: downloads only the needed GRIB2 messages (index byte ranges), draws every chart (`charts/core.py`)
  and packs them into one tar per view × chart plus `latest.json` (format described at the top of the file).
- `.github/workflows/wxcharts.yml`: the check job, then one build job per model; the result is attached to the
  model's release (tag = the model name). The website downloads it from there.

Local run: `python -m charts build --model aigfs --steps 0,24` (Python 3.12+, `pip install -r requirements.txt`).

Data credits: NOAA/NCEP (public domain); © ECMWF, open data under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), modified (visualised) by meteokav.gr; borders and coasts
from Natural Earth (public domain). These charts are not official products of, or endorsed by, NOAA, NWS or ECMWF.
