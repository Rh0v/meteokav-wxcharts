# meteokav-wxcharts

Static weather-model charts (PNG) for the charts page of [meteokav.gr](https://www.meteokav.gr), built by GitHub
Actions from open model data:

| Model | Source | Charts | Hours |
| --- | --- | --- | --- |
| NOAA AIGFS (main run) | NOMADS, U.S. public domain | 9 (500 hPa, temperatures, rain, wind, jet) | 0-384 h, every 6 h |
| NOAA HGEFS (62-member ensemble) | NOMADS, U.S. public domain | 10 (means + spreads) | 0-240 h, every 6 h |
| ECMWF AIFS Single v2 (main run) | ECMWF open data, CC BY 4.0 | 16 (+ snow, ERA5 anomalies, 10 hPa polar vortex) | 0-360 h, every 6 h |
| ECMWF AIFS-ENS v2 (51 members) | ECMWF open data, CC BY 4.0 | 19 (means, spreads, anomalies, rain / frost / wind probabilities) | 0-360 h, every 6 h |
| Met Office global 10 km | Met Office on AWS, CC BY-SA 4.0 | 56 (synoptic, convective, clouds, fog, snow ...) | Greece 0-48 h hourly ... 120 h; Europe 0-144 h |

Views: Europe close-up, Euro-Atlantic, Greece (+ Northern Greece for the Met Office, the Arctic disc for the polar
vortex). 256-colour PNGs with a WebP thumbnail each.

- `gen/` - the chart generators, kept verbatim: `gen/europe` (NOAA + ECMWF, package `europe_maps`) and `gen/ukmo`
  (Met Office, package `ukmo_hd`); each folder has its own guide (`*_PIPELINE.md`). To update one, replace its folder.
- `charts/check.py` (standard library only): which models have a complete run newer than the one published.
- `charts/build.py`: runs a generator for one part of a run, moves the charts into the site's layout, adds the
  thumbnails and packs one tar per view × chart; `publish` merges the parts into `latest.json` (format at the top of
  the file) after checking the run has no missing hour.
- `.github/workflows/wxcharts.yml` (the check, then one `model.yml` per model: its parts on separate runners, then the
  publish). Each model's result is attached to its release (tag = the model name); the website downloads it from there.
  Each model builds in a queue of its own (the Met Office takes about an hour a run and never holds the others back).
  The Met Office run is split into six hour ranges of every view (its generator is bound by the download round trips,
  so one runner per view was too slow); `publish` packs their tars into one per view × chart (`"merge"` in
  `charts/sources.py`).
- `charts/pace/sitecustomize.py`: keeps the generators under NOMADS' request limit (100 a minute) without touching
  `gen/` (build.py puts it on the generator's PYTHONPATH); since 2026-12-15 it also lets the NOAA and IFS-ENS
  generators wait (up to 20 min) for a data file of the run that the provider is still writing, instead of failing
  the run on its 404 (build.py `LATE`).
- The ERA5 1990-2019 climatology of the ECMWF anomaly charts (84 MB, built with
  `gen/europe/build_era5_1990_2019_clim.py`) lives on the `assets` release; its checksum is in `assets/`.

Local run (Linux, Python 3.12+, `pip install -r requirements.txt`):
`python -m charts build --model aigfs --run 2026120700 --steps 0,24` then
`python -m charts publish --model aigfs --run 2026120700 --parts-dir out/aigfs/release`.

Data credits: NOAA/NCEP (public domain); © ECMWF, open data under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), modified (visualised) by meteokav.gr; ERA5 climatology:
Copernicus Climate Change Service (C3S); contains British Crown copyright © Met Office data, licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) - the Met Office charts are released under CC BY-SA 4.0
too; borders and coasts from Natural Earth (public domain). These charts are not official products of, or endorsed by,
NOAA, NWS, ECMWF or the Met Office.
