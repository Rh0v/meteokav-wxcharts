"""
charts/sources.py - WHICH models we build, from WHICH generator, and WHEN a run counts as complete. Standard library
only: the workflow's cheap check (check.py) imports this before anything is installed.

The charts themselves are drawn by the owner's generators, kept verbatim in gen/ (2026-12-07: "meteokav_europe_maps_v2"
for NOAA AIGFS / HGEFS + ECMWF AIFS Single / AIFS-ENS, "meteokav_ukmo_hd_maps" for the Met Office 10 km model). This
file only knows what the pipeline around them needs: the cycles we build, the last forecast hour of each model (the
generators' own: europe_maps MODEL_MAX_FHR, ukmo_hd default_europe_fhrs), the PARTS a run is split into (one runner
each, see build.py) and the files whose presence means a run is complete (the providers write a run in step order, so
"the index of the LAST step is out" = the run is out; the same probes as the generators' is_*_ready()).

  aigfs        NOAA AIGFS main run              NOMADS aigfs/prod, f000-f384 every 6 h, T+4h11..4h25
  hgefs        NOAA HGEFS (62 members)          NOMADS hgefs/prod ensstat (.avg mean / .spr spread), f000-f240, T+6h40..6h47
  aifs-single  ECMWF AIFS Single v2             ECMWF open data aifs-single/0p25/oper, 0-360 h, T+5h22..5h35
  aifs-ens     ECMWF AIFS-ENS v2 (51 members)   aifs-ens/0p25/enfo: -ep (240h + 360h files) + cf/pf members, T+6h00..6h15
  ukmo_hd      Met Office global 10 km          AWS S3 (open data, CC BY-SA 4.0), 00Z + 12Z only, 0-144 h, T+6h30
(times = when the run is complete at the provider, measured 2026-12-06..08 on every cycle from the files' Last-Modified)
CYCLES: every AI model at 00/06/12/18Z, like the owner's v2 guide (its cron runs all four cycles; NOMADS and ECMWF
publish the ensembles' 06Z / 18Z to the full horizon - until 2026-12-08 the ensembles were 00Z + 12Z only, the
2026-12-02 default); the Met Office publishes its long global runs at 00Z + 12Z only (06Z / 18Z stop at 69 h).
"""

UA = "Mozilla/5.0 (compatible; MeteokavCharts/1.0; +https://www.meteokav.gr)"

NOMADS = "https://nomads.ncep.noaa.gov/pub/data/nccf/com"
UKMO_S3 = "https://met-office-atmospheric-model-data.s3.eu-west-2.amazonaws.com/global-deterministic-10km"

# ECMWF open data mirrors, tried in order (= the generator's ECMWF_MIRRORS): Google Cloud first (no connection limit
# seen), then ECMWF's own portal (limits simultaneous connections), then AWS ("503 Slow Down" under load in Oct 2026)
ECMWF_MIRRORS = [
    "https://storage.googleapis.com/ecmwf-open-data",
    "https://data.ecmwf.int/forecasts",
    "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com",
]

UKMO_VIEWS = ("europe_zoom", "euro_atlantic", "greece_zoom", "north_greece_zoom")
# the Met Office views' hours (= ukmo_hd default_europe_fhrs / default_greece_fhrs): 73 different hours in all
UKMO_EUROPE = list(range(0, 73, 3)) + list(range(78, 145, 6))
UKMO_GREECE = list(range(0, 49)) + list(range(51, 97, 3)) + list(range(102, 121, 6))
UKMO_STEPS = {"europe_zoom": UKMO_EUROPE, "euro_atlantic": UKMO_EUROPE,
              "greece_zoom": UKMO_GREECE, "north_greece_zoom": UKMO_GREECE}

# THE MET OFFICE RUN IS SPLIT BY HOURS, NOT BY VIEW (2026-12-07, measured on the first full GitHub build): the
# generator reads each step's ~45 NetCDF files from the Met Office bucket in London one step at a time, through many
# small byte-range requests, so a runner is bound by the round trips (~3 min a step whatever the area; its 4 drawing
# workers sat idle) - one runner per view took 116 / 125 min for the Europe views and over 3 h for each Greece view.
# "--view all" reads a step's files ONCE (the widest window, Europe and Greece cut from it in memory), so each runner
# draws every view for a range of hours and publish merges the ranges back into one tar per view x chart (MERGE).
# Measured on the first split build (2026-12-07 12Z, run 47930875363): ~140 s a step on every runner, a Europe hour
# (all four views) and a Greece-only hour alike (one runner 176 s: GitHub's runners vary by ~20 %), so the ranges hold
# an equal number of hours: six runners = 12-13 hours = ~30 min each, ~43 min from start to published.
UKMO_RUNNERS = 6


def _hour_parts(hours: list[int], n: int) -> dict[str, list[int]]:
    """n consecutive hour ranges of (nearly) equal length -> {"f000-012": [0, 1, ... 12], ...}"""
    size, extra = divmod(len(hours), n)
    parts, i = [], 0
    for k in range(n):
        j = i + size + (1 if k < extra else 0)
        parts.append(hours[i:j])
        i = j
    return {f"f{p[0]:03d}-{p[-1]:03d}": p for p in parts if p}


UKMO_HOURS = _hour_parts(sorted(set(UKMO_EUROPE) | set(UKMO_GREECE)), UKMO_RUNNERS)

# gen = which generator draws it (build.py GENERATORS); horizon = its last forecast hour (h).
# parts = how one run is split over runners: each part = extra arguments for the generator, drawn on its own runner
#   and published together (the workflow's model.yml). The AIFS-ENS run reads two separate data streams (the -ep
#   products file and the 51 members' rain / snow), one runner each. The Met Office run (~11,900 charts) = hour ranges
#   of every view: hours = each part's hours (build.py passes them as --only-fhrs), merge = several parts hold the same
#   view x chart, so their tars travel as workflow artifacts and publish packs one tar per view x chart (above).
MODELS = {
    "aigfs":       {"gen": "noaa",  "cycles": (0, 6, 12, 18), "horizon": 384, "parts": {"all": ["--view", "all"]}},
    "hgefs":       {"gen": "noaa",  "cycles": (0, 6, 12, 18), "horizon": 240, "parts": {"all": ["--view", "all"]}},
    "aifs-single": {"gen": "ecmwf", "cycles": (0, 6, 12, 18), "horizon": 360, "parts": {"all": ["--view", "all"]}},
    "aifs-ens":    {"gen": "ecmwf", "cycles": (0, 6, 12, 18), "horizon": 360,
                    "parts": {"ep": ["--view", "all", "--ens-part", "ep"], "tp": ["--view", "all", "--ens-part", "tp"]}},
    "ukmo_hd":     {"gen": "ukmo",  "cycles": (0, 12),        "horizon": 144, "merge": True,
                    "parts": {p: ["--view", "all"] for p in UKMO_HOURS}, "hours": UKMO_HOURS},
}


def noaa_url(model: str, ymd: str, cc: str, kind: str, fhr: int) -> str:
    """a NOMADS GRIB2 file; kind = sfc / pres (AIGFS), sfc.avg / sfc.spr / pres.avg / pres.spr (HGEFS)"""
    if model == "aigfs":
        return f"{NOMADS}/aigfs/prod/aigfs.{ymd}/{cc}/model/atmos/grib2/aigfs.t{cc}z.{kind}.f{fhr:03d}.grib2"
    if model == "hgefs":
        return f"{NOMADS}/hgefs/prod/hgefs.{ymd}/{cc}/ensstat/products/atmos/grib2/hgefs.t{cc}z.{kind}.f{fhr:03d}.grib2"
    raise ValueError(f"not a NOAA model: {model}")


def ecmwf_oper(ymd: str, cc: str, step: int, ext: str) -> str:
    """AIFS Single: one file per step (path relative to a mirror)"""
    return f"{ymd}/{cc}z/aifs-single/0p25/oper/{ymd}{cc}0000-{step}h-oper-fc.{ext}"


def ecmwf_ep(ymd: str, cc: str, tag: str, ext: str) -> str:
    """AIFS-ENS products file (mean / spread / probabilities of every step up to the tag: 240h, 360h)"""
    return f"{ymd}/{cc}z/aifs-ens/0p25/enfo/{ymd}{cc}0000-{tag}-enfo-ep.{ext}"


def ecmwf_member(ymd: str, cc: str, step: int, tag: str, ext: str) -> str:
    """AIFS-ENS members of one step: tag cf = control (1), pf = perturbed (50)"""
    return f"{ymd}/{cc}z/aifs-ens/0p25/enfo/{ymd}{cc}0000-{step}h-enfo-{tag}.{ext}"


def ukmo_url(ymd: str, cc: str, fhr: int, param: str) -> str:
    """a Met Office NetCDF file of one parameter at one step (the generator's build_ukmo_url)"""
    import calendar
    import time
    init = calendar.timegm(time.strptime(ymd + cc, "%Y%m%d%H"))
    valid = time.strftime("%Y%m%dT%H00Z", time.gmtime(init + fhr * 3600))
    return f"{UKMO_S3}/{ymd}T{cc}00Z/{valid}-PT{fhr:04d}H00M-{param}.nc"


# the generator's is_ukmo_ready() probes at the last step (144 h: > 54 h and a multiple of 6)
UKMO_PROBES = (
    "pressure_at_mean_sea_level",
    "geopotential_height_on_pressure_levels",
    "wind_vertical_velocity_on_pressure_levels",
    "CIN_mixed_layer_lowest_500m",
    "radiation_flux_in_shortwave_total_downward_at_surface",
    "precipitation_accumulation-PT03H",
    "wind_gust_at_10m_max-PT06H",
)


def ready_files(model: str, ymd: str, cc: str) -> list[str]:
    """the files whose presence means the run is complete: full URLs, except ECMWF = mirror-relative paths"""
    h = MODELS[model]["horizon"]
    if model == "aigfs":
        return [noaa_url(model, ymd, cc, k, h) + ".idx" for k in ("sfc", "pres")]
    if model == "hgefs":
        return [noaa_url(model, ymd, cc, k, h) + ".idx" for k in ("sfc.avg", "sfc.spr", "pres.avg", "pres.spr")]
    if model == "aifs-single":
        return [ecmwf_oper(ymd, cc, h, "index")]
    if model == "aifs-ens":
        return [ecmwf_ep(ymd, cc, "240h", "index"), ecmwf_ep(ymd, cc, f"{h}h", "index")] + [
            ecmwf_member(ymd, cc, h, t, "index") for t in ("cf", "pf")
        ]
    if model == "ukmo_hd":
        return [ukmo_url(ymd, cc, h, p) for p in UKMO_PROBES]
    raise ValueError(f"unknown model: {model}")


def is_ecmwf(model: str) -> bool:
    """ECMWF paths are relative to a mirror (check.py tries each)"""
    return MODELS[model]["gen"] == "ecmwf"
