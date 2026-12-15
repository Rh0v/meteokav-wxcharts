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
  ecmwf_hd     ECMWF IFS HRES 0.1 deg           ECMWF open data ifs/0p1/oper (-sfc + -pl), 00/12Z 0-360 h, 06/18Z 0-144 h,
                                                T+9h41 (00/12Z) / T+8h31 (06/18Z)
  ifs-ens      ECMWF IFS-ENS 0.25 deg (51)      ifs/0p25: oper-fc control + enfo-ef 50 members (+ enfo-ep 240h / 360h
                                                on 00/12Z), 00/12Z 0-360 h, 06/18Z 0-144 h, T+8h23 / T+8h14
  icon_eu      DWD ICON-EU (~6.5 km)            DWD open data v1/m/icon-eu/p (CC BY 4.0), 00/06/12/18Z 0-120 h, T+3h12
(times = when the run is complete at the provider, measured 2026-12-06..08 on every cycle from the files' Last-Modified;
the three models of 2026-12-15 on 2026-12-14's runs. The 2026-12-15 models are the owner's generators
meteokav_ecmwf_hd_maps, meteokav_ecmwf_ens_maps and icon-eu, verbatim in gen/ecmwf_hd, gen/ecmwf_ens, gen/icon_eu.)
CYCLE LENGTHS (2026-12-15): ECMWF publishes the 06Z / 18Z runs of IFS HRES and IFS-ENS to 144 h only, so a model's
horizon may differ per cycle (MODELS "horizon" = {cycle: hours}; horizon() below).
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

# THE 2026-12-15 MODELS' VIEWS + HOURS (= their generators: ecmwf_hd grid.default_ecmwf_fhrs, icon_eu
# grid.default_icon_eu_fhrs, ecmwf_ens palettes.default_fhrs_for_cycle) - every view of a run has the same hours:
#   IFS HRES  0-120 h every 3 h + 126 h to the cycle's end every 6 h (81 steps on 00/12Z, 45 on 06/18Z)
#   ICON-EU   0-48 h every hour + 51-120 h every 3 h (73 steps, every cycle)
#   IFS-ENS   every 6 h to the cycle's end (61 steps on 00/12Z, 25 on 06/18Z)
# ICON-EU has no euro_atlantic view (half of it lies outside the model's area), IFS-ENS no north_greece_zoom.
VIEWS = {
    "ukmo": UKMO_VIEWS,
    "ecmwf_hd": UKMO_VIEWS,
    "icon_eu": ("europe_zoom", "greece_zoom", "north_greece_zoom"),
    "ecmwf_ens": ("europe_zoom", "euro_atlantic", "greece_zoom"),
}
EUROPE_STEP = 6                     # h: the europe_maps generators' step (their --step-fhr default); IFS-ENS alike

# HOUR-RANGE RUNNERS of the big 2026-12-15 models (MERGE like the Met Office: each runner draws every view for a range of
# hours; per cycle, as the 06/18Z IFS HRES run is about half as long): about RANGE_STEPS steps a runner. The generators
# fetch what an hour needs from the hour before it themselves (accumulations, 3-hour tendencies), so a range may start
# anywhere.
RANGE_STEPS = {"ecmwf_hd": 12, "icon_eu": 13}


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

# gen = which generator draws it (build.py GENERATORS); horizon = its last forecast hour (h), or {cycle: hours} when the
#   cycles differ (IFS HRES / IFS-ENS: 360 h on 00/12Z, 144 h on 06/18Z).
# parts = how one run is split over runners: each part = extra arguments for the generator, drawn on its own runner
#   and published together (the workflow's model.yml). The AIFS-ENS run reads two separate data streams (the -ep
#   products file and the 51 members' rain / snow), one runner each. The Met Office run (~11,900 charts) = hour ranges
#   of every view: hours = each part's hours (build.py passes them as --only-fhrs), merge = several parts hold the same
#   view x chart (publish joins their hours). IFS HRES + ICON-EU: hour ranges too, cut per cycle (RANGE_STEPS; no
#   "parts" here = parts() below).
# ends = charts that stop before the run does: chart -> its last hour (IFS HRES mslp_tend3h: 3-144 h, its generator).
# workers = the generator's --workers (default: its own RAM-aware count; the IFS-ENS generator's own default is 1, its
#   guide: "--workers 2 on >=4 GiB RAM" - a runner has 16 GB).
MODELS = {
    "aigfs":       {"gen": "noaa",  "cycles": (0, 6, 12, 18), "horizon": 384, "parts": {"all": ["--view", "all"]}},
    "hgefs":       {"gen": "noaa",  "cycles": (0, 6, 12, 18), "horizon": 240, "parts": {"all": ["--view", "all"]}},
    "aifs-single": {"gen": "ecmwf", "cycles": (0, 6, 12, 18), "horizon": 360, "parts": {"all": ["--view", "all"]}},
    "aifs-ens":    {"gen": "ecmwf", "cycles": (0, 6, 12, 18), "horizon": 360,
                    "parts": {"ep": ["--view", "all", "--ens-part", "ep"], "tp": ["--view", "all", "--ens-part", "tp"]}},
    "ukmo_hd":     {"gen": "ukmo",  "cycles": (0, 12),        "horizon": 144, "merge": True,
                    "parts": {p: ["--view", "all"] for p in UKMO_HOURS}, "hours": UKMO_HOURS},
    "ecmwf_hd":    {"gen": "ecmwf_hd", "cycles": (0, 6, 12, 18), "horizon": {0: 360, 6: 144, 12: 360, 18: 144},
                    "merge": True, "ends": {"mslp_tend3h": 144}},
    "ifs-ens":     {"gen": "ecmwf_ens", "cycles": (0, 6, 12, 18), "horizon": {0: 360, 6: 144, 12: 360, 18: 144},
                    "parts": {"all": ["--view", "all"]}, "workers": 2},
    "icon_eu":     {"gen": "icon_eu", "cycles": (0, 6, 12, 18), "horizon": 120, "merge": True},
}


def horizon(model: str, cc: int | None = None) -> int:
    """the model's last forecast hour on cycle cc (UTC hour), or its longest over every cycle (cc None)"""
    h = MODELS[model]["horizon"]
    if isinstance(h, dict):
        return max(h.values()) if cc is None else h[int(cc)]
    return h


def model_views(model: str) -> tuple[str, ...] | None:
    """the views a full run draws, in their usual order; None = the europe_maps models (each its own set of views)"""
    return VIEWS.get(MODELS[model]["gen"])


def steps(model: str, view: str, cc: int) -> list[int]:
    """every hour a full run of cycle cc draws in the view"""
    gen, h = MODELS[model]["gen"], horizon(model, cc)
    if gen == "ukmo":
        return UKMO_STEPS[view]
    if gen == "ecmwf_hd":
        return list(range(0, 121, 3)) + list(range(126, h + 1, 6))
    if gen == "icon_eu":
        return list(range(0, 49)) + list(range(51, h + 1, 3))
    return list(range(0, h + 1, EUROPE_STEP))             # europe_maps (NOAA, AIFS) + IFS-ENS


def run_hours(model: str, cc: int) -> list[int]:
    """every hour a full run of cycle cc draws in any view"""
    return sorted({h for v in (model_views(model) or ("europe_zoom",)) for h in steps(model, v, cc)})


def parts(model: str, cc: int) -> dict[str, list[str]]:
    """the parts a run of cycle cc is split into: part -> the generator's extra arguments (one runner each)"""
    m = MODELS[model]
    if "parts" in m:
        return m["parts"]
    return {p: ["--view", "all"] for p in hour_parts(model, cc)}


def hour_parts(model: str, cc: int) -> dict[str, list[int]]:
    """a MERGE model's parts -> their hours ({} = a model split otherwise)"""
    m = MODELS[model]
    if "hours" in m:
        return m["hours"]
    if model not in RANGE_STEPS:
        return {}
    hours = run_hours(model, cc)
    return _hour_parts(hours, -(-len(hours) // RANGE_STEPS[model]))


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


# DWD open data ICON-EU (the generator's ICON_EU_BASE_URL): one GRIB2 file per parameter, level and step
DWD_ICON_EU = "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p"


def ecmwf_hd(ymd: str, cc: str, step: int, kind: str) -> str:
    """IFS HRES 0.1 deg: two index files per step, kind sfc / pl (the generator's sfc_rel / pl_rel)"""
    return f"{ymd}/{cc}z/ifs/0p1/oper/{ymd}{cc}0000-{step}h-oper-fc-{kind}.index"


def ifs_ens(ymd: str, cc: str, step: int, stream: str) -> str:
    """IFS-ENS 0.25 deg index files (the generator's _oper_fc_relpath / _enfo_ef_relpath / _enfo_ep_relpath): stream
    oper-fc = the control member (in the oper stream), enfo-ef = the 50 members, enfo-ep = products (00/12Z only)"""
    folder = "oper" if stream == "oper-fc" else "enfo"
    return f"{ymd}/{cc}z/ifs/0p25/{folder}/{ymd}{cc}0000-{step}h-{stream}.index"


def icon_eu(ymd: str, cc: str, step: int, param: str, hpa: int = 0) -> str:
    """an ICON-EU file (the generator's single_level_url / pressure_level_url)"""
    run = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}T{cc}%3A00"
    lvl = f"/lvt1/100/lv1/{hpa * 100}" if hpa else ""
    return f"{DWD_ICON_EU}/{param}{lvl}/r/{run}/s/PT{step:03d}H00M.grib2"


def ready_files(model: str, ymd: str, cc: str) -> list[str]:
    """the files whose presence means the run is complete: full URLs, except ECMWF = mirror-relative paths"""
    h = horizon(model, int(cc))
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
    if model == "ecmwf_hd":             # is_ecmwf_hd_ready(): both index files of the cycle's last step
        return [ecmwf_hd(ymd, cc, h, k) for k in ("sfc", "pl")]
    if model == "ifs-ens":              # _index_has_valid_run(): the last step's -ep (00/12Z), -ef and oper-fc indexes
        return [ifs_ens(ymd, cc, h, s) for s in (("enfo-ep",) if int(cc) in (0, 12) else ()) + ("enfo-ef", "oper-fc")]
    if model == "icon_eu":              # is_icon_eu_ready(): mean sea-level pressure, 500 hPa wind, the gust at 120 h
        return [icon_eu(ymd, cc, h, "PMSL"), icon_eu(ymd, cc, h, "U", 500), icon_eu(ymd, cc, h, "VMAX_10M")]
    raise ValueError(f"unknown model: {model}")


def is_ecmwf(model: str) -> bool:
    """ECMWF paths are relative to a mirror (check.py tries each)"""
    return MODELS[model]["gen"] in ("ecmwf", "ecmwf_hd", "ecmwf_ens")
