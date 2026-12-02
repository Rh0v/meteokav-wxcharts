"""
charts/sources.py - WHERE each model's files live and WHEN a run counts as complete. Standard library only: the
workflow's cheap check (check.py) imports this before anything is installed.

The four models (2026-12-02, checked on NOMADS / ECMWF open data: every cycle 00/06/12/18 reaches 240 h):
  aigfs        NOAA AIGFS (AI GFS) main run         NOMADS aigfs/prod, ~T+3h45 for the whole run
  hgefs        NOAA HGEFS (hybrid ensemble, 62 m.)  NOMADS hgefs/prod ensstat (mean .avg / spread .spr), ~T+6h40
  aifs-single  ECMWF AIFS Single main run           ECMWF open data aifs-single/0p25/oper, ~T+5h30..7h30
  aifs-ens     ECMWF AIFS-ENS (51 members)          aifs-ens/0p25/enfo: -ep (mean/spread/probabilities) + cf/pf, ~T+8h10
CYCLES = the runs we build (owner 2026-12-02, my default accepted: the main runs four times a day, the ensembles
00Z + 12Z only - they move slowly and cost the most to fetch). A run is COMPLETE when the index of its LAST step
(HORIZON) is out for every file kind we read (the providers write a run in step order).
"""

UA = "Mozilla/5.0 (compatible; MeteokavCharts/1.0; +https://www.meteokav.gr)"

HORIZON = 240                  # h: the last step drawn (10 days; every model here offers it at every cycle)
STEP = 6                       # h between steps (the AI models' own output step)

NOMADS = "https://nomads.ncep.noaa.gov/pub/data/nccf/com"

# ECMWF open data mirrors, tried in order for every file: the Google Cloud copy first (no connection limit seen),
# then ECMWF's own portal (limits simultaneous connections), then the AWS copy (answered "503 Slow Down" under load
# on the 0p1 folder in Oct 2026 - wxmodel's experience)
ECMWF_MIRRORS = [
    "https://storage.googleapis.com/ecmwf-open-data",
    "https://data.ecmwf.int/forecasts",
    "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com",
]

MODELS = {
    "aigfs":       {"provider": "noaa",  "cycles": (0, 6, 12, 18)},
    "hgefs":       {"provider": "noaa",  "cycles": (0, 12)},
    "aifs-single": {"provider": "ecmwf", "cycles": (0, 6, 12, 18)},
    "aifs-ens":    {"provider": "ecmwf", "cycles": (0, 12)},
}


def noaa_url(model: str, ymd: str, cc: str, kind: str, fhr: int) -> str:
    """a NOMADS GRIB2 file; kind = sfc / pres (AIGFS), sfc.avg / pres.avg / pres.spr (HGEFS)"""
    if model == "aigfs":
        return f"{NOMADS}/aigfs/prod/aigfs.{ymd}/{cc}/model/atmos/grib2/aigfs.t{cc}z.{kind}.f{fhr:03d}.grib2"
    if model == "hgefs":
        return f"{NOMADS}/hgefs/prod/hgefs.{ymd}/{cc}/ensstat/products/atmos/grib2/hgefs.t{cc}z.{kind}.f{fhr:03d}.grib2"
    raise ValueError(f"not a NOAA model: {model}")


def ecmwf_oper(ymd: str, cc: str, step: int, ext: str) -> str:
    """AIFS Single: one file per step (path relative to a mirror)"""
    return f"{ymd}/{cc}z/aifs-single/0p25/oper/{ymd}{cc}0000-{step}h-oper-fc.{ext}"


def ecmwf_ep(ymd: str, cc: str, tag: str, ext: str) -> str:
    """AIFS-ENS products file (em mean / es spread / ep probabilities of EVERY step, three GRIB streams in one file)"""
    return f"{ymd}/{cc}z/aifs-ens/0p25/enfo/{ymd}{cc}0000-{tag}-enfo-ep.{ext}"


def ecmwf_member(ymd: str, cc: str, step: int, tag: str, ext: str) -> str:
    """AIFS-ENS members of one step: tag cf = control (1), pf = perturbed (50)"""
    return f"{ymd}/{cc}z/aifs-ens/0p25/enfo/{ymd}{cc}0000-{step}h-enfo-{tag}.{ext}"


def ready_files(model: str, ymd: str, cc: str) -> list[str]:
    """the files whose presence means the run is complete: NOAA = full URLs, ECMWF = mirror-relative paths"""
    if model == "aigfs":
        return [noaa_url(model, ymd, cc, k, HORIZON) + ".idx" for k in ("sfc", "pres")]
    if model == "hgefs":
        return [noaa_url(model, ymd, cc, k, HORIZON) + ".idx" for k in ("sfc.avg", "pres.avg", "pres.spr")]
    if model == "aifs-single":
        return [ecmwf_oper(ymd, cc, HORIZON, "index")]
    if model == "aifs-ens":
        return [ecmwf_ep(ymd, cc, f"{HORIZON}h", "index")] + [
            ecmwf_member(ymd, cc, HORIZON, t, "index") for t in ("cf", "pf")
        ]
    raise ValueError(f"unknown model: {model}")
