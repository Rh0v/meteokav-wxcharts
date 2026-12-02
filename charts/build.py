"""
charts/build.py - builds ONE run of ONE model into the files the host pulls (wxcharts/pull.php on meteokav.gr).

  python -m charts build --model aigfs [--run 2026120206] [--steps 0,24,120] [--out out] [--workers 4]

WHY THIS SHAPE (2026-12-02, owner: "the GitHub way", a new public repository so nothing touches wxmodel's ecm9):
  - The steps are downloaded one after the other in this process (the providers' pace, see noaa.py) while a pool of
    WORKERS processes draws them: each (step, view) is one task that projects the fields once and draws every chart.
  - A full run is ~245-520 charts per model at ~0.3 MB (PNG-256, core.py), ~70-150 MB. Far too much for a git branch
    (wxmodel's ecm9 force-pushes a data branch - fine for its ~10 MB, not for this), so the workflow attaches the
    result to the model's GitHub RELEASE: one plain (uncompressed - PNGs do not shrink) USTAR tar per view x chart
    ("chunk", ~10-17 MB) plus latest.json. Chunks keep every download on the host short (PHP over HTTP has time
    limits) and let it resume chunk by chunk; plain USTAR needs no PHP extension to unpack.

out/<model>/<run>/<view>/<chart>/fNNN.png       the charts (precip24h_prob: <chart>/<ge1mm|ge10mm|ge25mm>/fNNN.png)
out/<model>/<run>/<view>/<chart>/tNNN.webp      each chart's thumbnail (core.THUMB_W px wide; FORMAT 2)
out/<model>/release/<model>_<run>_<view>_<chart>.tar + latest.json    what the workflow uploads
latest.json (FORMAT 2): {format, model, run, init, generated, partial, views, step, horizon,
  charts: {chart: {steps: [h...], thresholds?: [...]}}, chunks: [{name, view, chart, files, bytes, sha256}],
  files, bytes, thumbs: {ext, w, bytes}, source: {by, licence}}. "files" / "bytes" = the charts (PNG) only; a chunk's
  "files" = its members = every chart + its thumbnail. A chart's file = <view>/<chart>/[<threshold>/]f<h:03d>.png inside its chunk,
  its thumbnail t<h:03d>.webp beside it (FORMAT 1, before 2026-12-02: no thumbnails, no "thumbs");
  valid time = init + h; a precip24h_prob step h = the 24 h ENDING at h. "partial" = a test build of a few steps only.
"""

import argparse
import calendar
import datetime as dt
import hashlib
import json
import os
import shutil
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import core
from .sources import HORIZON, MODELS, STEP

FORMAT = 2                                  # 2 (2026-12-02): + thumbnails tNNN.webp ("thumbs")
VIEWS = ("europe_zoom", "euro_atlantic")
WORKERS = min(os.cpu_count() or 2, 8)       # GitHub's public runners have 4 vCPU; a local PC is capped at 8

# the charts of each model, in the order the page lists them (the prototype's 23 series)
CHARTS = {
    "aigfs":       ["z500_mslp", "t850", "precip6h_mslp", "t2m", "wind10m", "jet300"],
    "hgefs":       ["z500_mslp_mean", "t850_mean", "precip6h_mean", "z500_spread", "t850_spread"],
    "aifs-single": ["z500_mslp", "t850", "precip6h_mslp", "t2m", "wind10m", "jet300"],
    "aifs-ens":    ["z500_mslp_mean", "t850_mean", "precip6h_mean", "precip24h_prob", "z500_spread", "t850_spread"],
}
RENDER = {
    "z500_mslp": core.render_z500_mslp, "z500_mslp_mean": core.render_z500_mslp,
    "t850": core.render_t850, "t850_mean": core.render_t850,
    "precip6h_mslp": core.render_precip6h, "precip6h_mean": core.render_precip6h,
    "t2m": core.render_t2m, "wind10m": core.render_wind10m, "jet300": core.render_jet300,
    "z500_spread": core.render_z500_spread, "t850_spread": core.render_t850_spread,
}
PROB_THRESHOLDS = (("prob_ge1_pct", "ge1mm", 1), ("prob_ge10_pct", "ge10mm", 10), ("prob_ge25_pct", "ge25mm", 25))
SOURCE = {
    "noaa": {"by": "NOAA/NCEP", "licence": "U.S. public domain"},
    "ecmwf": {"by": "ECMWF", "licence": "CC BY 4.0"},
}


def chart_steps(chart: str, steps: list[int]) -> list[int]:
    """the steps a chart exists at: 6 h rain from +6 h, 24 h probabilities every 12 h from +24 h"""
    if chart.startswith("precip6h"):
        return [h for h in steps if h >= 6]
    if chart == "precip24h_prob":
        return [h for h in steps if h >= 24 and h % 12 == 0]
    return list(steps)


# ----------------------------- worker processes ----------------------------------------------------------------
_W: dict = {}


def _worker_init() -> None:
    _W["proj"] = core.build_projectors("both")      # coastlines etc. are projected once per worker, not per chart
    _W["logos"] = core.MapTemplateCache()


def _render(model: str, init_iso: str, fhr: int, view: str, npz: str, run_dir: str) -> int:
    """draw every chart of one (step, view); returns the number of charts written"""
    with np.load(npz) as z:
        fields = {k: z[k] for k in z.files}
    proj, logos = _W["proj"][view], _W["logos"]
    pf = core.project_step_fields(proj, fields)
    init = dt.datetime.strptime(init_iso, "%Y%m%d%H").replace(tzinfo=dt.timezone.utc)
    valid = init + dt.timedelta(hours=fhr)
    base, fname, n = Path(run_dir) / view, f"f{fhr:03d}.png", 0
    for chart in CHARTS[model]:
        if not chart_steps(chart, [fhr]):
            continue
        if chart == "precip24h_prob":
            for key, slug, mm in PROB_THRESHOLDS:
                core.render_precip24h_prob(proj, logos, pf, key, mm, model, init, fhr - 24, fhr,
                                           base / chart / slug / fname)
                n += 1
        else:
            RENDER[chart](proj, logos, pf, model, init, valid, fhr, base / chart / fname)
            n += 1
    return n


# ----------------------------- the run -------------------------------------------------------------------------
def _fetch(model: str, ymd: str, cc: str, fhr: int, cache: Path) -> dict[str, np.ndarray]:
    if MODELS[model]["provider"] == "noaa":
        from . import noaa
        return noaa.fetch_step(model, ymd, cc, fhr)
    from . import ecmwf
    return ecmwf.fetch_step(model, ymd, cc, fhr, cache)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pack(model: str, run: str, run_dir: Path, rel: Path, gen_epoch: int) -> list[dict]:
    """one USTAR tar per view x chart (sorted members, fixed owner / mtime: the same charts give the same tar)"""
    chunks = []
    for view in VIEWS:
        for chart in CHARTS[model]:
            files = sorted(p for p in (run_dir / view / chart).rglob("*") if p.suffix in (".png", ".webp"))
            if not files:
                continue
            name = f"{model}_{run}_{view}_{chart}.tar"
            with tarfile.open(rel / name, "w", format=tarfile.USTAR_FORMAT) as tar:
                for p in files:
                    ti = tar.gettarinfo(str(p), arcname=p.relative_to(run_dir).as_posix())
                    ti.mtime, ti.mode, ti.uid, ti.gid, ti.uname, ti.gname = gen_epoch, 0o644, 0, 0, "", ""
                    with open(p, "rb") as fh:
                        tar.addfile(ti, fh)
            chunks.append({"name": name, "view": view, "chart": chart, "files": len(files),
                           "bytes": (rel / name).stat().st_size, "sha256": _sha256(rel / name)})
    return chunks


def build(model: str, run: str, out: Path, steps: list[int], workers: int, partial: bool) -> Path:
    ymd, cc = run[:8], run[8:]
    root = out / model
    run_dir, rel, cache = root / run, root / "release", root / "cache"
    for d in (run_dir, rel, cache):
        shutil.rmtree(d, ignore_errors=True)
    rel.mkdir(parents=True)
    cache.mkdir(parents=True)

    t0 = time.time()
    fetch_s = 0.0
    expected = sum(len(chart_steps(c, steps)) * (3 if c == "precip24h_prob" else 1) for c in CHARTS[model]) * len(VIEWS)
    print(f"=== {model} {run}: {len(steps)} steps, {expected} charts, {workers} workers ===", flush=True)
    written = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as pool:
        futs = []
        for fhr in steps:
            t = time.time()
            fields = _fetch(model, ymd, cc, fhr, cache)
            fetch_s += time.time() - t
            npz = cache / f"step_{fhr:03d}.npz"
            np.savez(npz, **fields)
            futs += [pool.submit(_render, model, run, fhr, v, str(npz), str(run_dir)) for v in VIEWS]
            print(f"  fetched +{fhr:03d} h ({time.time() - t:.1f} s)", flush=True)
        t_fetched = time.time()
        for fut in as_completed(futs):
            written += fut.result()
    t_drawn = time.time()
    if written != expected:
        raise RuntimeError(f"wrote {written} charts, expected {expected}")

    gen_epoch = int(time.time())
    chunks = pack(model, run, run_dir, rel, gen_epoch)
    png_bytes = sum(p.stat().st_size for p in run_dir.rglob("*.png"))
    thumb_bytes = sum(p.stat().st_size for p in run_dir.rglob("*.webp"))
    charts_meta = {}
    for c in CHARTS[model]:
        charts_meta[c] = {"steps": chart_steps(c, steps)}
        if c == "precip24h_prob":
            charts_meta[c]["thresholds"] = [slug for _, slug, _ in PROB_THRESHOLDS]
    latest = {
        "format": FORMAT,
        "model": model,
        "run": run,
        "init": f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}T{cc}:00Z",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(gen_epoch)),
        "partial": partial,
        "views": list(VIEWS),
        "step": STEP,
        "horizon": max(steps),
        "charts": charts_meta,
        "chunks": chunks,
        "files": written,
        "bytes": png_bytes,
        "thumbs": {"ext": "webp", "w": core.THUMB_W, "bytes": thumb_bytes},
        "source": SOURCE[MODELS[model]["provider"]],
    }
    (rel / "latest.json").write_text(json.dumps(latest, indent=1), encoding="utf-8")
    shutil.rmtree(cache, ignore_errors=True)
    total = time.time() - t0
    print(f"=== {model} {run} done in {total:.0f} s: fetch {fetch_s:.0f} s (overlaps drawing), drawing ended "
          f"{t_drawn - t_fetched:.0f} s after the last fetch; {written} charts, {png_bytes / 1048576:.1f} MB, "
          f"{png_bytes / max(written, 1) / 1024:.0f} KB a chart + {thumb_bytes / max(written, 1) / 1024:.0f} KB thumbnail, "
          f"{len(chunks)} chunks ===", flush=True)
    return rel


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="charts build")
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--run", default="", help="YYYYMMDDHH (default: the newest complete run)")
    ap.add_argument("--steps", default="", help="comma-separated hours for a quick test (default: every step)")
    ap.add_argument("--out", default="out")
    ap.add_argument("--workers", type=int, default=WORKERS)
    a = ap.parse_args(argv)

    if a.run:
        run = a.run
    else:
        from .check import newest
        r = newest(a.model, 0, True)
        if r is None:
            raise SystemExit(f"no complete {a.model} run in the last 48 h")
        run = time.strftime("%Y%m%d%H", time.gmtime(r))
    if len(run) != 10 or int(run[8:]) not in MODELS[a.model]["cycles"]:
        raise SystemExit(f"{a.model} runs are built at {MODELS[a.model]['cycles']} UTC, not {run}")
    calendar.timegm(time.strptime(run, "%Y%m%d%H"))     # validates the date
    full = list(range(0, HORIZON + 1, STEP))
    steps = sorted({int(s) for s in a.steps.split(",") if s.strip()}) if a.steps else full
    bad = [s for s in steps if s not in full]
    if bad:
        raise SystemExit(f"not a step of this pipeline: {bad}")
    build(a.model, run, Path(a.out), steps, max(1, a.workers), partial=steps != full)
