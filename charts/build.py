"""
charts/build.py - turns ONE PART of ONE model run into the chunks the host pulls (wxcharts/pull.php on meteokav.gr),
and merges the parts of a run into its latest.json.

  python -m charts build   --model ukmo_hd --run 2026120700 --part f000-012 [--steps 0,24] [--out out] [--workers N]
  python -m charts publish --model ukmo_hd --run 2026120700 --parts-dir parts [--out out]

WHY THIS SHAPE (2026-12-07, owner: "improvements and overall enhancements" + the new Met Office model): the charts are
drawn by the owner's generators, kept VERBATIM in gen/ (gen/europe = meteokav_europe_maps_v2, gen/ukmo =
meteokav_ukmo_hd_maps; since 2026-12-15 gen/ecmwf_hd = meteokav_ecmwf_hd_maps, gen/ecmwf_ens = meteokav_ecmwf_ens_maps,
gen/icon_eu = icon-eu; to update one, replace its folder). This file only wraps them, so the host side and its layout
never depend on how a generator works inside:
  1. run the generator for the run + the part's arguments (sources.parts) into a work folder: its own layout
     <run_tag>/<view>/<model>/<chart>/[<threshold>/]fNNN.png + <run_tag>/manifest.json, PNG-8 (256 colours),
  2. read its manifest and move every chart into OUR layout (the host's, unchanged since format 1), add the thumbnail,
  3. pack the part's charts into plain USTAR tars of about CHUNK_BYTES ("chunks"; PNGs do not shrink, and plain USTAR
     needs no PHP extension to unpack) + part.json = this part's share of latest.json; the workflow uploads the chunks.
  publish (after every part of the run is built and uploaded): merge the part.json files, CHECK the run has no hole
  and that its chunks hold every chart exactly once (below), and write latest.json - uploaded LAST, so it never names
  a chunk that is not on the release yet.
A run is split into parts because one runner would take too long for the biggest runs - see the workflow's model.yml.
MERGE models (sources.MODELS "merge": the Met Office, IFS HRES, ICON-EU, whose parts are HOUR RANGES of every view - why
in sources.py): a view x chart comes from several parts, each part packs its own hours of it, and publish joins the
hours in latest.json. A static chart (model topography: every part draws it at step 0) is packed by one part only (the
first that draws anything). A part whose hours hold none of a test's --steps draws nothing and leaves an empty part.json.

CHUNKS BY SIZE, NOT ONE PER VIEW x CHART (format 4, 2026-12-15, the three new models): one tar per view x chart meant
~200 release uploads + ~200 deletions per big run, and GitHub allows 80 content-creating requests a minute and 500 an
hour (the 10 Dec Met Office publish failed on that limit; IFS HRES + ICON-EU would pass it every morning). A part now
fills each chunk with whole view x chart groups (its hours of them) up to CHUNK_BYTES: ~25-35 files for a big run.

out/<model>/parts/<part>/<run>/<view>/<chart>/[<threshold>/]fNNN.png + tNNN.webp   a part's charts + thumbnails
out/<model>/release/<part>/<model>_<run>_<part>_NN.tar + part-<part>.json         what a part job uploads
out/<model>/latest.json                                                         what publish writes
(per-part folders, so the parts of a run can also be built one after the other on one machine)
latest.json FORMAT 4 (2026-12-15): {format, model, run, init, generated, partial, views: [...], sizes: {view: [w, h]},
  horizon, charts: {chart: {steps: {view: [h...]}, thresholds?: [...], acc?: {view: [hours...]},
  win?: {view: [hours...]}, static?: true}}, chunks: [{name, groups: [[view, chart, from, to]...], files, bytes, sha256}],
  files, bytes, thumbs: {ext, w, bytes}, source: {by, licence}}
  - steps PER VIEW: the Met Office views have their own hours (Greece hourly to 48 h, Europe 3-hourly to 72 h ...);
    a chart exists only in the views listed (the 10 hPa polar vortex: arctic_polar only)
  - thresholds: the sub-charts of a probability chart (precip24h_prob ge1mm..ge50mm, wind10m_prob ge10ms / ge15ms),
    each with the chart's steps; a 24 h probability at step h = the 24 h ENDING at h
  - acc: the accumulation hours of each step when the generator states them (Met Office precip_mslp: 1 / 3 / 6 h)
  - win: the gust window of each step when the generator states it (IFS HRES gust10m: 1 h to +90 h, 3 h to +120 h,
    6 h after: ECMWF's open data has 10fg / 10fg3 / 10fg6)
  - static: one picture for the whole run at step 0 (model topography)
  - a chunk's groups: [view, chart, from, to] = that chart's hours from..to in that view (every threshold, chart +
    thumbnail); its "files" = its members. Together the chunks hold every chart of the run exactly once
  - "files" / "bytes" = the charts (PNG) only
  - sizes: each view's picture size (px), read from the charts
  FORMAT 3 (2026-12-07): chunks = one per view x chart, {name, view, chart, files, bytes, sha256}. FORMAT 2 (2026-12-02):
  steps one list per chart (every view alike), views a list, "step" = 6. FORMAT 1: no thumbnails.
"""

import argparse
import calendar
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .sources import MODELS, hour_parts, model_views, parts, run_hours, steps as model_steps

FORMAT = 4
ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "gen"
PACE = Path(__file__).resolve().parent / "pace"     # sitecustomize: provider request pacing for the generators
# generator per sources.MODELS "gen": (its folder, its script, does it take --model)
GENERATORS = {
    "noaa":      (GEN / "europe", "generate_noaa_europe_gallery.py", True),
    "ecmwf":     (GEN / "europe", "generate_ecmwf_europe_gallery.py", True),
    "ukmo":      (GEN / "ukmo", "generate_ukmo_hd_gallery.py", False),
    "ecmwf_hd":  (GEN / "ecmwf_hd", "generate_ecmwf_hd_gallery.py", False),
    "ecmwf_ens": (GEN / "ecmwf_ens", "generate_ecmwf_ens_gallery.py", False),
    "icon_eu":   (GEN / "icon_eu", "generate_icon_eu_gallery.py", False),
}
# LATE FILES (2026-12-15): the generators whose data files have no fallback - a 404 ends the run - wait for a data file of
# the run that the provider is still writing (charts/pace: why, how long, what is never touched). gen -> the file endings
# waited for: NOMADS .grib2 + its .idx (both GET, no other source), the IFS-ENS generator's .grib2 (it reads the file
# from the one mirror whose .index it found; the .index lookups themselves move on to the next mirror on a 404)
LATE = {
    "noaa":      (".grib2", ".grib2.idx"),
    "ecmwf_ens": (".grib2",),
}
ERA5 = "ERA5 1990-2019 (Copernicus C3S)"
SOURCE = {
    "noaa":      {"by": "NOAA/NCEP", "licence": "U.S. public domain"},
    "ecmwf":     {"by": "ECMWF", "licence": "CC BY 4.0", "clim": ERA5},
    "ukmo":      {"by": "Met Office", "licence": "CC BY-SA 4.0"},
    "ecmwf_hd":  {"by": "ECMWF", "licence": "CC BY 4.0"},
    "ecmwf_ens": {"by": "ECMWF", "licence": "CC BY 4.0", "clim": ERA5},
    "icon_eu":   {"by": "DWD", "licence": "CC BY 4.0"},
}
# Thumbnail beside every chart (2026-12-02, owner: thumbnails + a grid of all hours): tNNN.webp next to fNNN.png,
# THUMB_W px wide (a grid tile is ~190 CSS px on desktop = ~380 device px on a sharp screen), ~20-35 KB
THUMB_W = 400
THUMB_QUALITY = 70
WORKERS = min(os.cpu_count() or 2, 8)
# a chunk's target size (bytes): ~18 s of the host's download (~11 MB/s), far under GitHub's 2 GiB a file; a view x
# chart group (at most ~45 MB: 81 hours of a 4-view chart) is never split, so a chunk ends a little above or below
CHUNK_BYTES = 200_000_000
# the generator's per-step manifest fields kept in latest.json (per chart and view, one value per step)
PER_STEP = {"accum_hours": "acc", "gust_window_h": "win"}


def cycle(run: str) -> int:
    return int(run[8:])


def all_steps(model: str, run: str) -> list[int]:
    return run_hours(model, cycle(run))


# ----------------------------- 1. the generator ----------------------------------------------------------------
def part_hours(model: str, part: str, cc: int, steps: list[int] | None) -> list[int] | None:
    """the hours this part draws: its own range (sources.hour_parts) within a test's --steps; None = the generator's
    default (every hour); [] = nothing (a test whose hours are all in other parts)"""
    own = hour_parts(model, cc).get(part)
    if own is None:
        return steps
    return [h for h in own if not steps or h in steps]


def static_part(model: str, cc: int, steps: list[int] | None) -> str | None:
    """MERGE models: the part that packs the static charts (every part draws them at step 0) = the first that draws
    anything; None = a model not split by hours (its only part packs them)"""
    for p in hour_parts(model, cc):
        if part_hours(model, p, cc, steps):
            return p
    return None


def run_generator(model: str, run: str, part: str, work: Path, steps: list[int] | None,
                  workers: int | None) -> dict | None:
    """draw the part with the owner's generator; returns its manifest payload of this model (None: nothing to draw)"""
    hours = part_hours(model, part, cycle(run), steps)
    if hours == []:
        return None
    folder, script, takes_model = GENERATORS[MODELS[model]["gen"]]
    ymd, cc = run[:8], run[8:]
    cmd = [sys.executable, "-u", script]
    if takes_model:
        cmd += ["--model", model]
    cmd += ["--date", ymd, "--cycle", cc, *parts(model, cycle(run))[part],
            "--format", "png8", "--out-root", str(work.resolve()), "--clean-cache", "--no-update-latest"]   # the
    # generator runs in its own folder (cwd), so its output folder must be absolute
    if hours:
        cmd += ["--only-fhrs", ",".join(str(h) for h in hours)]
    workers = workers or MODELS[model].get("workers")
    if workers:
        cmd += ["--workers", str(workers)]     # default: the generator's own RAM-aware count
    print("$ " + " ".join(cmd), flush=True)
    # charts/pace (sitecustomize) keeps the generator under NOMADS' request limit without touching gen/ (see the file),
    # and lets the LATE generators wait for a data file of this run that the provider is still writing
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(PACE), os.environ.get("PYTHONPATH")]))}
    late = LATE.get(MODELS[model]["gen"])
    if late:
        env.update(WXCHARTS_LATE_RUN=run, WXCHARTS_LATE_EXT=",".join(late))
    subprocess.run(cmd, cwd=folder, check=True, env=env)
    return read_manifest(model, run, work)


def read_manifest(model: str, run: str, work: Path) -> dict:
    run_tag = f"{run[:8]}_{run[8:]}z"
    f = work / run_tag / "manifest.json"
    if not f.is_file():   # kept loud: a full run must draw something in every part
        raise RuntimeError(f"the generator wrote no manifest ({f}): it drew nothing - a TEST --steps list must hold an "
                           "hour this part draws (the AIFS-ENS rain / snow part starts at +6 h: use e.g. 0,6,24)")
    j = json.loads(f.read_text(encoding="utf-8"))
    payload = j["models"][model] if "models" in j else j       # most generators: {"models": {model: payload}}
    if payload.get("model") != model or payload.get("run_tag") != run_tag:
        raise RuntimeError(f"the manifest is not {model} {run_tag}: {payload.get('model')} {payload.get('run_tag')}")
    return payload


# ----------------------------- 2. into our layout --------------------------------------------------------------
def entries_of(spec) -> dict[str, list[dict]]:
    """a manifest chart -> {threshold or "": [entries]}: a list for a plain chart, {"thresholds": {...}} otherwise"""
    if isinstance(spec, list):
        return {"": spec}
    if isinstance(spec, dict) and isinstance(spec.get("thresholds"), dict):
        return dict(spec["thresholds"])
    raise RuntimeError(f"unknown manifest chart shape: {str(spec)[:120]}")


def adopt(model: str, payload: dict, work: Path, run_dir: Path) -> tuple[list[str], dict]:
    """move the generator's charts into run_dir/<view>/<chart>/[<thr>/]fNNN.png; returns (views, charts meta)"""
    views, charts = [], {}
    for view, chart_specs in payload["views"].items():
        drawn = False
        for chart, spec in chart_specs.items():
            per_thr = entries_of(spec)
            thr_steps, meta = {}, charts.setdefault(chart, {"steps": {}})
            for thr, entries in per_thr.items():
                if not entries:
                    continue
                hs, extra = [], {k: [] for k in PER_STEP.values()}
                for e in sorted(entries, key=lambda e: int(e["fhr"])):
                    h = int(e["fhr"])
                    src = work / e["path"]
                    if src.name != f"f{h:03d}.png":
                        raise RuntimeError(f"unexpected file name {e['path']} for +{h} h")
                    dst = run_dir / view / chart / (thr + "/" if thr else "") / src.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(src, dst)
                    hs.append(h)
                    for field, key in PER_STEP.items():
                        if e.get(field) is not None:
                            extra[key].append(int(e[field]))
                    if e.get("static"):
                        meta["static"] = True
                thr_steps[thr] = hs
                for key, vals in extra.items():
                    if vals:
                        if len(vals) != len(hs):
                            raise RuntimeError(f"{view}/{chart}: {key} on some steps only")
                        meta.setdefault(key, {})[view] = vals
            if not thr_steps:
                continue
            first = next(iter(thr_steps.values()))
            if any(v != first for v in thr_steps.values()):
                raise RuntimeError(f"{view}/{chart}: its thresholds have different hours")
            meta["steps"][view] = first
            if "" not in thr_steps:
                meta["thresholds"] = list(thr_steps)
            drawn = True
        if drawn:
            views.append(view)
    return views, {c: m for c, m in charts.items() if m["steps"]}


def _thumb(png: str) -> int:
    """fNNN.png -> tNNN.webp beside it; returns its size"""
    from PIL import Image
    src = Path(png)
    dst = src.with_name("t" + src.stem[1:] + ".webp")
    with Image.open(src) as im:
        rgb = im.convert("RGB")
    th = rgb.resize((THUMB_W, round(rgb.height * THUMB_W / rgb.width)), Image.Resampling.LANCZOS)
    th.save(dst, "WEBP", quality=THUMB_QUALITY, method=6)
    return dst.stat().st_size


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _tar_size(size: int) -> int:
    """a member's share of a USTAR tar: its 512-byte header + its data padded to 512"""
    return 512 + -(-size // 512) * 512


def pack(model: str, run: str, part: str, run_dir: Path, rel: Path, views: list[str], charts: dict,
         gen_epoch: int, skip_static: bool) -> list[dict]:
    """the part's charts -> plain USTAR tars of about CHUNK_BYTES, whole view x chart groups in order (sorted members,
    fixed owner / mtime: the same charts give the same tars); skip_static = another part packs the static charts"""
    groups = []                                     # (view, chart, files, tar bytes, from, to)
    for view in views:
        for chart, meta in charts.items():
            hs = meta["steps"].get(view)
            if not hs or (skip_static and meta.get("static")):
                continue
            files = sorted(p for p in (run_dir / view / chart).rglob("*") if p.suffix in (".png", ".webp"))
            groups.append((view, chart, files, sum(_tar_size(p.stat().st_size) for p in files), hs[0], hs[-1]))
    chunks, batch, size = [], [], 0

    def close() -> None:
        name = f"{model}_{run}_{part}_{len(chunks) + 1:02d}.tar"
        n = 0
        with tarfile.open(rel / name, "w", format=tarfile.USTAR_FORMAT) as tar:
            for _, _, files, _, _, _ in batch:
                for p in files:
                    ti = tar.gettarinfo(str(p), arcname=p.relative_to(run_dir).as_posix())
                    ti.mtime, ti.mode, ti.uid, ti.gid, ti.uname, ti.gname = gen_epoch, 0o644, 0, 0, "", ""
                    with open(p, "rb") as fh:
                        tar.addfile(ti, fh)
                    n += 1
        chunks.append({"name": name, "groups": [[v, c, a, b] for v, c, _, _, a, b in batch], "files": n,
                       "bytes": (rel / name).stat().st_size, "sha256": _sha256(rel / name)})

    for g in groups:
        if batch and size + g[3] > CHUNK_BYTES:
            close()
            batch, size = [], 0
        batch.append(g)
        size += g[3]
    if batch:
        close()
    return chunks


def build(model: str, run: str, part: str, out: Path, steps: list[int] | None, workers: int | None,
          from_work: Path | None = None) -> Path:
    from PIL import Image
    root = out / model
    run_dir, rel = root / "parts" / part / run, root / "release" / part
    work = from_work or root / "work" / part
    for d in (run_dir, rel) + (() if from_work else (work,)):
        shutil.rmtree(d, ignore_errors=True)
    rel.mkdir(parents=True)

    t0 = time.time()
    print(f"=== {model} {run} part {part}: {'+' + ','.join(map(str, steps)) + ' h' if steps else 'every step'} ===",
          flush=True)
    payload = read_manifest(model, run, work) if from_work else run_generator(model, run, part, work, steps, workers)
    if payload is None:        # a test whose hours all lie in other parts: an empty share, so publish finds every part
        part_json = {"model": model, "run": run, "part": part, "steps": steps or None,
                     "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "views": [], "sizes": {},
                     "charts": {}, "chunks": [], "files": 0, "bytes": 0, "thumbs": {"ext": "webp", "w": THUMB_W, "bytes": 0}}
        (rel / f"part-{part}.json").write_text(json.dumps(part_json, indent=1), encoding="utf-8")
        print(f"=== {model} {run} part {part}: none of the test's hours is in this part - nothing drawn ===", flush=True)
        return rel
    t_drawn = time.time()
    views, charts = adopt(model, payload, work, run_dir)
    if not charts:
        raise RuntimeError("the generator drew nothing")
    sp = static_part(model, cycle(run), steps)
    skip_static = sp is not None and sp != part
    pngs = sorted(p for p in run_dir.rglob("*.png")
                  if not (skip_static and charts.get(p.relative_to(run_dir).parts[1], {}).get("static")))
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        thumb_bytes = sum(pool.map(_thumb, [str(p) for p in pngs], chunksize=16))
    sizes = {}
    for v in views:
        first = next(iter(sorted((run_dir / v).rglob("f*.png"))))
        with Image.open(first) as im:
            sizes[v] = list(im.size)
    gen_epoch = int(time.time())
    chunks = pack(model, run, part, run_dir, rel, views, charts, gen_epoch, skip_static)
    png_bytes = sum(p.stat().st_size for p in pngs)
    part_json = {
        "model": model, "run": run, "part": part, "steps": steps or None,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(gen_epoch)),
        "views": views, "sizes": sizes, "charts": charts, "chunks": chunks,
        "files": len(pngs), "bytes": png_bytes, "thumbs": {"ext": "webp", "w": THUMB_W, "bytes": thumb_bytes},
    }
    (rel / f"part-{part}.json").write_text(json.dumps(part_json, indent=1), encoding="utf-8")
    if not from_work:
        shutil.rmtree(work, ignore_errors=True)
    n = max(len(pngs), 1)
    print(f"=== {model} {run} part {part} done in {time.time() - t0:.0f} s (generator {t_drawn - t0:.0f} s): "
          f"{len(pngs)} charts in {len(views)} views, {png_bytes / 1048576:.0f} MB, {png_bytes / n / 1024:.0f} KB a chart "
          f"+ {thumb_bytes / n / 1024:.0f} KB thumbnail, {len(chunks)} chunks ===", flush=True)
    return rel


# ----------------------------- 3. publish: the parts -> latest.json --------------------------------------------
def holes(model: str, cc: int, views: list[str], charts: dict, steps: list[int] | None) -> list[str]:
    """what a complete run would have and this one has not: every view must reach every hour the model draws there
    on this cycle (or the test's --steps), and every chart every one of those hours from its first to its own last
    (sources "ends": IFS HRES mslp_tend3h stops at 144 h), at its own cadence (6-hourly rain from +6 h, 12-hourly
    probabilities from +12 / +24 h ...) - a step lost in the middle or at the end is a hole"""
    problems, ends = [], MODELS[model].get("ends", {})
    for v in views:
        want = [h for h in model_steps(model, v, cc) if not steps or h in steps]
        drawn = sorted({h for m in charts.values() if not m.get("static") for h in m["steps"].get(v, [])})
        if drawn != want:
            problems.append(f"{v}: hours {sorted(set(want) - set(drawn))} missing, {sorted(set(drawn) - set(want))} extra")
            continue
        for c, m in charts.items():
            hs = m["steps"].get(v)
            if not hs or m.get("static"):
                continue
            g = 0
            for h in hs:
                g = math.gcd(g, h)
            exp = [h for h in drawn if hs[0] <= h <= ends.get(c, h) and (g == 0 or h % g == 0)]
            if hs != exp:
                problems.append(f"{v}/{c}: missing {sorted(set(exp) - set(hs))[:12]}, extra {sorted(set(hs) - set(exp))[:12]}")
    return problems


def coverage(charts: dict, chunks: list[dict]) -> list[str]:
    """the chunks must hold every chart of latest.json exactly once (each group = a chart's hours from..to in a view),
    and each chunk exactly the members its groups name (the host checks the same before it unpacks anything)"""
    problems, seen = [], Counter()
    for k in chunks:
        members = 0
        for v, c, a, b in k["groups"]:
            hs = [h for h in charts.get(c, {}).get("steps", {}).get(v, []) if a <= h <= b]
            if not hs:
                problems.append(f"{k['name']}: {v}/{c} {a}-{b} h is no chart of the run")
            seen.update((v, c, h) for h in hs)
            members += 2 * len(hs) * len(charts.get(c, {}).get("thresholds", [""]))     # chart + thumbnail
        if members != k["files"]:
            problems.append(f"{k['name']}: {k['files']} members, its groups say {members}")
    for c, m in charts.items():
        for v, hs in m["steps"].items():
            for h in hs:
                if seen[(v, c, h)] != 1:
                    problems.append(f"{v}/{c} +{h} h is in {seen[(v, c, h)]} chunks")
    return problems


def publish(model: str, run: str, parts_dir: Path, out: Path) -> Path:
    merge = bool(MODELS[model].get("merge"))
    cc = cycle(run)
    found_parts = []
    for p in parts(model, cc):
        found = sorted(parts_dir.rglob(f"part-{p}.json"))       # the workflow's artifacts land in sub-folders
        if len(found) != 1:
            raise SystemExit(f"part {p} of {model} {run}: {len(found)} part-{p}.json files in {parts_dir}")
        f = found[0]
        j = json.loads(f.read_text(encoding="utf-8"))
        if j["model"] != model or j["run"] != run:
            raise SystemExit(f"{f} is {j['model']} {j['run']}, not {model} {run}")
        found_parts.append(j)
    steps = found_parts[0]["steps"]
    if any(j["steps"] != steps for j in found_parts):
        raise SystemExit("the parts were built for different steps")
    # a view x chart in several parts = a MERGE model's hour ranges: its hours (and their per-step values) are joined;
    # an hour drawn twice is an error, except for a static chart (every part draws it at step 0)
    views, sizes, charts, chunks = [], {}, {}, []
    hours: dict[tuple[str, str], dict[int, dict[str, int]]] = {}
    for j in found_parts:
        views += [v for v in j["views"] if v not in views]
        sizes.update(j["sizes"])
        chunks += j["chunks"]
        for c, m in j["charts"].items():
            have = charts.setdefault(c, {"steps": {}})
            for v, hs in m["steps"].items():
                if not merge and (v, c) in hours:
                    raise SystemExit(f"{v}/{c} is in two parts")
                got = hours.setdefault((v, c), {})
                for i, h in enumerate(hs):
                    if h in got and not m.get("static"):
                        raise SystemExit(f"{v}/{c} +{h} h is in two parts")
                    got[h] = {k: m[k][v][i] for k in PER_STEP.values() if v in m.get(k, {})}
            for k in ("thresholds", "static"):
                if k in m:
                    have[k] = m[k]
    for (v, c), got in hours.items():
        hs = sorted(got)
        charts[c]["steps"][v] = hs
        for k in PER_STEP.values():
            if any(k in got[h] for h in hs):
                if not all(k in got[h] for h in hs):
                    raise SystemExit(f"{v}/{c}: {k} on some steps only")
                charts[c].setdefault(k, {})[v] = [got[h][k] for h in hs]
    order = model_views(model)
    if order:                                   # the views in their usual order (a part lists them as its generator does)
        views.sort(key=order.index)
    gaps = holes(model, cc, views, charts, steps)
    if gaps:
        raise SystemExit(f"{model} {run} has holes, not published:\n  " + "\n  ".join(gaps[:40]))
    bad = coverage(charts, chunks)
    if bad:
        raise SystemExit(f"{model} {run}: its chunks do not hold every chart once, not published:\n  " + "\n  ".join(bad[:40]))
    static = {c for c, m in charts.items() if m.get("static")}
    # the charts' sums: a static chart counts once (every part of a MERGE model drew it, one packed it)
    n_files = sum(len(hs) * len(m.get("thresholds", [""])) for m in charts.values() for hs in m["steps"].values())
    n_bytes = sum(j["bytes"] for j in found_parts)
    n_thumbs = sum(j["thumbs"]["bytes"] for j in found_parts)
    if static and merge:
        if sum(j["files"] for j in found_parts) != n_files:
            raise SystemExit(f"the parts drew {sum(j['files'] for j in found_parts)} charts, latest.json names {n_files}")
    ymd, hh = run[:8], run[8:]
    latest = {
        "format": FORMAT,
        "model": model,
        "run": run,
        "init": f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}T{hh}:00Z",
        "generated": max(j["generated"] for j in found_parts),
        "partial": bool(steps),
        "views": views,
        "sizes": sizes,
        "horizon": max(h for m in charts.values() for hs in m["steps"].values() for h in hs),
        "charts": charts,
        "chunks": chunks,
        "files": n_files,
        "bytes": n_bytes,
        "thumbs": {"ext": "webp", "w": THUMB_W, "bytes": n_thumbs},
        "source": SOURCE[MODELS[model]["gen"]],
    }
    dst = out / model / "latest.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(latest, indent=1), encoding="utf-8")
    print(f"=== {model} {run}: {latest['files']} charts in {len(views)} views, {len(charts)} charts, "
          f"{latest['bytes'] / 1048576:.0f} MB + {latest['thumbs']['bytes'] / 1048576:.0f} MB thumbnails, "
          f"{len(chunks)} chunks -> {dst} ===", flush=True)
    return dst


# ----------------------------- command line --------------------------------------------------------------------
def _run_arg(model: str, run: str) -> str:
    if not run:
        from .check import newest
        r = newest(model, 0, True)
        if r is None:
            raise SystemExit(f"no complete {model} run in the last 48 h")
        run = time.strftime("%Y%m%d%H", time.gmtime(r))
    if len(run) != 10 or int(run[8:]) not in MODELS[model]["cycles"]:
        raise SystemExit(f"{model} runs are built at {MODELS[model]['cycles']} UTC, not {run}")
    calendar.timegm(time.strptime(run, "%Y%m%d%H"))     # validates the date
    return run


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="charts build")
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--run", default="", help="YYYYMMDDHH (default: the newest complete run)")
    ap.add_argument("--part", default="", help="one of the run's parts (sources.parts; default: its first)")
    ap.add_argument("--steps", default="", help="comma-separated hours for a quick test (default: every step)")
    ap.add_argument("--out", default="out")
    ap.add_argument("--workers", type=int, default=0, help="generator workers (default: sources MODELS or its own count)")
    ap.add_argument("--from-work", default="", help="test: adopt an existing generator output folder, draw nothing")
    a = ap.parse_args(argv)
    run = _run_arg(a.model, a.run)
    run_parts = parts(a.model, cycle(run))
    part = a.part or next(iter(run_parts))
    if part not in run_parts:
        raise SystemExit(f"{a.model} {run} parts: {list(run_parts)}")
    steps = sorted({int(s) for s in a.steps.split(",") if s.strip()}) if a.steps else None
    if steps:
        bad = [s for s in steps if s not in all_steps(a.model, run)]
        if bad:
            raise SystemExit(f"not a step of {a.model} {run}: {bad}")
    build(a.model, run, part, Path(a.out), steps, a.workers or None, Path(a.from_work) if a.from_work else None)


def main_publish(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="charts publish")
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--run", required=True)
    ap.add_argument("--parts-dir", required=True, help="a folder holding (at any depth) every part-<part>.json of the run")
    ap.add_argument("--out", default="out")
    a = ap.parse_args(argv)
    publish(a.model, _run_arg(a.model, a.run), Path(a.parts_dir), Path(a.out))
