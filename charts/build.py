"""
charts/build.py - turns ONE PART of ONE model run into the chunks the host pulls (wxcharts/pull.php on meteokav.gr),
and merges the parts of a run into its latest.json.

  python -m charts build   --model ukmo_hd --run 2026120700 --part greece_zoom [--steps 0,24] [--out out] [--workers N]
  python -m charts publish --model ukmo_hd --run 2026120700 --parts-dir parts [--tars-dir tars] [--out out]

WHY THIS SHAPE (2026-12-07, owner: "improvements and overall enhancements" + the new Met Office model): the charts are
drawn by the owner's generators, kept VERBATIM in gen/ (gen/europe = meteokav_europe_maps_v2, gen/ukmo =
meteokav_ukmo_hd_maps; to update one, replace its folder). This file only wraps them, so the host side and its layout
never depend on how a generator works inside:
  1. run the generator for the run + the part's arguments (sources.MODELS parts) into a work folder: its own layout
     <run_tag>/<view>/<model>/<chart>/[<threshold>/]fNNN.png + <run_tag>/manifest.json, PNG-8 (256 colours),
  2. read its manifest and move every chart into OUR layout (the host's, unchanged since format 1), add the thumbnail,
  3. pack one plain USTAR tar per view x chart ("chunk"; PNGs do not shrink, and plain USTAR needs no PHP extension to
     unpack; chunks keep every host download short and resumable) + part.json = this part's share of latest.json.
  publish (after every part of the run is built and uploaded): merge the part.json files, CHECK the run has no hole
  (below) and write latest.json - uploaded LAST, so it never names a chunk that is not on the release yet.
A run is split into parts because one runner would take too long for the biggest runs - see the workflow's model.yml.
MERGE models (sources.MODELS "merge": the Met Office, whose parts are HOUR RANGES of every view - why in sources.py):
a view x chart comes from several parts, so a part's tars are named <model>_<run>_<view>_<chart>__<part>.tar and travel
as workflow artifacts (never on the release); publish packs them into the usual one tar per view x chart
(out/<model>/release/merged/) - the host and latest.json do not know a run was split. A part whose hours hold none of
a test's --steps draws nothing and leaves an empty part.json.

out/<model>/parts/<part>/<run>/<view>/<chart>/[<threshold>/]fNNN.png + tNNN.webp   a part's charts + thumbnails
out/<model>/release/<part>/<model>_<run>_<view>_<chart>.tar + part-<part>.json     what a part job uploads
out/<model>/latest.json                                                           what publish writes
(per-part folders, so the parts of a run can also be built one after the other on one machine)
latest.json FORMAT 3 (2026-12-07): {format, model, run, init, generated, partial, views: [...], sizes: {view: [w, h]},
  horizon, charts: {chart: {steps: {view: [h...]}, thresholds?: [...], acc?: {view: [hours...]}, static?: true}},
  chunks: [{name, view, chart, files, bytes, sha256}], files, bytes, thumbs: {ext, w, bytes}, source: {by, licence}}
  - steps PER VIEW: the Met Office views have their own hours (Greece hourly to 48 h, Europe 3-hourly to 72 h ...);
    a chart exists only in the views listed (the 10 hPa polar vortex: arctic_polar only)
  - thresholds: the sub-charts of a probability chart (precip24h_prob ge1mm..ge50mm, wind10m_prob ge10ms / ge15ms),
    each with the chart's steps; a 24 h probability at step h = the 24 h ENDING at h
  - acc: the accumulation hours of each step when the generator states them (Met Office precip_mslp: 1 / 3 / 6 h)
  - static: one picture for the whole run at step 0 (Met Office model topography)
  - "files" / "bytes" = the charts (PNG) only; a chunk's "files" = its members = every chart + its thumbnail
  - sizes: each view's picture size (px), read from the charts
  FORMAT 2 (2026-12-02): steps one list per chart (every view alike), views a list, "step" = 6. FORMAT 1: no thumbnails.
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
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .sources import MODELS, UKMO_STEPS, UKMO_VIEWS

FORMAT = 3
ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "gen"
PACE = Path(__file__).resolve().parent / "pace"     # sitecustomize: provider request pacing for the generators
# generator per sources.MODELS "gen": (its folder, its script, does it take --model)
GENERATORS = {
    "noaa":  (GEN / "europe", "generate_noaa_europe_gallery.py", True),
    "ecmwf": (GEN / "europe", "generate_ecmwf_europe_gallery.py", True),
    "ukmo":  (GEN / "ukmo", "generate_ukmo_hd_gallery.py", False),
}
SOURCE = {
    "noaa":  {"by": "NOAA/NCEP", "licence": "U.S. public domain"},
    "ecmwf": {"by": "ECMWF", "licence": "CC BY 4.0", "clim": "ERA5 1990-2019 (Copernicus C3S)"},
    "ukmo":  {"by": "Met Office", "licence": "CC BY-SA 4.0"},
}
EUROPE_STEP = 6                     # h: the europe_maps generators' step (their --step-fhr default)
# Thumbnail beside every chart (2026-12-02, owner: thumbnails + a grid of all hours): tNNN.webp next to fNNN.png,
# THUMB_W px wide (a grid tile is ~190 CSS px on desktop = ~380 device px on a sharp screen), ~20-35 KB
THUMB_W = 400
THUMB_QUALITY = 70
WORKERS = min(os.cpu_count() or 2, 8)


def full_steps(model: str, view: str) -> list[int]:
    """every hour a full run of the model draws in the view"""
    if MODELS[model]["gen"] == "ukmo":
        return UKMO_STEPS[view]
    return list(range(0, MODELS[model]["horizon"] + 1, EUROPE_STEP))


def all_steps(model: str) -> list[int]:
    return sorted({h for v in (UKMO_VIEWS if MODELS[model]["gen"] == "ukmo" else ("europe_zoom",))
                   for h in full_steps(model, v)})


# ----------------------------- 1. the generator ----------------------------------------------------------------
def part_hours(model: str, part: str, steps: list[int] | None) -> list[int] | None:
    """the hours this part draws: its own range (sources "hours") within a test's --steps; None = the generator's
    default (every hour); [] = nothing (a test whose hours are all in other parts)"""
    own = MODELS[model].get("hours", {}).get(part)
    if own is None:
        return steps
    return [h for h in own if not steps or h in steps]


def run_generator(model: str, run: str, part: str, work: Path, steps: list[int] | None,
                  workers: int | None) -> dict | None:
    """draw the part with the owner's generator; returns its manifest payload of this model (None: nothing to draw)"""
    hours = part_hours(model, part, steps)
    if hours == []:
        return None
    folder, script, takes_model = GENERATORS[MODELS[model]["gen"]]
    ymd, cc = run[:8], run[8:]
    cmd = [sys.executable, "-u", script]
    if takes_model:
        cmd += ["--model", model]
    cmd += ["--date", ymd, "--cycle", cc, *MODELS[model]["parts"][part],
            "--format", "png8", "--out-root", str(work.resolve()), "--clean-cache", "--no-update-latest"]   # the
    # generator runs in its own folder (cwd), so its output folder must be absolute
    if hours:
        cmd += ["--only-fhrs", ",".join(str(h) for h in hours)]
    if workers:
        cmd += ["--workers", str(workers)]     # default: the generator's own RAM-aware count
    print("$ " + " ".join(cmd), flush=True)
    # charts/pace (sitecustomize) keeps the generator under NOMADS' request limit without touching gen/ (see the file)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(PACE), os.environ.get("PYTHONPATH")]))}
    subprocess.run(cmd, cwd=folder, check=True, env=env)
    return read_manifest(model, run, work)


def read_manifest(model: str, run: str, work: Path) -> dict:
    run_tag = f"{run[:8]}_{run[8:]}z"
    f = work / run_tag / "manifest.json"
    if not f.is_file():   # kept loud: a full run must draw something in every part
        raise RuntimeError(f"the generator wrote no manifest ({f}): it drew nothing - a TEST --steps list must hold an "
                           "hour this part draws (the AIFS-ENS rain / snow part starts at +6 h: use e.g. 0,6,24)")
    j = json.loads(f.read_text(encoding="utf-8"))
    payload = j["models"][model] if "models" in j else j       # europe_maps: every model of the run; ukmo_hd: one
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
                hs, acc = [], []
                for e in sorted(entries, key=lambda e: int(e["fhr"])):
                    h = int(e["fhr"])
                    src = work / e["path"]
                    if src.name != f"f{h:03d}.png":
                        raise RuntimeError(f"unexpected file name {e['path']} for +{h} h")
                    dst = run_dir / view / chart / (thr + "/" if thr else "") / src.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(src, dst)
                    hs.append(h)
                    if e.get("accum_hours") is not None:
                        acc.append(int(e["accum_hours"]))
                    if e.get("static"):
                        meta["static"] = True
                thr_steps[thr] = hs
                if acc:
                    if len(acc) != len(hs):
                        raise RuntimeError(f"{view}/{chart}: accum_hours on some steps only")
                    meta.setdefault("acc", {})[view] = acc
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


def pack(model: str, run: str, part: str, run_dir: Path, rel: Path, views: list[str], charts: dict,
         gen_epoch: int) -> list[dict]:
    """one USTAR tar per view x chart (sorted members, fixed owner / mtime: the same charts give the same tar); a MERGE
    model's part tar carries the part in its name (publish packs the parts' tars of a view x chart into one)"""
    tail = f"__{part}" if MODELS[model].get("merge") else ""
    chunks = []
    for view in views:
        for chart, meta in charts.items():
            if view not in meta["steps"]:
                continue
            files = sorted(p for p in (run_dir / view / chart).rglob("*") if p.suffix in (".png", ".webp"))
            name = f"{model}_{run}_{view}_{chart}{tail}.tar"
            with tarfile.open(rel / name, "w", format=tarfile.USTAR_FORMAT) as tar:
                for p in files:
                    ti = tar.gettarinfo(str(p), arcname=p.relative_to(run_dir).as_posix())
                    ti.mtime, ti.mode, ti.uid, ti.gid, ti.uname, ti.gname = gen_epoch, 0o644, 0, 0, "", ""
                    with open(p, "rb") as fh:
                        tar.addfile(ti, fh)
            chunks.append({"name": name, "view": view, "chart": chart, "files": len(files),
                           "bytes": (rel / name).stat().st_size, "sha256": _sha256(rel / name)})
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
    pngs = sorted(run_dir.rglob("*.png"))
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        thumb_bytes = sum(pool.map(_thumb, [str(p) for p in pngs], chunksize=16))
    sizes = {}
    for v in views:
        first = next(iter(sorted((run_dir / v).rglob("f*.png"))))
        with Image.open(first) as im:
            sizes[v] = list(im.size)
    gen_epoch = int(time.time())
    chunks = pack(model, run, part, run_dir, rel, views, charts, gen_epoch)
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
def holes(model: str, views: list[str], charts: dict, steps: list[int] | None) -> list[str]:
    """what a complete run would have and this one has not: every view must reach every hour the model draws there
    (or the test's --steps), and every chart every one of those hours from its first, at its own cadence (6-hourly
    rain from +6 h, 12-hourly probabilities from +12 / +24 h ...) - a step lost in the middle or at the end is a hole"""
    problems = []
    for v in views:
        want = [h for h in full_steps(model, v) if not steps or h in steps]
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
            exp = [h for h in drawn if h >= hs[0] and (g == 0 or h % g == 0)]
            if hs != exp:
                problems.append(f"{v}/{c}: missing {sorted(set(exp) - set(hs))[:12]}")
    return problems


def merge_tars(model: str, run: str, part_chunks: dict[tuple[str, str], list[dict]], static: set[str],
               tars_dir: Path, out: Path) -> tuple[list[dict], int, int, int]:
    """MERGE models: the parts' tars of each view x chart -> ONE tar (members sorted, fixed owner, mtime = now), each
    part tar checked against its sha256 first and deleted once used (the runner's disk holds a run only once); a static
    chart (drawn by every part) is taken once. Returns (chunks, charts, chart bytes, thumbnail bytes) of the merged run
    (the parts' own sums would count the static chart once per part)"""
    dst_dir = out / model / "release" / "merged"
    shutil.rmtree(dst_dir, ignore_errors=True)
    dst_dir.mkdir(parents=True)
    found = {}
    for f in tars_dir.rglob("*.tar"):
        if f.name in found:
            raise SystemExit(f"{f.name} twice in {tars_dir}")
        found[f.name] = f
    epoch, chunks, n_png, png_bytes, thumb_bytes = int(time.time()), [], 0, 0, 0
    for (view, chart), ks in part_chunks.items():
        srcs = []
        for k in ks:
            f = found.get(k["name"])
            if f is None:
                raise SystemExit(f"{k['name']} is not in {tars_dir}")
            if f.stat().st_size != k["bytes"] or _sha256(f) != k["sha256"]:
                raise SystemExit(f"{k['name']}: not the tar its part built (size / sha256)")
            srcs.append(f)
        name = f"{model}_{run}_{view}_{chart}.tar"
        tars = [tarfile.open(f, "r") for f in srcs]
        try:
            members = {}
            for t in tars:
                for ti in t.getmembers():
                    if not ti.isfile():
                        raise SystemExit(f"{t.name}: {ti.name} is not a plain file")
                    if ti.name in members:
                        if chart in static:
                            continue
                        raise SystemExit(f"{ti.name} is in two parts")
                    members[ti.name] = (t, ti)
            with tarfile.open(dst_dir / name, "w", format=tarfile.USTAR_FORMAT) as tar:
                for mname in sorted(members):
                    t, ti = members[mname]
                    ti.mtime, ti.mode, ti.uid, ti.gid, ti.uname, ti.gname = epoch, 0o644, 0, 0, "", ""
                    tar.addfile(ti, t.extractfile(ti))
                    if mname.endswith(".png"):
                        n_png, png_bytes = n_png + 1, png_bytes + ti.size
                    else:
                        thumb_bytes += ti.size
        finally:
            for t in tars:
                t.close()
        for f in srcs:
            f.unlink()
        chunks.append({"name": name, "view": view, "chart": chart, "files": len(members),
                       "bytes": (dst_dir / name).stat().st_size, "sha256": _sha256(dst_dir / name)})
    return chunks, n_png, png_bytes, thumb_bytes


def publish(model: str, run: str, parts_dir: Path, out: Path, tars_dir: Path | None = None) -> Path:
    merge = bool(MODELS[model].get("merge"))
    if merge and tars_dir is None:
        raise SystemExit(f"{model} is split by hours: publish needs --tars-dir (the parts' tars)")
    parts = []
    for p in MODELS[model]["parts"]:
        found = sorted(parts_dir.rglob(f"part-{p}.json"))       # the workflow's artifacts land in sub-folders
        if len(found) != 1:
            raise SystemExit(f"part {p} of {model} {run}: {len(found)} part-{p}.json files in {parts_dir}")
        f = found[0]
        j = json.loads(f.read_text(encoding="utf-8"))
        if j["model"] != model or j["run"] != run:
            raise SystemExit(f"{f} is {j['model']} {j['run']}, not {model} {run}")
        parts.append(j)
    steps = parts[0]["steps"]
    if any(j["steps"] != steps for j in parts):
        raise SystemExit("the parts were built for different steps")
    # a view x chart in several parts = a MERGE model's hour ranges: its hours (and their accumulation hours) are
    # joined; an hour drawn twice is an error, except for a static chart (every part draws it at step 0)
    views, sizes, charts, chunks = [], {}, {}, []
    hours: dict[tuple[str, str], dict[int, int | None]] = {}
    part_chunks: dict[tuple[str, str], list[dict]] = {}
    for j in parts:
        views += [v for v in j["views"] if v not in views]
        sizes.update(j["sizes"])
        for k in j["chunks"]:
            part_chunks.setdefault((k["view"], k["chart"]), []).append(k)
        for c, m in j["charts"].items():
            have = charts.setdefault(c, {"steps": {}})
            for v, hs in m["steps"].items():
                if not merge and (v, c) in hours:
                    raise SystemExit(f"{v}/{c} is in two parts")
                acc = m.get("acc", {}).get(v)
                got = hours.setdefault((v, c), {})
                for i, h in enumerate(hs):
                    if h in got and not m.get("static"):
                        raise SystemExit(f"{v}/{c} +{h} h is in two parts")
                    got[h] = acc[i] if acc else None
            for k in ("thresholds", "static"):
                if k in m:
                    have[k] = m[k]
    for (v, c), got in hours.items():
        hs = sorted(got)
        charts[c]["steps"][v] = hs
        if any(got[h] is not None for h in hs):
            if any(got[h] is None for h in hs):
                raise SystemExit(f"{v}/{c}: accumulation hours on some steps only")
            charts[c].setdefault("acc", {})[v] = [got[h] for h in hs]
    if merge:
        chunks, n_files, n_bytes, n_thumbs = merge_tars(model, run, part_chunks,
                                                        {c for c, m in charts.items() if m.get("static")}, tars_dir, out)
    else:
        chunks = [k for ks in part_chunks.values() for k in ks]
        n_files, n_bytes = sum(j["files"] for j in parts), sum(j["bytes"] for j in parts)
        n_thumbs = sum(j["thumbs"]["bytes"] for j in parts)
    if MODELS[model]["gen"] == "ukmo":          # the views in their usual order (a part lists them as its generator does)
        views.sort(key=UKMO_VIEWS.index)
    gaps = holes(model, views, charts, steps)
    if gaps:
        raise SystemExit(f"{model} {run} has holes, not published:\n  " + "\n  ".join(gaps[:40]))
    ymd, cc = run[:8], run[8:]
    latest = {
        "format": FORMAT,
        "model": model,
        "run": run,
        "init": f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}T{cc}:00Z",
        "generated": max(j["generated"] for j in parts),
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
    ap.add_argument("--part", default="", help="one of the model's parts (sources.MODELS; default: its first)")
    ap.add_argument("--steps", default="", help="comma-separated hours for a quick test (default: every step)")
    ap.add_argument("--out", default="out")
    ap.add_argument("--workers", type=int, default=0, help="generator workers (default: its own RAM-aware count)")
    ap.add_argument("--from-work", default="", help="test: adopt an existing generator output folder, draw nothing")
    a = ap.parse_args(argv)
    run = _run_arg(a.model, a.run)
    part = a.part or next(iter(MODELS[a.model]["parts"]))
    if part not in MODELS[a.model]["parts"]:
        raise SystemExit(f"{a.model} parts: {list(MODELS[a.model]['parts'])}")
    steps = sorted({int(s) for s in a.steps.split(",") if s.strip()}) if a.steps else None
    if steps:
        bad = [s for s in steps if s not in all_steps(a.model)]
        if bad:
            raise SystemExit(f"not a step of {a.model}: {bad}")
    build(a.model, run, part, Path(a.out), steps, a.workers or None, Path(a.from_work) if a.from_work else None)


def main_publish(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="charts publish")
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--run", required=True)
    ap.add_argument("--parts-dir", required=True, help="a folder holding (at any depth) every part-<part>.json of the run")
    ap.add_argument("--tars-dir", default="", help="MERGE models: a folder holding (at any depth) the parts' tars")
    ap.add_argument("--out", default="out")
    a = ap.parse_args(argv)
    publish(a.model, _run_arg(a.model, a.run), Path(a.parts_dir), Path(a.out), Path(a.tars_dir) if a.tars_dir else None)
