#!/usr/bin/env python3
"""
Logos, Unified Chrome, Edge-Aligned Colorbars, City & Mountain Labels,
Collision-Free Contour & H/L Placement, Two-Tier Wind Arrows & Atomic Image Saving
for Meteokav.gr Europe Maps.
"""

import datetime as dt
import math
import os
import threading
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
from matplotlib.collections import LineCollection, PolyCollection
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.text import Text
import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter, minimum_filter

from .grid import BaseEuropeProjector, FIG_DPI, LOGO_PATH, SQLOGO_PATH
from .palettes import (
    ARCTIC_POLAR_CITIES,
    ARCTIC_POLAR_MOUNTAINS,
    EURO_ATLANTIC_CITIES,
    EURO_ATLANTIC_MOUNTAINS,
    EUROPE_CITIES,
    EUROPE_MOUNTAINS,
    GREECE_CITIES,
    GREECE_MOUNTAINS,
)

SUPPORTED_IMG_FORMATS = ("png8", "png", "webp", "webp_lossless")


def image_ext_for_format(img_format: str) -> str:
    if img_format in ("webp", "webp_lossless"):
        return ".webp"
    return ".png"


# ---------------------------------------------------------------------------
# Logos & Renderer Utilities
# ---------------------------------------------------------------------------
def load_contrasted_logo(path: Path, neutral_gamma: float = 4.5) -> np.ndarray:
    im = Image.open(path).convert("RGBA")
    bbox = im.getbbox()
    if bbox:
        im = im.crop(bbox)
    arr = np.array(im, dtype=np.float32)
    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3:4]
    mx = rgb.max(axis=2)
    mn = rgb.min(axis=2)
    sat = np.where(mx > 0.0, (mx - mn) / np.maximum(mx, 1.0), 0.0)
    w_vivid = np.clip((sat - 0.35) / 0.15, 0.0, 1.0)[:, :, None]
    norm = np.clip(rgb / 255.0, 0.0, 1.0)
    dark_neutral = np.power(norm, neutral_gamma) * 255.0
    rich_vivid = np.power(norm, 1.15) * 255.0
    out_rgb = np.clip((1.0 - w_vivid) * dark_neutral + w_vivid * rich_vivid, 0.0, 255.0)
    return np.concatenate([out_rgb, alpha], axis=2).astype(np.uint8)


class MapTemplateCache:
    def __init__(self) -> None:
        self.sqlogo = np.array(Image.open(SQLOGO_PATH).convert("RGBA"))
        self.logo = load_contrasted_logo(LOGO_PATH)


def _get_agg_renderer(fig, ax):
    """Return Agg renderer without triggering a full figure rasterization unless needed."""
    ax.apply_aspect()
    try:
        renderer = fig.canvas.get_renderer()
        if renderer is not None:
            return renderer
    except Exception:
        pass
    fig.canvas.draw()
    return fig.canvas.get_renderer()


def _boxes_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return not (a[1] < b[0] or a[0] > b[1] or a[3] < b[2] or a[2] > b[3])


def _box_overlap_area(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    dx = min(a[1], b[1]) - max(a[0], b[0])
    dy = min(a[3], b[3]) - max(a[2], b[2])
    if dx <= 0.0 or dy <= 0.0:
        return 0.0
    return dx * dy


def _text_window_box(
    txt_obj, renderer, px_per_pt: float, pad_px: float = 0.0,
) -> tuple[float, float, float, float]:
    """Return rendered window box of `txt_obj`, taking union of stroked glyph halo and bbox patch."""
    t_bb = txt_obj.get_window_extent(renderer)
    stroke_pad = max(
        (
            0.5 * float(gc["linewidth"]) * px_per_pt
            for eff in (txt_obj.get_path_effects() or ())
            for gc in (getattr(eff, "_gc", None),)
            if isinstance(gc, dict) and gc.get("linewidth")
        ),
        default=0.0,
    )
    x0 = float(t_bb.x0) - stroke_pad
    x1 = float(t_bb.x1) + stroke_pad
    y0 = float(t_bb.y0) - stroke_pad
    y1 = float(t_bb.y1) + stroke_pad
    patch = txt_obj.get_bbox_patch()
    if patch is not None:
        txt_obj.update_bbox_position_size(renderer)
        p_bb = patch.get_window_extent(renderer)
        ec = patch.get_edgecolor()
        edge_pad = 0.5 * float(patch.get_linewidth() or 0.0) * px_per_pt if (len(ec) >= 4 and ec[3] > 0.0) else 0.0
        x0 = min(x0, float(p_bb.x0) - edge_pad)
        x1 = max(x1, float(p_bb.x1) + edge_pad)
        y0 = min(y0, float(p_bb.y0) - edge_pad)
        y1 = max(y1, float(p_bb.y1) + edge_pad)
    return (x0 - pad_px, x1 + pad_px, y0 - pad_px, y1 + pad_px)


def _measure_label_rel_box(
    fig,
    renderer,
    px_per_pt: float,
    text: str,
    fontsize: float,
    fontweight: str = "bold",
    bbox_kw: dict[str, Any] | None = None,
    stroke_lw: float | None = None,
    pad_px: float = 0.0,
    va: str = "center",
) -> tuple[float, float, float, float]:
    """Measure exact signed pixel offsets `(dx0, dx1, dy0, dy1)` around `(0, 0)` for a centered label."""
    t = Text(0.0, 0.0, text, fontsize=fontsize, fontweight=fontweight, ha="center", va=va, bbox=bbox_kw)
    t.set_figure(fig)
    t_bb = t.get_window_extent(renderer)
    stroke_pad = 0.5 * float(stroke_lw) * px_per_pt if stroke_lw else 0.0
    x0 = float(t_bb.x0) - stroke_pad
    x1 = float(t_bb.x1) + stroke_pad
    y0 = float(t_bb.y0) - stroke_pad
    y1 = float(t_bb.y1) + stroke_pad
    if bbox_kw is not None:
        patch = t.get_bbox_patch()
        if patch is not None:
            t.update_bbox_position_size(renderer)
            p_bb = patch.get_window_extent(renderer)
            ec = patch.get_edgecolor()
            edge_pad = 0.5 * float(patch.get_linewidth() or 0.0) * px_per_pt if (len(ec) >= 4 and ec[3] > 0.0) else 0.0
            x0 = min(x0, float(p_bb.x0) - edge_pad)
            x1 = max(x1, float(p_bb.x1) + edge_pad)
            y0 = min(y0, float(p_bb.y0) - edge_pad)
            y1 = max(y1, float(p_bb.y1) + edge_pad)
    return (x0 - pad_px, x1 + pad_px, y0 - pad_px, y1 + pad_px)


def _format_contour_level(lev: Any, fmt: Any, levels: Any = None) -> str:
    if isinstance(lev, str):
        return lev
    if isinstance(lev, (int, float, np.number)) and float(lev) == 0.0:
        lev = 0.0
    if isinstance(fmt, dict):
        if lev in fmt:
            return str(fmt[lev])
        flev = float(lev)
        for k, v in fmt.items():
            try:
                if math.isclose(float(k), flev, rel_tol=0.0, abs_tol=1e-6):
                    return str(v)
            except (TypeError, ValueError):
                continue
        return f"{flev:g}"
    if callable(getattr(fmt, "format_ticks", None)):
        return str(fmt.format_ticks([*levels, lev] if levels is not None else [lev])[-1])
    if callable(fmt):
        return str(fmt(lev))
    return str(fmt % lev)


def _collect_obstacle_boxes(
    fig, ax, proj: BaseEuropeProjector, pad_px: float = 5.0, exact_badges: bool = False,
) -> list[tuple[float, float, float, float]]:
    renderer = _get_agg_renderer(fig, ax)
    ax_bb = ax.bbox
    w_px, h_px = max(1.0, float(ax_bb.width)), max(1.0, float(ax_bb.height))
    px_per_pt = fig.dpi / 72.0

    obs_boxes: list[tuple[float, float, float, float]] = []
    has_tl = has_bl = has_br = False
    for txt_obj in ax.texts:
        if not txt_obj.get_visible() or not txt_obj.get_text():
            continue
        is_badge = float(txt_obj.get_zorder()) >= 15.0
        box = _text_window_box(
            txt_obj, renderer, px_per_pt, pad_px=(pad_px + 2.0) if (exact_badges and is_badge) else pad_px,
        )
        obs_boxes.append(box)
        if exact_badges and is_badge:
            if box[0] < ax_bb.x0 + 0.35 * w_px and box[3] > ax_bb.y0 + 0.85 * h_px:
                has_tl = True
            if box[0] < ax_bb.x0 + 0.35 * w_px and box[2] < ax_bb.y0 + 0.15 * h_px:
                has_bl = True
            if box[1] > ax_bb.x0 + 0.55 * w_px and box[2] < ax_bb.y0 + 0.15 * h_px:
                has_br = True

    if not exact_badges or not has_tl:
        obs_boxes.append((ax_bb.x0, ax_bb.x0 + 0.30 * w_px, ax_bb.y0 + 0.89 * h_px, ax_bb.y1))
    if not exact_badges or not has_bl:
        obs_boxes.append((ax_bb.x0, ax_bb.x0 + 0.22 * w_px, ax_bb.y0, ax_bb.y0 + 0.11 * h_px))
    if proj.view_name in ("greece_zoom", "arctic_polar") and (not exact_badges or not has_br):
        obs_boxes.append((ax_bb.x0 + 0.56 * w_px, ax_bb.x1, ax_bb.y0, ax_bb.y0 + 0.11 * h_px))

    for ln in ax.lines:
        xd, yd = ln.get_xdata(), ln.get_ydata()
        if len(xd) == 1:
            cx, cy = ax.transData.transform((float(xd[0]), float(yd[0])))
            r = 0.5 * (float(ln.get_markersize()) + float(ln.get_markeredgewidth() or 0.0)) * px_per_pt + pad_px
            obs_boxes.append((cx - r, cx + r, cy - r, cy + r))

    return obs_boxes


def _display_gradient_mag(ax, proj: BaseEuropeProjector, field: np.ndarray) -> np.ndarray:
    """Return |grad(field)| in field units per display pixel for contour-crowding scoring."""
    ax_bb = ax.bbox
    px_per_x = max(float(ax_bb.width) / max(proj.x_max - proj.x_min, 1e-9), 1e-9)
    px_per_y = max(float(ax_bb.height) / max(proj.y_max - proj.y_min, 1e-9), 1e-9)
    dx_px = max(abs(float(proj.x_1d[1] - proj.x_1d[0])) * px_per_x, 1e-4)
    dy_px = max(abs(float(proj.y_1d[1] - proj.y_1d[0])) * px_per_y, 1e-4)
    gy, gx = np.gradient(field.astype(np.float64), dy_px, dx_px)
    return np.hypot(gx, gy).astype(np.float32)


def _fmt_int_deg(v: float) -> str:
    iv = int(round(v))
    return "0°" if iv == 0 else f"{iv}°"


def _spot_and_arrow_grids(proj: BaseEuropeProjector) -> tuple[int, int, int, int, int]:
    """Return symmetrically centered (stride, spot_off_x, spot_off_y, arrow_off_x, arrow_off_y)."""
    if proj.view_name == "greece_zoom":
        return 28, 20, 24, 6, 10
    return 18, 19, 21, 10, 12


# ---------------------------------------------------------------------------
# Contour Labels & Pressure Centers
# ---------------------------------------------------------------------------
def _place_clean_clabels(
    ax,
    proj: BaseEuropeProjector,
    cs,
    fmt: Any = "%d",
    fontsize: float = 7.2,
    color: str = "white",
    stroke_color: str = "black",
    inline: bool = False,
    inline_spacing: float = 4.0,
    min_tot_px: float = 65.0,
    min_sep_px: float = 54.0,
    same_seg_sep_px: float = 150.0,
    long_seg_px: float = 420.0,
    max_per_seg: int = 2,
    box_pill: bool = False,
    stroke_lw: float | None = 2.3,
    zorder: int = 12,
    char_count: int = 4,
    smart_place: bool = False,
    min_closed_px: float = 0.0,
    same_level_sep_px: float = 0.0,
    grad_field: np.ndarray | None = None,
    contour_step: float | None = None,
    exact_badges: bool = False,
) -> list:
    """
    Place upright contour labels along unobstructed interior curve points away from edges, badges, cities, and H/L.
    Contour paths are never sliced (even if `inline=True` is passed) so closed and steep contours stay continuous.
    """
    del inline, inline_spacing, char_count
    fig = ax.figure
    renderer = _get_agg_renderer(fig, ax)
    obs_boxes = _collect_obstacle_boxes(fig, ax, proj, pad_px=3.0, exact_badges=exact_badges)
    ax_bb = ax.bbox
    px_per_pt = fig.dpi / 72.0
    inv = ax.transData.inverted()
    label_va = "center_baseline" if smart_place else "center"
    dx_data = abs(float(proj.x_1d[1] - proj.x_1d[0])) if proj.grid_nx > 1 else 1.0
    dy_data = abs(float(proj.y_1d[1] - proj.y_1d[0])) if proj.grid_ny > 1 else 1.0

    if box_pill:
        bbox_kw: dict[str, Any] | None = dict(
            boxstyle="round,pad=0.18", facecolor="#ffffff", edgecolor="#475569", linewidth=0.55, alpha=0.92,
        )
        path_effects = None
        eff_stroke_lw: float | None = None
    elif stroke_lw is None:
        bbox_kw = None
        path_effects = None
        eff_stroke_lw = None
    else:
        bbox_kw = None
        path_effects = [pe.withStroke(linewidth=stroke_lw, foreground=stroke_color)]
        eff_stroke_lw = float(stroke_lw)

    size_cache: dict[str, tuple[float, float, float, float]] = {}
    placements: list[tuple[float, float, str]] = []
    placed_boxes: list[tuple[float, float, float, float, float, float]] = []
    placed_by_level: dict[str, list[tuple[float, float]]] = {}

    def _clear_pt(
        px: float,
        py: float,
        rel_box: tuple[float, float, float, float],
        seg_pts: list[tuple[float, float]],
    ) -> tuple[float, float, float, float] | None:
        box = (px + rel_box[0], px + rel_box[1], py + rel_box[2], py + rel_box[3])
        if box[0] < ax_bb.x0 + 12.0 or box[1] > ax_bb.x1 - 12.0 or box[2] < ax_bb.y0 + 12.0 or box[3] > ax_bb.y1 - 12.0:
            return None
        if proj.view_name == "arctic_polar":
            corners = inv.transform([(box[0], box[2]), (box[0], box[3]), (box[1], box[2]), (box[1], box[3])])
            if any(math.hypot(float(cx), float(cy)) > 0.975 for cx, cy in corners):
                return None
        if any(_boxes_overlap(box, ob) for ob in obs_boxes):
            return None
        if any(math.hypot(px - sx, py - sy) < same_seg_sep_px for sx, sy in seg_pts):
            return None
        for bx0, bx1, by0, by1, qx, qy in placed_boxes:
            if _boxes_overlap(box, (bx0, bx1, by0, by1)) or math.hypot(px - qx, py - qy) < min_sep_px:
                return None
        return box

    cand_fracs = (0.50, 0.36, 0.64, 0.24, 0.76, 0.14, 0.86, 0.43, 0.57, 0.30, 0.70, 0.19, 0.81, 0.06, 0.94)
    for lev, segs in zip(cs.levels, cs.allsegs):
        lbl_str = _format_contour_level(lev, fmt, cs.levels)
        if not lbl_str:
            continue
        rel_box = size_cache.get(lbl_str)
        if rel_box is None:
            rel_box = _measure_label_rel_box(
                fig, renderer, px_per_pt, lbl_str, fontsize=fontsize, fontweight="bold",
                bbox_kw=bbox_kw, stroke_lw=eff_stroke_lw, pad_px=3.0, va=label_va,
            )
            size_cache[lbl_str] = rel_box
        lbl_w = rel_box[1] - rel_box[0]
        lbl_h = rel_box[3] - rel_box[2]
        for seg in segs:
            if len(seg) < 4:
                continue
            disp = ax.transData.transform(seg)
            dl = np.hypot(np.diff(disp[:, 0]), np.diff(disp[:, 1]))
            cum = np.concatenate([[0.0], np.cumsum(dl)])
            tot = float(cum[-1])
            if tot < min_tot_px:
                continue
            n_want = max_per_seg if (max_per_seg > 1 and tot > long_seg_px) else 1
            seg_pts: list[tuple[float, float]] = []

            if not smart_place:
                for fr in cand_fracs:
                    s_target = fr * tot
                    idx = min(len(disp) - 2, max(0, int(np.searchsorted(cum, s_target, side="right")) - 1))
                    seg_dl = float(dl[idx])
                    if seg_dl > 1e-9:
                        t_frac = (s_target - float(cum[idx])) / seg_dl
                        px = float(disp[idx, 0] + t_frac * (disp[idx + 1, 0] - disp[idx, 0]))
                        py = float(disp[idx, 1] + t_frac * (disp[idx + 1, 1] - disp[idx, 1]))
                    else:
                        px, py = float(disp[idx, 0]), float(disp[idx, 1])
                    box = _clear_pt(px, py, rel_box, seg_pts)
                    if box is not None:
                        seg_pts.append((px, py))
                        placed_boxes.append((box[0], box[1], box[2], box[3], px, py))
                        xd, yd = inv.transform((px, py))
                        placements.append((float(xd), float(yd), lbl_str))
                        if len(seg_pts) >= n_want:
                            break
                continue

            is_closed = math.hypot(float(disp[0, 0] - disp[-1, 0]), float(disp[0, 1] - disp[-1, 1])) < 2.0
            if is_closed and min_closed_px > 0.0:
                span_x = float(disp[:, 0].max() - disp[:, 0].min())
                span_y = float(disp[:, 1].max() - disp[:, 1].min())
                if tot < min_closed_px or (span_x < 0.85 * lbl_w and span_y < 1.15 * lbl_h):
                    continue

            def _interp_disp(s_val: float) -> tuple[float, float]:
                s_use = (s_val % tot) if (is_closed and tot > 1e-9) else min(tot, max(0.0, s_val))
                idx = min(len(disp) - 2, max(0, int(np.searchsorted(cum, s_use, side="right")) - 1))
                seg_dl = float(dl[idx])
                if seg_dl > 1e-9:
                    tf = (s_use - float(cum[idx])) / seg_dl
                    return (
                        float(disp[idx, 0] + tf * (disp[idx + 1, 0] - disp[idx, 0])),
                        float(disp[idx, 1] + tf * (disp[idx + 1, 1] - disp[idx, 1])),
                    )
                return float(disp[idx, 0]), float(disp[idx, 1])

            n_cand = max(16, min(64, int(round(tot / 20.0))))
            fr_grid = np.linspace(0.0, 1.0, n_cand, endpoint=False) if is_closed else np.linspace(0.06, 0.94, n_cand)
            hc = max(8.0, 0.48 * lbl_w)
            scored_cands: list[tuple[float, float, float, float, tuple[float, float, float, float], float, float]] = []
            for fr in fr_grid:
                fr_f = float(fr)
                s_pos = fr_f * tot
                px, py = _interp_disp(s_pos)
                if not is_closed and (s_pos < hc or tot - s_pos < hc):
                    xm, ym = _interp_disp(max(0.0, s_pos - 0.5 * hc))
                    xp, yp = _interp_disp(min(tot, s_pos + 0.5 * hc))
                else:
                    xm, ym = _interp_disp(s_pos - hc)
                    xp, yp = _interp_disp(s_pos + hc)
                tang_dx, tang_dy = xp - xm, yp - ym
                tang_len = math.hypot(tang_dx, tang_dy)
                slope_pen = 2.2 * (abs(tang_dy) / tang_len) if tang_len > 1e-6 else 2.2
                vmx, vmy = px - xm, py - ym
                vpx, vpy = xp - px, yp - py
                lm, lp = math.hypot(vmx, vmy), math.hypot(vpx, vpy)
                if lm > 1e-6 and lp > 1e-6:
                    cos_t = max(-1.0, min(1.0, (vmx * vpx + vmy * vpy) / (lm * lp)))
                    turn_rad = math.acos(cos_t)
                else:
                    turn_rad = 0.0
                if turn_rad > 1.8:
                    continue
                curv_pen = 3.0 * turn_rad

                box = (px + rel_box[0], px + rel_box[1], py + rel_box[2], py + rel_box[3])
                edge_d = min(box[0] - ax_bb.x0, ax_bb.x1 - box[1], box[2] - ax_bb.y0, ax_bb.y1 - box[3])
                edge_pen = 1.5 * max(0.0, 1.0 - edge_d / 55.0)
                bal_pen = 0.0 if is_closed else 0.6 * abs(fr_f - 0.5)

                xd, yd = inv.transform((px, py))
                crowd_pen = 0.0
                if grad_field is not None and contour_step is not None:
                    g_ix = int(np.clip(round((float(xd) - float(proj.x_1d[0])) / dx_data), 0, proj.grid_nx - 1))
                    g_iy = int(np.clip(round((float(yd) - float(proj.y_1d[0])) / dy_data), 0, proj.grid_ny - 1))
                    g_px = float(grad_field[g_iy, g_ix])
                    nbr_dist_px = float(contour_step) / max(g_px, 1e-6)
                    if nbr_dist_px < 1.85 * lbl_h:
                        crowd_pen = 6.0 * ((1.85 * lbl_h) / max(nbr_dist_px, 2.0) - 1.0)

                score = slope_pen + curv_pen + crowd_pen + edge_pen + bal_pen
                scored_cands.append((score, px, py, s_pos, box, float(xd), float(yd)))

            scored_cands.sort(key=lambda it: it[0])
            lvl_pts = placed_by_level.setdefault(lbl_str, [])
            for _, px, py, s_pos, _, xd, yd in scored_cands:
                box = _clear_pt(px, py, rel_box, seg_pts)
                if box is None:
                    continue
                if same_level_sep_px > 0.0 and any(math.hypot(px - lx, py - ly) < same_level_sep_px for lx, ly in lvl_pts):
                    continue
                if is_closed and seg_pts:
                    if any(math.hypot(px - sx, py - sy) < max(same_seg_sep_px, same_level_sep_px) for sx, sy in seg_pts):
                        continue
                elif same_level_sep_px > 0.0 and any(math.hypot(px - sx, py - sy) < same_level_sep_px for sx, sy in seg_pts):
                    continue
                seg_pts.append((px, py))
                lvl_pts.append((px, py))
                placed_boxes.append((box[0], box[1], box[2], box[3], px, py))
                placements.append((xd, yd, lbl_str))
                if len(seg_pts) >= n_want:
                    break

    texts: list = []
    for xd, yd, lbl_str in placements:
        kw: dict[str, Any] = dict(
            fontsize=fontsize, fontweight="bold", color=color,
            ha="center", va=label_va, rotation=0, zorder=zorder, clip_on=True,
        )
        if bbox_kw is not None:
            kw["bbox"] = bbox_kw
        if path_effects is not None:
            kw["path_effects"] = path_effects
        texts.append(ax.text(xd, yd, lbl_str, **kw))
    return texts


def _find_centers(
    field: np.ndarray, kind: str, threshold: float, nbr: int, prominence: float,
    min_sep_cells: float, margin_x: int, margin_y: int, nx: int, ny: int,
) -> list[tuple[int, int, float]]:
    from scipy.ndimage import gaussian_filter

    valid = np.isfinite(field)
    if not np.any(valid):
        return []
    if np.all(valid):
        work = field
        env = gaussian_filter(field, sigma=nbr / 2.0)
    else:
        work = np.where(valid, field, -1e9 if kind == "max" else 1e9)
        wgt = gaussian_filter(valid.astype(np.float32), sigma=nbr / 2.0)
        num = gaussian_filter(np.where(valid, field, 0.0), sigma=nbr / 2.0)
        env = num / np.maximum(wgt, 1e-6)

    if kind == "max":
        loc = valid & (maximum_filter(work, size=nbr) == work) & (work >= threshold)
        prom_ok = (work - env) >= prominence
    else:
        loc = valid & (minimum_filter(work, size=nbr) == work) & (work <= threshold)
        prom_ok = (env - work) >= prominence
    ys, xs = np.where(loc & prom_ok)
    cands = [
        (iy, ix, float(field[iy, ix]))
        for iy, ix in zip(ys, xs)
        if margin_x <= ix < nx - margin_x and margin_y <= iy < ny - margin_y
    ]
    cands.sort(key=lambda c: -c[2] if kind == "max" else c[2])
    kept: list[tuple[int, int, float]] = []
    for c in cands:
        if all(math.hypot(c[0] - k[0], c[1] - k[1]) >= min_sep_cells for k in kept):
            kept.append(c)
    return kept


def _consistent_hl_value(s_ext: float, kind: str, step: int) -> int:
    """Round extreme to integer hPa without crossing an undrawn enclosing isobar for step >= 2."""
    val = int(round(s_ext))
    if step <= 1:
        return val
    if kind == "max":
        if val > math.floor(s_ext) and val % step == 0:
            val = int(math.floor(s_ext))
        val = max(val, (int(math.floor(s_ext)) // step) * step)
    else:
        if val < math.ceil(s_ext) and val % step == 0:
            val = int(math.ceil(s_ext))
        val = min(val, int(math.ceil(s_ext / step)) * step)
    return val


def _snap_and_refine_center(
    field: np.ndarray, iy: int, ix: int, kind: str, snap_px: int, margin_x: int, margin_y: int,
) -> tuple[int, int, float, float]:
    """Snap detected center onto local extremum of contoured field with 3-point sub-grid parabolic fit."""
    ny, nx = field.shape
    for r in (snap_px, max(2, snap_px // 2)):
        y0, y1 = max(margin_y, iy - r), min(ny - margin_y, iy + r + 1)
        x0, x1 = max(margin_x, ix - r), min(nx - margin_x, ix + r + 1)
        if y1 <= y0 or x1 <= x0:
            continue
        sub = field[y0:y1, x0:x1]
        if not np.any(np.isfinite(sub)):
            continue
        sy, sx = np.unravel_index(int(np.nanargmax(sub) if kind == "max" else np.nanargmin(sub)), sub.shape)
        if 0 < sy < sub.shape[0] - 1 and 0 < sx < sub.shape[1] - 1 and np.isfinite(sub[sy, sx]):
            iy, ix = y0 + sy, x0 + sx
            break
    fx, fy = float(ix), float(iy)
    if 1 <= ix < nx - 1:
        fm, f0, fp = float(field[iy, ix - 1]), float(field[iy, ix]), float(field[iy, ix + 1])
        if math.isfinite(fm) and math.isfinite(f0) and math.isfinite(fp):
            denom = fm - 2.0 * f0 + fp
            if (kind == "max" and denom < -1e-9) or (kind == "min" and denom > 1e-9):
                fx += max(-0.5, min(0.5, 0.5 * (fm - fp) / denom))
    if 1 <= iy < ny - 1:
        fm, f0, fp = float(field[iy - 1, ix]), float(field[iy, ix]), float(field[iy + 1, ix])
        if math.isfinite(fm) and math.isfinite(f0) and math.isfinite(fp):
            denom = fm - 2.0 * f0 + fp
            if (kind == "max" and denom < -1e-9) or (kind == "min" and denom > 1e-9):
                fy += max(-0.5, min(0.5, 0.5 * (fm - fp) / denom))
    return iy, ix, fx, fy


def _place_hl_markers(
    ax,
    proj: BaseEuropeProjector,
    det: np.ndarray,
    src: np.ndarray,
    specs: tuple[tuple[str, str, str, str, float, float], ...],
    r_px: int,
    letter_fs: float,
    val_fs: float,
    nbr: int,
    min_sep: float,
    margin_x: int,
    margin_y: int,
    limit_per_kind: int | None = None,
    disc_mask: np.ndarray | None = None,
) -> None:
    """Place collision-nudged H/L markers and central value badges for MSLP or Z10 fields."""
    stroke_w = [pe.withStroke(linewidth=2.6, foreground="white")]
    val_bbox_kw = dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88)
    fig = ax.figure
    renderer = _get_agg_renderer(fig, ax)
    obs_boxes = _collect_obstacle_boxes(fig, ax, proj, pad_px=3.0)
    ax_bb = ax.bbox
    px_per_pt = fig.dpi / 72.0
    inv_data = ax.transData.inverted()
    dpi_scale = px_per_pt / (200.0 / 72.0)

    nudge_offsets_px: list[tuple[float, float]] = [(0.0, 0.0)]
    for r_base in (16.0, 26.0, 38.0, 50.0, 64.0, 78.0):
        rn = r_base * dpi_scale
        dn = 0.72 * rn
        nudge_offsets_px.extend([
            (0.0, rn), (0.0, -rn), (rn, 0.0), (-rn, 0.0),
            (dn, dn), (-dn, dn), (dn, -dn), (-dn, -dn),
        ])

    def _in_bounds(box: tuple[float, float, float, float]) -> bool:
        if box[0] < ax_bb.x0 + 8.0 or box[1] > ax_bb.x1 - 8.0 or box[2] < ax_bb.y0 + 8.0 or box[3] > ax_bb.y1 - 8.0:
            return False
        if disc_mask is not None:
            corners = inv_data.transform([(box[0], box[2]), (box[0], box[3]), (box[1], box[2]), (box[1], box[3])])
            if any(math.hypot(float(cx), float(cy)) > 0.96 for cx, cy in corners):
                return False
        return True

    hl_size_cache: dict[tuple[str, float, bool], tuple[float, float, float, float]] = {}

    for kind, letter, c_main, c_val, thr, prom in specs:
        centers = _find_centers(
            det, kind, thr, nbr, prominence=prom,
            min_sep_cells=min_sep, margin_x=margin_x,
            margin_y=margin_y, nx=proj.grid_nx, ny=proj.grid_ny,
        )
        l_rel = hl_size_cache.get((letter, letter_fs, False))
        if l_rel is None:
            l_rel = _measure_label_rel_box(
                fig, renderer, px_per_pt, letter, fontsize=letter_fs, fontweight="bold",
                bbox_kw=None, stroke_lw=2.6, pad_px=2.0,
            )
            hl_size_cache[(letter, letter_fs, False)] = l_rel

        placed_kind = 0
        for iy, ix, _ in centers:
            if disc_mask is not None and not disc_mask[iy, ix]:
                continue
            x_pos = float(proj.x_1d[ix])
            y_pos = float(proj.y_1d[iy])
            if disc_mask is not None and math.hypot(x_pos, y_pos) > 0.88:
                continue

            y0_w = max(0, iy - r_px)
            y1_w = min(proj.grid_ny, iy + r_px + 1)
            x0_w = max(0, ix - r_px)
            x1_w = min(proj.grid_nx, ix + r_px + 1)
            patch_arr = src[y0_w:y1_w, x0_w:x1_w]
            raw_ext = float(np.nanmax(patch_arr) if kind == "max" else np.nanmin(patch_arr))
            val = int(round(raw_ext))
            val_str = f"{val}"

            v_rel = hl_size_cache.get((val_str, val_fs, True))
            if v_rel is None:
                v_rel = _measure_label_rel_box(
                    fig, renderer, px_per_pt, val_str, fontsize=val_fs, fontweight="bold",
                    bbox_kw=val_bbox_kw, stroke_lw=2.6, pad_px=2.0,
                )
                hl_size_cache[(val_str, val_fs, True)] = v_rel

            cx0, cy0 = ax.transData.transform((x_pos, y_pos))
            dy_l_px = float(ax.transData.transform((x_pos, y_pos + proj.hl_dy_letter))[1] - cy0)
            dy_v_px = float(ax.transData.transform((x_pos, y_pos + proj.hl_dy_val))[1] - cy0)

            chosen: tuple[float, float, tuple[float, float, float, float], tuple[float, float, float, float]] | None = None
            pass2_cand: tuple[float, float, tuple[float, float, float, float], tuple[float, float, float, float]] | None = None
            pass3_best: tuple[float, float, float, float, tuple[float, float, float, float], tuple[float, float, float, float]] | None = None

            for dx_px, dy_px in nudge_offsets_px:
                cx = cx0 + dx_px
                cy = cy0 + dy_px
                ly = cy + dy_l_px
                vy = cy + dy_v_px
                lb = (cx + l_rel[0], cx + l_rel[1], ly + l_rel[2], ly + l_rel[3])
                vb = (cx + v_rel[0], cx + v_rel[1], vy + v_rel[2], vy + v_rel[3])
                if not (_in_bounds(lb) and _in_bounds(vb)):
                    continue
                ub = (min(lb[0], vb[0]), max(lb[1], vb[1]), min(lb[2], vb[2]), max(lb[3], vb[3]))
                if _in_bounds(ub) and not any(_boxes_overlap(ub, ob) for ob in obs_boxes):
                    chosen = (cx, cy, lb, vb)
                    break
                if pass2_cand is None and not any(_boxes_overlap(lb, ob) or _boxes_overlap(vb, ob) for ob in obs_boxes):
                    pass2_cand = (cx, cy, lb, vb)
                ov_area = sum(_box_overlap_area(lb, ob) + _box_overlap_area(vb, ob) for ob in obs_boxes)
                dist = math.hypot(dx_px, dy_px)
                if pass3_best is None or (ov_area, dist) < (pass3_best[0], pass3_best[1]):
                    pass3_best = (ov_area, dist, cx, cy, lb, vb)

            if chosen is None:
                if pass2_cand is not None:
                    chosen = pass2_cand
                elif pass3_best is not None:
                    chosen = (pass3_best[2], pass3_best[3], pass3_best[4], pass3_best[5])

            if chosen is not None:
                cx, cy, chosen_lb, chosen_vb = chosen
                xd, yd = inv_data.transform((cx, cy))
                chosen_x, chosen_y = float(xd), float(yd)
                obs_boxes.append((chosen_lb[0] - 1.0, chosen_lb[1] + 1.0, chosen_lb[2] - 1.0, chosen_lb[3] + 1.0))
                obs_boxes.append((chosen_vb[0] - 1.0, chosen_vb[1] + 1.0, chosen_vb[2] - 1.0, chosen_vb[3] + 1.0))
            else:
                chosen_x, chosen_y = x_pos, y_pos

            ax.text(
                chosen_x, chosen_y + proj.hl_dy_letter, letter, color=c_main, fontsize=letter_fs, fontweight="bold",
                ha="center", va="center", path_effects=stroke_w, zorder=13,
            )
            ax.text(
                chosen_x, chosen_y + proj.hl_dy_val, val_str, color=c_val, fontsize=val_fs, fontweight="bold",
                ha="center", va="center", path_effects=stroke_w,
                bbox=val_bbox_kw,
                zorder=13,
            )
            placed_kind += 1
            if limit_per_kind is not None and placed_kind >= limit_per_kind:
                break


def draw_pressure_centers(
    ax, proj: BaseEuropeProjector, mslp_smooth: np.ndarray, mslp_raw: np.ndarray | None = None,
) -> None:
    """Pin exact Low center cross markers with isobar-consistent values and collision-nudged H/L labels."""
    del mslp_raw
    is_synoptic = proj.view_name in ("euro_atlantic", "europe_zoom")
    det = proj.smooth_for_contours(mslp_smooth, smooth_km=24.0 if is_synoptic else 18.0)
    snap_px = max(3, int(round((75.0 if is_synoptic else 45.0) / max(proj.dx_km, 0.5))))
    stroke_w = [pe.withStroke(linewidth=2.6, foreground="white")]
    cross_stroke = [pe.withStroke(linewidth=2.8, foreground="white")]
    leader_stroke = [pe.withStroke(linewidth=2.3, foreground="white")]
    val_bbox_kw = dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88)
    letter_fs, val_fs = 12.4, 7.8

    fig = ax.figure
    renderer = _get_agg_renderer(fig, ax)
    obs_boxes = _collect_obstacle_boxes(fig, ax, proj, pad_px=2.5, exact_badges=True)
    ax_bb = ax.bbox
    px_per_pt = fig.dpi / 72.0
    inv_data = ax.transData.inverted()
    dpi_scale = px_per_pt / (200.0 / 72.0)
    dx_data = abs(float(proj.x_1d[1] - proj.x_1d[0])) if proj.grid_nx > 1 else 1.0
    dy_data = abs(float(proj.y_1d[1] - proj.y_1d[0])) if proj.grid_ny > 1 else 1.0
    cross_r_px = 4.5 * dpi_scale
    pad_hl_px = 1.8

    nudge_offsets_px: list[tuple[float, float]] = []
    for r_base in (14.0, 18.0, 22.0, 26.0, 31.0, 36.0, 42.0, 48.0, 56.0, 66.0):
        rn = r_base * dpi_scale
        for deg in range(0, 360, 22):
            ang = math.radians(deg)
            nudge_offsets_px.append((rn * math.cos(ang), rn * math.sin(ang)))

    def _in_bounds(box: tuple[float, float, float, float]) -> bool:
        return not (
            box[0] < ax_bb.x0 + 8.0 or box[1] > ax_bb.x1 - 8.0
            or box[2] < ax_bb.y0 + 8.0 or box[3] > ax_bb.y1 - 8.0
        )

    hl_size_cache: dict[tuple[str, float, bool], tuple[float, float, float, float]] = {}

    for kind, letter, c_main, c_val, thr in (
        ("max", "H", "#1d4ed8", "#1e3a8a", proj.hl_h_min),
        ("min", "L", "#dc2626", "#991b1b", proj.hl_l_max),
    ):
        centers = _find_centers(
            det, kind, thr, proj.hl_nbr, prominence=proj.hl_prominence,
            min_sep_cells=proj.hl_min_sep, margin_x=proj.hl_margin_x,
            margin_y=proj.hl_margin_y, nx=proj.grid_nx, ny=proj.grid_ny,
        )
        l_rel = hl_size_cache.get((letter, letter_fs, False))
        if l_rel is None:
            l_rel = _measure_label_rel_box(
                fig, renderer, px_per_pt, letter, fontsize=letter_fs, fontweight="bold",
                bbox_kw=None, stroke_lw=2.6, pad_px=pad_hl_px, va="center_baseline",
            )
            hl_size_cache[(letter, letter_fs, False)] = l_rel

        kept_snapped: list[tuple[int, int]] = []
        for iy_det, ix_det, _ in centers:
            iy, ix, fx, fy = _snap_and_refine_center(
                mslp_smooth, iy_det, ix_det, kind, snap_px, proj.hl_margin_x, proj.hl_margin_y,
            )
            s_ext = float(mslp_smooth[iy, ix])
            if (kind == "max" and s_ext < thr) or (kind == "min" and s_ext > thr):
                continue
            if any(math.hypot(iy - ky, ix - kx) < 0.7 * proj.hl_min_sep for ky, kx in kept_snapped):
                continue
            kept_snapped.append((iy, ix))

            val = _consistent_hl_value(s_ext, kind, int(proj.mslp_minor_step))
            val_str = f"{val}"
            v_rel = hl_size_cache.get((val_str, val_fs, True))
            if v_rel is None:
                v_rel = _measure_label_rel_box(
                    fig, renderer, px_per_pt, val_str, fontsize=val_fs, fontweight="bold",
                    bbox_kw=val_bbox_kw, stroke_lw=2.6, pad_px=pad_hl_px, va="center_baseline",
                )
                hl_size_cache[(val_str, val_fs, True)] = v_rel

            is_low = kind == "min"
            x_true = float(proj.x_1d[0]) + fx * dx_data
            y_true = float(proj.y_1d[0]) + fy * dy_data
            cx0, cy0 = ax.transData.transform((x_true, y_true))
            cross_box = (
                cx0 - cross_r_px - 1.5, cx0 + cross_r_px + 1.5,
                cy0 - cross_r_px - 1.5, cy0 + cross_r_px + 1.5,
            )

            if is_low:
                ax.plot(
                    [x_true], [y_true], marker="x", markersize=4.6, markeredgewidth=1.55,
                    color=c_main, linestyle="none", path_effects=cross_stroke, zorder=12.8, clip_on=True,
                )
                dy_l_cen = 21.0 * dpi_scale
                dy_v_cen = -20.0 * dpi_scale
                dy_l_off = 20.0 * dpi_scale
                dy_v_off = -19.0 * dpi_scale
            else:
                dy_l_cen = 14.5 * dpi_scale
                dy_v_cen = -14.5 * dpi_scale
                dy_l_off = 14.5 * dpi_scale
                dy_v_off = -14.5 * dpi_scale

            lb0 = (cx0 + l_rel[0], cx0 + l_rel[1], cy0 + dy_l_cen + l_rel[2], cy0 + dy_l_cen + l_rel[3])
            vb0 = (cx0 + v_rel[0], cx0 + v_rel[1], cy0 + dy_v_cen + v_rel[2], cy0 + dy_v_cen + v_rel[3])
            ub0 = (min(lb0[0], vb0[0]), max(lb0[1], vb0[1]), min(lb0[2], vb0[2]), max(lb0[3], vb0[3]))

            chosen: tuple[float, float, float, float, tuple[float, float, float, float], tuple[float, float, float, float], bool] | None = None
            if _in_bounds(lb0) and _in_bounds(vb0) and _in_bounds(ub0) and not any(_boxes_overlap(ub0, ob) for ob in obs_boxes):
                chosen = (cx0, cy0, dy_l_cen, dy_v_cen, lb0, vb0, False)
            else:
                all_obs = (obs_boxes + [cross_box]) if is_low else obs_boxes
                pass1_best: tuple[float, float, float, float, float, tuple[float, float, float, float], tuple[float, float, float, float]] | None = None
                pass2_best: tuple[float, float, float, float, float, tuple[float, float, float, float], tuple[float, float, float, float]] | None = None
                pass3_best: tuple[float, float, float, float, float, float, tuple[float, float, float, float], tuple[float, float, float, float]] | None = None

                for dx_px, dy_px in nudge_offsets_px:
                    cx = cx0 + dx_px
                    cy = cy0 + dy_px
                    ly = cy + dy_l_off
                    vy = cy + dy_v_off
                    lb = (cx + l_rel[0], cx + l_rel[1], ly + l_rel[2], ly + l_rel[3])
                    vb = (cx + v_rel[0], cx + v_rel[1], vy + v_rel[2], vy + v_rel[3])
                    if not (_in_bounds(lb) and _in_bounds(vb)):
                        continue
                    xd_c, yd_c = inv_data.transform((cx, cy))
                    c_ix = int(np.clip(round((float(xd_c) - float(proj.x_1d[0])) / dx_data), 0, proj.grid_nx - 1))
                    c_iy = int(np.clip(round((float(yd_c) - float(proj.y_1d[0])) / dy_data), 0, proj.grid_ny - 1))
                    dp = abs(s_ext - float(mslp_smooth[c_iy, c_ix]))
                    cost = math.hypot(dx_px, dy_px) + 22.0 * dp

                    ub = (min(lb[0], vb[0]), max(lb[1], vb[1]), min(lb[2], vb[2]), max(lb[3], vb[3]))
                    if _in_bounds(ub) and not any(_boxes_overlap(ub, ob) for ob in all_obs):
                        if pass1_best is None or cost < pass1_best[0]:
                            pass1_best = (cost, cx, cy, dy_l_off, dy_v_off, lb, vb)
                    elif not any(_boxes_overlap(lb, ob) or _boxes_overlap(vb, ob) for ob in all_obs):
                        if pass2_best is None or cost < pass2_best[0]:
                            pass2_best = (cost, cx, cy, dy_l_off, dy_v_off, lb, vb)
                    else:
                        ov_area = sum(_box_overlap_area(lb, ob) + _box_overlap_area(vb, ob) for ob in all_obs)
                        if pass3_best is None or (ov_area, cost) < (pass3_best[0], pass3_best[1]):
                            pass3_best = (ov_area, cost, cx, cy, dy_l_off, dy_v_off, lb, vb)

                picked = pass1_best or pass2_best
                if picked is not None:
                    _, cx, cy, dl_u, dv_u, lb, vb = picked
                    chosen = (cx, cy, dl_u, dv_u, lb, vb, True)
                elif pass3_best is not None:
                    _, _, cx, cy, dl_u, dv_u, lb, vb = pass3_best
                    chosen = (cx, cy, dl_u, dv_u, lb, vb, True)
                else:
                    chosen = (cx0, cy0, dy_l_cen, dy_v_cen, lb0, vb0, False)

            cx, cy, dy_l_px, dy_v_px, chosen_lb, chosen_vb, used_offset = chosen
            l_xd, l_yd = inv_data.transform((cx, cy + dy_l_px))
            v_xd, v_yd = inv_data.transform((cx, cy + dy_v_px))
            obs_boxes.append((chosen_lb[0] - 1.0, chosen_lb[1] + 1.0, chosen_lb[2] - 1.0, chosen_lb[3] + 1.0))
            obs_boxes.append((chosen_vb[0] - 1.0, chosen_vb[1] + 1.0, chosen_vb[2] - 1.0, chosen_vb[3] + 1.0))
            if is_low:
                obs_boxes.append(cross_box)

            if is_low and used_offset:
                ub_unpad = (
                    min(chosen_lb[0], chosen_vb[0]) + pad_hl_px,
                    max(chosen_lb[1], chosen_vb[1]) - pad_hl_px,
                    min(chosen_lb[2], chosen_vb[2]) + pad_hl_px,
                    max(chosen_lb[3], chosen_vb[3]) - pad_hl_px,
                )
                tx = min(max(cx0, ub_unpad[0]), ub_unpad[1])
                ty = min(max(cy0, ub_unpad[2]), ub_unpad[3])
                ld_dist = math.hypot(tx - cx0, ty - cy0)
                if ld_dist > 5.0 * dpi_scale:
                    sx_p = cx0 + (tx - cx0) * (cross_r_px / ld_dist)
                    sy_p = cy0 + (ty - cy0) * (cross_r_px / ld_dist)
                    xd_s, yd_s = inv_data.transform((sx_p, sy_p))
                    xd_e, yd_e = inv_data.transform((tx, ty))
                    ax.plot(
                        [float(xd_s), float(xd_e)], [float(yd_s), float(yd_e)],
                        color=c_main, linewidth=1.0, alpha=0.88, path_effects=leader_stroke,
                        zorder=12.6, clip_on=True,
                    )

            ax.text(
                float(l_xd), float(l_yd), letter, color=c_main, fontsize=letter_fs, fontweight="bold",
                ha="center", va="center_baseline", path_effects=stroke_w, zorder=13,
            )
            ax.text(
                float(v_xd), float(v_yd), val_str, color=c_val, fontsize=val_fs, fontweight="bold",
                ha="center", va="center_baseline", path_effects=stroke_w,
                bbox=val_bbox_kw,
                zorder=13,
            )


def draw_z10_centers(
    ax,
    proj: BaseEuropeProjector,
    z10_smooth: np.ndarray,
    z10_raw: np.ndarray,
    disc_mask: np.ndarray,
) -> None:
    """Draw 10 hPa stratospheric polar vortex L (core) and H (Aleutian/mid-lat ridge) centers."""
    det = np.where(disc_mask, z10_smooth, float(np.nanmean(z10_smooth[disc_mask])))
    r_px = max(2, min(8, int(round(60.0 / max(proj.dx_km, 1.0)))))
    specs = (
        ("max", "H", "#dc2626", "#991b1b", 3090.0, 18.0),
        ("min", "L", "#1d4ed8", "#1e3a8a", 3040.0, 28.0),
    )
    _place_hl_markers(
        ax, proj, det, z10_raw, specs, r_px, 11.0, 7.2,
        proj.hl_nbr, proj.hl_min_sep, proj.hl_margin_x, proj.hl_margin_y,
        limit_per_kind=2, disc_mask=disc_mask,
    )


def draw_mslp_hierarchy(
    ax,
    proj: BaseEuropeProjector,
    mslp_hpa: np.ndarray,
    major_color: str,
    minor_color: str,
    label_color: str,
    label_stroke: str,
    smooth_km: float | None = None,
) -> np.ndarray:
    resolved_km = (22.0 if proj.view_name == "greece_zoom" else 26.0) if smooth_km is None else float(smooth_km)
    mslp_s = proj.smooth_for_contours(mslp_hpa, smooth_km=resolved_km)

    all_lvls = np.arange(920, 1075, proj.mslp_minor_step)
    major_lvls = [int(v) for v in all_lvls if int(v) % proj.mslp_major_step == 0]
    minor_lvls = [int(v) for v in all_lvls if int(v) % proj.mslp_major_step != 0]

    if minor_lvls:
        ax.contour(
            proj.xx, proj.yy, mslp_s, levels=minor_lvls,
            colors=minor_color, linewidths=0.68, linestyles="solid", alpha=0.76, zorder=9,
        )
    cs = ax.contour(
        proj.xx, proj.yy, mslp_s, levels=major_lvls,
        colors=major_color, linewidths=1.45, linestyles="solid", zorder=10,
    )
    draw_pressure_centers(ax, proj, mslp_s, mslp_raw=mslp_hpa)
    is_synoptic = proj.view_name in ("euro_atlantic", "europe_zoom")
    grad_disp = _display_gradient_mag(ax, proj, mslp_s)
    _place_clean_clabels(
        ax, proj, cs, fmt="%d", fontsize=7.8, color=label_color, stroke_color=label_stroke,
        inline=False, inline_spacing=3.0, min_tot_px=65.0, min_sep_px=58.0,
        same_seg_sep_px=200.0 if is_synoptic else 170.0,
        long_seg_px=520.0 if is_synoptic else 420.0,
        max_per_seg=2, stroke_lw=2.8, zorder=12, char_count=4,
        smart_place=True,
        min_closed_px=125.0 if is_synoptic else 100.0,
        same_level_sep_px=220.0 if is_synoptic else 180.0,
        grad_field=grad_disp,
        contour_step=float(proj.mslp_major_step),
        exact_badges=True,
    )
    return mslp_s


# ---------------------------------------------------------------------------
# Geography, Cities & Mountains
# ---------------------------------------------------------------------------
def add_land_sea_base(ax, proj: BaseEuropeProjector, sea_color: str = "#e8f1f8", land_color: str = "#f5f4ef") -> None:
    ax.set_facecolor(sea_color)
    ax.add_collection(PolyCollection(proj.land_polys, facecolor=land_color, edgecolor="none", zorder=1))
    if proj.lake_polys:
        ax.add_collection(PolyCollection(proj.lake_polys, facecolor=sea_color, edgecolor="none", zorder=2))


def draw_place_labels(ax, proj: BaseEuropeProjector) -> None:
    """Render distinct City (dot + upright bold) and Mountain (triangle + italic) labels across all 4 views."""
    if proj.view_name == "euro_atlantic":
        cities = EURO_ATLANTIC_CITIES
        mountains = EURO_ATLANTIC_MOUNTAINS
        base_fs, hub_fs, ms = 5.4, 6.0, 2.6
        mtn_fs, mtn_ms = 5.2, 3.2
        stroke_city = [pe.withStroke(linewidth=2.1, foreground="white")]
        stroke_hub = [pe.withStroke(linewidth=2.4, foreground="#fffbeb")]
        stroke_mtn = [pe.withStroke(linewidth=2.0, foreground="#fffbeb")]
    elif proj.view_name == "europe_zoom":
        cities = EUROPE_CITIES
        mountains = EUROPE_MOUNTAINS
        base_fs, hub_fs, ms = 5.9, 6.6, 3.0
        mtn_fs, mtn_ms = 5.6, 3.8
        stroke_city = [pe.withStroke(linewidth=2.3, foreground="white")]
        stroke_hub = [pe.withStroke(linewidth=2.6, foreground="#fffbeb")]
        stroke_mtn = [pe.withStroke(linewidth=2.2, foreground="#fffbeb")]
    elif proj.view_name == "arctic_polar":
        cities = ARCTIC_POLAR_CITIES
        mountains = ARCTIC_POLAR_MOUNTAINS
        base_fs, hub_fs, ms = 5.6, 6.2, 2.8
        mtn_fs, mtn_ms = 5.3, 3.4
        stroke_city = [pe.withStroke(linewidth=2.1, foreground="white")]
        stroke_hub = [pe.withStroke(linewidth=2.3, foreground="#fffbeb")]
        stroke_mtn = [pe.withStroke(linewidth=2.0, foreground="#fffbeb")]
        ax.plot(0.0, 0.0, marker="+", markersize=6.0, color="#0f172a", markeredgewidth=1.0, zorder=14)
    else:
        cities = GREECE_CITIES
        mountains = GREECE_MOUNTAINS
        base_fs, hub_fs, ms = 5.4, 6.0, 2.7
        mtn_fs, mtn_ms = 5.2, 3.6
        stroke_city = [pe.withStroke(linewidth=2.0, foreground="white")]
        stroke_hub = [pe.withStroke(linewidth=2.2, foreground="#fffbeb")]
        stroke_mtn = [pe.withStroke(linewidth=2.0, foreground="#fffbeb")]

    def _in_corner_badge(x_val: float, y_val: float) -> bool:
        fx = (x_val - proj.x_min) / (proj.x_max - proj.x_min)
        fy = (y_val - proj.y_min) / (proj.y_max - proj.y_min)
        if fx < 0.30 and fy > 0.89:
            return True
        if fx < 0.22 and fy < 0.11:
            return True
        if proj.view_name in ("greece_zoom", "arctic_polar") and fx > 0.56 and fy < 0.11:
            return True
        return False

    for name, lon, lat, dx_off, dy_off, ha, is_hub in cities:
        px, py = proj.forward(np.array([lon]), np.array([lat]))
        x0, y0 = float(px[0]), float(py[0])
        if proj.view_name == "arctic_polar":
            if math.hypot(x0, y0) > 0.96:
                continue
        elif not (proj.x_min + 8 <= x0 <= proj.x_max - 8 and proj.y_min + 8 <= y0 <= proj.y_max - 8):
            continue
        if _in_corner_badge(x0, y0) or _in_corner_badge(x0 + dx_off, y0 + dy_off):
            continue
        ax.plot(x0, y0, marker="o", markersize=ms, color="#0f172a", markeredgecolor="white", markeredgewidth=0.65, zorder=14)
        ax.text(
            x0 + dx_off, y0 + dy_off, name,
            fontsize=hub_fs if is_hub else base_fs,
            fontweight="bold",
            color="#0f2942" if is_hub else "#111827",
            ha=ha, va="center",
            path_effects=stroke_hub if is_hub else stroke_city,
            zorder=14,
        )

    for name, lon, lat, dx_off, dy_off, ha in mountains:
        px, py = proj.forward(np.array([lon]), np.array([lat]))
        x0, y0 = float(px[0]), float(py[0])
        if proj.view_name == "arctic_polar":
            if math.hypot(x0, y0) > 0.96:
                continue
        elif not (proj.x_min + 8 <= x0 <= proj.x_max - 8 and proj.y_min + 8 <= y0 <= proj.y_max - 8):
            continue
        if _in_corner_badge(x0, y0) or _in_corner_badge(x0 + dx_off, y0 + dy_off):
            continue
        ax.plot(
            x0, y0, marker="^", markersize=mtn_ms,
            color="#57534e", markeredgecolor="white", markeredgewidth=0.65, zorder=14,
        )
        ax.text(
            x0 + dx_off, y0 + dy_off, name,
            fontsize=mtn_fs,
            fontweight="semibold",
            fontstyle="italic",
            color="#44403c",
            ha=ha, va="center",
            path_effects=stroke_mtn,
            zorder=14,
        )


def clip_artists_to_arctic_disc(ax, proj: BaseEuropeProjector) -> None:
    """Clip all geographic/data artists to the circular 20°N polar disc and add rim + meridian labels."""
    clip_circle = mpatches.Circle((0.0, 0.0), 1.0, transform=ax.transData)
    ax.set_facecolor("#f1f5f9")
    for coll in ax.collections:
        coll.set_clip_path(clip_circle)
    for ln in ax.lines:
        ln.set_clip_path(clip_circle)
    for txt in ax.texts:
        if txt.get_zorder() < 15:
            txt.set_clip_path(clip_circle)

    rim = mpatches.Circle(
        (0.0, 0.0), 1.0, transform=ax.transData,
        fill=False, edgecolor="#1e293b", linewidth=1.25, zorder=14.5,
    )
    ax.add_patch(rim)

    for lon_val in range(-150, 185, 30):
        px, py = proj.forward(np.array([float(lon_val)]), np.array([20.0]))
        x_rim, y_rim = float(px[0]) * 1.045, float(py[0]) * 1.045
        if lon_val == 0:
            lbl = "0°"
        elif lon_val == 180:
            lbl = "180°"
        elif lon_val > 0:
            lbl = f"{lon_val}°E"
        else:
            lbl = f"{abs(lon_val)}°W"
        ax.text(
            x_rim, y_rim, lbl,
            fontsize=6.4, fontweight="semibold", color="#475569",
            ha="center", va="center", zorder=15,
        )


def add_coast_and_borders(
    ax, proj: BaseEuropeProjector, coast_lw: float | None = None, border_lw: float | None = None,
) -> None:
    is_gr = proj.view_name == "greece_zoom"
    res_coast_lw = (1.05 if is_gr else 0.88) if coast_lw is None else coast_lw
    res_border_lw = (0.80 if is_gr else 0.60) if border_lw is None else border_lw
    ax.add_collection(
        LineCollection(
            proj.graticule_segs,
            colors="#334155",
            linewidths=0.52,
            linestyles=(0, (2, 3)),
            alpha=0.28,
            zorder=6,
        )
    )
    if proj.prefecture_segs:
        ax.add_collection(
            LineCollection(
                proj.prefecture_segs,
                colors="#475569",
                linewidths=0.40,
                linestyles=(0, (3, 2)),
                alpha=0.20,
                zorder=7,
            )
        )
    if proj.river_segs:
        ax.add_collection(
            LineCollection(proj.river_segs, colors="#0284c7", linewidths=0.50, alpha=0.30, zorder=7)
        )
    ax.add_collection(LineCollection(proj.border_segs, colors="#1f2937", linewidths=res_border_lw, zorder=8))
    ax.add_collection(LineCollection(proj.coast_segs, colors="#000000", linewidths=res_coast_lw, zorder=11))
    draw_place_labels(ax, proj)


# ---------------------------------------------------------------------------
# Map Badges, Colorbars & Unified Chrome
# ---------------------------------------------------------------------------
def draw_meteokav_map_badges(ax, map_pill_text: str) -> None:
    """Render unmistakable Meteokav.gr corner watermark & forecast-step pill inside the map."""
    ax.text(
        0.012, 0.022,
        "● METEOKAV.GR",
        transform=ax.transAxes,
        fontsize=9.2, fontweight="bold", color="white",
        ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#0f2942", edgecolor="#38bdf8", linewidth=0.95, alpha=0.88),
        zorder=15,
    )
    ax.text(
        0.012, 0.976,
        map_pill_text,
        transform=ax.transAxes,
        fontsize=8.0, fontweight="bold", color="#f8fafc",
        ha="left", va="top",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#0f2942", edgecolor="#94a3b8", linewidth=0.75, alpha=0.84),
        zorder=15,
    )


def draw_summary_badge(ax, proj: BaseEuropeProjector, summary_text: str) -> None:
    """Compact domain extrema pill in bottom-right corner for `greece_zoom` and `arctic_polar`."""
    if proj.view_name not in ("greece_zoom", "arctic_polar") or not summary_text:
        return
    ax.text(
        0.988, 0.022,
        summary_text,
        transform=ax.transAxes,
        fontsize=7.3, fontweight="bold", color="#0f172a",
        ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#f8fafc", edgecolor="#64748b", linewidth=0.80, alpha=0.88),
        zorder=15,
    )


def _wcag_contrast_text_color(hex_color: str) -> str:
    """Return 'white' or '#0f172a', whichever maximizes WCAG 2.1 contrast ratio against `hex_color`."""
    r, g, b = mcolors.to_rgb(hex_color)
    r_l = r / 12.92 if r <= 0.04045 else ((r + 0.055) / 1.055) ** 2.4
    g_l = g / 12.92 if g <= 0.04045 else ((g + 0.055) / 1.055) ** 2.4
    b_l = b / 12.92 if b <= 0.04045 else ((b + 0.055) / 1.055) ** 2.4
    lum = 0.2126 * r_l + 0.7152 * g_l + 0.0722 * b_l
    return "white" if (1.05 / (lum + 0.05)) > ((lum + 0.05) / 0.068) else "#0f172a"


def _draw_colorbar_boxes(
    ax_cb,
    colors: list[str],
    tick_labels: list[str],
    unit_label: str,
    bf_notes: list[tuple[int, str]] | None = None,
    extend: str = "neither",
    under_color: str | None = None,
    over_color: str | None = None,
) -> None:
    ext_w = 1.15
    has_min = extend in ("min", "both")
    has_max = extend in ("max", "both")
    bar_x0 = ext_w if has_min else 0.0
    right_reserve = 8.4 if len(unit_label) >= 6 else 7.2
    bar_x1 = 100.0 - right_reserve - (ext_w if has_max else 0.0)
    bar_w = max(40.0, bar_x1 - bar_x0)
    box_y0, box_h, tick_y = 1.0, 4.1, 5.7
    n_boxes = len(colors)
    box_w = bar_w / n_boxes

    if has_min:
        ax_cb.add_patch(
            mpatches.Polygon(
                [(bar_x0 - ext_w, box_y0 + 0.5 * box_h), (bar_x0, box_y0), (bar_x0, box_y0 + box_h)],
                closed=True,
                facecolor=under_color or colors[0],
                edgecolor="#1e293b",
                linewidth=0.55,
            )
        )

    for i, hex_c in enumerate(colors):
        ax_cb.add_patch(
            mpatches.Rectangle(
                (bar_x0 + i * box_w, box_y0), box_w, box_h,
                facecolor=hex_c, edgecolor="#1e293b", linewidth=0.55,
            )
        )

    if has_max:
        ax_cb.add_patch(
            mpatches.Polygon(
                [(bar_x1, box_y0), (bar_x1 + ext_w, box_y0 + 0.5 * box_h), (bar_x1, box_y0 + box_h)],
                closed=True,
                facecolor=over_color or colors[-1],
                edgecolor="#1e293b",
                linewidth=0.55,
            )
        )

    if bf_notes:
        for idx, bfl in bf_notes:
            if 0 <= idx < n_boxes:
                ax_cb.text(
                    bar_x0 + (idx + 0.5) * box_w, box_y0 + 2.0, bfl,
                    fontsize=5.6, fontweight="bold",
                    color=_wcag_contrast_text_color(colors[idx]),
                    ha="center", va="center",
                )

    n_ticks = len(tick_labels)
    if n_ticks == n_boxes + 1:
        tick_step = 2 if n_ticks > 38 else 1
        tick_fs = 5.8 if n_ticks > 38 else (6.1 if n_ticks > 30 else 6.4)
        for i, lbl in enumerate(tick_labels):
            if (i % tick_step != 0 and lbl != "0") or not lbl:
                continue
            ax_cb.text(
                bar_x0 + i * box_w, tick_y, lbl, fontsize=tick_fs, fontweight="bold",
                color="#0f172a", ha="center", va="bottom",
            )
    else:
        step_skip = 2 if n_ticks > 32 else 1
        for i, lbl in enumerate(tick_labels):
            if (i % step_skip != 0 and lbl != "0") or not lbl:
                continue
            ax_cb.text(
                bar_x0 + (i + 0.5) * box_w, tick_y, lbl,
                fontsize=6.2 if n_ticks > 25 else 6.5,
                fontweight="bold", color="#0f172a", ha="center", va="bottom",
            )

    unit_x = bar_x1 + (ext_w if has_max else 0.0) + 1.0
    ax_cb.text(unit_x, 3.05, unit_label, fontsize=7.5, fontweight="bold", color="#0f2942", ha="left", va="center")


def create_branded_map_figure(
    proj: BaseEuropeProjector,
    logos: MapTemplateCache,
    title: str,
    subtitle: str,
    init_dt: dt.datetime,
    valid_pill_text: str,
    map_pill_text: str,
    footer_text: str,
    colors: list[str],
    tick_labels: list[str],
    unit_label: str,
    bf_notes: list[tuple[int, str]] | None = None,
    detail_subtitle: str | None = None,
    extend: str = "neither",
    under_color: str | None = None,
    over_color: str | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Unified Meteokav.gr figure chrome for `europe_zoom`, `greece_zoom` (1600x1450), `euro_atlantic` (1600x1210) & `arctic_polar` (1600x1820)."""
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig_w = proj.fig_w_in
    fig_h = proj.fig_h_in
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=FIG_DPI, facecolor="white")

    has_sub = bool(detail_subtitle)
    top_bar_in = 0.055
    header_in = 0.600 if has_sub else 0.525
    gap_top_in = 0.025
    map_w_frac = 0.972
    map_w_in = map_w_frac * fig_w
    y_span = proj.y_max - proj.y_min
    x_span = proj.x_max - proj.x_min
    map_h_in = map_w_in * (y_span / x_span)
    bottom_in = fig_h - (top_bar_in + header_in + gap_top_in + map_h_in)

    # 1. Top Navy Accent Bar + Subtle Header Background
    bar_ax = fig.add_axes([0.0, 1.0 - (top_bar_in / fig_h), 1.0, top_bar_in / fig_h])
    bar_ax.set_facecolor("#0f2942")
    bar_ax.axis("off")

    hdr_y0 = (bottom_in + map_h_in + gap_top_in) / fig_h
    hdr_h = header_in / fig_h
    hdr_bg = fig.add_axes([0.0, hdr_y0, 1.0, hdr_h])
    hdr_bg.set_facecolor("#f8fafc")
    hdr_bg.axis("off")

    logo_pad_in = 0.10 if has_sub else 0.06
    sq_w_in = 0.40
    ax_sq = fig.add_axes([0.014, hdr_y0 + logo_pad_in / fig_h, sq_w_in / fig_w, sq_w_in / fig_h])
    ax_sq.imshow(logos.sqlogo, interpolation="bilinear")
    ax_sq.axis("off")

    ax_lg = fig.add_axes([0.802, hdr_y0 + logo_pad_in / fig_h, 0.184, 0.40 / fig_h])
    ax_lg.imshow(logos.logo, interpolation="bilinear")
    ax_lg.axis("off")

    if has_sub:
        row1_y = hdr_y0 + 0.465 / fig_h
        sub_y = hdr_y0 + 0.295 / fig_h
        row2_y = hdr_y0 + 0.125 / fig_h
    else:
        row1_y = hdr_y0 + 0.365 / fig_h
        row2_y = hdr_y0 + 0.145 / fig_h

    title_txt = fig.text(0.072, row1_y, title, fontsize=10.5, fontweight="bold", color="#0f2942", ha="left", va="center")
    sub_txt = (
        fig.text(
            0.072, sub_y, detail_subtitle,
            fontsize=7.3, fontweight="semibold", color="#475569", ha="left", va="center",
        )
        if has_sub
        else None
    )

    badge_txt = fig.text(
        0.072, row2_y, proj.domain_badge,
        fontsize=6.4, fontweight="bold", color="white", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#0f2942", edgecolor="none"),
    )
    run_str = init_dt.strftime("%d/%m %HZ")
    vpill_txt = fig.text(
        0.790, row2_y, valid_pill_text,
        fontsize=6.8, fontweight="bold", color="#1e3a8a", ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#eff6ff", edgecolor="#93c5fd", linewidth=0.8),
    )

    div_ax = fig.add_axes([0.014, hdr_y0, 0.972, 0.002])
    div_ax.axhline(0.5, color="#cbd5e1", linewidth=1.1)
    div_ax.axis("off")

    # 2. Main Map Axes
    map_y0 = bottom_in / fig_h
    map_h_frac = map_h_in / fig_h
    ax = fig.add_axes([0.014, map_y0, map_w_frac, map_h_frac])
    ax.set_xlim(proj.x_min, proj.x_max)
    ax.set_ylim(proj.y_min, proj.y_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])

    # Guard against header title/subtitle overlapping the right-side METEOKAV.GR logo (x0 = 0.802)
    # and position Row-2 metadata dynamically between domain badge and valid pill
    hdr_renderer = _get_agg_renderer(fig, ax)
    badge_txt.update_bbox_position_size(hdr_renderer)
    vpill_txt.update_bbox_position_size(hdr_renderer)
    badge_x1 = badge_txt.get_bbox_patch().get_window_extent(hdr_renderer).transformed(fig.transFigure.inverted()).x1
    vpill_x0 = vpill_txt.get_bbox_patch().get_window_extent(hdr_renderer).transformed(fig.transFigure.inverted()).x0
    meta_txt = fig.text(
        badge_x1 + 0.013, row2_y, f"{subtitle}  |  Run: {run_str}",
        fontsize=6.6, color="#334e68", ha="left", va="center",
    )
    for _ in range(2):
        m_bb = meta_txt.get_window_extent(hdr_renderer).transformed(fig.transFigure.inverted())
        if m_bb.x1 <= vpill_x0 - 0.012:
            break
        cur_w_m = max(m_bb.x1 - m_bb.x0, 1e-4)
        avail_w_m = max(0.05, (vpill_x0 - 0.012) - m_bb.x0)
        meta_txt.set_fontsize(max(5.0, meta_txt.get_fontsize() * (avail_w_m / cur_w_m) * 0.985))

    for txt_obj, min_fs in ((title_txt, 7.6), (sub_txt, 5.6)):
        if txt_obj is None:
            continue
        for _ in range(2):
            bb = txt_obj.get_window_extent(hdr_renderer).transformed(fig.transFigure.inverted())
            if bb.x1 <= 0.790:
                break
            cur_w = max(bb.x1 - bb.x0, 1e-4)
            avail_w = 0.790 - bb.x0
            txt_obj.set_fontsize(max(min_fs, txt_obj.get_fontsize() * (avail_w / cur_w) * 0.985))

    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")
        spine.set_linewidth(0.95)

    draw_meteokav_map_badges(ax, map_pill_text)

    # 3. Colorbar Strip
    cb_h_in = 0.34
    cb_y0 = (bottom_in - cb_h_in - 0.03) / fig_h
    ax_cb = fig.add_axes([0.014, cb_y0, 0.972, cb_h_in / fig_h])
    ax_cb.set_xlim(0.0, 100.0)
    ax_cb.set_ylim(0.0, 10.0)
    ax_cb.axis("off")

    _draw_colorbar_boxes(
        ax_cb, colors, tick_labels, unit_label, bf_notes=bf_notes,
        extend=extend, under_color=under_color, over_color=over_color,
    )

    # 4. Branded Legal Footer (with horizontal auto-shrink guard for longer climatology attributions)
    footer_txt = fig.text(
        0.50, 0.11 / fig_h, footer_text,
        fontsize=6.2, fontweight="semibold", color="#334155", ha="center", va="center",
    )
    for _ in range(2):
        bb_f = footer_txt.get_window_extent(hdr_renderer).transformed(fig.transFigure.inverted())
        cur_w_f = max(bb_f.x1 - bb_f.x0, 1e-4)
        if bb_f.x0 >= 0.015 and bb_f.x1 <= 0.985:
            break
        footer_txt.set_fontsize(max(4.4, footer_txt.get_fontsize() * (0.968 / cur_w_f) * 0.985))
    return fig, ax


# ---------------------------------------------------------------------------
# Two-Tier Wind Arrows (Down to 1 km/h, Omitting Only Calm < 1 km/h)
# ---------------------------------------------------------------------------
def _draw_wind_arrows(
    ax,
    proj: BaseEuropeProjector,
    u_map: np.ndarray,
    v_map: np.ndarray,
    speed_kmh: np.ndarray,
    min_speed_kmh: float = 1.0,
) -> None:
    """Draw directional wind arrows for all non-calm winds (>= 1 km/h), two-tier styled."""
    if proj.view_name == "greece_zoom":
        stride, _, _, arrow_off_x, arrow_off_y = _spot_and_arrow_grids(proj)
        sl_y = slice(arrow_off_y, None, stride)
        sl_x = slice(arrow_off_x, None, stride)
        scale = 36.0
    else:
        stride = proj.quiver_stride_w10
        off = 14
        sl_y = slice(off, None, stride)
        sl_x = slice(off, None, stride)
        scale = 35.0

    sub_x = proj.xx[sl_y, sl_x]
    sub_y = proj.yy[sl_y, sl_x]
    sub_u = u_map[sl_y, sl_x]
    sub_v = v_map[sl_y, sl_x]
    sub_s = speed_kmh[sl_y, sl_x]

    mask_light = (sub_s >= min_speed_kmh) & (sub_s < 12.0)
    if np.any(mask_light):
        mag = np.maximum(np.hypot(sub_u[mask_light], sub_v[mask_light]), 1e-4)
        ax.quiver(
            sub_x[mask_light], sub_y[mask_light], sub_u[mask_light] / mag, sub_v[mask_light] / mag,
            pivot="middle", color="#1e293b", edgecolor="white", linewidth=0.25,
            scale=scale, width=0.0018, headwidth=3.6, headlength=4.2, headaxislength=3.7,
            alpha=0.66, zorder=10,
        )

    mask_mod = sub_s >= 12.0
    if np.any(mask_mod):
        mag = np.maximum(np.hypot(sub_u[mask_mod], sub_v[mask_mod]), 1e-4)
        ax.quiver(
            sub_x[mask_mod], sub_y[mask_mod], sub_u[mask_mod] / mag, sub_v[mask_mod] / mag,
            pivot="middle", color="#0f172a", edgecolor="white", linewidth=0.30,
            scale=scale, width=0.0022, headwidth=3.8, headlength=4.4, headaxislength=3.9,
            alpha=0.88, zorder=10,
        )


# ---------------------------------------------------------------------------
# Atomic PNG-8 / PNG-24 / WebP Saving
# ---------------------------------------------------------------------------
def save_figure_atomic(fig: plt.Figure, out_path: Path, img_format: str = "png8") -> None:
    """Render Agg canvas to RGB and save atomically in PNG-8, PNG-24, WebP (q=90), or lossless WebP."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        im = Image.fromarray(rgba[:, :, :3], mode="RGB")
        if img_format == "png8":
            im_q = im.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
            im_q.save(tmp_path, format="PNG", optimize=False, compress_level=6)
        elif img_format == "png":
            im.save(tmp_path, format="PNG", optimize=False, compress_level=4)
        elif img_format == "webp":
            im.save(tmp_path, format="WEBP", quality=90, method=4)
        elif img_format == "webp_lossless":
            im.save(tmp_path, format="WEBP", lossless=True, method=4)
        else:
            raise ValueError(f"Unsupported img_format: {img_format}")
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        plt.close(fig)


def draw_spot_values(
    fig,
    ax,
    proj: BaseEuropeProjector,
    raw_field: np.ndarray,
    fmt_fn,
    min_val: float | None = None,
    fontsize: float | None = None,
    color: str = "#0f172a",
    stroke_color: str = "white",
    wind_speed_for_arrows: np.ndarray | None = None,
    zero_alpha: float = 1.0,
    zero_scale: float = 1.0,
) -> None:
    """Plot uniform, renderer-exact collision-free spot values with 2D micro-nudge fallback."""
    if proj.view_name != "greece_zoom":
        return

    stride, spot_off_x, spot_off_y, arrow_off_x, arrow_off_y = _spot_and_arrow_grids(proj)
    base_fs = 5.3 if fontsize is None else fontsize
    stroke = [pe.withStroke(linewidth=1.85, foreground=stroke_color)]
    stroke_zero = (
        [pe.withStroke(linewidth=1.55, foreground=stroke_color, alpha=zero_alpha)]
        if zero_alpha < 0.99
        else stroke
    )

    renderer = _get_agg_renderer(fig, ax)
    ax_bb = ax.bbox
    px_per_pt = fig.dpi / 72.0
    inv_data = ax.transData.inverted()

    obs: list[tuple[float, float, float, float]] = []
    badge_obs: list[tuple[float, float, float, float]] = []
    for t in ax.texts:
        if not t.get_visible() or not t.get_text():
            continue
        obs.append(_text_window_box(t, renderer, px_per_pt, pad_px=2.0))
        if t.get_zorder() == 15:
            patch = t.get_bbox_patch()
            bb = patch.get_window_extent(renderer) if patch is not None else t.get_window_extent(renderer)
            badge_obs.append((bb.x0, bb.x1, bb.y0, bb.y1))

    for ln in ax.lines:
        xd, yd = ln.get_xdata(), ln.get_ydata()
        if len(xd) == 1:
            cx, cy = ax.transData.transform((float(xd[0]), float(yd[0])))
            r = 0.5 * (float(ln.get_markersize()) + float(ln.get_markeredgewidth() or 0.0)) * px_per_pt + 1.8
            obs.append((cx - r, cx + r, cy - r, cy + r))

    arrow_obs: list[tuple[float, float, float, float]] = []
    if wind_speed_for_arrows is not None:
        sl_y = slice(arrow_off_y, None, stride)
        sl_x = slice(arrow_off_x, None, stride)
        ax_pts = np.column_stack([proj.xx[sl_y, sl_x].ravel(), proj.yy[sl_y, sl_x].ravel()])
        s_pts = wind_speed_for_arrows[sl_y, sl_x].ravel()
        ax_pts = ax_pts[s_pts >= 1.0]
        if len(ax_pts):
            ax_disp = ax.transData.transform(ax_pts)
            ar = 7.5
            arrow_obs = [(float(p[0]) - ar, float(p[0]) + ar, float(p[1]) - ar, float(p[1]) + ar) for p in ax_disp]

    shifts: list[tuple[float, float]] = [(0.0, 0.0)]
    for r_px in (8.0, 12.5, 17.0, 22.0):
        d = 0.72 * r_px
        shifts.extend([
            (0.0, r_px), (0.0, -r_px), (r_px, 0.0), (-r_px, 0.0),
            (d, d), (-d, d), (d, -d), (-d, -d),
        ])

    spot_size_cache: dict[tuple[str, float, bool], tuple[float, float, float, float]] = {}
    placed: list[tuple[float, float, float, float]] = []
    for iy in range(spot_off_y, proj.grid_ny - 8, stride):
        y = float(proj.y_1d[iy])
        for ix in range(spot_off_x, proj.grid_nx - 8, stride):
            x = float(proj.x_1d[ix])
            cx0, cy0 = ax.transData.transform((x, y))
            if any(b[0] + 2.0 <= cx0 <= b[1] - 2.0 and b[2] + 2.0 <= cy0 <= b[3] - 2.0 for b in badge_obs):
                continue

            val0 = float(raw_field[iy, ix])
            if not math.isfinite(val0) or (min_val is not None and val0 < min_val):
                continue

            for dx_px, dy_px in shifts:
                if dx_px == 0.0 and dy_px == 0.0:
                    cx, cy = cx0, cy0
                    xn, yn, val = x, y, val0
                else:
                    cx, cy = cx0 + dx_px, cy0 + dy_px
                    xn, yn = inv_data.transform((cx, cy))
                    ixn = int(np.clip(round((float(xn) - proj.x_min) / proj.dx_km), 0, proj.grid_nx - 1))
                    iyn = int(np.clip(round((float(yn) - proj.y_min) / proj.dy_km), 0, proj.grid_ny - 1))
                    val = float(raw_field[iyn, ixn])
                    if not math.isfinite(val) or (min_val is not None and val < min_val):
                        continue

                txt = fmt_fn(val)
                if not txt:
                    break

                is_zero_txt = txt == "0"
                fs_txt = base_fs
                if is_zero_txt and zero_scale != 1.0:
                    fs_txt *= zero_scale
                muted_zero = is_zero_txt and zero_alpha < 0.99
                eff_slw = 1.55 if muted_zero else 1.85
                cache_key = (txt, round(fs_txt, 4), muted_zero)
                rel = spot_size_cache.get(cache_key)
                if rel is None:
                    rel = _measure_label_rel_box(
                        fig, renderer, px_per_pt, txt, fontsize=fs_txt, fontweight="bold",
                        bbox_kw=None, stroke_lw=eff_slw, pad_px=1.5,
                    )
                    spot_size_cache[cache_key] = rel
                box = (cx + rel[0], cx + rel[1], cy + rel[2], cy + rel[3])

                if box[0] < ax_bb.x0 + 3.0 or box[1] > ax_bb.x1 - 3.0 or box[2] < ax_bb.y0 + 3.0 or box[3] > ax_bb.y1 - 3.0:
                    continue
                if any(_boxes_overlap(box, b) for b in obs) or any(_boxes_overlap(box, b) for b in placed):
                    continue
                if (dx_px != 0.0 or dy_px != 0.0) and arrow_obs and any(_boxes_overlap(box, b) for b in arrow_obs):
                    continue

                placed.append(box)
                ax.text(
                    float(xn), float(yn), txt,
                    fontsize=fs_txt, fontweight="bold", color=color,
                    alpha=zero_alpha if is_zero_txt else 1.0,
                    ha="center", va="center",
                    path_effects=stroke_zero if is_zero_txt else stroke, zorder=13,
                )
                break
