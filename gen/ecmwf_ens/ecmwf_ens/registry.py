#!/usr/bin/env python3
"""
Unified MapSpec Registry for ECMWF IFS-ENS 51-Member Ensemble Maps.
Mirrors the exact 19 ensemble parameter families from AIFS-ENS across regional views.
"""

from dataclasses import dataclass, field
from typing import Callable

from .palettes import IFS_ENS_SLUGS, is_valid_fhr_for_cycle
from .renderers import RENDERER_REGISTRY


@dataclass(frozen=True)
class MapSpec:
    slug: str
    nh_keys: frozenset[str]
    proj_keys: frozenset[str]
    min_fhr: int = 0
    step_div: int = 1
    kind: str = "standard"
    renderer: Callable[..., None] = field(repr=False, compare=False, default=lambda *a, **kw: None)

    def applies(self, view_name: str, fhr: int, cycle: str | None = None) -> bool:
        del view_name
        if fhr < self.min_fhr or (fhr % self.step_div != 0):
            return False
        if cycle is not None and not is_valid_fhr_for_cycle(fhr, cycle):
            return False
        return True


def _spec(slug: str, nh_keys: set[str], proj_keys: set[str], min_fhr: int = 0, step_div: int = 1, kind: str = "standard") -> MapSpec:
    return MapSpec(
        slug=slug,
        nh_keys=frozenset(nh_keys),
        proj_keys=frozenset(proj_keys),
        min_fhr=min_fhr,
        step_div=step_div,
        kind=kind,
        renderer=RENDERER_REGISTRY[slug],
    )


IFS_ENS_SPECS: tuple[MapSpec, ...] = (
    _spec("z500_mslp_mean", {"z500_dam", "mslp_hpa"}, {"z500_dam", "mslp_hpa"}),
    _spec("t500_mean", {"t500_c", "z500_dam"}, {"t500_c", "z500_dam"}),
    _spec("t850_mean", {"t850_c"}, {"t850_c"}),
    _spec("t2m_mean", {"t2m_c"}, {"t2m_c"}),
    _spec("precip6h_mean", {"tp_cum_mean_mm", "mslp_hpa"}, {"apcp_mm", "mslp_hpa"}, min_fhr=6),
    _spec("precip24h_mean", {"tp_cum_mean_mm"}, {"precip24h_mm"}, min_fhr=24),
    _spec("accum_precip_mean", {"tp_cum_mean_mm"}, {"accum_precip_mm"}, min_fhr=6),
    _spec("snow6h_mean", {"sf_cum_mean_mm"}, {"snow6h_mm"}, min_fhr=6),
    _spec("snow24h_mean", {"sf_cum_mean_mm"}, {"snow24h_mm"}, min_fhr=24),
    _spec("accum_snow_mean", {"sf_cum_mean_mm"}, {"accum_snow_mm"}, min_fhr=6),
    _spec("z500_spread", {"z500_spr_dam", "z500_dam"}, {"z500_spr_dam", "z500_dam"}),
    _spec("t850_spread", {"t850_spr_c", "t850_c"}, {"t850_spr_c", "t850_c"}),
    _spec("mslp_spread", {"mslp_spr_hpa", "mslp_hpa"}, {"mslp_spr_hpa", "mslp_hpa"}),
    _spec(
        "precip24h_prob",
        {"prob_ge1_pct", "prob_ge10_pct", "prob_ge25_pct", "prob_ge50_pct", "mslp_hpa"},
        {"prob_ge1_pct", "prob_ge10_pct", "prob_ge25_pct", "prob_ge50_pct", "mslp_hpa"},
        min_fhr=24, step_div=12, kind="precip_prob",
    ),
    _spec("frost_prob", {"prob_frost_pct", "t2m_c"}, {"prob_frost_pct", "t2m_c"}, min_fhr=12, step_div=12),
    _spec(
        "wind10m_prob",
        {"prob_w10_10_pct", "prob_w10_15_pct", "mslp_hpa"},
        {"prob_w10_10_pct", "prob_w10_15_pct", "mslp_hpa"},
        min_fhr=12, step_div=12, kind="wind_prob",
    ),
    _spec("z500_anom_mean", {"z500_dam"}, {"z500_anom_dam", "z500_dam"}),
    _spec("t850_anom_mean", {"t850_c"}, {"t850_anom_c", "t850_c"}),
    _spec("t2m_anom_mean", {"t2m_c"}, {"t2m_anom_c", "t2m_c"}),
)

SPEC_BY_SLUG: dict[str, MapSpec] = {sp.slug: sp for sp in IFS_ENS_SPECS}
SpecsBySlug = SPEC_BY_SLUG


def select_specs(model: str, only_slugs: set[str] | None = None) -> tuple[MapSpec, ...]:
    if model != "ifs-ens":
        raise ValueError(f"Unsupported model '{model}'. Expected 'ifs-ens'.")
    if not only_slugs:
        return IFS_ENS_SPECS
    unknown = sorted(only_slugs - set(IFS_ENS_SLUGS))
    if unknown:
        raise ValueError(f"Unknown IFS-ENS slug(s): {', '.join(unknown)}. Valid: {', '.join(IFS_ENS_SLUGS)}")
    return tuple(sp for sp in IFS_ENS_SPECS if sp.slug in only_slugs)


def required_nh_keys_for_specs(specs: tuple[MapSpec, ...]) -> set[str]:
    keys: set[str] = set()
    for sp in specs:
        keys.update(sp.nh_keys)
    return keys


def required_proj_keys_for_specs(specs: tuple[MapSpec, ...]) -> set[str]:
    keys: set[str] = set()
    for sp in specs:
        keys.update(sp.proj_keys)
    return keys
