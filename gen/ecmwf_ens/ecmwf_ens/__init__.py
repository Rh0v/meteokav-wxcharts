#!/usr/bin/env python3
"""
Standalone ECMWF IFS-ENS (51-member, 0.25 deg) Europe & Greece ensemble map package for Meteokav.gr.
Shares canonical map geometry, projections, color ramps, chrome, and renderers with `europe_maps` (`aifs-ens`).
"""

from .palettes import (
    ALL_CYCLES,
    ALL_SLUGS,
    CYCLE_MAX_FHR,
    IFS_ENS_SLUGS,
    MODEL_MAX_FHR,
    MODEL_META,
    PROB_PRECIP_THRESHOLDS,
    PROB_WIND10_THRESHOLDS,
    WIND_PROB_COLORS,
    default_fhrs_for_cycle,
    is_valid_fhr_for_cycle,
)
from .grid import (
    ALL_VIEW_NAMES,
    BASE_DIR,
    DEFAULT_OUT_ROOT,
    EUR_VIEWS,
    NH_LAT_MAX,
    NH_LAT_MIN,
    NH_N_COLS,
    NH_N_ROWS,
    VIEW_NAMES,
    BaseEuropeProjector,
    EuroAtlanticPSProjector,
    EuropeLCCProjector,
    GreeceLCCProjector,
    build_projectors,
    project_step_fields,
)
from .climatology import ERA5NHClimatology, Era5Climatology, get_era5_climatology
from .chrome import (
    MapTemplateCache,
    SUPPORTED_IMG_FORMATS,
    image_ext_for_format,
    save_figure_atomic,
    wcag_contrast_text_color,
)
from .renderers import RENDERER_REGISTRY
from .registry import (
    IFS_ENS_SPECS,
    MapSpec,
    SPEC_BY_SLUG,
    SpecsBySlug,
    required_nh_keys_for_specs,
    required_proj_keys_for_specs,
    select_specs,
)
from .io_utils import (
    atomic_write_json,
    clean_stale_tmp_files,
    file_lock,
    parse_utc_cycle,
)
from .manifest import prune_old_runs, write_gallery_manifest, write_manifests

__all__ = [
    "ALL_CYCLES",
    "ALL_SLUGS",
    "ALL_VIEW_NAMES",
    "BASE_DIR",
    "BaseEuropeProjector",
    "CYCLE_MAX_FHR",
    "DEFAULT_OUT_ROOT",
    "ERA5NHClimatology",
    "EUR_VIEWS",
    "Era5Climatology",
    "EuroAtlanticPSProjector",
    "EuropeLCCProjector",
    "GreeceLCCProjector",
    "IFS_ENS_SLUGS",
    "IFS_ENS_SPECS",
    "MODEL_MAX_FHR",
    "MODEL_META",
    "MapSpec",
    "MapTemplateCache",
    "NH_LAT_MAX",
    "NH_LAT_MIN",
    "NH_N_COLS",
    "NH_N_ROWS",
    "PROB_PRECIP_THRESHOLDS",
    "PROB_WIND10_THRESHOLDS",
    "RENDERER_REGISTRY",
    "SPEC_BY_SLUG",
    "SUPPORTED_IMG_FORMATS",
    "SpecsBySlug",
    "VIEW_NAMES",
    "WIND_PROB_COLORS",
    "atomic_write_json",
    "build_projectors",
    "clean_stale_tmp_files",
    "default_fhrs_for_cycle",
    "file_lock",
    "get_era5_climatology",
    "image_ext_for_format",
    "is_valid_fhr_for_cycle",
    "parse_utc_cycle",
    "project_step_fields",
    "prune_old_runs",
    "required_nh_keys_for_specs",
    "required_proj_keys_for_specs",
    "save_figure_atomic",
    "select_specs",
    "wcag_contrast_text_color",
    "write_gallery_manifest",
    "write_manifests",
]
