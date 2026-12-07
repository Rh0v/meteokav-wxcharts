#!/usr/bin/env python3
"""
Backward-Compatibility Facade for the Meteokav.gr Automated Europe Synoptic Gallery Core.

All implementation lives in the modular `europe_maps/` package (`palettes`, `grid`, `chrome`, `renderers`, `manifest`).
"""

import europe_maps as _europe_maps
from europe_maps import *  # noqa: F401, F403
from europe_maps import (  # noqa: F401
    _draw_colorbar_boxes,
    _draw_wind_arrows,
    _place_clean_clabels,
    _wcag_contrast_text_color,
)

__all__ = list(_europe_maps.__all__)
