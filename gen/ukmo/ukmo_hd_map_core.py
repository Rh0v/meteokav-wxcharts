#!/usr/bin/env python3
"""
Backward-Compatibility Facade for the Meteokav.gr UKMO Global 10 km HD Core (`56` Maps × `4` Views).

All implementation lives in the modular `ukmo_hd/` package (`palettes`, `grid`, `chrome`, `renderers`, `manifest`).
"""

import ukmo_hd as _ukmo_hd
from ukmo_hd import *  # noqa: F401, F403
from ukmo_hd import (  # noqa: F401
    _draw_colorbar_boxes,
    _draw_streamlines,
    _draw_wind_arrows,
    _fmt_int_deg,
    _integrate_continuous_streamlines,
    _place_clean_clabels,
    _reproject_masked,
    _shade_masked_terrain,
)

__all__ = list(_ukmo_hd.__all__)
