#!/usr/bin/env python3
"""
Color Ramps, Edge-Aligned Ticks, Model Metadata, and City / Mountain Place Specs
for the Meteokav.gr ECMWF IFS-ENS 51-Member Ensemble Gallery (19 Series × 3 Regional Views).
"""

from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Model Horizons, Slugs & Legal Metadata
# ---------------------------------------------------------------------------
ALL_CYCLES = ("00", "06", "12", "18")

CYCLE_MAX_FHR: dict[str, int] = {
    "00": 360,
    "06": 144,
    "12": 360,
    "18": 144,
}


def default_fhrs_for_cycle(cycle: str) -> list[int]:
    """Exact 6-hourly step cadence matching AIFS-ENS, bounded by IFS-ENS cycle horizon."""
    cyc = str(cycle).strip().zfill(2)
    if cyc not in CYCLE_MAX_FHR:
        raise ValueError(f"Unsupported ECMWF cycle '{cycle}'. Expected one of {ALL_CYCLES}.")
    return list(range(0, CYCLE_MAX_FHR[cyc] + 1, 6))


def is_valid_fhr_for_cycle(fhr: int, cycle: str) -> bool:
    cyc = str(cycle).strip().zfill(2)
    max_fhr = CYCLE_MAX_FHR.get(cyc)
    if max_fhr is None:
        return False
    return 0 <= fhr <= max_fhr and fhr % 6 == 0


MODEL_MAX_FHR: dict[str, int] = {
    "ifs-ens": 360,
}

IFS_ENS_SLUGS: tuple[str, ...] = (
    "z500_mslp_mean", "t500_mean", "t850_mean", "t2m_mean",
    "precip6h_mean", "precip24h_mean", "accum_precip_mean",
    "snow6h_mean", "snow24h_mean", "accum_snow_mean",
    "precip24h_prob", "frost_prob", "wind10m_prob",
    "z500_spread", "t850_spread", "mslp_spread",
    "z500_anom_mean", "t850_anom_mean", "t2m_anom_mean",
)
ALL_SLUGS: tuple[str, ...] = IFS_ENS_SLUGS

PROB_PRECIP_THRESHOLDS: tuple[tuple[str, str, int], ...] = (
    ("prob_ge1_pct", "ge1mm", 1),
    ("prob_ge10_pct", "ge10mm", 10),
    ("prob_ge25_pct", "ge25mm", 25),
    ("prob_ge50_pct", "ge50mm", 50),
)
PROB_WIND10_THRESHOLDS: tuple[tuple[str, str, int, str], ...] = (
    ("prob_w10_10_pct", "ge10ms", 36, "10 m/s"),
    ("prob_w10_15_pct", "ge15ms", 54, "15 m/s"),
)

MODEL_META: dict[str, dict[str, Any]] = {
    "ifs-ens": {
        "is_ens": True,
        "subtitle_mean": "ECMWF IFS-ENS 0.25° · Mean (51m)",
        "subtitle_spread": "ECMWF IFS-ENS 0.25° · Spread (51m)",
        "subtitle_prob": "ECMWF IFS-ENS 0.25° · Prob. (51m)",
        "footer_tpl": "METEOKAV.GR  ·  Based on ECMWF open data: IFS-ENS (51 members, 0.25°, © ECMWF, CC BY 4.0) · Run: {run_txt} · Modified by Meteokav.gr",
    },
}

# ---------------------------------------------------------------------------
# Edge-Aligned Discrete Color Palettes (len(levels) == len(colors) + 1)
# ---------------------------------------------------------------------------
Z500_LEVELS = np.arange(492, 620, 4, dtype=float)
Z500_TICKS = list(range(492, 620, 4))
Z500_COLORS = [
    "#2d004b", "#4a0072", "#6a0099", "#8510b5", "#5e17eb", "#3b28cc",
    "#1d4ed8", "#0264d6", "#0284c7", "#06a0dc", "#22bce8", "#5ce1e6",
    "#80f5d2", "#6ee7b7", "#4ade80", "#84cc16", "#bef264", "#facc15",
    "#fde047", "#fcd34d", "#fbbf24", "#f59e0b", "#f97316", "#ea580c",
    "#ef4444", "#dc2626", "#b91c1c", "#991b1b", "#7f1d1d", "#5c1111",
    "#360808",
]

T850_LEVELS = np.arange(-34, 38, 2, dtype=float)
T850_TICKS = list(range(-34, 38, 2))
T850_COLORS = [
    "#e2e8f0", "#cbd5e1", "#94a3b8", "#64748b", "#3b0764", "#581c87",
    "#7e22ce", "#9333ea", "#6d28d9", "#4338ca", "#1d4ed8", "#2563eb",
    "#0284c7", "#0ea5e9", "#38bdf8", "#67e8f9", "#a5f3fc",
    "#6ee7b7", "#34d399", "#4ade80", "#84cc16", "#bef264", "#fde047",
    "#facc15", "#fbbf24", "#f59e0b", "#fb923c", "#f97316", "#ea580c",
    "#ef4444", "#dc2626", "#b91c1c", "#991b1b", "#7f1d1d", "#450a0a",
]

T2M_LEVELS = np.arange(-30, 44, 2, dtype=float)
T2M_TICKS = list(range(-30, 44, 2))
T2M_COLORS = [
    "#b0b0b0", "#8d5b97", "#603070", "#400040", "#6e0082", "#9b00a8",
    "#4b2676", "#1d297a", "#0033a0", "#0050d8", "#0073ff", "#0099ff",
    "#33ccff", "#70e8ff", "#aef7ff",
    "#9ef79e", "#6ee86e", "#3fd43f", "#8be81e", "#d4f50a", "#ffff40",
    "#ffe033", "#ffbe1a", "#ff9900", "#ff7400", "#ff4d00", "#ff2600",
    "#e60000", "#b80000", "#8f0000", "#660000", "#470000", "#300018",
    "#4d0038", "#700058", "#94007a",
]

PRECIP_ENS_LEVELS = [0.2, 0.5, 1, 2, 3.5, 5, 7, 10, 15, 20, 30, 45, 65]
PRECIP_ENS_COLORS = [
    "#a8e6ff", "#5cc2ff", "#1e90ff", "#0055cc", "#00c853", "#64dd17",
    "#ffd600", "#ff9100", "#ff3d00", "#d50000", "#aa00ff", "#6a0080",
]

PROB24H_LEVELS = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
# Strictly decreasing WCAG/Rec.709 luminance multi-hue sequential ramps for Ensemble Probabilities:
# YlGnBu -> Midnight Indigo (Precipitation Probability)
PROB24H_COLORS = [
    "#eef8b8", "#c7e9b4", "#8fd4b2", "#54b9be", "#2c98c2",
    "#1f76b4", "#2155a4", "#25388e", "#1e216d", "#120e42",
]
# YlOrRd -> Deep Maroon (10m Wind Exceedance Probability)
WIND_PROB_COLORS = [
    "#fef6b5", "#fde088", "#fdc15c", "#fb9a3c", "#f27229",
    "#e14b22", "#c52822", "#9d1524", "#700a21", "#400516",
]
# BuPu -> Deep Aubergine (2m Frost Probability)
FROST_PROB_COLORS = [
    "#d6edfb", "#b8dcf6", "#8ec5ef", "#62a9e6", "#4587d4",
    "#4864be", "#5746a6", "#672d8c", "#5c1a6e", "#3a0b47",
]

Z500_SPREAD_LEVELS = [0.8, 1.5, 2.5, 4, 6, 8, 10, 12.5, 15, 18, 21, 25, 32]
T850_SPREAD_LEVELS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.5, 8.0, 10.0, 12.0, 16.0]
MSLP_SPREAD_LEVELS = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.5, 7.0, 9.0, 11.5, 14.0, 18.0, 24.0]
SPREAD_COLORS = [
    "#fef9c3", "#fef08a", "#fde047", "#fbbf24", "#fb923c", "#f97316",
    "#ef4444", "#dc2626", "#b91c1c", "#8c1646", "#621268", "#350644",
]

PRECIP_24H_ENS_LEVELS = [0.5, 1, 2, 4, 7, 10, 15, 22, 32, 45, 65, 90, 130]
ACCUM_PRECIP_ENS_LEVELS = [0.5, 1, 2, 5, 10, 20, 35, 50, 75, 100, 140, 200, 300]

T500_LEVELS = np.arange(-48, 2, 2, dtype=float)
T500_TICKS = list(range(-48, 2, 2))
T500_COLORS = [
    "#f1f5f9", "#cbd5e1", "#c4b5fd", "#a78bfa", "#7c3aed", "#5b21b6",
    "#3730a3", "#1d4ed8", "#2563eb", "#0284c7", "#0ea5e9", "#38bdf8",
    "#7dd3fc", "#67e8f9", "#5eead4", "#34d399", "#4ade80", "#84cc16",
    "#bef264", "#fde047", "#facc15", "#fb923c", "#f97316", "#ef4444",
]

# ECMWF IFS-ENS Snowfall Water Equivalent (mm SWE; 12-bin Ice Cyan -> Violet -> Deep Wine)
SNOW_6H_ENS_LEVELS = [0.2, 0.5, 1, 2, 3, 5, 7, 10, 15, 22, 32, 45, 65]
SNOW_24H_ENS_LEVELS = [0.5, 1, 2, 4, 6, 10, 15, 22, 32, 45, 65, 90, 120]
ACCUM_SNOW_ENS_LEVELS = [0.5, 1, 2, 5, 10, 15, 25, 40, 60, 85, 120, 175, 250]
SNOW_COLORS = [
    "#d4ecfa", "#b6dcf5", "#8ec6f0", "#64abe8", "#4a8cdb", "#536ecd",
    "#6851b8", "#7c38a3", "#88218a", "#791469", "#5a0b4c", "#36042e",
]

TEMP_ANOM_LEVELS = [-16, -12, -10, -8, -6, -4, -2, -1, 1, 2, 4, 6, 8, 10, 12, 16]
Z500_ANOM_LEVELS = [-36, -28, -22, -16, -12, -8, -4, -2, 2, 4, 8, 12, 16, 22, 28, 36]
ANOM_DIV_COLORS = [
    "#1e1b4b", "#1e3a8a", "#1d4ed8", "#2563eb", "#0284c7", "#38bdf8", "#bae6fd",
    "#f8fafc",
    "#fef08a", "#fde047", "#fbbf24", "#fb923c", "#f97316", "#dc2626", "#7f1d1d",
]

# ---------------------------------------------------------------------------
# Cities & Mountain Ranges for All 3 Regional Views
# City:     (name, lon, lat, dx_offset_map, dy_offset_map, ha, is_hub)
# Mountain: (name, lon, lat, dx_offset_map, dy_offset_map, ha)
# ---------------------------------------------------------------------------
PlaceSpec = tuple[str, float, float, float, float, str, bool]
MountainSpec = tuple[str, float, float, float, float, str]

EURO_ATLANTIC_CITIES: list[PlaceSpec] = [
    ("Reykjavik", -21.90, 64.15, 5.0, 4.5, "left", False),
    ("London", -0.12, 51.51, -5.0, 4.5, "right", False),
    ("Lisbon", -9.14, 38.72, -5.0, -3.5, "right", False),
    ("Madrid", -3.70, 40.42, 0.0, 5.8, "center", False),
    ("Paris", 2.35, 48.86, 0.0, 5.8, "center", False),
    ("Rome", 12.49, 41.90, 5.0, -4.0, "left", False),
    ("Berlin", 13.40, 52.52, 0.0, 5.8, "center", False),
    ("Oslo", 10.75, 59.91, -5.0, 4.0, "right", False),
    ("Stockholm", 18.07, 59.33, 0.0, -5.2, "center", False),
    ("Warsaw", 21.01, 52.23, 0.0, 5.2, "center", False),
    ("St. Petersburg", 30.34, 59.93, 0.0, 5.5, "center", False),
    ("Murmansk", 33.08, 68.97, 0.0, 5.2, "center", False),
    ("Kyiv", 30.52, 50.45, 5.0, 3.5, "left", False),
    ("Moscow", 37.62, 55.76, 5.0, 3.5, "left", True),
    ("Kazan", 49.11, 55.79, 5.0, 3.5, "left", False),
    ("Volgograd", 44.51, 48.71, 5.0, 2.5, "left", False),
    ("Yekaterinburg", 60.60, 56.84, 5.0, -3.0, "left", False),
    ("Astana", 71.45, 51.17, 5.0, 2.5, "left", False),
    ("Novosibirsk", 82.93, 55.01, -5.0, 3.5, "right", False),
    ("Tashkent", 69.24, 41.30, -5.0, 3.5, "right", False),
    ("Athens", 23.73, 37.98, 5.0, -4.0, "left", True),
    ("Istanbul", 28.98, 41.01, -4.5, 4.0, "right", False),
    ("Ankara", 32.86, 39.93, 5.0, 2.5, "left", False),
    ("Baku", 49.87, 40.41, 4.8, 3.5, "left", False),
    ("Tehran", 51.39, 35.69, 4.8, 2.5, "left", False),
    ("Baghdad", 44.37, 33.31, -4.8, -2.5, "right", False),
    ("Damascus", 36.29, 33.51, 4.5, -2.5, "left", False),
    ("Algiers", 3.06, 36.75, 5.0, 3.5, "left", False),
    ("Cairo", 31.24, 30.04, 5.0, 4.0, "left", False),
]

EURO_ATLANTIC_MOUNTAINS: list[MountainSpec] = [
    ("Alps", 9.8, 46.5, 0.0, 5.2, "center"),
    ("Pyrenees", 0.8, 42.65, 4.8, -4.0, "left"),
    ("Carpathians", 24.5, 47.0, 5.0, 3.5, "left"),
    ("Scandes", 13.2, 63.6, -4.5, 3.5, "right"),
    ("Ural Mts", 59.5, 62.5, -4.5, 4.0, "right"),
    ("Caucasus", 43.5, 42.8, -4.5, 4.2, "right"),
    ("Taurus", 33.0, 37.2, 0.0, -4.8, "center"),
    ("Zagros", 48.5, 32.8, 4.5, -3.5, "left"),
    ("Altai", 86.5, 49.8, -4.5, -4.0, "right"),
    ("Atlas", -4.5, 32.5, 0.0, 4.5, "center"),
]

EUROPE_CITIES: list[PlaceSpec] = [
    ("Athens", 23.73, 37.98, 28.0, -18.0, "left", True),
    ("Thessaloniki", 22.94, 40.64, 24.0, 14.0, "left", False),
    ("Lisbon", -9.14, 38.72, -22.0, -16.0, "right", False),
    ("Madrid", -3.70, 40.42, 0.0, 26.0, "center", False),
    ("Dublin", -6.26, 53.35, -22.0, 18.0, "right", False),
    ("London", -0.12, 51.51, -24.0, 22.0, "right", False),
    ("Paris", 2.35, 48.86, 0.0, 28.0, "center", False),
    ("Rome", 12.49, 41.90, -24.0, -18.0, "right", False),
    ("Berlin", 13.40, 52.52, 0.0, 28.0, "center", False),
    ("Vienna", 16.37, 48.21, -22.0, 22.0, "right", False),
    ("Warsaw", 21.01, 52.23, 0.0, 28.0, "center", False),
    ("Budapest", 19.04, 47.50, 22.0, -24.0, "left", False),
    ("Belgrade", 20.45, 44.79, 22.0, 18.0, "left", False),
    ("Bucharest", 26.10, 44.43, 24.0, -18.0, "left", False),
    ("Sofia", 23.32, 42.70, 24.0, 14.0, "left", False),
    ("Istanbul", 28.98, 41.01, 24.0, 16.0, "left", False),
    ("Ankara", 32.86, 39.93, 24.0, 18.0, "left", False),
    ("Nicosia", 33.38, 35.19, -22.0, -16.0, "right", False),
    ("Damascus", 36.29, 33.51, 22.0, -14.0, "left", False),
    ("Riga", 24.11, 56.95, 22.0, 14.0, "left", False),
    ("Minsk", 27.57, 53.90, 0.0, 26.0, "center", False),
    ("St. Petersburg", 30.34, 59.93, 24.0, 18.0, "left", False),
    ("Kyiv", 30.52, 50.45, 0.0, 28.0, "center", False),
    ("Odesa", 30.73, 46.48, 22.0, 20.0, "left", False),
    ("Moscow", 37.62, 55.76, 0.0, 28.0, "center", True),
    ("Kazan", 49.11, 55.79, 0.0, 26.0, "center", False),
    ("Volgograd", 44.51, 48.71, -22.0, 20.0, "right", False),
    ("Oslo", 10.75, 59.91, -22.0, 20.0, "right", False),
    ("Stockholm", 18.07, 59.33, 24.0, 16.0, "left", False),
]

EUROPE_MOUNTAINS: list[MountainSpec] = [
    ("Alps", 9.8, 46.55, 0.0, 26.0, "center"),
    ("Pyrenees", 0.8, 42.65, 24.0, -22.0, "left"),
    ("Apennines", 13.4, 43.15, -22.0, 14.0, "right"),
    ("Carpathians", 24.5, 47.0, 24.0, 18.0, "left"),
    ("Dinaric Alps", 17.5, 43.75, 22.0, -14.0, "left"),
    ("Pindos", 21.25, 39.65, -24.0, -18.0, "right"),
    ("Scandes", 13.2, 63.4, -20.0, 16.0, "right"),
    ("Crimean Mts", 34.30, 44.70, 22.0, -16.0, "left"),
    ("Caucasus", 42.8, 43.0, 0.0, 28.0, "center"),
    ("Pontic Mts", 39.50, 40.60, 0.0, -24.0, "center"),
    ("Taurus", 33.0, 37.2, 0.0, -26.0, "center"),
]

# Greek names for `greece_zoom` (offsets in km)
GREECE_CITIES: list[PlaceSpec] = [
    ("Αθήνα", 23.73, 37.98, 7.0, 5.0, "left", True),
    ("Θεσσαλονίκη", 22.94, 40.64, -6.5, -5.5, "right", True),
    ("Καβάλα", 24.41, 40.94, 6.0, 5.5, "left", True),
    ("Αλεξανδρούπολη", 25.87, 40.85, 6.0, 6.0, "left", False),
    ("Ιωάννινα", 20.85, 39.67, -6.0, -5.5, "right", False),
    ("Λάρισα", 22.42, 39.64, -6.0, 5.5, "right", False),
    ("Βόλος", 22.94, 39.36, 6.0, -5.0, "left", False),
    ("Πάτρα", 21.73, 38.25, -6.0, 5.5, "right", False),
    ("Καλαμάτα", 22.11, 37.04, -6.0, -5.0, "right", False),
    ("Ηράκλειο", 25.14, 35.34, 6.0, 5.0, "left", False),
    ("Χανιά", 24.02, 35.51, -6.0, 5.5, "right", False),
    ("Ρόδος", 28.23, 36.44, 6.0, -5.0, "left", False),
    ("Κέρκυρα", 19.92, 39.62, -6.0, 5.0, "right", False),
    ("Μυτιλήνη", 26.55, 39.11, 6.0, 4.5, "left", False),
    ("Κωνσταντινούπολη", 28.98, 41.01, 0.0, 7.5, "center", False),
    ("Σμύρνη", 27.14, 38.42, 6.0, -5.0, "left", False),
]

GREECE_MOUNTAINS: list[MountainSpec] = [
    ("Όλυμπος", 22.36, 40.08, -6.0, 3.5, "right"),
    ("Πίνδος", 21.42, 39.45, 6.0, 3.0, "left"),
    ("Ροδόπη", 24.65, 41.45, 0.0, 7.5, "center"),
    ("Βόρας", 21.82, 40.92, -6.0, 5.5, "right"),
    ("Παρνασσός", 22.62, 38.53, 0.0, 7.5, "center"),
    ("Ταΰγετος", 22.35, 36.95, 6.0, -5.0, "left"),
    ("Ψηλορείτης", 24.77, 35.23, 0.0, -8.0, "center"),
    ("Φαλακρό", 24.09, 41.29, -6.0, 5.5, "right"),
    ("Ρίλα", 23.59, 42.18, 0.0, 7.5, "center"),
    ("Ίδη", 26.83, 39.70, 6.0, 4.5, "left"),
]
