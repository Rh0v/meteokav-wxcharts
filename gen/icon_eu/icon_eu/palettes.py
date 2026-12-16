#!/usr/bin/env python3
"""
Color Ramps, Levels, Tick Labels, Legal Footer & Place Label Definitions
for the Meteokav.gr DWD ICON-EU (~6.5 km) Gallery (`00Z`, `06Z`, `12Z`, `18Z`).
"""

import matplotlib.colors as mcolors
import numpy as np

# ---------------------------------------------------------------------------
# All 56 ICON-EU HD Map Slugs (55 forecast + static model topography)
# ---------------------------------------------------------------------------
ALL_SLUGS: list[str] = [
    "z500_mslp", "z850_mslp", "z925",
    "thick_850_1000", "thick_925_1000",
    "precip_mslp", "t850", "t925", "t2m", "theta_e850",
    "wind10m", "gust6h_max", "freezing_level", "wet_bulb_zero", "jet300",
    "rh_850_500", "rh850", "rh700", "rh500",
    "wind850", "wind700", "wind500", "wind_850_500", "shear_0_6km",
    "mlcape", "vort850", "vort700", "vort500", "topography",
    "total_cloud", "low_cloud", "medium_cloud", "high_cloud",
    "fog", "visibility",
    "mlcin", "htop_con", "lpi_con_max",
    "vv850", "vv700", "vv500",
    "snow_depth", "solar", "accum_precip", "precip_24h",
    # 11 derived diagnostic maps
    "tw2m", "td2m", "rh2m",
    "lapse_700_500", "lapse_850_500",
    "shear_0_1km", "shear_0_3km",
    "tadv_850", "pva_500",
    "mslp_tend3h", "dswe_24h",
]


def _interp_hex_ramp(hex_list: list[str], n_out: int) -> list[str]:
    """Piecewise-linear RGB interpolation across hex anchor colors into `n_out` discrete colors."""
    rgbs = np.array([mcolors.to_rgb(c) for c in hex_list], dtype=float)
    x_in = np.linspace(0.0, 1.0, len(rgbs))
    x_out = np.linspace(0.0, 1.0, n_out)
    out = np.column_stack([np.interp(x_out, x_in, rgbs[:, ch]) for ch in range(3)])
    return [mcolors.to_hex(np.clip(rgb, 0.0, 1.0)) for rgb in out]


# ---------------------------------------------------------------------------
# Color Ramps & Edge-Aligned Levels / Ticks (len(ticks) == len(levels) == len(colors) + 1)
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

Z850_LEVELS = np.arange(114, 168, 2, dtype=float)
Z850_COLORS = _interp_hex_ramp(Z500_COLORS, len(Z850_LEVELS) - 1)
Z850_TICKS = [str(int(v)) if (i > 0 and i < len(Z850_LEVELS) - 1 and int(v) % 4 == 0) else "" for i, v in enumerate(Z850_LEVELS)]

Z925_LEVELS = np.arange(46, 100, 2, dtype=float)
Z925_COLORS = _interp_hex_ramp(Z500_COLORS, len(Z925_LEVELS) - 1)
Z925_TICKS = [str(int(v)) if (i > 0 and i < len(Z925_LEVELS) - 1 and int(v) % 4 == 0) else "" for i, v in enumerate(Z925_LEVELS)]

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
# High-resolution 1 °C scale exclusively for Northern Greece (`north_greece_zoom`), preserving the 0 °C cyan->green break
T850_NG_LEVELS = np.arange(-24, 31, 1, dtype=float)
T850_NG_COLORS = _interp_hex_ramp(T850_COLORS[5:17], 24) + _interp_hex_ramp(T850_COLORS[17:32], 30)

# Low-level hypsometric thickness scales (28 continuous bins proportional to layer-mean virtual temperature)
THICK_COLORS = _interp_hex_ramp(T850_COLORS[5:34], 28)
THICK_850_1000_LEVELS = np.arange(1180, 1470, 10, dtype=float)
THICK_850_1000_TICKS = [str(int(v)) if (i > 0 and int(v) % 20 == 0) else "" for i, v in enumerate(THICK_850_1000_LEVELS)]
THICK_925_1000_LEVELS = np.arange(565, 710, 5, dtype=float)
THICK_925_1000_TICKS = [str(int(v)) if int(v) % 10 == 0 else "" for v in THICK_925_1000_LEVELS]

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
# High-resolution 1 °C scale exclusively for Northern Greece (`north_greece_zoom`), preserving the 0 °C cyan->green break
T2M_NG_LEVELS = np.arange(-20, 43, 1, dtype=float)
T2M_NG_COLORS = _interp_hex_ramp(T2M_COLORS[5:15], 20) + _interp_hex_ramp(T2M_COLORS[15:36], 42)

# Screen-level Dewpoint (27 bins: 12 sub-zero <=0 °C + 15 >=0 °C; plus 1 °C N. Greece ramp)
TD2M_LEVELS = np.arange(-24, 30, 2, dtype=float)
TD2M_TICKS = [str(int(v)) for v in TD2M_LEVELS]
_TD_COLD_ANCHORS = ["#475569", "#6d28d9", "#1d4ed8", "#0284c7", "#38bdf8", "#a5f3fc"]
_TD_WARM_ANCHORS = ["#6ee7b7", "#34d399", "#22c55e", "#84cc16", "#fde047", "#f59e0b", "#ef4444", "#dc2626", "#9333ea"]
TD2M_COLORS = _interp_hex_ramp(_TD_COLD_ANCHORS, 12) + _interp_hex_ramp(_TD_WARM_ANCHORS, 14)
TD2M_NG_LEVELS = np.arange(-20, 29, 1, dtype=float)
TD2M_NG_COLORS = _interp_hex_ramp(_TD_COLD_ANCHORS, 20) + _interp_hex_ramp(_TD_WARM_ANCHORS, 28)

PRECIP_COLORS = [
    "#a8e6ff", "#5cc2ff", "#1e90ff", "#0055cc", "#00c853", "#64dd17",
    "#ffd600", "#ff9100", "#ff3d00", "#d50000", "#aa00ff", "#7b1fa2",
    "#4a0072", "#28003d",
]
PRECIP_LEVELS_BY_PERIOD: dict[int, list[float]] = {
    1: [0.1, 0.3, 0.6, 1, 2, 3.5, 5, 8, 12, 18, 25, 35, 50, 75, 110],
    3: [0.1, 0.3, 0.7, 1.5, 3, 5, 8, 12, 18, 25, 35, 50, 70, 95, 130],
}

WIND10M_LEVELS = [0, 12, 20, 29, 39, 50, 62, 75, 89, 103, 118, 135, 160]
WIND10M_COLORS = [
    "#e6f4ea", "#b7e4c7", "#74c69d", "#52b788", "#40916c", "#ffd166",
    "#fca311", "#f77f00", "#e63946", "#b5179e", "#7209b7", "#3a0ca3",
]
WIND10M_BF_NOTES: list[tuple[int, str]] = [
    (1, "3Bf"), (2, "4Bf"), (3, "5Bf"), (4, "6Bf"), (5, "7Bf"),
    (6, "8Bf"), (7, "9Bf"), (8, "10Bf"), (9, "11Bf"), (10, "12Bf"),
]

GUST_LEVELS = [0, 20, 29, 39, 50, 62, 75, 89, 103, 118, 135, 155, 180]
GUST_COLORS = [
    "#ecfdf5", "#bae6fd", "#67e8f9", "#34d399", "#a3e635",
    "#facc15", "#fb923c", "#f97316", "#ef4444", "#dc2626",
    "#a855f7", "#581c87",
]
GUST_BF_NOTES: list[tuple[int, str]] = [
    (1, "4Bf"), (2, "5Bf"), (3, "6Bf"), (4, "7Bf"), (5, "8Bf"),
    (6, "9Bf"), (7, "10Bf"), (8, "11Bf"), (9, "12Bf+"),
]

JET300_LEVELS = [90, 110, 130, 150, 175, 200, 225, 250, 280, 310, 350, 400]
JET300_COLORS = [
    "#7dd3fc", "#38bdf8", "#0284c7", "#0369a1", "#4ade80", "#facc15",
    "#fb923c", "#ef4444", "#dc2626", "#a855f7", "#6b21a8",
]

FREEZE_LEVELS = [0, 200, 400, 600, 800, 1000, 1200, 1500, 1800, 2100, 2400, 2800, 3200, 3600, 4200, 5000]
FREEZE_COLORS = [
    "#4c1d95", "#6d28d9", "#2563eb", "#0284c7", "#06b6d4",
    "#38bdf8", "#a5f3fc", "#6ee7b7", "#34d399", "#84cc16",
    "#bef264", "#fde047", "#fbbf24", "#f97316", "#dc2626",
]

RH_LEVELS = [10, 20, 30, 40, 50, 60, 70, 80, 85, 90, 95, 100]
RH_COLORS = [
    "#c2410c", "#ea580c", "#f59e0b", "#fcd34d", "#fef3c7",
    "#ecfdf5", "#a7f3d0", "#5eead4", "#38bdf8", "#0284c7", "#1d4ed8",
]

UPPER_WIND_LEVELS: dict[int, list[int]] = {
    850: [0, 12, 20, 30, 40, 50, 65, 80, 95, 110, 130, 155, 185],
    700: [0, 15, 25, 35, 50, 65, 80, 100, 120, 140, 165, 195, 230],
    500: [0, 20, 35, 50, 65, 85, 105, 125, 150, 175, 205, 240, 280],
}
UPPER_WIND_COLORS = [
    "#eff6ff", "#bae6fd", "#7dd3fc", "#38bdf8", "#34d399", "#a3e635",
    "#facc15", "#fb923c", "#f97316", "#ef4444", "#dc2626", "#7e22ce",
]

TOPO_LEVELS = [0, 1, 50, 100, 200, 300, 450, 600, 800, 1000, 1250, 1500, 1800, 2200, 2700, 3500, 4500]
TOPO_TICKS = ["0", "", "50", "100", "200", "300", "450", "600", "800", "1000", "1250", "1500", "1800", "2200", "2700", "3500", "4500"]
TOPO_COLORS = [
    "#cce5f6", "#a7e3a1", "#7fd37b", "#57bf5d", "#82cc4d", "#b4d94e",
    "#dedb59", "#ebc24d", "#e29c3b", "#cf782f", "#b85826", "#9b4222",
    "#7d3320", "#6b3b3b", "#8c858b", "#cbd5e1",
]

THETA_E_LEVELS = np.arange(-12, 92, 4, dtype=float)
THETA_E_COLORS = _interp_hex_ramp(
    [
        "#475569", "#4338ca", "#1d4ed8", "#0284c7", "#22d3ee", "#99f6e4",
        "#34d399", "#84cc16", "#fde047", "#fbbf24", "#f97316", "#ef4444",
        "#b91c1c", "#9333ea", "#4a044e",
    ],
    len(THETA_E_LEVELS) - 1,
)

UPPER_WIND_850_500_LEVELS = [0, 15, 25, 35, 50, 65, 80, 95, 115, 135, 160, 185, 220]

SHEAR01_LEVELS = [0, 2, 4, 6, 8, 10, 12, 15, 18, 22, 26, 32, 40]
SHEAR03_LEVELS = [0, 3, 6, 9, 12, 15, 18, 21, 25, 30, 35, 42, 50]
SHEAR06_LEVELS = [0, 4, 8, 10, 12.5, 15, 17.5, 20, 22.5, 25, 30, 35, 45]
SHEAR06_COLORS = [
    "#f1f5f9", "#cbd5e1", "#7dd3fc", "#38bdf8", "#34d399", "#a3e635",
    "#facc15", "#fb923c", "#f97316", "#ef4444", "#dc2626", "#9333ea",
]

LAPSE_LEVELS = [3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5]
LAPSE_COLORS = [
    "#e2e8f0", "#cbd5e1", "#93c5fd", "#38bdf8", "#6ee7b7", "#a3e635",
    "#fde047", "#facc15", "#fb923c", "#ef4444", "#dc2626", "#9333ea",
]

MLCAPE_LEVELS = [25, 50, 100, 250, 500, 750, 1000, 1500, 2000, 2500, 3000, 4000, 5000]
MLCAPE_COLORS = [
    "#cffafe", "#67e8f9", "#34d399", "#4ade80", "#a3e635", "#fde047",
    "#facc15", "#fb923c", "#f97316", "#ef4444", "#dc2626", "#9333ea",
]

VORT_LEVELS = [-60, -40, -25, -15, -8, -4, 0, 4, 8, 15, 25, 40, 60, 85]
VORT_COLORS = [
    "#1e1b4b", "#1d4ed8", "#0284c7", "#38bdf8", "#93c5fd", "#eff6ff",
    "#fffbeb", "#fde68a", "#fbbf24", "#f97316", "#ef4444", "#b91c1c", "#7e22ce",
]

TADV_LEVELS = [-4.0, -2.5, -1.5, -1.0, -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1.0, 1.5, 2.5, 4.0]
TADV_COLORS = [
    "#1e1b4b", "#1d4ed8", "#0284c7", "#38bdf8", "#7dd3fc", "#bae6fd",
    "#f8fafc",
    "#fef08a", "#fde047", "#fb923c", "#f97316", "#dc2626", "#7f1d1d",
]

PVA_LEVELS = [-40, -28, -18, -11, -6, -3, -1, 1, 3, 6, 11, 18, 28, 40]
PVA_COLORS = [
    "#1e1b4b", "#1d4ed8", "#0284c7", "#38bdf8", "#93c5fd", "#e0f2fe",
    "#f8fafc",
    "#fef3c7", "#fde047", "#fb923c", "#ef4444", "#b91c1c", "#7e22ce",
]

TEND3H_LEVELS = [-10, -7, -5, -3.5, -2, -1, -0.5, 0.5, 1, 2, 3.5, 5, 7, 10]
TEND3H_COLORS = [
    "#4a044e", "#7e22ce", "#be123c", "#ef4444", "#fb923c", "#fde047",
    "#f8fafc",
    "#dbeafe", "#7dd3fc", "#38bdf8", "#0284c7", "#1d4ed8", "#1e3a8a",
]

DSWE_LEVELS = [-50, -30, -15, -8, -4, -1.5, -0.5, 0.5, 1.5, 4, 8, 15, 30, 50]
DSWE_COLORS = [
    "#7c2d12", "#c2410c", "#ea580c", "#f59e0b", "#fbbf24", "#fde68a",
    "#f8fafc",
    "#cffafe", "#67e8f9", "#38bdf8", "#0284c7", "#2563eb", "#6d28d9",
]

CLOUD_LEVELS = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]
CLOUD_COLORS = [
    "#ffffff", "#f1f5f9", "#e2e8f0", "#cbd5e1", "#b0bec5", "#94a3b8",
    "#78909c", "#64748b", "#526378", "#415266", "#334155",
]

FOG_LEVELS = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
FOG_COLORS = [
    "#fef9c3", "#fde047", "#facc15", "#fb923c", "#f97316",
    "#ef4444", "#dc2626", "#c026d3", "#9333ea", "#581c87",
]

VIS_LEVELS = [0, 0.2, 0.5, 1, 2, 4, 7, 10, 15, 20, 30]
VIS_COLORS = [
    "#4a044e", "#881337", "#dc2626", "#ea580c", "#f59e0b",
    "#fde047", "#bef264", "#6ee7b7", "#bae6fd", "#f1f5f9",
]

HTOP_CON_LEVELS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14]
HTOP_CON_COLORS = [
    "#e0f2fe", "#bae6fd", "#7dd3fc", "#38bdf8", "#34d399", "#a3e635",
    "#fde047", "#fb923c", "#f97316", "#ef4444", "#dc2626", "#9333ea",
]

LPI_LEVELS = [0.5, 1, 2, 4, 7, 10, 15, 20, 30, 45, 60]
LPI_COLORS = [
    "#fef9c3", "#fef08a", "#fde047", "#facc15", "#fb923c",
    "#f97316", "#ef4444", "#dc2626", "#c026d3", "#7e22ce",
]

MLCIN_LEVELS = [-500, -300, -200, -150, -100, -75, -50, -25, -10, -1, 1]
MLCIN_TICKS = ["-500", "-300", "-200", "-150", "-100", "-75", "-50", "-25", "-10", "-1", "0"]
MLCIN_COLORS = [
    "#991b1b", "#dc2626", "#ef4444", "#f97316", "#fb923c",
    "#facc15", "#fde047", "#bef264", "#bbf7d0", "#ecfeff",
]

VV_LEVELS = [-100, -60, -35, -20, -10, -5, -2, 2, 5, 10, 20, 35, 60, 100]
VV_COLORS = [
    "#451a03", "#92400e", "#d97706", "#f59e0b", "#fcd34d", "#fef3c7",
    "#f8fafc",
    "#ccfbf1", "#5eead4", "#14b8a6", "#0284c7", "#2563eb", "#6d28d9",
]

SWE_LEVELS = [0.5, 2, 5, 10, 20, 35, 50, 75, 100, 150, 250, 400, 750, 1500]
SWE_COLORS = [
    "#e0f2fe", "#bae6fd", "#7dd3fc", "#38bdf8", "#0ea5e9", "#0284c7", "#2563eb",
    "#4338ca", "#6d28d9", "#7e22ce", "#a21caf", "#86198f", "#4a044e",
]

SOLAR_LEVELS = [5, 25, 50, 100, 175, 250, 350, 450, 550, 650, 750, 850, 950, 1100]
SOLAR_COLORS = [
    "#fef9c3", "#fef08a", "#fde047", "#facc15", "#fbbf24", "#fb923c", "#f97316",
    "#ea580c", "#ef4444", "#dc2626", "#be123c", "#9d174d", "#701a75",
]

ACCUM_PRECIP_LEVELS = [0.5, 1, 2, 5, 10, 15, 25, 40, 60, 85, 115, 150, 200, 300, 450]
PRECIP_24H_LEVELS = [0.5, 1, 2, 4, 8, 12, 20, 30, 45, 65, 90, 120, 160, 220, 300]

ICON_EU_FOOTER_TPL = (
    "METEOKAV.GR  ·  Data: Deutscher Wetterdienst (DWD) ICON-EU "
    "(~6.5 km, Open Data) · Run: {run_txt} · Visualized by Meteokav.gr"
)
UKMO_FOOTER_TPL = ICON_EU_FOOTER_TPL

# ---------------------------------------------------------------------------
# Significant Place Labels & Mountain Ranges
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

# Backward-compatible aliases
EUROPE_PLACES: list[PlaceSpec] = EUROPE_CITIES
GREECE_PLACES: list[PlaceSpec] = GREECE_CITIES

NORTH_GREECE_PLACES: list[PlaceSpec] = [
    ("Kavala", 24.41, 40.94, -2.0, 8.0, "center", True),
    ("Drama", 24.15, 41.15, -5.0, 5.5, "right", True),
    ("Thessaloniki", 22.94, 40.64, -5.5, 5.5, "right", True),
    ("Eleftheroupoli", 24.25, 40.91, -5.5, -5.5, "right", False),
    ("Chrysoupoli", 24.69, 40.98, 5.0, -6.5, "left", False),
    ("K. Nevrokopi", 23.86, 41.34, -5.5, 5.5, "right", False),
    ("Paranesti", 24.50, 41.27, 0.0, -7.8, "center", False),
    ("Xanthi", 24.89, 41.13, 5.5, 5.0, "left", False),
    ("Komotini", 25.40, 41.12, 5.0, 5.5, "left", False),
    ("Alexandroupoli", 25.87, 40.85, 5.0, -6.5, "left", False),
    ("Didymoteicho", 26.50, 41.35, -5.0, -5.5, "right", False),
    ("Orestiada", 26.53, 41.50, -5.0, 5.5, "right", False),
    ("Serres", 23.55, 41.09, 5.0, -5.5, "left", False),
    ("Sidirokastro", 23.39, 41.24, -5.0, 5.5, "right", False),
    ("Kilkis", 22.87, 40.99, -5.0, 5.5, "right", False),
    ("Polygyros", 23.44, 40.37, 5.5, -5.5, "left", False),
    ("Katerini", 22.51, 40.27, -5.5, -5.0, "right", False),
    ("Veria", 22.20, 40.52, -5.5, -5.5, "right", False),
    ("Edessa", 22.05, 40.80, 5.0, 4.5, "left", False),
    ("Kozani", 21.79, 40.30, 0.0, -8.5, "center", False),
    ("Ptolemaida", 21.68, 40.51, 0.0, 7.5, "center", False),
    ("Florina", 21.41, 40.78, -5.0, 0.0, "right", False),
    ("Kastoria", 21.27, 40.52, 5.0, -5.5, "left", False),
    ("Thasos", 24.65, 40.68, 0.0, -8.5, "center", False),
    ("Samothraki", 25.53, 40.47, 0.0, -8.5, "center", False),
    ("Limnos", 25.22, 39.90, 0.0, -8.5, "center", False),
]
