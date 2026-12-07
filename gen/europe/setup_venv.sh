#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${ROOT_DIR}/.venv"

echo "=== Meteokav.gr Europe Synoptic Gallery — Environment Setup ==="
echo "Project root: ${ROOT_DIR}"

if [ ! -d "${VENV_DIR}" ]; then
    echo "Creating virtual environment in ${VENV_DIR}..."
    if ! python3 -m venv --system-site-packages "${VENV_DIR}" 2>/dev/null; then
        echo "Falling back to --without-pip (Debian/Ubuntu host without ensurepip)..."
        python3 -m venv --system-site-packages --without-pip "${VENV_DIR}"
    fi
fi

PYTHON_BIN="${VENV_DIR}/bin/python3"

if "${PYTHON_BIN}" -m pip --version >/dev/null 2>&1; then
    "${PYTHON_BIN}" -m pip install --upgrade pip
    "${PYTHON_BIN}" -m pip install -r "${ROOT_DIR}/requirements.txt"
elif command -v pip3 >/dev/null 2>&1; then
    echo "Using system pip3 with --python targeting ${PYTHON_BIN}..."
    pip3 --python "${PYTHON_BIN}" install --break-system-packages -r "${ROOT_DIR}/requirements.txt"
else
    echo "ERROR: Neither venv pip nor system pip3 found. Install python3-pip and python3-venv."
    exit 1
fi

echo "Verifying Python dependencies, europe_maps package & static assets..."
PYTHONPATH="${ROOT_DIR}" "${PYTHON_BIN}" - "${ROOT_DIR}" <<'EOF'
import pathlib, sys, lz4.block, pygrib, numpy, scipy, matplotlib, requests, PIL
import europe_maps, meteokav_map_core
root = pathlib.Path(sys.argv[1]).resolve()
required_assets = [
    "assets/ne_50m_coastline.geojson",
    "assets/ne_50m_borders.geojson",
    "assets/ne_50m_land.geojson",
    "assets/ne_50m_lakes.geojson",
    "assets/ne_10m_balkan_coastline.geojson",
    "assets/ne_10m_balkan_borders.geojson",
    "assets/ne_10m_balkan_land.geojson",
    "assets/ne_10m_balkan_lakes.geojson",
    "assets/ne_10m_balkan_rivers.geojson",
    "assets/greece_prefectures.geojson",
    "assets/era5_clim_1990_2019_nh.npz",
    "assets/meteokav_logo.png",
    "assets/meteokav_sqlogo.png",
]
for rel in required_assets:
    assert (root / rel).exists(), f"Missing required asset: {rel}"
clim = europe_maps.get_era5_climatology()
assert clim.period == "1990-2019", f"Unexpected ERA5 clim period: {clim.period}"
assert clim.t850_a0.shape[1] == europe_maps.NH_N_ROWS, f"Expected 0.25 deg T850 clim, got shape {clim.t850_a0.shape}"
total_series = (
    len(europe_maps.AIGFS_SLUGS)
    + len(europe_maps.HGEFS_SLUGS)
    + len(europe_maps.AIFS_SINGLE_SLUGS)
    + len(europe_maps.AIFS_ENS_ALL_SLUGS)
)
print("OK: Python deps (pygrib %s, lz4), europe_maps (%d series, %d views + polar), ERA5 %s (0.25d T850) & assets verified." % (pygrib.__version__, total_series, len(europe_maps.VIEW_NAMES), clim.period))
EOF

chmod +x "${ROOT_DIR}/generate_noaa_europe_gallery.py" "${ROOT_DIR}/generate_ecmwf_europe_gallery.py"
echo "Setup complete! Run:"
echo "  ${PYTHON_BIN} ${ROOT_DIR}/generate_noaa_europe_gallery.py --auto-latest --model both --view all"
echo "  ${PYTHON_BIN} ${ROOT_DIR}/generate_ecmwf_europe_gallery.py --auto-latest --model both --view all"
