#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${ROOT_DIR}/.venv"

echo "=== Meteokav.gr ECMWF IFS 0.1 deg HD Gallery — Environment Setup ==="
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
    "${PYTHON_BIN}" -m pip install -r "${ROOT_DIR}/requirements_ecmwf_hd.txt"
elif command -v pip3 >/dev/null 2>&1; then
    echo "Using system pip3 with --python targeting ${PYTHON_BIN}..."
    pip3 --python "${PYTHON_BIN}" install --break-system-packages -r "${ROOT_DIR}/requirements_ecmwf_hd.txt"
else
    echo "ERROR: Neither venv pip nor system pip3 found. Install python3-pip and python3-venv."
    exit 1
fi

echo "Verifying ECMWF HD Python dependencies & 50m/10m Natural Earth assets..."
cd "${ROOT_DIR}"
PYTHONPATH="${ROOT_DIR}" "${PYTHON_BIN}" - <<'EOF'
import pathlib, pygrib, numpy, scipy, matplotlib, requests, PIL, ecmwf_hd, ecmwf_hd_map_core
root = pathlib.Path(".").resolve()
required_assets = [
    "assets/ne_50m_coastline.geojson",
    "assets/ne_50m_borders.geojson",
    "assets/ne_50m_land.geojson",
    "assets/ne_10m_balkan_coastline.geojson",
    "assets/ne_10m_balkan_borders.geojson",
    "assets/ne_10m_balkan_land.geojson",
    "assets/ne_10m_balkan_lakes.geojson",
    "assets/ne_10m_balkan_rivers.geojson",
    "assets/greece_prefectures.geojson",
    "assets/meteokav_logo.png",
    "assets/meteokav_sqlogo.png",
]
for rel in required_assets:
    assert (root / rel).exists(), f"Missing required asset: {rel}"
print("OK: pygrib %s, ecmwf_hd (%d slugs), and all 50m/10m/prefecture assets verified." % (pygrib.__version__, len(ecmwf_hd.ALL_SLUGS)))
EOF

chmod +x "${ROOT_DIR}/generate_ecmwf_hd_gallery.py"
echo "Setup complete! Run:"
echo "  ${PYTHON_BIN} ${ROOT_DIR}/generate_ecmwf_hd_gallery.py --auto-latest --view all"
