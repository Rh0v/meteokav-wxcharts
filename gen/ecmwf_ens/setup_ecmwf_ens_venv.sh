#!/usr/bin/env bash
# Standalone virtual environment installer for the ECMWF IFS-ENS 51-Member Map Pipeline
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-.venv}"

if [[ ! -d "$VENV_DIR" ]]; then
  echo "[ecmwf_ens] Creating venv in $VENV_DIR using $PYTHON_BIN..."
  if ! "$PYTHON_BIN" -m venv --system-site-packages "$VENV_DIR" 2>/dev/null; then
    echo "[ecmwf_ens] Falling back to --without-pip..."
    "$PYTHON_BIN" -m venv --system-site-packages --without-pip "$VENV_DIR"
  fi
fi

VENV_PY="$VENV_DIR/bin/python3"
if "$VENV_PY" -m pip --version >/dev/null 2>&1; then
  "$VENV_PY" -m pip install --upgrade pip wheel
  "$VENV_PY" -m pip install -r "$SCRIPT_DIR/requirements_ecmwf_ens.txt"
elif command -v pip3 >/dev/null 2>&1; then
  pip3 --python "$VENV_PY" install --break-system-packages -r "$SCRIPT_DIR/requirements_ecmwf_ens.txt"
else
  echo "ERROR: Neither venv pip nor system pip3 found. Install python3-pip and python3-venv."
  exit 1
fi

echo "[ecmwf_ens] Verifying imports & required assets..."
PYTHONPATH="$SCRIPT_DIR" "$VENV_PY" - <<'EOF'
import pathlib, matplotlib, numpy, PIL, pygrib, requests, scipy, ecmwf_ens, ecmwf_ens_map_core
root = pathlib.Path(".").resolve()
required_assets = [
    "assets/era5_clim_1990_2019_nh.npz",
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
    "assets/meteokav_logo.png",
    "assets/meteokav_sqlogo.png",
]
for rel in required_assets:
    assert (root / rel).exists(), f"Missing required asset: {rel}"
print("OK: pygrib %s, ecmwf_ens (%d parameter families), ERA5 climatology, and all 50m/10m/prefecture assets verified." % (pygrib.__version__, len(ecmwf_ens.ALL_SLUGS)))
EOF

chmod +x "$SCRIPT_DIR/generate_ecmwf_ens_gallery.py"
echo "Setup complete! Run:"
echo "  $VENV_PY $SCRIPT_DIR/generate_ecmwf_ens_gallery.py --auto-latest --view all"
