#!/usr/bin/env bash
# Build and upload a new hl-hexcore sdist to PyPI.
#
# Requires a PyPI API token with upload rights for the `hl-hexcore` project:
#   TWINE_USERNAME=__token__ TWINE_PASSWORD=pypi-AgEIcHlwaS5vcmc... ./tools/release_pypi.sh
#
# What it does:
#   1. swaps README.md for the PyPI-safe variant (tools/make_pypi_readme.py)
#   2. python -m build --sdist   (sdist only; the [cuda] extra builds on install)
#   3. restores README.md
#   4. twine upload dist/hl_hexcore-*.tar.gz
set -euo pipefail
cd "$(dirname "$0")/.."

: "${TWINE_USERNAME:?set TWINE_USERNAME=__token__}"
: "${TWINE_PASSWORD:?set TWINE_PASSWORD=<pypi token>}"

python -m pip install -q build twine

python tools/make_pypi_readme.py > README.pypi.tmp
cp README.md README.github.tmp
cp README.pypi.tmp README.md
rm -f README.pypi.tmp
restore() { mv -f README.github.tmp README.md; }
trap restore EXIT

rm -rf dist/
python -m build --sdist

restore
trap - EXIT

twine check dist/hl_hexcore-*.tar.gz
twine upload dist/hl_hexcore-*.tar.gz

echo "uploaded -> https://pypi.org/project/hl-hexcore/"
