#!/bin/bash
# Download PubChem 3D pharmaceutical SDFs (Caffeine CID 2519, Ibuprofen CID 3672,
# Aspirin CID 2244) and generate converged PySCF RHF-CCSD spin-orbital .exabin fixtures.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${SCRIPT_DIR}"

python3 "${SCRIPT_DIR}/prepare_data.py" "$@"
