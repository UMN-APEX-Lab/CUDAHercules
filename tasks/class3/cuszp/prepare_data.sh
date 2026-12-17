#!/bin/bash
# Download Argonne National Laboratory SDRBench 3D scientific simulation volumes
# (Hurricane-ISABEL, EXASKY-NYX, Miranda) for multi-regime cuSZp verification.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${SCRIPT_DIR}"

python3 "${SCRIPT_DIR}/prepare_data.py" "$@"
