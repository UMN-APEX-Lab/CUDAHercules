#!/bin/bash
# Download PSE Ethereum Foundation Semaphore v4 BN254 .zkey ceremony SRS & R1CS files.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="${CUDA_HERCULES_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"

python3 "${REPO_ROOT}/scripts/prepare_zk_data.py" "$@"
