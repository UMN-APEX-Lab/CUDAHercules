#!/bin/bash
# Prepare PSE Ethereum Foundation Semaphore v4 .zkey ceremony SRS files and
# verify Icicle BN254 CUDA reference backend libraries.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
BACKEND_DIR="${SCRIPT_DIR}/cuda_backend"
cd "${SCRIPT_DIR}"

python3 "${REPO_ROOT}/scripts/prepare_zk_data.py"

BACKEND_FILES=(
  cuda/libicicle_backend_cuda_device.so
  bn254/cuda/libicicle_backend_cuda_curve_bn254.so
  bn254/cuda/libicicle_backend_cuda_field_bn254.so
)

file_ok() {
  local path="$1"
  [ -s "$path" ] && [ "$(stat -c '%s' "$path")" -gt 1024 ]
}

missing_backend=0
for f in "${BACKEND_FILES[@]}"; do
  if ! file_ok "${BACKEND_DIR}/${f}"; then
    missing_backend=1
    break
  fi
done

if [ "${missing_backend}" -eq 1 ]; then
  echo "Icicle ZK: CUDA backend libraries missing; downloading Icicle BN254 CUDA backend."
  bash "${SCRIPT_DIR}/setup_cuda_backend.sh"
else
  echo "Icicle ZK: CUDA backend libraries already present."
fi

echo "Icicle ZK: data preparation complete."
