#!/bin/bash
# Prepare official WikiText-2 GPT-2 BPE token streams (and optional pretrained
# OpenAI gpt2-large 774M stage fixtures) for the llm.c training benchmark.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DATA_DIR="${1:-$SCRIPT_DIR/data}"

python3 "${SCRIPT_DIR}/prepare_data.py" "${DATA_DIR}"
