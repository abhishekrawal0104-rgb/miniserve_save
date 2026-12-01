#!/usr/bin/env bash
# Build a separate vLLM environment and run one experiment config in it (Kaggle/Colab, Linux).
#   bash scripts/vllm_job.sh configs/experiments/m1_english_baseline_vllm.yaml [--resume DIR]
# The environment goes under /tmp, not /kaggle/working, so it is not saved as notebook output.
set -euo pipefail
CONFIG="$1"; shift
VENV="${VLLM_VENV:-/tmp/vllm-env}"

if [ ! -x "$VENV/bin/python" ]; then
  python -m venv "$VENV" || { python -m pip install -q virtualenv && python -m virtualenv "$VENV"; }
  "$VENV/bin/python" -m pip install -q --upgrade pip
  "$VENV/bin/python" -m pip install -q -r requirements-vllm.txt
  "$VENV/bin/python" -m pip install -q --no-deps -e .
fi
"$VENV/bin/python" -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)"
"$VENV/bin/python" scripts/gpu_run.py --config "$CONFIG" "$@"
