#!/usr/bin/env bash
# Build a separate vLLM environment and run one experiment config in it (Kaggle/Colab, Linux).
#   bash scripts/vllm_job.sh configs/experiments/m1_english_baseline_vllm.yaml [--resume DIR]
# The environment goes under /tmp, not /kaggle/working, so it is not saved as notebook output.
set -euo pipefail
CONFIG="$1"; shift
VENV="${VLLM_VENV:-/tmp/vllm-env}"
# vLLM 0.6.6.post1 publishes wheels for Python 3.9-3.12 only, and Kaggle's image has 3.13, so
# the environment gets its own Python 3.12 through uv (which downloads it if needed). The
# Python actually used is printed below and recorded in each run's run.json.
PYVER="${VLLM_PYTHON:-3.12}"

if [ ! -x "$VENV/bin/python" ]; then
  python -m pip install -q uv
  python -m uv venv --python "$PYVER" "$VENV"
  python -m uv pip install -q --python "$VENV/bin/python" -r requirements-vllm.txt
  python -m uv pip install -q --python "$VENV/bin/python" --no-deps -e .
fi
"$VENV/bin/python" -c "import sys, vllm, torch; print('python', sys.version.split()[0], 'vllm', vllm.__version__, 'torch', torch.__version__)"
"$VENV/bin/python" scripts/gpu_run.py --config "$CONFIG" "$@"
