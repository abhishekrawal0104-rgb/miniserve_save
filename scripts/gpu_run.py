"""GPU entry point for Kaggle/Colab (and for scripts/kaggle_job.py).

    python scripts/gpu_run.py --config configs/experiments/m1_english_baseline.yaml
    python scripts/gpu_run.py --config ... --resume results/<exp>/<run_id>

Refuses to run without CUDA (a GPU experiment must never silently run on CPU), logs the GPU,
runs the experiment through ``miniserve.bench.run`` and zips the run folder next to it.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import sys

logger = logging.getLogger("gpu_run")


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args(argv)

    import torch

    if not torch.cuda.is_available():
        print("error: CUDA is not available; GPU experiments do not fall back to CPU",  # noqa: T201
              file=sys.stderr)
        return 2
    smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
    logger.info("GPU: %s\n%s", torch.cuda.get_device_name(0), smi.stdout)

    from miniserve.bench.run import main as run_main

    run_args = ["--config", args.config, "--results-root", args.results_root,
                "--data-dir", args.data_dir]
    if args.resume:
        run_args += ["--resume", args.resume]
    run_dir = run_main(run_args)
    archive = shutil.make_archive(str(run_dir), "zip", root_dir=run_dir)
    logger.info("run folder: %s\nzip: %s", run_dir, archive)
    return 0


if __name__ == "__main__":
    sys.exit(main())
