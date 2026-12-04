"""Run a command on a Kaggle T4 GPU from the laptop: upload code, submit, wait, fetch.

    python scripts/kaggle_job.py run --job gpu-test --cmd "pytest -m gpu -v tests/test_gpu_qwen.py"
    python scripts/kaggle_job.py status --job gpu-test
    python scripts/kaggle_job.py fetch --job gpu-test

How it works:
1. ``git archive HEAD`` (committed files only, so git-ignored ``data/`` never leaves the laptop)
   plus a ``MINISERVE_COMMIT`` file is uploaded as the private dataset ``<user>/miniserve-code``.
   Uncommitted changes to tracked files are refused, so every GPU result maps to one commit.
2. A generated runner script is pushed as the private kernel ``<user>/miniserve-<job>`` with
   GPU (machine shape ``NvidiaTeslaT4``) and internet on. On Kaggle it checks the GPU name,
   unpacks the code, ``pip install -e ".[dev,bench]"``, runs the command, and writes
   ``job.log``, ``job_info.json`` and any ``results/`` folder to ``/kaggle/working``.
3. ``wait`` polls ``kaggle kernels status``; ``fetch`` downloads the outputs into
   ``kaggle_runs/<job>/<UTC time>/`` (git-ignored) and prints the outcome.

The runner always exits 0 so Kaggle keeps its outputs; the real outcome (``finished``,
``command_failed``, ``gpu_mismatch``) and the command's exit code are in ``job_info.json``.
A wrong GPU is an error, never a silent substitute (CLAUDE.md golden rule 4).

Needs ``pip install -e ".[kaggle]"`` and a Kaggle API token (Kaggle -> Settings -> API).
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger("kaggle_job")

REPO_ROOT = Path(__file__).resolve().parents[1]
CODE_DATASET_SLUG = "miniserve-code"
CODE_ARCHIVE = "miniserve-code.tar.gz"
COMMIT_FILE = "MINISERVE_COMMIT"
RUNNER_FILE = "kaggle_runner.py"
DEFAULT_ACCELERATOR = "NvidiaTeslaT4"
DEFAULT_EXPECT_GPU = "T4"
_JOB_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")
_STATUS_ALIASES = {
    "complete": "complete",
    "error": "error",
    "running": "running",
    "queued": "queued",
    "cancelrequested": "cancelled",
    "cancelacknowledged": "cancelled",
}


class JobError(RuntimeError):
    """A Kaggle job could not be prepared, submitted or fetched."""


# ----------------------------------------------------------------------------- metadata


def kernel_slug(job: str) -> str:
    if not _JOB_NAME.fullmatch(job):
        raise ValueError(
            f"job name {job!r} must be 1-40 chars of lowercase letters, digits and '-'"
        )
    return f"miniserve-{job}"


def kernel_metadata(
    *, user: str, job: str, code_file: str, accelerator: str = DEFAULT_ACCELERATOR
) -> dict[str, Any]:
    """kernel-metadata.json for a private GPU script with the code dataset attached."""
    slug = kernel_slug(job)
    return {
        "id": f"{user}/{slug}",
        "title": slug,
        "code_file": code_file,
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "true",
        "machine_shape": accelerator,
        "dataset_sources": [f"{user}/{CODE_DATASET_SLUG}"],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }


def dataset_metadata(*, user: str) -> dict[str, Any]:
    return {
        "id": f"{user}/{CODE_DATASET_SLUG}",
        "title": CODE_DATASET_SLUG,
        "licenses": [{"name": "other"}],
    }


def parse_status(cli_output: str) -> str:
    """Normalise ``kaggle kernels status`` output to queued/running/complete/error/cancelled."""
    match = re.search(r'has status "([^"]+)"', cli_output)
    if not match:
        if "Authentication required" in cli_output:
            return "auth_required"
        return "unknown"  # e.g. a transient network error
    raw = match.group(1).rsplit(".", 1)[-1].lower()
    return _STATUS_ALIASES.get(raw, "unknown")


# ----------------------------------------------------------------------------- staging


def stage_code(repo: Path, stage: Path, *, user: str) -> str:
    """Write the committed tree (+ commit hash) and dataset metadata into ``stage``."""
    dirty = _git(repo, "status", "--porcelain", "--untracked-files=no")
    if dirty:
        raise JobError(
            "refusing to upload: uncommitted changes to tracked files (commit them first so "
            f"the GPU result maps to one commit):\n{dirty}"
        )
    commit = _git(repo, "rev-parse", "HEAD")
    tar_bytes = subprocess.run(
        ["git", "archive", "--format=tar", "HEAD"], cwd=repo, check=True, capture_output=True
    ).stdout

    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    with (
        tarfile.open(fileobj=io.BytesIO(tar_bytes)) as src,
        tarfile.open(stage / CODE_ARCHIVE, "w:gz") as dst,
    ):
        for member in src.getmembers():
            dst.addfile(member, src.extractfile(member) if member.isfile() else None)
        data = commit.encode("utf-8")
        info = tarfile.TarInfo(COMMIT_FILE)
        info.size = len(data)
        dst.addfile(info, io.BytesIO(data))
    _write_json(stage / "dataset-metadata.json", dataset_metadata(user=user))
    return commit


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- runner

_RUNNER_TEMPLATE = r'''"""Generated by scripts/kaggle_job.py: runs one command on a Kaggle GPU."""
import json, os, platform, shutil, subprocess, sys, tarfile
from datetime import datetime, timezone
from pathlib import Path

COMMAND = __COMMAND__
EXPECT_GPU = __EXPECT_GPU__
CODE_ARCHIVE = __CODE_ARCHIVE__
COMMIT_FILE = __COMMIT_FILE__
# Environment overrides exist only so the runner can be tested off Kaggle.
INPUT_ROOT = Path(os.environ.get("KJOB_INPUT_ROOT", "/kaggle/input"))
WORK = Path(os.environ.get("KJOB_WORK", "/kaggle/working"))
CODE_DIR = Path(os.environ.get("KJOB_CODE_DIR", "/tmp/miniserve"))


def now():
    return datetime.now(timezone.utc).isoformat()


def gpu_name():
    fake = os.environ.get("KJOB_FAKE_GPU_NAME")
    if fake is not None:
        return fake
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             check=True, capture_output=True, text=True).stdout
        return out.strip().splitlines()[0] if out.strip() else "none"
    except (OSError, subprocess.SubprocessError) as exc:
        return f"none ({exc})"


def find_code():
    archives = sorted(INPUT_ROOT.rglob(CODE_ARCHIVE))
    if archives:
        if CODE_DIR.exists():
            shutil.rmtree(CODE_DIR)
        CODE_DIR.mkdir(parents=True)
        with tarfile.open(archives[0]) as tar:
            try:
                tar.extractall(CODE_DIR, filter="data")
            except TypeError:  # Python < 3.11.4 has no extraction filters
                tar.extractall(CODE_DIR)
        return CODE_DIR
    commits = sorted(INPUT_ROOT.rglob(COMMIT_FILE))  # Kaggle may have unpacked the archive
    if commits:  # ... under the read-only /kaggle/input: copy it so the job can write results/
        if CODE_DIR.exists():
            shutil.rmtree(CODE_DIR)
        shutil.copytree(commits[0].parent, CODE_DIR)
        return CODE_DIR
    raise SystemExit(f"code archive {CODE_ARCHIVE} not found under {INPUT_ROOT}")


def link_results(code):
    """Make the job's results/ live inside WORK, so every result file is in Kaggle's saved
    output as soon as it is written (not only if the job reaches its end). Returns "live", or
    "copied" where symlinks are unavailable (then results/ is copied at the end)."""
    live = WORK / "results"
    probe = WORK / ".symlink_probe"
    try:
        os.symlink(WORK, probe, target_is_directory=True)
        probe.unlink()
    except OSError as exc:
        print(f"[kaggle_runner] no symlinks here ({exc}); results/ is copied at the end",
              flush=True)
        return "copied"
    src = code / "results"
    if src.is_dir():
        shutil.copytree(src, live, dirs_exist_ok=True)
        shutil.rmtree(src)
    live.mkdir(parents=True, exist_ok=True)
    os.symlink(live, src, target_is_directory=True)
    return "live"


def run_logged(cmd, cwd, log):
    log.write(f"$ {cmd}\n")
    log.flush()
    proc = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace")
    for line in proc.stdout:
        sys.stdout.write(line)
        log.write(line)
        log.flush()
    return proc.wait()


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    info = {"command": COMMAND, "expect_gpu": EXPECT_GPU, "start_time": now(),
            "end_time": None, "gpu_name": gpu_name(), "commit": None,
            "python_version": platform.python_version(), "status": None, "exit_code": None,
            "results_mode": None}

    def save(status):
        info["status"], info["end_time"] = status, now()
        (WORK / "job_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        print(f"[kaggle_runner] status={status} exit_code={info['exit_code']}", flush=True)

    if EXPECT_GPU and EXPECT_GPU not in info["gpu_name"]:
        print(f"[kaggle_runner] expected a {EXPECT_GPU} GPU, got {info['gpu_name']!r}", flush=True)
        save("gpu_mismatch")
        return
    code = find_code()
    info["commit"] = (code / COMMIT_FILE).read_text(encoding="utf-8").strip()
    info["results_mode"] = link_results(code)
    with open(WORK / "job.log", "w", encoding="utf-8") as log:
        if not os.environ.get("KJOB_SKIP_INSTALL"):
            rc = run_logged(f'"{sys.executable}" -m pip install -q -e ".[dev,bench]"', code, log)
            if rc != 0:
                info["exit_code"] = rc
                save("install_failed")
                return
        info["exit_code"] = run_logged(COMMAND, code, log)
    if info["results_mode"] == "copied" and (code / "results").is_dir():
        shutil.copytree(code / "results", WORK / "results", dirs_exist_ok=True)
    save("finished" if info["exit_code"] == 0 else "command_failed")


main()
'''


def render_runner(*, command: str, expect_gpu: str | None) -> str:
    """The Python script Kaggle executes; values are embedded as JSON literals."""
    replacements = {
        "__COMMAND__": json.dumps(command),
        "__EXPECT_GPU__": json.dumps(expect_gpu or ""),
        "__CODE_ARCHIVE__": json.dumps(CODE_ARCHIVE),
        "__COMMIT_FILE__": json.dumps(COMMIT_FILE),
    }
    text = _RUNNER_TEMPLATE
    for key, value in replacements.items():
        text = text.replace(key, value)
    return text


# ----------------------------------------------------------------------------- Kaggle CLI


def kaggle_cli(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    exe = shutil.which("kaggle", path=str(Path(sys.executable).parent)) or shutil.which("kaggle")
    if exe is None:
        raise JobError('kaggle CLI not found; run: pip install -e ".[kaggle]"')
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}  # Windows code pages break decoding
    proc = subprocess.run(
        [exe, *args], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env
    )
    proc.stdout, proc.stderr = proc.stdout or "", proc.stderr or ""
    if check and proc.returncode != 0:
        raise JobError(f"kaggle {' '.join(args)} failed:\n{proc.stdout}\n{proc.stderr}")
    return proc


def kaggle_username(explicit: str | None) -> str:
    if explicit:
        return explicit
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as exc:
        raise JobError('kaggle package not installed; run: pip install -e ".[kaggle]"') from exc
    api = KaggleApi()
    try:
        api.authenticate()
    except (SystemExit, OSError, ValueError) as exc:
        raise JobError(
            "not logged in to Kaggle; run `kaggle auth login` once (see the message above)"
        ) from exc
    user = api.get_config_value("username")
    if not user:
        raise JobError("could not read your Kaggle username; pass --user <kaggle-username>")
    return user


def upload_code(user: str, stage: Path) -> str:
    commit = stage_code(REPO_ROOT, stage, user=user)
    dataset = f"{user}/{CODE_DATASET_SLUG}"
    exists = kaggle_cli("datasets", "status", dataset, check=False).returncode == 0
    if exists:
        kaggle_cli("datasets", "version", "-p", str(stage), "-m", f"commit {commit}", "-q")
    else:
        kaggle_cli("datasets", "create", "-p", str(stage), "-q")
    logger.info("uploaded commit %s to dataset %s; waiting until it is ready", commit[:10], dataset)
    for _ in range(60):
        out = kaggle_cli("datasets", "status", dataset, check=False).stdout.strip().lower()
        if "ready" in out:
            return commit
        if "error" in out:
            raise JobError(f"dataset {dataset} failed to process: {out}")
        time.sleep(10)
    raise JobError(f"dataset {dataset} was not ready after 10 minutes")


def push_job(user: str, job: str, command: str, accelerator: str, expect_gpu: str | None,
             stage: Path) -> str:
    kernel_dir = stage / "kernel"
    kernel_dir.mkdir(parents=True, exist_ok=True)
    (kernel_dir / RUNNER_FILE).write_text(
        render_runner(command=command, expect_gpu=expect_gpu), encoding="utf-8"
    )
    meta = kernel_metadata(user=user, job=job, code_file=RUNNER_FILE, accelerator=accelerator)
    _write_json(kernel_dir / "kernel-metadata.json", meta)
    out = kaggle_cli("kernels", "push", "-p", str(kernel_dir))
    logger.info("%s", out.stdout.strip())
    check_push_output(out.stdout + out.stderr)
    return meta["id"]


def check_push_output(text: str) -> None:
    """The Kaggle CLI exits 0 even when it refuses a push; read its message instead."""
    if "push error" in text.lower() or "successfully pushed" not in text.lower():
        raise JobError(f"Kaggle refused the job: {text.strip()}")


def job_status(kernel_id: str) -> str:
    out = kaggle_cli("kernels", "status", kernel_id, check=False)
    status = parse_status(out.stdout + out.stderr)
    if status == "unknown":
        logger.warning("unrecognised status output: %s %s", out.stdout.strip(), out.stderr.strip())
    return status


def wait_for(kernel_id: str, poll_s: int, timeout_h: float, max_unknown: int = 15) -> str:
    """Poll until the job ends. Brief network errors are tolerated; an expired login is not."""
    deadline = time.monotonic() + timeout_h * 3600
    last, unknown_streak = None, 0
    while time.monotonic() < deadline:
        status = job_status(kernel_id)
        if status == "auth_required":
            raise JobError(
                "Kaggle login expired; run `kaggle auth login`, then "
                "`python scripts/kaggle_job.py wait --job <job>` (the job keeps running on Kaggle)"
            )
        unknown_streak = unknown_streak + 1 if status == "unknown" else 0
        if unknown_streak >= max_unknown:
            raise JobError(f"no valid status for {kernel_id} after {max_unknown} tries")
        if status != last:
            logger.info("%s: %s", kernel_id, status)
            last = status
        if status in ("complete", "error", "cancelled"):
            return status
        time.sleep(poll_s)
    raise JobError(f"{kernel_id} still {last} after {timeout_h} h; check later with `status`")


def fetch(kernel_id: str, job: str) -> dict[str, Any]:
    out_dir = REPO_ROOT / "kaggle_runs" / job / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir.mkdir(parents=True)
    kaggle_cli("kernels", "output", kernel_id, "-p", str(out_dir), "-o", "-q")
    info_path = out_dir / "job_info.json"
    info: dict[str, Any] = {}
    if info_path.is_file():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        logger.info(
            "job %s: status=%s exit_code=%s gpu=%s commit=%s",
            job, info.get("status"), info.get("exit_code"), info.get("gpu_name"),
            (info.get("commit") or "")[:10],
        )
    else:
        logger.warning("no job_info.json in the outputs; the runner did not finish")
    log = out_dir / "job.log"
    if log.is_file():
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
        logger.info("last lines of job.log:\n%s", "\n".join(tail))
    logger.info("outputs saved to %s", out_dir)
    return info


# ----------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("run", "status", "wait", "fetch"):
        p = sub.add_parser(name)
        p.add_argument("--job", required=True, help="short name, e.g. gpu-test")
        p.add_argument("--user", help="Kaggle username (default: from your API token)")
        if name in ("run", "wait"):
            p.add_argument("--poll", type=int, default=60, help="seconds between status checks")
            p.add_argument("--timeout-hours", type=float, default=3.0)
        if name == "run":
            p.add_argument("--cmd", required=True, help="shell command run in the repo root")
            p.add_argument("--accelerator", default=DEFAULT_ACCELERATOR)
            p.add_argument("--expect-gpu", default=DEFAULT_EXPECT_GPU,
                           help="substring the GPU name must contain ('' to skip the check)")
            p.add_argument("--no-wait", action="store_true", help="submit and return")
    args = parser.parse_args(argv)

    try:
        user = kaggle_username(args.user)
        kernel_id = f"{user}/{kernel_slug(args.job)}"
        if args.action == "run":
            stage = REPO_ROOT / ".kaggle_stage"
            commit = upload_code(user, stage / "code")
            push_job(user, args.job, args.cmd, args.accelerator, args.expect_gpu, stage)
            logger.info("submitted %s (commit %s)", kernel_id, commit[:10])
            if args.no_wait:
                return 0
            wait_for(kernel_id, args.poll, args.timeout_hours)
            info = fetch(kernel_id, args.job)
            return 0 if info.get("status") == "finished" else 1
        if args.action == "status":
            print(job_status(kernel_id))
            return 0
        if args.action == "wait":
            status = wait_for(kernel_id, args.poll, args.timeout_hours)
            return 0 if status == "complete" else 1
        info = fetch(kernel_id, args.job)
        return 0 if info.get("status") == "finished" else 1
    except (JobError, ValueError) as exc:
        logger.error("error: %s", exc)
        return 2


if __name__ == "__main__":
    sys.exit(main())
