"""scripts/kaggle_job.py: metadata, code staging, status parsing, and the remote runner script.

No network and no Kaggle account needed: the runner is executed locally against a fake
/kaggle/input tree with a fake GPU name.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "kaggle_job", REPO_ROOT / "scripts" / "kaggle_job.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["kaggle_job"] = module
    spec.loader.exec_module(module)
    return module


kj = _load_module()


# ----------------------------------------------------------------------------- metadata


def test_kernel_metadata_requests_t4_gpu_internet_private() -> None:
    meta = kj.kernel_metadata(user="alice", job="gpu-test", code_file="runner.py")
    assert meta["id"] == "alice/miniserve-gpu-test"
    assert meta["code_file"] == "runner.py"
    assert meta["language"] == "python" and meta["kernel_type"] == "script"
    assert meta["is_private"] == "true"
    assert meta["enable_gpu"] == "true"
    assert meta["enable_internet"] == "true"
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["dataset_sources"] == ["alice/miniserve-code"]


def test_dataset_metadata_is_private_code_dataset() -> None:
    meta = kj.dataset_metadata(user="alice")
    assert meta["id"] == "alice/miniserve-code"
    assert meta["title"]


@pytest.mark.parametrize("job", ["Bad Name", "../x", "", "a" * 60])
def test_job_name_is_validated(job: str) -> None:
    with pytest.raises(ValueError, match="job name"):
        kj.kernel_metadata(user="alice", job=job, code_file="runner.py")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('alice/miniserve-x has status "KernelWorkerStatus.COMPLETE"', "complete"),
        ('alice/miniserve-x has status "complete"', "complete"),
        ('alice/miniserve-x has status "running"', "running"),
        ('alice/miniserve-x has status "queued"', "queued"),
        ('alice/miniserve-x has status "error"\nFailure message: "boom"', "error"),
        ('alice/miniserve-x has status "cancelAcknowledged"', "cancelled"),
        ("something unexpected", "unknown"),
        ("Authentication required to call the Kaggle API.", "auth_required"),
        ("HTTPSConnectionPool(host='api.kaggle.com'): Max retries exceeded", "unknown"),
    ],
)
def test_parse_status(text: str, expected: str) -> None:
    assert kj.parse_status(text) == expected


# ----------------------------------------------------------------------------- staging


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture()
def tiny_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "test")
    (repo / "pyproject.toml").write_text("[project]\nname = 'x'\n", encoding="utf-8")
    (repo / ".gitignore").write_text("data/\n", encoding="utf-8")
    (repo / "data").mkdir()
    (repo / "data" / "secret.txt").write_text("dataset text", encoding="utf-8")
    _git(repo, "add", "pyproject.toml", ".gitignore")
    _git(repo, "commit", "-q", "-m", "init")
    return repo


def test_stage_code_archives_committed_files_only(tiny_repo: Path, tmp_path: Path) -> None:
    (tiny_repo / "untracked.py").write_text("x = 1", encoding="utf-8")
    stage = tmp_path / "stage"
    commit = kj.stage_code(tiny_repo, stage, user="alice")

    assert commit == _git(tiny_repo, "rev-parse", "HEAD")
    with tarfile.open(stage / kj.CODE_ARCHIVE) as tar:
        names = set(tar.getnames())
    assert "pyproject.toml" in names
    assert kj.COMMIT_FILE in names
    assert not any(n.startswith("data") for n in names), "git-ignored data must not be uploaded"
    assert "untracked.py" not in names
    meta = json.loads((stage / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "alice/miniserve-code"


def test_stage_code_refuses_uncommitted_changes(tiny_repo: Path, tmp_path: Path) -> None:
    (tiny_repo / "pyproject.toml").write_text("changed", encoding="utf-8")
    with pytest.raises(kj.JobError, match="uncommitted"):
        kj.stage_code(tiny_repo, tmp_path / "stage", user="alice")


# ----------------------------------------------------------------------------- runner


def _fake_input(root: Path, files: dict[str, str], commit: str = "abc123") -> None:
    """A /kaggle/input/<dataset>/miniserve-code.tar.gz like the one stage_code uploads."""
    dataset = root / "miniserve-code"
    dataset.mkdir(parents=True)
    with tarfile.open(dataset / kj.CODE_ARCHIVE, "w:gz") as tar:
        for name, content in {**files, kj.COMMIT_FILE: commit}.items():
            data = content.encode("utf-8")
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def _run_runner(
    tmp_path: Path, command: str, gpu_name: str, files: dict[str, str] | None = None
) -> tuple[subprocess.CompletedProcess, Path]:
    input_root, work = tmp_path / "input", tmp_path / "working"
    work.mkdir()
    _fake_input(input_root, files or {"pyproject.toml": "[project]\nname='x'\n"})
    runner = tmp_path / "runner.py"
    runner.write_text(kj.render_runner(command=command, expect_gpu="T4"), encoding="utf-8")
    env = {
        **os.environ,
        "KJOB_INPUT_ROOT": str(input_root),
        "KJOB_WORK": str(work),
        "KJOB_CODE_DIR": str(tmp_path / "code"),
        "KJOB_FAKE_GPU_NAME": gpu_name,
        "KJOB_SKIP_INSTALL": "1",
    }
    proc = subprocess.run(
        [sys.executable, str(runner)], env=env, capture_output=True, text=True, timeout=120
    )
    return proc, work


def test_runner_is_valid_python() -> None:
    compile(kj.render_runner(command="pytest -m gpu", expect_gpu="T4"), "runner.py", "exec")


def test_runner_runs_command_and_saves_log_info_and_results(tmp_path: Path) -> None:
    files = {
        "pyproject.toml": "[project]\nname='x'\n",
        "make_results.py": (
            "import pathlib\n"
            "p = pathlib.Path('results/exp/20270101T000000Z')\n"
            "p.mkdir(parents=True)\n"
            "(p / 'summary.json').write_text('{\"n\": 3}')\n"
            "print('hello from the job')\n"
        ),
    }
    proc, work = _run_runner(tmp_path, f'"{sys.executable}" make_results.py', "Tesla T4", files)
    assert proc.returncode == 0, proc.stderr

    info = json.loads((work / "job_info.json").read_text(encoding="utf-8"))
    assert info["status"] == "finished"
    assert info["exit_code"] == 0
    assert info["commit"] == "abc123"
    assert info["gpu_name"] == "Tesla T4"
    assert info["start_time"] <= info["end_time"]
    assert "hello from the job" in (work / "job.log").read_text(encoding="utf-8")
    assert (work / "results" / "exp" / "20270101T000000Z" / "summary.json").is_file()
    # "live": results/ is a link into the saved output (Linux, Kaggle); "copied": no symlinks
    assert info["results_mode"] in ("live", "copied")
    if info["results_mode"] == "live":
        assert (tmp_path / "code" / "results").is_symlink()


def test_runner_copies_code_kaggle_unpacked_out_of_read_only_input(tmp_path: Path) -> None:
    """Kaggle sometimes unpacks the uploaded archive itself, under the read-only /kaggle/input
    (seen on the 2026-12-03 gpu-all job). The command must still run in a writable copy so it
    can write results/."""
    input_root, work, code = tmp_path / "input", tmp_path / "working", tmp_path / "code"
    unpacked = input_root / "datasets" / "user" / "miniserve-code"
    unpacked.mkdir(parents=True)
    (unpacked / kj.COMMIT_FILE).write_text("def456", encoding="utf-8")
    (unpacked / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    (unpacked / "where.py").write_text(
        "import os, pathlib\n"
        "pathlib.Path('results/exp/r1').mkdir(parents=True)\n"
        "pathlib.Path('results/exp/r1/cwd.txt').write_text(os.getcwd())\n",
        encoding="utf-8",
    )
    work.mkdir()
    runner = tmp_path / "runner.py"
    runner.write_text(
        kj.render_runner(command=f'"{sys.executable}" where.py', expect_gpu="T4"),
        encoding="utf-8",
    )
    env = {**os.environ, "KJOB_INPUT_ROOT": str(input_root), "KJOB_WORK": str(work),
           "KJOB_CODE_DIR": str(code), "KJOB_FAKE_GPU_NAME": "Tesla T4", "KJOB_SKIP_INSTALL": "1"}
    proc = subprocess.run([sys.executable, str(runner)], env=env, capture_output=True, text=True,
                          timeout=120)
    assert proc.returncode == 0, proc.stderr

    info = json.loads((work / "job_info.json").read_text(encoding="utf-8"))
    assert info["status"] == "finished"
    assert info["commit"] == "def456"
    ran_in = (work / "results" / "exp" / "r1" / "cwd.txt").read_text(encoding="utf-8")
    assert Path(ran_in).resolve() == code.resolve()
    assert not (unpacked / "results").exists()


def test_runner_records_command_failure(tmp_path: Path) -> None:
    proc, work = _run_runner(tmp_path, f'"{sys.executable}" -c "import sys; sys.exit(5)"', "T4")
    assert proc.returncode == 0  # Kaggle keeps outputs; the failure is in job_info.json
    info = json.loads((work / "job_info.json").read_text(encoding="utf-8"))
    assert info["status"] == "command_failed"
    assert info["exit_code"] == 5


def test_runner_refuses_wrong_gpu(tmp_path: Path) -> None:
    proc, work = _run_runner(tmp_path, f'"{sys.executable}" -c "print(1)"', "Tesla P100-PCIE-16GB")
    info = json.loads((work / "job_info.json").read_text(encoding="utf-8"))
    assert info["status"] == "gpu_mismatch"
    assert info["exit_code"] is None
    assert "P100" in info["gpu_name"]


def test_wait_stops_on_expired_login(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kj, "job_status", lambda kernel_id: "auth_required")
    with pytest.raises(kj.JobError, match="kaggle auth login"):
        kj.wait_for("alice/miniserve-x", poll_s=0, timeout_h=0.01)


def test_wait_tolerates_brief_network_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    statuses = iter(["queued", "unknown", "unknown", "running", "complete"])
    monkeypatch.setattr(kj, "job_status", lambda kernel_id: next(statuses))
    monkeypatch.setattr(kj.time, "sleep", lambda s: None)
    assert kj.wait_for("alice/miniserve-x", poll_s=0, timeout_h=1) == "complete"


def test_wait_gives_up_after_many_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kj, "job_status", lambda kernel_id: "unknown")
    monkeypatch.setattr(kj.time, "sleep", lambda s: None)
    with pytest.raises(kj.JobError, match="no valid status"):
        kj.wait_for("alice/miniserve-x", poll_s=0, timeout_h=1, max_unknown=3)


@pytest.mark.parametrize(
    "text",
    [
        "Kernel push error: Maximum batch GPU session count of 2 reached.",
        "Kernel push error: Notebook not found",
    ],
)
def test_refused_push_raises_instead_of_reporting_submitted(text: str) -> None:
    with pytest.raises(kj.JobError, match="refused"):
        kj.check_push_output(text)


def test_accepted_push_passes() -> None:
    kj.check_push_output(
        "Kernel version 1 successfully pushed.  Please check progress at https://www.kaggle.com/x"
    )


def test_shell_scripts_reach_linux_with_lf_line_endings() -> None:
    """The 2026-12-03 m1-sweep job failed with `set: pipefail\r`: a BOM in .gitattributes hid
    the `*.sh eol=lf` rule, so `git archive` exported CRLF scripts."""
    raw = (REPO_ROOT / ".gitattributes").read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), ".gitattributes must not start with a BOM"
    for script in sorted((REPO_ROOT / "scripts").glob("*.sh")):
        rel = script.relative_to(REPO_ROOT).as_posix()
        out = subprocess.run(["git", "check-attr", "eol", "--", rel], cwd=REPO_ROOT,
                             capture_output=True, text=True, check=True).stdout
        assert out.strip().endswith("eol: lf"), out
