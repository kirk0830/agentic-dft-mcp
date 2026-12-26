"""tools/run_python_tests.sh 退出码语义自测（纯控制流）。"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER = REPO_ROOT / "tools" / "run_python_tests.sh"

GPU_TARGETS = (
    "tests/python/test_gpu_fft.py",
    "tests/python/test_gpu_hpsi.py",
    "tests/python/test_gpu_pwproj.py",
    "tests/python/test_gpu_forces_stress.py",
)
SERIAL_TARGETS_CUPY_MISSING = (
    "tests/python/test_mpi_session",
    "tests/python/test_box_quadrature_mpi.py",
    "tests/python/test_boxes_mpi.py",
    "tests/python/test_box_rank_mpi.py",
    "tests/python/test_box_strategies_mpi.py",
    "tests/python/test_box_kb_mpi.py",
    "tests/python/test_box_hpsi_mpi.py",
    "tests/python/test_box_domain_mpi.py",
    "tests/python/test_box_energy_mpi.py",
    "tests/python/test_box_vloc_mpi.py",
    "tests/python/test_box_fft_mpi.py",
    "tests/python/test_point_stencil_mpi.py",
    "tests/python/test_gpu_session",
    "tests/python/test_mcp",
)
SERIAL_TARGETS_CUPY_PRESENT = (
    "tests/python/test_mpi_session",
    "tests/python/test_box_quadrature_mpi.py",
    "tests/python/test_boxes_mpi.py",
    "tests/python/test_box_rank_mpi.py",
    "tests/python/test_box_strategies_mpi.py",
    "tests/python/test_box_kb_mpi.py",
    "tests/python/test_box_hpsi_mpi.py",
    "tests/python/test_box_domain_mpi.py",
    "tests/python/test_box_energy_mpi.py",
    "tests/python/test_box_vloc_mpi.py",
    "tests/python/test_box_fft_mpi.py",
    "tests/python/test_point_stencil_mpi.py",
    "tests/python/test_gpu_session",
    "tests/python/test_mcp",
    *GPU_TARGETS,
    "tests/python/test_davidson/test_cupy_cross.py",
)
THREAD_ENV_KEYS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")

STUB_BODY = '''import json
import os
import subprocess
import sys

with open(os.environ["ADM_RUNNER_STUB_CONFIG"], encoding="utf-8") as handle:
    config = json.load(handle)
argv = sys.argv[1:]
thread_env = {key: os.environ.get(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
kind = "other"
rc = 0
if len(argv) >= 2 and argv[0] == "-c":
    kind = "probe"
    probe = "xdist" if "xdist" in argv[1] else ("cupy" if "cupy" in argv[1] else argv[1])
    if config.get("forward_real_probe") and "find_spec" in argv[1]:
        rc = subprocess.run([config["real_python"], *argv], capture_output=True).returncode
    else:
        rc = int(config.get("probe", {}).get(probe, 0))
elif argv[:2] == ["-m", "pytest"]:
    kind = "pytest"
    tokens = set(argv[2:])
    rc = int(config.get("default_rc", 0))
    for rule in config.get("rules", []):
        if all(token in tokens for token in rule.get("tokens", [])):
            rc = int(rule["rc"])
            break
    if any(token in config.get("real_import_targets", []) for token in tokens):
        rc = subprocess.run([config["real_python"], "-c", "import cupy"], capture_output=True).returncode
with open(os.environ["ADM_RUNNER_STUB_LOG"], "a", encoding="utf-8") as handle:
    handle.write(json.dumps({"kind": kind, "argv": argv, "thread_env": thread_env}) + "\\n")
sys.exit(rc)
'''


def _write_stub(tmp_path: Path, config: dict) -> tuple[Path, Path, Path]:
    stub_path = tmp_path / "fakepy_runner_stub.py"
    stub_path.write_text(f"#!{sys.executable}\n" + STUB_BODY, encoding="utf-8")
    stub_path.chmod(0o755)
    config_path = tmp_path / "stub_config.json"
    config_path.write_text(
        json.dumps({"real_python": sys.executable, **config}), encoding="utf-8"
    )
    log_path = tmp_path / "stub_calls.jsonl"
    return stub_path, config_path, log_path


def _run_runner(
    tmp_path: Path,
    config: dict,
    args: list[str],
    env_overrides: dict | None = None,
    *,
    runner: Path = RUNNER,
    repo_root: Path = REPO_ROOT,
) -> subprocess.CompletedProcess:
    stub_path, config_path, log_path = _write_stub(tmp_path, config)
    env = os.environ.copy()
    for key in (
        "ADM_PYTHON",
        "ADM_TEST_JOBS_FAST",
        "ADM_TEST_JOBS_GATE",
        "ADM_TEST_WORKER_THREADS",
        "ADM_THREAD_BUDGET",
        "ADM_THREAD_STRICT",
        "PYTEST_XDIST_WORKER_COUNT",
        *THREAD_ENV_KEYS,
    ):
        env.pop(key, None)
    env.update(
        {
            "ADM_PYTHON": str(stub_path),
            "ADM_RUNNER_STUB_CONFIG": str(config_path),
            "ADM_RUNNER_STUB_LOG": str(log_path),
        }
    )
    if env_overrides:
        env.update(env_overrides)
    return subprocess.run(
        ["bash", str(runner), *args],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def _read_calls(tmp_path: Path) -> list[dict]:
    log_path = tmp_path / "stub_calls.jsonl"
    if not log_path.exists():
        return []
    return [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]


def _pytest_calls(calls: list[dict]) -> list[dict]:
    return [call for call in calls if call["kind"] == "pytest"]


def _target_of(call: dict) -> str:
    return call["argv"][2]


def _targets(calls: list[dict]) -> list[str]:
    return [_target_of(call) for call in _pytest_calls(calls)]


def test_gate_cupy_missing_skips_only_four_gpu_targets(tmp_path: Path) -> None:
    config = {"probe": {"xdist": 0, "cupy": 3}, "rules": []}
    result = _run_runner(tmp_path, config, ["gate"], {"ADM_TEST_JOBS_GATE": "4", "ADM_THREAD_BUDGET": "12"})
    assert result.returncode == 0, result.stderr
    assert _targets(_read_calls(tmp_path)) == [
        "tests/python",
        "tests/python",
        *SERIAL_TARGETS_CUPY_MISSING,
    ]
    for target in GPU_TARGETS:
        line = f"显式跳过 GPU-only 目标：{target}"
        assert line in result.stdout
        assert "缺可选依赖 cupy" in result.stdout
        assert "abk-gpu 轨" in result.stdout


def test_gate_cupy_present_calls_all_gpu_targets(tmp_path: Path) -> None:
    config = {"probe": {"xdist": 0, "cupy": 0}, "rules": []}
    result = _run_runner(tmp_path, config, ["gate"], {"ADM_TEST_JOBS_GATE": "4", "ADM_THREAD_BUDGET": "12"})
    assert result.returncode == 0, result.stderr
    assert _targets(_read_calls(tmp_path)) == [
        "tests/python",
        "tests/python",
        *SERIAL_TARGETS_CUPY_PRESENT,
    ]
    assert "显式跳过 GPU-only 目标" not in result.stdout


def test_gate_cupy_present_propagates_gpu_exit5(tmp_path: Path) -> None:
    config = {
        "probe": {"xdist": 0, "cupy": 0},
        "rules": [{"tokens": ["tests/python/test_gpu_fft.py"], "rc": 5}],
    }
    result = _run_runner(tmp_path, config, ["gate"], {"ADM_TEST_JOBS_GATE": "4", "ADM_THREAD_BUDGET": "12"})
    assert result.returncode == 5
    targets = _targets(_read_calls(tmp_path))
    assert targets[-1] == "tests/python/test_gpu_fft.py"
    assert "tests/python/test_gpu_hpsi.py" not in targets


def test_gate_cupy_present_propagates_gpu_exit1(tmp_path: Path) -> None:
    config = {
        "probe": {"xdist": 0, "cupy": 0},
        "rules": [{"tokens": ["tests/python/test_gpu_hpsi.py"], "rc": 1}],
    }
    result = _run_runner(tmp_path, config, ["gate"], {"ADM_TEST_JOBS_GATE": "4", "ADM_THREAD_BUDGET": "12"})
    assert result.returncode == 1
    targets = _targets(_read_calls(tmp_path))
    assert targets[-2:] == ["tests/python/test_gpu_fft.py", "tests/python/test_gpu_hpsi.py"]


def test_phase_one_failure_stops_gate(tmp_path: Path) -> None:
    config = {
        "probe": {"xdist": 0, "cupy": 3},
        "rules": [{"tokens": ["tests/python", "not bitwise"], "rc": 3}],
    }
    result = _run_runner(tmp_path, config, ["gate"], {"ADM_TEST_JOBS_GATE": "4", "ADM_THREAD_BUDGET": "12"})
    assert result.returncode == 3
    assert _targets(_read_calls(tmp_path)) == ["tests/python"]


def test_phase_two_failure_stops_gate(tmp_path: Path) -> None:
    config = {
        "probe": {"xdist": 0, "cupy": 3},
        "rules": [{"tokens": ["tests/python", "bitwise"], "rc": 5}],
    }
    result = _run_runner(tmp_path, config, ["gate"], {"ADM_TEST_JOBS_GATE": "4", "ADM_THREAD_BUDGET": "12"})
    assert result.returncode == 5
    assert _targets(_read_calls(tmp_path)) == ["tests/python", "tests/python"]


def test_gate_quota_overrun_exits_two_before_pytest(tmp_path: Path) -> None:
    config = {"probe": {"xdist": 0, "cupy": 3}, "rules": []}
    result = _run_runner(tmp_path, config, ["gate"], {"ADM_TEST_JOBS_GATE": "20", "ADM_THREAD_BUDGET": "12"})
    assert result.returncode == 2
    assert _pytest_calls(_read_calls(tmp_path)) == []
    assert "超订" in result.stderr


def test_unknown_mode_exits_two(tmp_path: Path) -> None:
    result = _run_runner(tmp_path, {}, ["bogus-mode"])
    assert result.returncode == 2
    assert _read_calls(tmp_path) == []
    assert "未知模式" in result.stderr


def test_gate_parallel_four_injects_quota_args_and_thread_env(tmp_path: Path) -> None:
    config = {"probe": {"xdist": 0, "cupy": 3}, "rules": []}
    result = _run_runner(tmp_path, config, ["gate"], {"ADM_TEST_JOBS_GATE": "4", "ADM_THREAD_BUDGET": "12"})
    assert result.returncode == 0, result.stderr
    calls = _pytest_calls(_read_calls(tmp_path))
    phase_one = calls[0]
    argv = phase_one["argv"]
    assert ["-n", "4"] == argv[argv.index("-n") : argv.index("-n") + 2]
    assert ["--dist", "loadscope"] == argv[argv.index("--dist") : argv.index("--dist") + 2]
    assert phase_one["thread_env"] == {key: "1" for key in THREAD_ENV_KEYS}
    for call in calls[1:]:
        assert call["thread_env"] == {key: None for key in THREAD_ENV_KEYS}


def test_real_pytest_importorskip_is_exit5_and_bad_path_is_exit4(tmp_path: Path) -> None:
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    skip_module = tmp_path / "test_missing_dep_probe.py"
    skip_module.write_text(
        "import pytest\n\n"
        "pytest.importorskip('adm_missing_optional_dep_25g')\n\n"
        "def test_never_collected():\n"
        "    assert True\n",
        encoding="utf-8",
    )
    missing_dep = subprocess.run(
        [sys.executable, "-m", "pytest", str(skip_module), "-q", "-p", "no:cacheprovider"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert missing_dep.returncode == 5, missing_dep.stdout + missing_dep.stderr

    bad_path = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(tmp_path / "no_such_test_file.py"),
            "-q",
            "-p",
            "no:cacheprovider",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert bad_path.returncode == 4, bad_path.stdout + bad_path.stderr


@pytest.mark.parametrize("probe_rc", [1, 2])
def test_gate_cupy_probe_error_propagates_without_pytest(tmp_path: Path, probe_rc: int) -> None:
    config = {"probe": {"xdist": 0, "cupy": probe_rc}, "rules": []}
    result = _run_runner(tmp_path, config, ["gate"], {"ADM_TEST_JOBS_GATE": "4", "ADM_THREAD_BUDGET": "12"})
    assert result.returncode == probe_rc
    assert _pytest_calls(_read_calls(tmp_path)) == []
    assert "探测异常" in result.stderr


def test_gate_cupy_missing_but_gpu_target_missing_propagates_exit4(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "tools").mkdir(parents=True)
    runner = repo / "tools" / "run_python_tests.sh"
    shutil.copyfile(RUNNER, runner)
    (repo / "tests" / "python").mkdir(parents=True)
    missing_target = GPU_TARGETS[-1]
    for target in GPU_TARGETS[:-1]:
        (repo / target).write_text("", encoding="utf-8")
    config = {
        "probe": {"xdist": 0, "cupy": 3},
        "rules": [{"tokens": [missing_target], "rc": 4}],
    }
    result = _run_runner(
        tmp_path,
        config,
        ["gate"],
        {"ADM_TEST_JOBS_GATE": "4", "ADM_THREAD_BUDGET": "12"},
        runner=runner,
        repo_root=repo,
    )
    assert result.returncode == 4
    assert _targets(_read_calls(tmp_path))[-1] == missing_target
    for target in GPU_TARGETS[:-1]:
        assert f"显式跳过 GPU-only 目标：{target}" in result.stdout
    assert f"显式跳过 GPU-only 目标：{missing_target}" not in result.stdout


@pytest.mark.parametrize("exc_name", ["RuntimeError", "ImportError"])
def test_gate_broken_cupy_package_is_present_and_not_skipped(tmp_path: Path, exc_name: str) -> None:
    site = tmp_path / "site"
    pkg = site / "cupy"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(f"raise {exc_name}('broken cupy fixture')\n", encoding="utf-8")
    probe_code = (
        "import importlib.util, sys; "
        'sys.exit(0 if importlib.util.find_spec("cupy") is not None else 3)'
    )
    env = {**os.environ, "PYTHONPATH": str(site)}
    probe = subprocess.run(
        [sys.executable, "-c", probe_code],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert probe.returncode == 0, probe.stderr
    import_check = subprocess.run(
        [sys.executable, "-c", "import cupy"],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert import_check.returncode != 0
    assert exc_name in import_check.stderr
    config = {
        "probe": {"xdist": 0, "cupy": 3},
        "rules": [],
        "forward_real_probe": True,
        "real_import_targets": [GPU_TARGETS[-1]],
    }
    result = _run_runner(
        tmp_path,
        config,
        ["gate"],
        {"ADM_TEST_JOBS_GATE": "4", "ADM_THREAD_BUDGET": "12", "PYTHONPATH": str(site)},
    )
    assert result.returncode == import_check.returncode
    targets = _targets(_read_calls(tmp_path))
    for target in GPU_TARGETS:
        assert target in targets
    assert "显式跳过 GPU-only 目标" not in result.stdout
