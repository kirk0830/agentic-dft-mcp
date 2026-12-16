"""tools/run_python_tests.sh 退出码语义自测（25g-impl，纯控制流）。

用 tmp_path 下的 fakepy stub 驱动真 runner（不 import adm / 数值面，不需 cupy/构建产物），钉住：
- cupy 缺：gate 阶段 3 仅显式跳过四个顶层 GPU-only 目标，其余阶段照常、总码 0；
- cupy 在：四个 GPU 目标必须被调用，exit1/exit5 照常传播；
- 阶段 1/2 非零：总码同值且后续阶段不跑（set -e 中断）；
- 配额超限（W=20）：exit2 且 pytest 零调用；
- 未知模式：exit2；
- W=4 并行：`-n 4 --dist loadscope` + 三键线程 env 注入（仅并行阶段）；
- 真 pytest 语义钉桩：模块级 importorskip 缺依赖 → exit5，错路径 → exit4。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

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
    "tests/python/test_mpi_fft.py",
    "tests/python/test_gpu_session",
    "tests/python/test_mcp",
)
SERIAL_TARGETS_CUPY_PRESENT = (
    "tests/python/test_mpi_session",
    "tests/python/test_mpi_fft.py",
    "tests/python/test_gpu_session",
    "tests/python/test_mcp",
    *GPU_TARGETS,
)
THREAD_ENV_KEYS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")

STUB_BODY = '''import json
import os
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
    rc = int(config.get("probe", {}).get(probe, 0))
elif argv[:2] == ["-m", "pytest"]:
    kind = "pytest"
    tokens = set(argv[2:])
    rc = int(config.get("default_rc", 0))
    for rule in config.get("rules", []):
        if all(token in tokens for token in rule.get("tokens", [])):
            rc = int(rule["rc"])
            break
with open(os.environ["ADM_RUNNER_STUB_LOG"], "a", encoding="utf-8") as handle:
    handle.write(json.dumps({"kind": kind, "argv": argv, "thread_env": thread_env}) + "\\n")
sys.exit(rc)
'''


def _write_stub(tmp_path: Path, config: dict) -> tuple[Path, Path, Path]:
    stub_path = tmp_path / "fakepy_runner_stub.py"
    stub_path.write_text(f"#!{sys.executable}\n" + STUB_BODY, encoding="utf-8")
    stub_path.chmod(0o755)
    config_path = tmp_path / "stub_config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    log_path = tmp_path / "stub_calls.jsonl"
    return stub_path, config_path, log_path


def _run_runner(
    tmp_path: Path,
    config: dict,
    args: list[str],
    env_overrides: dict | None = None,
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
        ["bash", str(RUNNER), *args],
        cwd=REPO_ROOT,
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
    config = {"probe": {"xdist": 0, "cupy": 1}, "rules": []}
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
        "probe": {"xdist": 0, "cupy": 1},
        "rules": [{"tokens": ["tests/python", "not bitwise"], "rc": 3}],
    }
    result = _run_runner(tmp_path, config, ["gate"], {"ADM_TEST_JOBS_GATE": "4", "ADM_THREAD_BUDGET": "12"})
    assert result.returncode == 3
    assert _targets(_read_calls(tmp_path)) == ["tests/python"]


def test_phase_two_failure_stops_gate(tmp_path: Path) -> None:
    config = {
        "probe": {"xdist": 0, "cupy": 1},
        "rules": [{"tokens": ["tests/python", "bitwise"], "rc": 5}],
    }
    result = _run_runner(tmp_path, config, ["gate"], {"ADM_TEST_JOBS_GATE": "4", "ADM_THREAD_BUDGET": "12"})
    assert result.returncode == 5
    assert _targets(_read_calls(tmp_path)) == ["tests/python", "tests/python"]


def test_gate_quota_overrun_exits_two_before_pytest(tmp_path: Path) -> None:
    config = {"probe": {"xdist": 0, "cupy": 1}, "rules": []}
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
    config = {"probe": {"xdist": 0, "cupy": 1}, "rules": []}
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
