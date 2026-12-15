"""共享线程配额策略单测（ADR-0041 D5/D8；机制 G 唯一实现）。

覆盖：预算 env 覆盖/缺省/非法值；OpenBLAS 线程 env 优先级解析；并行超订 fail-fast
（``assert_no_oversubscription`` 通过/超限异常/诊断消息/非法参数）；``rank_blas_threads``
公式与非法参数；三键默认 env；caller 显式覆盖与非整数保留；超预算 warning 与
``ADM_THREAD_STRICT=1`` 抛错；无副作用。
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from adm import thread_policy  # noqa: E402
from adm.thread_policy import (  # noqa: E402
    ThreadOversubscriptionError,
    assert_no_oversubscription,
    default_rank_env,
    merge_rank_env,
    rank_blas_threads,
    resolve_cpu_budget,
    resolve_process_blas_threads,
    set_current_process_blas_threads,
)

KEYS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


def test_resolve_cpu_budget_env_override_and_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ADM_THREAD_BUDGET", raising=False)
    assert resolve_cpu_budget() == max(1, os.cpu_count() or 1)

    monkeypatch.setenv("ADM_THREAD_BUDGET", "7")
    assert resolve_cpu_budget() == 7

    monkeypatch.setenv("ADM_THREAD_BUDGET", "  ")
    assert resolve_cpu_budget() == max(1, os.cpu_count() or 1)


@pytest.mark.parametrize("raw", ["0", "-3", "abc", "1.5"])
def test_resolve_cpu_budget_rejects_invalid(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    monkeypatch.setenv("ADM_THREAD_BUDGET", raw)
    with pytest.raises(ValueError, match="ADM_THREAD_BUDGET"):
        resolve_cpu_budget()


def test_resolve_process_blas_threads_priority() -> None:
    default = max(1, os.cpu_count() or 1)
    assert resolve_process_blas_threads({}) == default
    assert resolve_process_blas_threads({"OPENBLAS_NUM_THREADS": "3"}) == 3
    assert (
        resolve_process_blas_threads(
            {"OPENBLAS_NUM_THREADS": "3", "GOTO_NUM_THREADS": "5", "OMP_NUM_THREADS": "7"}
        )
        == 3
    )
    assert resolve_process_blas_threads({"GOTO_NUM_THREADS": "5", "OMP_NUM_THREADS": "7"}) == 5
    assert resolve_process_blas_threads({"OMP_NUM_THREADS": "7"}) == 7
    assert resolve_process_blas_threads({"OPENBLAS_NUM_THREADS": " 4 "}) == 4


@pytest.mark.parametrize("raw", ["0", "-2", "abc", "", "  ", "1.5"])
def test_resolve_process_blas_threads_invalid_falls_back_to_default(raw: str) -> None:
    default = max(1, os.cpu_count() or 1)
    assert resolve_process_blas_threads({"OPENBLAS_NUM_THREADS": raw}) == default
    # 已设置但为 0/非法值按默认处理（不继续落到低优先级 env）
    assert (
        resolve_process_blas_threads(
            {"OPENBLAS_NUM_THREADS": raw, "GOTO_NUM_THREADS": "4", "OMP_NUM_THREADS": "5"}
        )
        == default
    )


def test_resolve_process_blas_threads_reads_os_environ(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key in ("OPENBLAS_NUM_THREADS", "GOTO_NUM_THREADS", "OMP_NUM_THREADS"):
        monkeypatch.delenv(key, raising=False)
    assert resolve_process_blas_threads() == max(1, os.cpu_count() or 1)
    monkeypatch.setenv("OMP_NUM_THREADS", "6")
    assert resolve_process_blas_threads() == 6
    monkeypatch.setenv("GOTO_NUM_THREADS", "5")
    assert resolve_process_blas_threads() == 5
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "2")
    assert resolve_process_blas_threads() == 2


def test_assert_no_oversubscription_returns_tuple_and_accepts_boundary() -> None:
    assert assert_no_oversubscription(12, 1, 12) == (12, 1, 12)
    assert assert_no_oversubscription(4, 3, 12) == (4, 3, 12)
    assert assert_no_oversubscription(1, 12, 12) == (1, 12, 12)


def test_assert_no_oversubscription_defaults_from_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.delenv("ADM_THREAD_BUDGET", raising=False)
    budget = max(1, os.cpu_count() or 1)
    workers = min(12, budget)
    assert assert_no_oversubscription(workers) == (workers, 1, budget)
    monkeypatch.setenv("ADM_THREAD_BUDGET", "8")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "2")
    assert assert_no_oversubscription(4) == (4, 2, 8)


def test_assert_no_oversubscription_raises_with_diagnostic_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "12")
    monkeypatch.delenv("GOTO_NUM_THREADS", raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "12")
    monkeypatch.delenv("ADM_THREAD_BUDGET", raising=False)
    with pytest.raises(ThreadOversubscriptionError) as caught:
        assert_no_oversubscription(4, budget=12, context="unit test")
    assert isinstance(caught.value, ValueError)
    message = str(caught.value)
    for needle in (
        "workers=4",
        "threads_per_worker=12",
        "total=48",
        "budget=12",
        "OPENBLAS_NUM_THREADS",
        "ADM_THREAD_BUDGET",
        "修复建议",
        "unit test",
    ):
        assert needle in message


def test_assert_no_oversubscription_raises_with_explicit_threads() -> None:
    with pytest.raises(ThreadOversubscriptionError):
        assert_no_oversubscription(2, 7, 12)


@pytest.mark.parametrize(
    ("workers", "threads", "budget"),
    [
        (0, 1, 12),
        (-1, 1, 12),
        (True, 1, 12),
        (2, 0, 12),
        (2, -1, 12),
        (2, 1, 0),
        (2, 1, -3),
    ],
)
def test_assert_no_oversubscription_rejects_invalid_arguments(
    workers: object, threads: object, budget: object
) -> None:
    with pytest.raises(ValueError):
        assert_no_oversubscription(workers, threads, budget)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("ranks", "n_threads", "budget", "expected"),
    [
        (1, 1, 12, 12),
        (2, 1, 12, 6),
        (4, 1, 12, 3),
        (1, 2, 12, 6),
        (2, 2, 12, 3),
        (4, 2, 12, 1),
        (12, 1, 12, 1),
        (13, 1, 12, 1),  # P > budget：下限 1
        (24, 1, 12, 1),
    ],
)
def test_rank_blas_threads_quota_formula(
    ranks: int, n_threads: int, budget: int, expected: int
) -> None:
    assert rank_blas_threads(ranks, n_threads, budget) == expected


def test_rank_blas_threads_reads_budget_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ADM_THREAD_BUDGET", "12")
    assert rank_blas_threads(2) == 6
    assert rank_blas_threads(4, 1) == 3
    assert rank_blas_threads(1, 2) == 6


@pytest.mark.parametrize(
    ("ranks", "n_threads", "budget"),
    [(0, 1, 12), (-1, 1, 12), (True, 1, 12), (2, 0, 12), (2, -2, 12), (2, 1, 0), (2, 1, -1)],
)
def test_rank_blas_threads_rejects_invalid(
    ranks: object, n_threads: object, budget: object
) -> None:
    with pytest.raises(ValueError):
        rank_blas_threads(ranks, n_threads, budget)  # type: ignore[arg-type]


def test_default_rank_env_three_keys_same_value() -> None:
    env = default_rank_env(2, 1, budget=12)
    assert set(env) == set(KEYS)
    assert env == {key: "6" for key in KEYS}
    assert all(isinstance(value, str) for value in env.values())


def test_merge_rank_env_defaults_and_caller_override_without_mutation() -> None:
    caller = {"OPENBLAS_NUM_THREADS": "4", "CUSTOM_FLAG": "x"}
    snapshot = dict(caller)
    merged = merge_rank_env(caller, 2, 1, budget=12)
    assert merged is not caller
    assert caller == snapshot, "不得原地改 caller env"
    assert merged["OPENBLAS_NUM_THREADS"] == "4", "caller 显式键必须覆盖默认配额"
    assert merged["OMP_NUM_THREADS"] == "6"
    assert merged["MKL_NUM_THREADS"] == "6"
    assert merged["CUSTOM_FLAG"] == "x"


def test_merge_rank_env_preserves_non_integer_explicit_values() -> None:
    caller = {
        "OPENBLAS_NUM_THREADS": "auto",
        "OMP_NUM_THREADS": " 5 ",
        "MKL_NUM_THREADS": "none",
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        merged = merge_rank_env(caller, 2, 1, budget=12)
    assert merged["OPENBLAS_NUM_THREADS"] == "auto"
    assert merged["OMP_NUM_THREADS"] == " 5 "
    assert merged["MKL_NUM_THREADS"] == "none"
    assert caught == [], "非整数显式值不得静默崩溃或意外告警"


def test_merge_rank_env_boundary_not_over_budget_does_not_warn() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        merged = merge_rank_env({"OPENBLAS_NUM_THREADS": "6"}, 2, 1, budget=12)
    assert merged["OPENBLAS_NUM_THREADS"] == "6"
    assert caught == []


def test_merge_rank_env_over_budget_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ADM_THREAD_STRICT", raising=False)
    caller = {"OPENBLAS_NUM_THREADS": "12"}
    with pytest.warns(RuntimeWarning) as record:
        merged = merge_rank_env(caller, 2, 1, budget=12)
    assert merged["OPENBLAS_NUM_THREADS"] == "12"
    message = str(record[0].message)
    assert "P=2" in message
    assert "blas=12" in message
    assert "fft=1" in message
    assert "budget=12" in message


def test_merge_rank_env_over_budget_includes_fft_factor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ADM_THREAD_STRICT", raising=False)
    with pytest.warns(RuntimeWarning) as record:
        merge_rank_env({"MKL_NUM_THREADS": "4"}, 2, 2, budget=12)
    message = str(record[0].message)
    assert "P=2" in message and "blas=4" in message and "fft=2" in message
    assert "budget=12" in message


def test_merge_rank_env_strict_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ADM_THREAD_STRICT", "1")
    with pytest.raises(ValueError) as caught:
        merge_rank_env({"OPENBLAS_NUM_THREADS": "12"}, 2, 1, budget=12)
    message = str(caught.value)
    assert "P=2" in message and "blas=12" in message and "fft=1" in message
    assert "budget=12" in message


def test_set_current_process_blas_threads_rejects_non_positive() -> None:
    with pytest.raises(ValueError):
        set_current_process_blas_threads(0)
    with pytest.raises(ValueError):
        set_current_process_blas_threads(-1)


def test_thread_policy_module_exposes_expected_names() -> None:
    assert thread_policy.THREAD_ENV_KEYS == KEYS
