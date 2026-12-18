"""Wave D / D3：OpenTelemetry exporter 配置（缺 SDK 时静默 no-op）。"""

from __future__ import annotations

import importlib.util
import logging
import sys

import pytest

from adm.mcp import _otel


def test_setup_otel_exporter_none_is_noop() -> None:
    """``exporter_type="none"`` 直接返回，不 import SDK、不抛异常。"""
    assert _otel.setup_otel_exporter("none") is None


def test_setup_otel_exporter_unknown_type_warns(caplog: pytest.LogCaptureFixture) -> None:
    """未知 exporter 类型记 warning 并返回，不崩溃。"""
    with caplog.at_level(logging.WARNING, logger="adm.mcp.otel"):
        assert _otel.setup_otel_exporter("no_such_exporter") is None
    assert any("Unknown exporter type" in record.message for record in caplog.records)


def test_setup_otel_exporter_missing_sdk_is_silent_noop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """缺 ``opentelemetry-sdk`` 时静默 no-op（不抛 ImportError）。"""
    for mod in (
        "opentelemetry.sdk",
        "opentelemetry.sdk.trace",
        "opentelemetry.sdk.trace.export",
    ):
        monkeypatch.setitem(sys.modules, mod, None)  # type: ignore[arg-type]
    assert _otel.setup_otel_exporter("console") is None


def test_setup_otel_exporter_console_configures_when_sdk_available() -> None:
    """有 ``opentelemetry-sdk`` 时配置 console exporter 成功。"""
    if importlib.util.find_spec("opentelemetry.sdk") is None:
        pytest.skip("opentelemetry-sdk 未安装（pip install adm[otel]）")
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider

    _otel.setup_otel_exporter("console")
    assert isinstance(trace.get_tracer_provider(), TracerProvider)


def test_auto_setup_otel_reads_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """``auto_setup_otel`` 按 ``ADM_OTEL_EXPORTER`` 选择 exporter（缺省 none）。"""
    calls: list[str] = []
    monkeypatch.setattr(_otel, "setup_otel_exporter", calls.append)
    monkeypatch.delenv("ADM_OTEL_EXPORTER", raising=False)
    _otel.auto_setup_otel()
    monkeypatch.setenv("ADM_OTEL_EXPORTER", "console")
    _otel.auto_setup_otel()
    assert calls == ["none", "console"]
