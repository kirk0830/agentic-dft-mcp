"""OpenTelemetry 集成（分布式追踪；ADR-0057 后续）。

fastmcp 默认 ``telemetry_mode="native"``，自动创建 MCP span。
本模块只负责配置 SDK exporter（可选依赖）。

缺 ``opentelemetry-sdk`` 时静默 no-op（fastmcp 只用 opentelemetry-api，span 是 no-op）。
"""

from __future__ import annotations

import logging
import os

__all__ = ["auto_setup_otel", "setup_otel_exporter"]

logger = logging.getLogger("adm.mcp.otel")


def setup_otel_exporter(exporter_type: str = "console") -> None:
    """配置 OTel span exporter（缺包时 no-op）。

    Args:
        exporter_type: ``"console"`` | ``"otlp"`` | ``"none"``
    """
    if exporter_type == "none":
        return
    if exporter_type not in {"console", "otlp"}:
        logger.warning(f"Unknown exporter type: {exporter_type}")
        return

    try:
        from opentelemetry import trace
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor

        if exporter_type == "console":
            from opentelemetry.sdk.trace.export import ConsoleSpanExporter

            exporter = ConsoleSpanExporter()
        elif exporter_type == "otlp":
            try:
                from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
                    OTLPSpanExporter,
                )
            except ImportError:
                logger.warning(
                    "OTLP exporter not available (pip install opentelemetry-exporter-otlp)"
                )
                return
            exporter = OTLPSpanExporter()
        else:  # pragma: no cover - 上面已挡掉未知类型
            return

        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        trace.set_tracer_provider(provider)
        logger.info(f"OTel exporter configured: {exporter_type}")

    except ImportError:
        logger.debug("OpenTelemetry SDK not available (pip install opentelemetry-sdk)")


def auto_setup_otel() -> None:
    """按环境变量自动配置 OTel。

    环境变量 ``ADM_OTEL_EXPORTER``：``"console"`` | ``"otlp"`` | ``"none"``（默认 ``"none"``）。
    """
    setup_otel_exporter(os.environ.get("ADM_OTEL_EXPORTER", "none"))
