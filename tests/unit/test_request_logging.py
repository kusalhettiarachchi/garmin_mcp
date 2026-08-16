"""Unit tests for request/response logging (GarminCallLogger, ToolCallLogger)."""

import asyncio
import json
from unittest.mock import Mock

import pytest

from garmin_mcp.request_logging import (
    GarminCallLogger,
    ToolCallLogger,
    _redact,
    _truncate,
    configure_logger,
)


def _read_lines(log_dir):
    path = log_dir / "requests.log"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class TestRedact:
    def test_masks_sensitive_keys(self):
        assert _redact({"password": "hunter2"}) == {"password": "***REDACTED***"}
        assert _redact({"Authorization": "Bearer x"}) == {"Authorization": "***REDACTED***"}

    def test_leaves_other_keys_untouched(self):
        assert _redact({"activity_id": 123}) == {"activity_id": 123}

    def test_recurses_into_nested_dicts_and_lists(self):
        value = {"outer": {"token": "abc"}, "items": [{"secret": "s"}, {"ok": 1}]}
        assert _redact(value) == {
            "outer": {"token": "***REDACTED***"},
            "items": [{"secret": "***REDACTED***"}, {"ok": 1}],
        }

    def test_scalars_pass_through(self):
        assert _redact("hello") == "hello"
        assert _redact(42) == 42


class TestTruncate:
    def test_short_value_unchanged(self):
        assert _truncate({"a": 1}) == '{"a": 1}'

    def test_long_value_truncated(self):
        big = "x" * 5000
        result = _truncate(big, max_len=100)
        assert result.endswith("...<truncated>")
        assert len(result) < 5000


class TestConfigureLogger:
    def test_disabled_returns_none(self, tmp_path):
        assert configure_logger(False, "basic", str(tmp_path)) is None

    def test_enabled_creates_log_dir_and_file(self, tmp_path):
        log_dir = tmp_path / "logs"
        logger = configure_logger(True, "basic", str(log_dir))
        assert log_dir.is_dir()
        logger.info({"event": "tool_request", "name": "get_activities"})
        for handler in logger.handlers:
            handler.flush()
        lines = _read_lines(log_dir)
        assert len(lines) == 1
        assert lines[0]["event"] == "tool_request"
        assert "ts" in lines[0]


class TestGarminCallLogger:
    def _proxy(self, tmp_path, verbose=False, **methods):
        client = Mock()
        for name, behaviour in methods.items():
            if isinstance(behaviour, Exception):
                getattr(client, name).side_effect = behaviour
            else:
                getattr(client, name).return_value = behaviour
        logger = configure_logger(True, "verbose" if verbose else "basic", str(tmp_path))
        proxy = GarminCallLogger(client, logger, verbose=verbose)
        return proxy, logger

    def test_successful_call_logs_request_and_response(self, tmp_path):
        proxy, logger = self._proxy(tmp_path, get_full_name="Alice")
        assert proxy.get_full_name() == "Alice"
        for handler in logger.handlers:
            handler.flush()
        lines = _read_lines(tmp_path)
        events = [l["event"] for l in lines]
        assert events == ["garmin_request", "garmin_response"]
        assert lines[1]["status"] == "ok"
        assert "duration_ms" in lines[1]

    def test_basic_level_omits_args_and_result(self, tmp_path):
        proxy, logger = self._proxy(tmp_path, verbose=False, get_full_name="Alice")
        proxy.get_full_name()
        for handler in logger.handlers:
            handler.flush()
        lines = _read_lines(tmp_path)
        assert "args" not in lines[0]
        assert "result" not in lines[1]

    def test_verbose_level_includes_args_and_result(self, tmp_path):
        proxy, logger = self._proxy(tmp_path, verbose=True, get_activities="[]")
        proxy.get_activities(0, 10)
        for handler in logger.handlers:
            handler.flush()
        lines = _read_lines(tmp_path)
        assert "args" in lines[0]
        assert "result" in lines[1]

    def test_exception_logs_error_and_reraises(self, tmp_path):
        proxy, logger = self._proxy(tmp_path, get_activities=ValueError("boom"))
        with pytest.raises(ValueError, match="boom"):
            proxy.get_activities()
        for handler in logger.handlers:
            handler.flush()
        lines = _read_lines(tmp_path)
        assert lines[1]["status"] == "error"
        assert "boom" in lines[1]["error"]

    def test_non_callable_attribute_passes_through_unlogged(self, tmp_path):
        client = Mock()
        client.some_attr = 42
        logger = configure_logger(True, "basic", str(tmp_path))
        proxy = GarminCallLogger(client, logger, verbose=False)
        assert proxy.some_attr == 42


class FakeApp:
    """Minimal FastMCP stand-in, mirroring the one in test_tool_filter.py."""

    def __init__(self):
        self.registered = {}

    def tool(self, *args, **kwargs):
        def decorator(fn):
            self.registered[fn.__name__] = fn
            return fn

        return decorator


class TestToolCallLogger:
    def test_wrapped_tool_logs_request_and_response(self, tmp_path):
        app = FakeApp()
        logger = configure_logger(True, "basic", str(tmp_path))
        wrapped = ToolCallLogger(app, logger, verbose=False)

        @wrapped.tool()
        async def get_activities():
            return "ok"

        result = asyncio.run(app.registered["get_activities"]())
        assert result == "ok"
        for handler in logger.handlers:
            handler.flush()
        lines = _read_lines(tmp_path)
        assert [l["event"] for l in lines] == ["tool_request", "tool_response"]
        assert lines[1]["status"] == "ok"

    def test_exception_in_tool_logs_error_and_reraises(self, tmp_path):
        app = FakeApp()
        logger = configure_logger(True, "basic", str(tmp_path))
        wrapped = ToolCallLogger(app, logger, verbose=False)

        @wrapped.tool()
        async def failing_tool():
            raise RuntimeError("nope")

        with pytest.raises(RuntimeError, match="nope"):
            asyncio.run(app.registered["failing_tool"]())
        for handler in logger.handlers:
            handler.flush()
        lines = _read_lines(tmp_path)
        assert lines[1]["status"] == "error"
        assert "nope" in lines[1]["error"]

    def test_verbose_includes_args_and_result(self, tmp_path):
        app = FakeApp()
        logger = configure_logger(True, "verbose", str(tmp_path))
        wrapped = ToolCallLogger(app, logger, verbose=True)

        @wrapped.tool()
        async def echo(value: str):
            return value

        asyncio.run(app.registered["echo"]("hi"))
        for handler in logger.handlers:
            handler.flush()
        lines = _read_lines(tmp_path)
        assert "args" in lines[0]
        assert "result" in lines[1]

    def test_other_attributes_pass_through(self, tmp_path):
        app = FakeApp()
        app.run = lambda: "ran"
        logger = configure_logger(True, "basic", str(tmp_path))
        wrapped = ToolCallLogger(app, logger, verbose=False)
        assert wrapped.run() == "ran"
