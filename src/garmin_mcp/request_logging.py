"""Local structured logging for MCP tool calls and Garmin API calls.

Two independent layers can be logged, each via a small proxy class mirroring
the wrapping style already used in ``garmin_mcp.__init__`` (``_GarminProxy``,
``_ToolFilter``):

- ``GarminCallLogger`` wraps the raw Garmin client, logging every outbound
  call to the Garmin Connect API.
- ``ToolCallLogger`` wraps a FastMCP-like app's ``tool()`` decorator, logging
  every MCP tool invocation from the client.

Both write JSON-lines to a rotating local file via ``configure_logger``.
Nothing here ever leaves the machine.
"""

import json
import logging
import logging.handlers
import os
import time
from functools import wraps

from garmin_mcp import token_utils

_SENSITIVE_KEYS = {
    "password",
    "token",
    "secret",
    "authorization",
    "cookie",
    "oauth",
    "access_token",
    "refresh_token",
}
_REDACTED = "***REDACTED***"


def _redact(value):
    """Recursively mask dict values whose key looks like a credential."""
    if isinstance(value, dict):
        return {
            k: _REDACTED
            if isinstance(k, str) and any(s in k.lower() for s in _SENSITIVE_KEYS)
            else _redact(v)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact(v) for v in value]
    return value


def _truncate(value, max_len=4000):
    """JSON-serialize value, truncating with a marker if it's too long."""
    try:
        text = json.dumps(value, default=str)
    except (TypeError, ValueError):
        text = str(value)
    if len(text) > max_len:
        return text[:max_len] + "...<truncated>"
    return text


class _JsonLineFormatter(logging.Formatter):
    def format(self, record):
        payload = record.msg
        payload["ts"] = self.formatTime(record, "%Y-%m-%dT%H:%M:%S")
        return json.dumps(payload, default=str)


def configure_logger(enabled: bool, level: str, log_dir: str):
    """Create the request/response logger, or return None if disabled.

    Creates ``log_dir`` (resolving ``~``/env vars like the token store) and
    writes JSON-lines to ``<log_dir>/requests.log``, rotated at 5MB x 3
    backups. The directory is restricted to owner-only access since logs may
    contain personal health data at the verbose level.
    """
    if not enabled:
        return None

    resolved_dir = token_utils.resolve_token_path(log_dir)
    os.makedirs(resolved_dir, exist_ok=True)
    os.chmod(resolved_dir, 0o700)

    logger = logging.getLogger("garmin_mcp.requests")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    # Avoid stacking duplicate handlers if configure_logger is ever called twice.
    logger.handlers.clear()

    handler = logging.handlers.RotatingFileHandler(
        os.path.join(resolved_dir, "requests.log"),
        maxBytes=5_000_000,
        backupCount=3,
    )
    handler.setFormatter(_JsonLineFormatter())
    logger.addHandler(handler)
    return logger


def _log_request(logger, event, name, args, kwargs, verbose):
    payload = {"event": event, "name": name}
    if verbose:
        payload["args"] = _truncate(_redact({"args": args, "kwargs": kwargs}))
    logger.info(payload)


def _log_response(logger, event, name, duration_ms, verbose, result=None, error=None):
    payload = {
        "event": event,
        "name": name,
        "status": "error" if error else "ok",
        "duration_ms": round(duration_ms, 2),
    }
    if error is not None:
        payload["error"] = str(error)
    elif verbose:
        payload["result"] = _truncate(_redact(result))
    logger.info(payload)


class GarminCallLogger:
    """Wraps a Garmin client, logging every outbound call to the Garmin API."""

    def __init__(self, client, logger, verbose: bool):
        self._client = client
        self._logger = logger
        self._verbose = verbose

    def __getattr__(self, name):
        attr = getattr(self._client, name)
        if not callable(attr):
            return attr

        def _call(*args, **kwargs):
            _log_request(self._logger, "garmin_request", name, args, kwargs, self._verbose)
            start = time.monotonic()
            try:
                result = attr(*args, **kwargs)
            except Exception as exc:
                duration_ms = (time.monotonic() - start) * 1000
                _log_response(self._logger, "garmin_response", name, duration_ms, self._verbose, error=exc)
                raise
            duration_ms = (time.monotonic() - start) * 1000
            _log_response(self._logger, "garmin_response", name, duration_ms, self._verbose, result=result)
            return result

        return _call


class ToolCallLogger:
    """Wraps a FastMCP-like app, logging every MCP tool invocation."""

    def __init__(self, app, logger, verbose: bool):
        self._app = app
        self._logger = logger
        self._verbose = verbose

    def tool(self, *args, **kwargs):
        decorator = self._app.tool(*args, **kwargs)

        def wrapper(fn):
            name = getattr(fn, "__name__", "")

            @wraps(fn)
            async def logged_fn(*fn_args, **fn_kwargs):
                _log_request(self._logger, "tool_request", name, fn_args, fn_kwargs, self._verbose)
                start = time.monotonic()
                try:
                    result = await fn(*fn_args, **fn_kwargs)
                except Exception as exc:
                    duration_ms = (time.monotonic() - start) * 1000
                    _log_response(self._logger, "tool_response", name, duration_ms, self._verbose, error=exc)
                    raise
                duration_ms = (time.monotonic() - start) * 1000
                _log_response(self._logger, "tool_response", name, duration_ms, self._verbose, result=result)
                return result

            return decorator(logged_fn)

        return wrapper

    def __getattr__(self, item):
        return getattr(self._app, item)
