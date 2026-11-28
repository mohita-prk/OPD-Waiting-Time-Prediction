"""Structured JSON logging for OPD Pulse API requests (one JSON object per line on stdout)."""

from __future__ import annotations

import json
import logging
import sys
from typing import Any

EXTRA_KEYS = ("request_id", "method", "path", "status_code", "duration_ms", "outcome",
              "model_version", "model_kind", "estimate")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname.lower(),
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in EXTRA_KEYS:
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_json_logging() -> logging.Logger:
    logger = logging.getLogger("opd-pulse-api")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    return logger
