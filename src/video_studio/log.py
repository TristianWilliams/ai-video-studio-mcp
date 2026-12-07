"""Logging to stderr and a rotating file. Never to stdout (stdout is the MCP channel)."""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler

from .config import redact, studio_home

_CONFIGURED = False


class RedactingFormatter(logging.Formatter):
    """Redacts the whole formatted line, including exception tracebacks and stack info."""

    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))


class RedactFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact(record.getMessage())
        record.args = ()
        return True


def get_logger(name: str = "video_studio") -> logging.Logger:
    global _CONFIGURED
    root = logging.getLogger("video_studio")
    if not _CONFIGURED:
        root.setLevel(logging.INFO)
        fmt = RedactingFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        logs = studio_home() / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        fh = RotatingFileHandler(logs / "studio.log", maxBytes=2_000_000, backupCount=3)
        fh.setFormatter(fmt)
        fh.addFilter(RedactFilter())
        sh = logging.StreamHandler(sys.stderr)
        sh.setFormatter(fmt)
        sh.setLevel(logging.WARNING)
        sh.addFilter(RedactFilter())
        root.addHandler(fh)
        root.addHandler(sh)
        root.propagate = False
        _CONFIGURED = True
    return logging.getLogger(name if name.startswith("video_studio") else f"video_studio.{name}")


def reset_logging() -> None:
    """Used by tests that switch VIDEO_STUDIO_HOME."""
    global _CONFIGURED
    root = logging.getLogger("video_studio")
    for h in list(root.handlers):
        root.removeHandler(h)
        h.close()
    _CONFIGURED = False
