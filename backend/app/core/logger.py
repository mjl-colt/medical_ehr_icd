"""Logging configuration for the application."""
from __future__ import annotations

import logging
import sys
from typing import Optional

_LOG = logging.getLogger("icd")

if not _LOG.handlers:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    _LOG.addHandler(handler)
    _LOG.setLevel(logging.INFO)


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Get a logger instance with optional name."""
    return logging.getLogger(name or "icd")
