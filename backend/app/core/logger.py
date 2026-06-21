from __future__ import annotations

import logging
import sys
from typing import Optional

_LOG = logging.getLogger("icd")
if not _LOG.handlers:
    h = logging.StreamHandler(sys.stderr)
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    _LOG.addHandler(h)
    _LOG.setLevel(logging.INFO)


def get_logger(name: Optional[str] = None) -> logging.Logger:
    return logging.getLogger(name or "icd")
