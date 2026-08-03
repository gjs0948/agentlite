from __future__ import annotations

import logging
import sys
from pathlib import Path

_configured: bool = False
_root = logging.getLogger("agentlite")


def setup_logging(level: int = logging.INFO, log_file: str = "") -> logging.Logger:
    """Configure the agentlite logger. Level is always applied;
    handlers are only added once."""
    global _configured
    _root.setLevel(level)
    if _configured:
        return _root
    handler: logging.Handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    _root.addHandler(handler)
    if log_file:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path, encoding="utf-8")
        file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        _root.addHandler(file_handler)
    _configured = True
    return _root


def get_logger(name: str = "agentlite") -> logging.Logger:
    return logging.getLogger(name)
