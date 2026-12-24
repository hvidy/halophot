"""Warnings that point at the user's own line of code."""

from __future__ import annotations

import sys
import warnings


def warn_user(message: str, category: type[Warning] = UserWarning) -> None:
    """Issue a warning placed at the first caller outside this package."""
    level, frame = 1, sys._getframe()
    while frame is not None and frame.f_globals.get("__name__", "").startswith("halophot"):
        level, frame = level + 1, frame.f_back
    warnings.warn(message, category, stacklevel=level)
