"""Wrappers that switch the halo-bearing floor off by default for older tests.

The synthetic stamps in the older test modules have no ``FLUX_BKG`` column and no
physical halo, and those tests are about saturation, glitches, cosmic rays, solver
behaviour and so on, not pixel eligibility. The halo-bearing floor needs a sky level,
so these tests call the masking and extraction entry points with ``halo_fraction=None``
unless they say otherwise. Eligibility itself is tested in ``test_pixel_eligibility.py``.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import Any

from halophot.lightcurve import extract_halo_lightcurve as _extract_halo_lightcurve
from halophot.masking import MaskConfig
from halophot.masking import build_halo_masks as _build_halo_masks

_DEFAULT_FRACTION = MaskConfig().halo_fraction


def _floor_off(kwargs: dict[str, Any], config_key: str) -> dict[str, Any]:
    """Return ``kwargs`` with the halo floor off, unless the caller chose a value."""
    cfg = kwargs.get(config_key)
    if cfg is None:
        kwargs.setdefault("halo_fraction", None)
    elif cfg.halo_fraction == _DEFAULT_FRACTION and "halo_fraction" not in kwargs:
        kwargs[config_key] = dataclasses.replace(cfg, halo_fraction=None)
    return kwargs


@functools.wraps(_build_halo_masks)
def build_halo_masks(*args: Any, **kwargs: Any):
    return _build_halo_masks(*args, **_floor_off(kwargs, "config"))


@functools.wraps(_extract_halo_lightcurve)
def extract_halo_lightcurve(*args: Any, **kwargs: Any):
    return _extract_halo_lightcurve(*args, **_floor_off(kwargs, "mask_config"))
