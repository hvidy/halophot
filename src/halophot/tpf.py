"""Read units, exposure time, sky coordinates and magnitudes from a target pixel file.

*Kepler*, *K2* and *TESS* files, and those written by ``mundey``, store these facts in
different places. The functions here look in each place in turn.
"""

from __future__ import annotations

import contextlib
import math
from typing import Any

import astropy.units as u
import numpy as np
from astropy.time import Time
from astropy.wcs import WCS

from .observation import Cube, detector_for, nan_reduce


def tpf_attribute(tpf: Any, name: str, default: Any = None) -> Any:
    """``getattr`` that also survives the ``KeyError`` lightkurve raises for a missing keyword."""
    try:
        return getattr(tpf, name)
    except (AttributeError, KeyError):
        return default


# ------------------------------------------------------------------------------- units


def _is_electron_unit(unit: Any) -> bool:
    if unit is None or unit == u.dimensionless_unscaled:
        return False
    return unit == u.electron or str(unit).strip().lower() in ("electron", "electrons", "e-")


def is_integrated_unit(unit: Any) -> bool:
    """Whether ``unit`` is counts or electrons per cadence, rather than a rate."""
    if unit is None or unit == u.dimensionless_unscaled:
        return False
    if _is_electron_unit(unit) or unit == u.count:
        return True
    return str(unit).strip().lower() in ("count", "counts", "ct", "adu")


def rate_unit(unit: Any) -> u.UnitBase:
    """The per-second unit of an integrated ``unit``."""
    return (u.electron if _is_electron_unit(unit) else u.count) / u.s


def column_unit(tpf: Any, name: str, unit: Any) -> Any:
    """``unit`` if it says something, else the ``TUNIT`` of table column ``name``."""
    if unit is not None and unit != u.dimensionless_unscaled:
        return unit
    hdus = getattr(tpf, "hdu", None)
    if hdus is not None and len(hdus) > 1 and hasattr(hdus[1], "columns"):
        for i, column in enumerate(hdus[1].columns, start=1):
            if column.name.upper() == name.upper():
                header_unit = hdus[1].header.get(f"TUNIT{i}") or column.unit
                if isinstance(header_unit, str) and header_unit.strip():
                    return header_unit.strip()
    return unit


def extension_unit(tpf: Any, name: str, default: Any) -> Any:
    """``BUNIT`` of the image extension ``name``, else ``default``."""
    hdus = getattr(tpf, "hdu", None)
    if hdus is not None and name in hdus:
        unit = hdus[name].header.get("BUNIT")
        if isinstance(unit, str) and unit.strip():
            return unit.strip()
    return default


# --------------------------------------------------------------------- time and exposure


def _positive(value: Any) -> float | None:
    """``value`` as a positive finite number, or ``None``."""
    if value is None or isinstance(value, bool):
        return None
    with contextlib.suppress(TypeError, ValueError):
        number = float(value)
        if math.isfinite(number) and number > 0.0:
            return number
    return None


def _headers(tpf: Any, *extensions: int) -> list[Any]:
    """The headers of the given extensions, then the ``meta`` dictionary, where they exist."""
    hdus = getattr(tpf, "hdu", None)
    found = [] if hdus is None else [hdus[i].header for i in extensions if len(hdus) > i]
    return [h for h in (*found, getattr(tpf, "meta", None)) if hasattr(h, "get")]


def integration_seconds(tpf: Any, dt_days: float) -> float:
    """Exposure time per cadence, for turning integrated counts into a rate.

    ``TIMEDEL * DEADC`` or ``INT_TIME * NREADOUT`` from the header, else the cadence spacing.
    """
    for header in _headers(tpf, 1, 0):
        spacing = _positive(header.get("TIMEDEL"))
        if spacing is not None:
            live = _positive(header.get("DEADC", 1.0))
            return spacing * 86400.0 * (live if live is not None and live <= 1.0 else 1.0)
        n_readout = header.get("NREADOUT")
        n_frames = _positive(n_readout if n_readout is not None else header.get("NUM_FRM"))
        frame = _positive(header.get("INT_TIME"))
        if frame is not None and n_frames is not None:
            return frame * n_frames
    return max(float(dt_days) * 86400.0, 1.0)


def median_time(tpf: Any) -> Time | None:
    """Mid-time of the observation."""
    time = getattr(tpf, "time", None)
    if time is None or len(time) == 0:
        return None
    jd = np.asarray(time.jd, dtype=np.float64)
    jd = jd[np.isfinite(jd)]
    return Time(float(np.median(jd)), format="jd", scale="tdb") if jd.size else None


# ----------------------------------------------------------------- coordinates and target


def tpf_wcs(tpf: Any) -> WCS | None:
    """The celestial WCS, from the file object, the ``APERTURE`` extension or extension 2."""
    wcs = tpf_attribute(tpf, "wcs")
    if wcs is not None and wcs.has_celestial:
        return wcs
    hdus = getattr(tpf, "hdu", None)
    if hdus is None:
        return None
    for name, present in (("APERTURE", "APERTURE" in hdus), (2, len(hdus) > 2)):
        if present:
            wcs = WCS(hdus[name].header)
            if wcs.has_celestial:
                return wcs
    return None


def estimate_target_mag(
    *,
    tpf: Any | None = None,
    flux: np.ndarray | None = None,
    mission: str | None = None,
    flux_scale: float = 1.0,
) -> float | None:
    """Target magnitude from the file's header, else from the summed flux of the median stamp."""
    for header in _headers(tpf, 0):
        for key in ("TESSMAG", "TMAG", "KEPMAG", "GMAG", "VMAG"):
            value = header.get(key)
            if value is not None and not isinstance(value, bool):
                with contextlib.suppress(TypeError, ValueError):
                    if math.isfinite(float(value)):
                        return float(value)

    if flux is None or np.ndim(flux) != 3 or np.size(flux) == 0:
        return None
    flux = np.asarray(flux)
    sampled = np.arange(0, flux.shape[0], max(1, flux.shape[0] // 512))
    image = nan_reduce(np.nanmedian, Cube(flux, flux_scale).read(sampled))
    total = float(np.sum(np.maximum(np.nan_to_num(image, nan=0.0), 0.0)))
    if not (math.isfinite(total) and total > 0.0):
        return None
    detector = detector_for(mission if mission is not None else tpf_attribute(tpf, "mission"))
    return float(detector.zero_point - 2.5 * math.log10(total))
