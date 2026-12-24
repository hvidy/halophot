"""Read units, exposure time, sky coordinates and magnitudes from a target pixel file.

*Kepler*, *K2* and *TESS* files, and those written by ``mundey``, store these facts in
different places. The functions here look in each place in turn.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Iterator
from typing import Any

import astropy.units as u
import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS

from .observation import Cube, Detector, detector_for, nan_reduce

#: Header entries that may hold the magnitude of the target, best first.
TARGET_MAG_KEYS: tuple[str, ...] = ("TESSMAG", "TMAG", "KEPMAG", "GMAG", "VMAG")


def bare_array(values: Any) -> np.ndarray:
    """``values`` without their unit, and without copying them."""
    return np.asarray(getattr(values, "value", values))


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


def is_photon_rate(unit: Any) -> bool:
    """Whether ``unit`` is electrons or counts per second. No unit at all is taken as a yes."""
    if (
        unit is None
        or unit == u.dimensionless_unscaled
        or unit in (u.electron / u.s, u.count / u.s)
    ):
        return True
    counts = ("electron", "electrons", "e-", "count", "counts", "ct", "adu")
    text = str(unit).strip().lower().replace(" ", "")
    return text in {f"{c}/s" for c in counts} | {"electron*s**-1", "count*s**-1"}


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


def positive_number(value: Any) -> float | None:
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


def header_numbers(header: Any, *keys: str) -> Iterator[float]:
    """The finite numbers stored in a header under ``keys``, in that order."""
    for key in keys:
        value = header.get(key)
        if value is None or isinstance(value, bool | np.bool_):
            continue
        with contextlib.suppress(TypeError, ValueError):
            number = float(value)
            if math.isfinite(number):
                yield number


def header_value(tpf: Any, *keys: str) -> Any:
    """The first value stored under any of ``keys`` in the table header, primary header or meta."""
    for header in _headers(tpf, 1, 0):
        for key in keys:
            value = header.get(key)
            if value is not None:
                return value
    return None


def cosmic_rays_mitigated(tpf: Any) -> bool | None:
    """The FITS keyword ``CRMITEN``: whether cosmic rays were removed on board."""
    value = header_value(tpf, "CRMITEN")
    return bool(value) if isinstance(value, bool | np.bool_) else None


def integration_seconds(tpf: Any, dt_days: float) -> float:
    """Exposure time per cadence, for turning integrated counts into a rate.

    ``TIMEDEL * DEADC`` or ``INT_TIME * NREADOUT`` from the header, else the cadence spacing.
    """
    for header in _headers(tpf, 1, 0):
        spacing = positive_number(header.get("TIMEDEL"))
        if spacing is not None:
            live = positive_number(header.get("DEADC", 1.0))
            return spacing * 86400.0 * (live if live is not None and live <= 1.0 else 1.0)
        n_readout = header.get("NREADOUT")
        n_frames = positive_number(n_readout if n_readout is not None else header.get("NUM_FRM"))
        frame = positive_number(header.get("INT_TIME"))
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
    """The celestial WCS, as lightkurve gives it or from the extensions of the file."""
    wcs = tpf_attribute(tpf, "wcs")
    if wcs is not None and wcs.has_celestial:
        return wcs
    hdus = getattr(tpf, "hdu", None)
    return None if hdus is None else celestial_wcs(hdus)


def celestial_wcs(hdus: fits.HDUList) -> WCS | None:
    """The celestial WCS in the ``APERTURE`` extension, else in extension 2."""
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
    detector: Detector | None = None,
) -> float | None:
    """Target magnitude from the file's header, else from the summed flux of the median stamp.

    The flux is turned into a magnitude with ``detector``, or else that of ``mission``.
    """
    for header in _headers(tpf, 0):
        for value in header_numbers(header, *TARGET_MAG_KEYS):
            return value

    if flux is None or np.ndim(flux) != 3 or np.size(flux) == 0:
        return None
    flux = np.asarray(flux)
    sampled = np.arange(0, flux.shape[0], max(1, flux.shape[0] // 512))
    image = nan_reduce(np.nanmedian, Cube(flux, flux_scale).read(sampled))
    total = float(np.sum(np.maximum(np.nan_to_num(image, nan=0.0), 0.0)))
    if not (math.isfinite(total) and total > 0.0):
        return None
    if detector is None:
        detector = detector_for(mission if mission is not None else tpf_attribute(tpf, "mission"))
    return float(detector.zero_point - 2.5 * math.log10(total))
