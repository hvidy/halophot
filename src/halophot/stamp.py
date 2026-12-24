"""The input of an extraction: a target pixel file or an array, with everything in e-/s.

:func:`read_stamp` accepts what the user may pass in. The rest of the package then asks the
:class:`Stamp` for fluxes, background, noise and pointing, and need not know where in the
file they were or in which unit.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import lightkurve as lk
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from lightkurve.targetpixelfile import TargetPixelFile

from ._contract import (
    BkgCovariance,
    PixelQuality,
    infer_bkg_poly_order,
    read_bkg_covariance,
    read_bkgsub_state,
    read_pixel_quality,
    read_smear_err,
)
from ._warn import warn_user
from .catalogue import pixel_scale_arcsec
from .config import MaskConfig
from .noise import NoiseData, noise_data
from .observation import DEFAULT_SPACING_DAYS, Cube, Detector, detector_for, typical_step
from .tpf import (
    bare_array,
    column_unit,
    estimate_target_mag,
    extension_unit,
    integration_seconds,
    is_integrated_unit,
    rate_unit,
    tpf_attribute,
    tpf_wcs,
)

# Names that lightkurve knows for ``aperture_mask``.
_APERTURE_NAMES = ("all", "pipeline", "threshold", "default", "background", "empty")

# TESS cadence QUALITY bits excluded before halo fitting (SPOC SDPDD names): attitude tweak (1),
# safe mode (2), coarse point (4), Earth point (8), Argabrightening (16), reaction-wheel desat
# (32), manual exclude (128), discontinuity (256), collateral cosmic ray (1024), stray light
# (2048) and scattered light (4096). Bits 64 (aperture cosmic ray) and 32768 (insufficient
# targets) are deliberately kept: they flag 6-23% of ordinary 20-s frames.
_TESS_EXCLUDE_CADENCE_QUALITY: int = 1 | 2 | 4 | 8 | 16 | 32 | 128 | 256 | 1024 | 2048 | 4096


@dataclass(frozen=True)
class Stamp:
    """One observation of one star. ``tpf`` is ``None`` if the user gave an array."""

    tpf: TargetPixelFile | None
    time: Time
    flux: Cube
    #: Unit of the fluxes after scaling, and as they are in the file.
    unit: Any
    file_unit: Any
    #: Seconds per cadence if the file holds counts per cadence, else ``None``.
    exposure: float | None
    #: Median time between cadences.
    dt_days: float
    #: Uncertainties given by the user, for an array.
    given_flux_err: np.ndarray | None = None

    @cached_property
    def times(self) -> np.ndarray:
        """Time of every cadence, days."""
        return np.asarray(self.time.value, dtype=np.float64)

    @cached_property
    def mission(self) -> str | None:
        """``"TESS"``, ``"Kepler"``, ``"K2"``, or ``None``."""
        return tpf_attribute(self.tpf, "mission")

    @cached_property
    def detector(self) -> Detector:
        """The telescope's detector: by ``mission``, else by the pixel size of the WCS."""
        return detector_for(self.mission, pixel_scale_arcsec(tpf_wcs(self.tpf)))

    # ------------------------------------------------------------------ other cubes

    def _column(self, name: str) -> Cube | None:
        """A flux-like column of the file, in e-/s."""
        values = tpf_attribute(self.tpf, name.lower())
        if values is None:
            return None
        unit = column_unit(self.tpf, name, getattr(values, "unit", self.file_unit))
        # Some files store electrons per cadence, not e-/s: divide those by the exposure time.
        in_counts = self.exposure is not None and is_integrated_unit(unit)
        return Cube(bare_array(values), 1.0 / self.exposure if in_counts else 1.0)

    @cached_property
    def flux_err(self) -> Cube | None:
        """Total error of every pixel."""
        errors = self._column("FLUX_ERR")
        if errors is None and self.given_flux_err is not None:
            errors = Cube(bare_array(self.given_flux_err))
        return _if_any_positive(errors)

    @cached_property
    def background(self) -> Cube | None:
        """``FLUX_BKG``, unless it is zero everywhere."""
        cube = self._column("FLUX_BKG")
        if cube is None or not np.any(np.isfinite(cube.data) & (cube.data != 0.0)):
            return None
        return cube

    @cached_property
    def background_subtracted(self) -> bool:
        """Whether the background has been subtracted from ``flux``."""
        return self.tpf is not None and read_bkgsub_state(self.tpf, warn_legacy_mundey=True)

    @property
    def subtracted_background(self) -> Cube | None:
        """What must be added to ``flux`` to get what the detector saw."""
        return self.background if self.background_subtracted else None

    # ------------------------------------------------------------------------ noise

    @cached_property
    def background_order(self) -> int | None:
        """Order of the polynomial background."""
        return None if self.tpf is None else infer_bkg_poly_order(self.tpf)

    @cached_property
    def noise(self) -> NoiseData | None:
        """All the uncertainties, or ``None`` if there are none at all."""
        smear_err = covariance = None
        if self.tpf is not None:
            smear_err = read_smear_err(self.tpf, quality_mask=True)
            covariance = read_bkg_covariance(self.tpf, quality_mask=True)
        if self.exposure is not None:
            if smear_err is not None:
                if is_integrated_unit(column_unit(self.tpf, "SMEAR_ERR", self.file_unit)):
                    smear_err = smear_err / self.exposure
            if covariance is not None:
                unit = extension_unit(self.tpf, "BKG_CHOL", self.file_unit)
                if is_integrated_unit(column_unit(self.tpf, "BKG_CHOL", unit)):
                    # BKG_CHOL is a square root (Cholesky factor) of the covariance, so it has the
                    # unit of a flux and is divided once.
                    covariance = BkgCovariance(
                        chol=covariance.chol / self.exposure, basis=covariance.basis
                    )
        background_err = _if_any_positive(self._column("FLUX_BKG_ERR"))
        if all(x is None for x in (self.flux_err, smear_err, covariance, background_err)):
            return None
        # Pixels that the background was fitted to: part of their noise is subtracted again with the
        # background.
        fitted = (self.pixel_quality & np.uint16(PixelQuality.BKG_USED)) != 0
        return noise_data(
            flux_err=self.flux_err,
            flux=self.flux,
            smear_err=smear_err,
            background_cov=covariance,
            background_err=background_err,
            background_pixels=fitted if np.any(fitted) else None,
            background_order=self.background_order,
            background_subtracted=self.background_subtracted,
        )

    # ------------------------------------------------------------ pixels and cadences

    @cached_property
    def pixel_quality(self) -> np.ndarray:
        """:class:`~halophot.PixelQuality` bits of every pixel."""
        if self.tpf is None:
            return np.zeros(self.flux.shape[1:], dtype=np.uint16)
        return read_pixel_quality(self.tpf)

    @cached_property
    def pointing(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Offsets ``POS_CORR1`` and ``POS_CORR2``, pixels."""
        offsets = (tpf_attribute(self.tpf, name) for name in ("pos_corr1", "pos_corr2"))
        first, second = (None if x is None else bare_array(x) for x in offsets)
        return first, second

    @cached_property
    def usable_cadences(self) -> np.ndarray:
        """Cadences with a time and without a bad ``QUALITY`` flag."""
        return _cadence_quality_mask(self.tpf, self.times, self.mission)

    def aperture(self, config: MaskConfig) -> np.ndarray:
        """The pixels allowed by the options ``aperture_mask`` and ``rr``."""
        _, ny, nx = self.flux.shape
        aperture = config.aperture_mask
        if isinstance(aperture, str) and aperture == "all":
            aperture = np.ones((ny, nx), dtype=bool)
        elif self.tpf is not None:
            if isinstance(aperture, str) and aperture.lower() not in _APERTURE_NAMES:
                raise ValueError(
                    f"There is no aperture_mask={aperture!r}; use 'all', 'pipeline', "
                    "'threshold', or a boolean mask of shape (ny, nx)."
                )
            aperture = self.tpf._parse_aperture_mask(aperture)
        elif isinstance(aperture, str):
            raise ValueError(
                f"String aperture_mask={aperture!r} requires a TargetPixelFile; "
                "pass 'all' or a 2D boolean mask for raw 3D arrays."
            )
        aperture = np.asarray(aperture, dtype=bool)
        if config.rr is not None:
            y, x = np.arange(ny) - ny / 2.0, np.arange(nx) - nx / 2.0
            radius = np.hypot(x[None, :], y[:, None])
            aperture = aperture & (radius >= float(config.rr[0])) & (radius <= float(config.rr[1]))
        return aperture

    def part(self, cadences: slice) -> Stamp:
        """The same stamp with only some of its cadences."""
        if self.tpf is not None:
            return read_stamp(self.tpf[cadences])
        errors = None if self.given_flux_err is None else bare_array(self.given_flux_err)[cadences]
        return read_stamp(self.flux.data[cadences], self.time[cadences], errors)

    # ------------------------------------------------------------------------ target

    @property
    def target_position(self) -> tuple[float, float] | None:
        """Right ascension and declination of the target, degrees."""
        ra, dec = tpf_attribute(self.tpf, "ra"), tpf_attribute(self.tpf, "dec")
        return None if ra is None or dec is None else (float(ra), float(dec))

    def target_mag(self, config: MaskConfig) -> float | None:
        """Magnitude of the target: the option ``target_mag``, else from the file."""
        if config.target_mag is not None or self.tpf is None:
            return config.target_mag
        return estimate_target_mag(
            tpf=self.tpf, flux=self.flux.data, detector=self.detector, flux_scale=self.flux.scale
        )


def _if_any_positive(errors: Cube | None) -> Cube | None:
    """``errors``, or ``None`` if no value is a positive number."""
    if errors is None or not np.any(np.isfinite(errors.data) & (errors.data > 0.0)):
        return None
    return errors


def _cadence_quality_mask(tpf: Any | None, times: np.ndarray, mission: Any) -> np.ndarray:
    """Cadences with a finite time and, for *TESS*, without a bad ``QUALITY`` flag.

    The flags are ignored if fewer than 10 cadences would be left.
    """
    finite = np.isfinite(times)
    quality = tpf_attribute(tpf, "quality")
    if quality is None or str(mission or "").strip().upper() != "TESS":
        return finite
    quality = bare_array(quality)
    if quality.shape != times.shape or not np.issubdtype(quality.dtype, np.integer):
        return finite
    keep = finite & ((quality.astype(np.int64) & _TESS_EXCLUDE_CADENCE_QUALITY) == 0)
    return keep if int(np.sum(keep)) >= 10 else finite


# --------------------------------------------------------------------- reading the input


def _array_times(times: np.ndarray | Time | None, n_cadences: int) -> Time:
    """The times that came with an array: JD if they are that large, else BTJD."""
    if isinstance(times, Time):
        return times
    if times is None:
        warn_user(
            "No times= were given with the array, so a cadence of 30 minutes is assumed. Unless "
            "that is right, the time axis and every frequency measured from it are wrong."
        )
        times = np.arange(n_cadences, dtype=np.float64) * DEFAULT_SPACING_DAYS
        return Time(times, format="btjd", scale="tdb")
    times = np.asarray(times, dtype=np.float64)
    if times.shape != (n_cadences,):
        raise ValueError(f"times shape {times.shape} does not match ({n_cadences},).")
    is_jd = np.any(np.isfinite(times)) and float(np.nanmedian(times)) > 2.4e6
    return Time(times, format="jd" if is_jd else "btjd", scale="tdb")


def _refuse_non_arrays(source: Any) -> None:
    """Refuse what is neither one file nor an array, before ``np.asarray`` tries to read it.

    A collection of files would be read one by one, for minutes and gigabytes.
    """
    one_file = (TargetPixelFile, str, os.PathLike, fits.HDUList)
    several = isinstance(source, lk.SearchResult | lk.collections.Collection) or (
        isinstance(source, list | tuple) and any(isinstance(x, one_file) for x in source)
    )
    if several:
        raise TypeError(
            f"Expected one target pixel file, got a {type(source).__name__}. Pass one file, "
            "for example search.download() or collection[0], and repeat for the others."
        )
    if isinstance(source, Table):  # a light curve is a Table
        raise TypeError(
            f"Expected a target pixel file, got a {type(source).__name__}. Download one with "
            "lightkurve.search_targetpixelfile, not search_lightcurve."
        )
    if not (hasattr(source, "__array__") or isinstance(source, list | tuple)):
        raise TypeError(
            "Expected a lightkurve.TargetPixelFile, FITS path, or 3D (N_cad, ny, nx) array; "
            f"got {type(source).__name__}."
        )


def read_stamp(
    source: Any, times: np.ndarray | Time | None = None, flux_err: np.ndarray | None = None
) -> Stamp:
    """Read a ``TargetPixelFile``, the path or ``HDUList`` of one, or a 3-D array.

    ``times`` is used only for an array, and ``flux_err`` if the file has none.
    """
    tpf = source
    if isinstance(source, str | os.PathLike | fits.HDUList):
        tpf = lk.read(source)
        if not isinstance(tpf, TargetPixelFile):
            raise TypeError(
                f"Input resolved to {type(tpf).__name__}, not a lightkurve.TargetPixelFile."
            )
    if isinstance(tpf, TargetPixelFile):
        time = Time(tpf.time.value, format=tpf.time.format, scale=tpf.time.scale)
        flux = tpf.flux  # lightkurve copies the whole cube every time that it is asked for
        data, unit = bare_array(flux), getattr(flux, "unit", None)
        file_unit = column_unit(tpf, "FLUX", unit)
    else:
        _refuse_non_arrays(source)
        tpf, data, unit = None, bare_array(source), getattr(source, "unit", None)
        if data.ndim != 3:
            got = f"an array of shape {data.shape}" if data.ndim else type(source).__name__
            raise TypeError(
                "Expected a lightkurve.TargetPixelFile, FITS path, or 3D (N_cad, ny, nx) array; "
                f"got {got}."
            )
        time, file_unit = _array_times(times, data.shape[0]), unit

    if data.shape[0] < 2:
        raise ValueError(f"Input must have at least 2 cadences, got {data.shape[0]}.")
    finite = np.asarray(time.value, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size < 2:
        raise ValueError("Input contains fewer than 2 finite timestamps.")
    dt_days = typical_step(finite)

    exposure = None
    if is_integrated_unit(file_unit):
        unit = rate_unit(file_unit)
        exposure = 1.0 if tpf is None else integration_seconds(tpf, dt_days)
    return Stamp(
        tpf=tpf,
        time=time,
        flux=Cube(data, 1.0 if exposure is None else 1.0 / exposure),
        unit=unit,
        file_unit=file_unit,
        exposure=exposure,
        dt_days=dt_days,
        given_flux_err=flux_err,
    )
