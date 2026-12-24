"""What the user gets: the light curve object, its quality flags and its FITS file.

``_contract.write_lightcurve_fits`` writes the file format that ``halophot`` shares with
``mundey`` and ``tessbkgd``. The functions here call it and then add halophot's own header
cards, columns and tables.
"""

from __future__ import annotations

import os
import tempfile
import warnings
from collections.abc import Mapping
from enum import IntFlag
from pathlib import Path
from typing import Any

import lightkurve as lk
import numpy as np
from astropy.io import fits
from astropy.time import TimeDeltaMissingUnitWarning

from ._contract import write_lightcurve_fits as _write_contract_fits
from .optimise import HaloFitResult
from .superpixel_report import SUPERPIXEL_CARDS, SuperpixelReport, superpixels_hdu

# ------------------------------------------------------------------------- quality flags


class HaloQuality(IntFlag):
    """Per-cadence ``HALO_QUALITY`` bits: why halophot dropped or altered a cadence.

    The TPF's own ``QUALITY`` column is passed through unchanged; these bits
    record what halophot itself did. A dropped cadence has ``flux = NaN``; a
    sigma-clip outlier or a repaired cadence keeps a finite flux.
    """

    NONE = 0
    #: Dropped: scattered-light (Earthshine) glare mask.
    GLARE = 1
    #: Dropped: a cosmic ray dominated the whole stamp at this cadence.
    COSMIC_RAY_CADENCE = 2
    #: Kept, but left out of the weight fit and the normalisation (sigma clipping).
    SIGCLIP_OUTLIER = 4
    #: Kept: one or more halo pixels were interpolated across a cosmic-ray hit.
    PIXEL_REPAIRED = 8
    #: Dropped before masking: non-finite time or an excluded TESS ``QUALITY`` bit.
    INPUT_EXCLUDED = 16
    #: Dropped by the masking stage without a stated cause. A safety net so that
    #: every missing cadence carries a bit; ``build_halo_masks`` itemises all its cuts.
    MASK_DROPPED = 32
    #: Dropped: a halo pixel was non-finite or below ``minflux`` at this cadence.
    PIXEL_GLITCH = 64
    #: Dropped: pointing far from the median, or a non-finite ``POS_CORR``.
    POINTING_OUTLIER = 128
    #: Dropped: offered superpixel outer rows reached 0.1 full well at this cadence.
    SUPERPIXEL_INVALID = 256


_HALO_QUALITY_COMMENT = (
    "HALO_QUALITY bits: 1 glare, 2 cosmic-ray cadence, 4 sigma-clip outlier, "
    "8 pixel repaired, 16 excluded on input, 32 dropped (cause not stated), "
    "64 bad halo pixel, 128 pointing outlier, 256 superpixel envelope excursion"
)


def _halo_quality_flags(
    n_cad: int,
    *,
    input_ok: np.ndarray,
    mask_res: Any,
    act_idx: np.ndarray,
    inlier_active: np.ndarray,
    repaired_active: np.ndarray,
    superpixel_invalid_mask: np.ndarray | None = None,
    superpixel_glitch_mask: np.ndarray | None = None,
) -> np.ndarray:
    """The ``HALO_QUALITY`` bits of every cadence.

    ``input_ok`` is the cadence mask handed to the masking stage, and ``mask_res`` what that
    returned. ``inlier_active`` and ``repaired_active`` have one entry per cadence of the
    light curve, whose numbers are ``act_idx``. A dropped cadence that no step accounts for
    is flagged ``MASK_DROPPED``, so a cadence is never missing without a reason.
    """
    dropped_by = (
        (~np.asarray(input_ok, dtype=bool), HaloQuality.INPUT_EXCLUDED),
        (getattr(mask_res, "pointing_cadence_mask", None), HaloQuality.POINTING_OUTLIER),
        (getattr(mask_res, "glare_cadence_mask", None), HaloQuality.GLARE),
        (getattr(mask_res, "glitch_cadence_mask", None), HaloQuality.PIXEL_GLITCH),
        (getattr(mask_res, "cosmic_ray_cadence_mask", None), HaloQuality.COSMIC_RAY_CADENCE),
        (superpixel_invalid_mask, HaloQuality.SUPERPIXEL_INVALID),
        (superpixel_glitch_mask, HaloQuality.PIXEL_GLITCH),
    )
    flags = np.zeros(n_cad, dtype=np.int32)
    for dropped, bit in dropped_by:
        if dropped is not None:
            flags[np.asarray(dropped, dtype=bool)] |= int(bit)
    unexplained = ~np.asarray(mask_res.cadence_mask, dtype=bool) & (flags == 0)
    flags[unexplained] |= int(HaloQuality.MASK_DROPPED)
    flags[act_idx[~np.asarray(inlier_active, dtype=bool)]] |= int(HaloQuality.SIGCLIP_OUTLIER)
    flags[act_idx[np.asarray(repaired_active, dtype=bool)]] |= int(HaloQuality.PIXEL_REPAIRED)
    return flags


# -------------------------------------------------------------------------- header cards

#: Cards about the solver: ``{key in lc.meta and in the primary header: comment}``.
SOLVER_CARDS: dict[str, str] = {
    "HALOCONV": "Halo solver met its KKT tolerance",
    "HALOEXIT": "Why the solver stopped (kkt = converged)",
    "HALONIT": "Solver steps in the final pass",
    "HALOKKT": "Final KKT gap (optimal if <= HALOKTOL)",
    "HALOKTOL": "KKT tolerance the solver had to reach",
    "HALOLINI": "Objective at the start of the final pass",
    "HALOLFIN": "Objective at the end of the final pass",
    "HALONPAS": "Solver passes (2 = refit after sigma clip)",
    "HALO1CNV": "Pass 1 met its KKT tolerance",
    "HALO1EXT": "Why pass 1 stopped",
    "HALO1NIT": "Solver steps in pass 1",
    "HALO1KKT": "Pass 1 final KKT gap",
    "HALO1LIN": "Objective at the cold start of pass 1",
    "HALO1LFN": "Objective at the end of pass 1",
    "HALONSEG": "Segments fitted; solver cards = worst one",
    "NCRPIX": "Halo pixel samples repaired (cosmic rays)",
}


def _solver_meta(fit: HaloFitResult) -> dict[str, Any]:
    """How the solver stopped, as entries of ``lc.meta``."""
    meta: dict[str, Any] = {
        "HALOCONV": bool(fit.converged),
        "HALOEXIT": str(fit.exit_reason),
        "HALONIT": int(fit.n_steps),
        "HALOKKT": float(fit.kkt_gap),
        "HALOKTOL": float(fit.kkt_tol),
        "HALOLINI": float(fit.loss_init),
        "HALOLFIN": float(fit.loss_final),
        "HALONPAS": 1 if fit.pass1 is None else 2,
    }
    if fit.pass1 is not None:
        meta |= {
            "HALO1CNV": bool(fit.pass1.converged),
            "HALO1EXT": str(fit.pass1.exit_reason),
            "HALO1NIT": int(fit.pass1.n_steps),
            "HALO1KKT": float(fit.pass1.kkt_gap),
            "HALO1LIN": float(fit.pass1.loss_init),
            "HALO1LFN": float(fit.pass1.loss_final),
        }
    return meta


# ------------------------------------------------------------------------------ the file


def _set_cards(header: fits.Header, meta: Mapping[str, Any], comments: Mapping[str, str]) -> None:
    """Copy the entries of ``meta`` named in ``comments``. A FITS header cannot hold NaN."""
    for key, comment in comments.items():
        value = meta.get(key)
        value = value.item() if isinstance(value, np.generic) else value
        if value is not None and not (isinstance(value, float) and not np.isfinite(value)):
            header[key] = (value, comment)


def _add_column(lc: Any, column: str, hdul: fits.HDUList, name: str, fits_format: str) -> bool:
    """Add a column of ``lc`` to the light-curve table as ``name``, unless it is there already."""
    names = {str(c).lower(): str(c) for c in (getattr(lc, "colnames", ()) or ())}
    table = hdul[1] if len(hdul) > 1 else None
    if column not in names or not isinstance(table, fits.BinTableHDU):
        return False
    values = lc[names[column]]
    values = np.asarray(getattr(values, "value", values)).ravel()
    present = {c.name.upper() for c in table.columns}
    if name in present or values.size != len(table.data):
        return False
    is_error = name.startswith("FLUX_ERR") and "FLUX_ERR" in present
    unit = table.columns["FLUX_ERR"].unit if is_error else None
    added = fits.ColDefs([fits.Column(name, fits_format, unit=unit, array=values)])
    header = table.header.copy()
    hdul[1] = fits.BinTableHDU.from_columns(table.columns + added, header, name=table.name)
    return True


def _add_superpixels(lc: Any, hdul: fits.HDUList) -> None:
    """Add what summing saturated columns did: cards, empirical errors and the table."""
    report = lc.meta.get("SUPERPIXEL_REPORT")
    segments = lc.meta.get("SUPERPIXEL_SEGMENT_REPORTS")
    cards = report.header_cards() if isinstance(report, SuperpixelReport) else {}
    values = {key: value for key, (value, _) in cards.items()}
    # The comments depend on the mode, which all the parts of a split observation share.
    described = segments[0].header_cards() if segments else cards
    comments = SUPERPIXEL_CARDS | {key: comment for key, (_, comment) in described.items()}
    # What stands in lc.meta wins: after split_times it describes all the parts together.
    _set_cards(hdul[0].header, values | dict(lc.meta), comments)
    _add_column(lc, "flux_err_empirical", hdul, "FLUX_ERR_EMP", "D")
    if isinstance(report, SuperpixelReport):
        hdul.append(superpixels_hdu([report]))
    elif segments:
        hdul.append(superpixels_hdu(list(segments), number_segments=True))


def _add_halo_diagnostics(lc: Any, hdul: fits.HDUList) -> None:
    """Add how the solver stopped, and the ``HALO_QUALITY`` column."""
    _set_cards(hdul[0].header, lc.meta, SOLVER_CARDS)
    if _add_column(lc, "halo_quality", hdul, "HALO_QUALITY", "J"):
        hdul[1].header["COMMENT"] = _HALO_QUALITY_COMMENT


def _read_copy(path: str | os.PathLike[str]) -> fits.HDUList:
    """The contents of a FITS file, independent of the file."""
    with fits.open(path) as on_disk:
        return fits.HDUList([hdu.copy() for hdu in on_disk])


def write_lightcurve_fits(
    lc: Any, path: str | os.PathLike[str], weightmap: Any = None, *, overwrite: bool = True
) -> Path:
    """Write a ``HALOCVER = 1`` FITS file, then add the pixel-eligibility and superpixel cards.

    For a light curve from :func:`~halophot.extract_halo_lightcurve` use ``lc.to_fits(path)``
    instead: it calls this and also writes the ``HALO_QUALITY`` column and the solver cards.

    Calls :func:`halophot._contract.write_lightcurve_fits`, which owns the file layout,
    and appends the scalar summary of what the masks removed and where the weight went
    (``lc.meta["ELIGIBILITY"]``, see :mod:`halophot.eligibility`) to the primary header.
    When saturated columns were summed, also appends the primary ``SP*`` cards,
    the ``FLUX_ERR_EMP`` column, and the ``SUPERPIXELS`` binary table extension.
    Non-finite values are skipped because FITS headers cannot hold them.
    """
    with warnings.catch_warnings():
        # For Kepler and K2, lightkurve's own to_fits adds a plain number of days to a time.
        # The user can do nothing about that warning.
        warnings.simplefilter("ignore", TimeDeltaMissingUnitWarning)
        out = Path(_write_contract_fits(lc, path, weightmap, overwrite=overwrite))
    meta = getattr(lc, "meta", None)
    if not isinstance(meta, Mapping):
        return out
    cards = meta.get("ELIGIBILITY") or {}
    summed = meta.get("SPMODE", "none") != "none" or meta.get("SUPERPIXEL_REPORT") is not None
    if cards or summed:
        hdul = _read_copy(out)
        _set_cards(hdul[0].header, cards, dict.fromkeys(cards, "halophot pixel eligibility"))
        if summed:
            _add_superpixels(lc, hdul)
        hdul.writeto(out, overwrite=True)
    return out


# ----------------------------------------------------------------------- the light curve


class HaloLightCurve(lk.LightCurve):
    """``lightkurve.LightCurve`` subclass whose ``.to_fits()`` preserves ``HALOCVER = 1`` extensions.

    The file holds ``WEIGHTMAP``, ``WEIGHTMAP_ERR``, ``SPLIT_TIMES``, ``SEGMENT_SCALES``,
    ``INLIER_MASK``, ``POS_CORR1``/``POS_CORR2`` and the units of the flux, so all of them can
    be read back. It also holds halophot's own diagnostics: the
    per-cadence ``HALO_QUALITY`` bit column (see :class:`HaloQuality`) and the
    solver keywords ``HALOCONV``, ``HALOEXIT``, ``HALONIT``, ``HALOKKT``,
    ``HALOKTOL`` and friends in the primary header.
    """

    def to_fits(
        self,
        path: str | os.PathLike[str] | None = None,
        overwrite: bool = False,
        **kwargs: Any,
    ) -> fits.HDUList:
        """Return the light curve as a ``HALOCVER = 1`` ``HDUList``, and write it to ``path``."""
        if path is None:
            with tempfile.TemporaryDirectory() as folder:
                return self.to_fits(Path(folder) / "halo_lc.fits")
        write_lightcurve_fits(self, path, overwrite=overwrite)
        hdul = _read_copy(path)
        _add_halo_diagnostics(self, hdul)
        hdul.writeto(path, overwrite=True)
        return hdul


class HaloTessLightCurve(HaloLightCurve, lk.TessLightCurve):
    """``TessLightCurve`` subclass preserving ``HALOCVER = 1`` extensions in ``.to_fits()``."""


class HaloKeplerLightCurve(HaloLightCurve, lk.KeplerLightCurve):
    """``KeplerLightCurve`` subclass preserving ``HALOCVER = 1`` extensions in ``.to_fits()``."""
