"""Functional ``lightkurve`` API, ``HaloLightCurve``, coherent ``flux_err``, and diagnostics."""

from __future__ import annotations

import dataclasses
import os
import tempfile
import threading
import warnings
from collections.abc import Callable, Mapping
from enum import IntFlag
from pathlib import Path
from typing import Any

import astropy.units as u
import lightkurve as lk
import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.timeseries import LombScargle
from lightkurve.targetpixelfile import (
    KeplerTargetPixelFile,
    TargetPixelFile,
    TessTargetPixelFile,
)

from ._contract import (
    BkgCovariance,
    PixelQuality,
    infer_bkg_poly_order,
    read_bkg_covariance,
    read_bkgsub_state,
    read_pixel_quality,
    read_smear_err,
)
from ._contract import write_lightcurve_fits as _write_contract_fits
from ._precision import in_float64
from .eligibility import weight_diagnostics
from .masking import (
    _CR_CHUNK_ELEMENTS,
    _CR_FAST_CADENCE_DAYS,
    _CR_SIGMA_PAIRS,
    _LAG1_GAUSS_MAD_SCALE,
    KEPLER_SAT_RATE_E_PER_S,
    TESS_SAT_RATE_E_PER_S,
    MaskConfig,
    _contiguous_steps,
    _estimate_target_mag,
    _integrated_to_rate_unit,
    _is_integrated_count_unit,
    _resolve_cadence_exposure_sec,
    _resolve_hdu_unit,
    _resolve_tpf_column_unit,
    _resolve_tpf_obs_time,
    _resolve_tpf_wcs,
    _safe_col_nanmedian,
    build_halo_masks,
)
from .optimise import HaloFitResult, OptimConfig, optimise_halo
from .superpixels import (
    _SP_HEADER_COMMENTS,
    SuperpixelReport,
    build_superpixel_units,
    extract_offered_unit_series,
    finalize_superpixel_report,
    solve_in_contribution_space,
    validate_superpixel_mode,
)

__all__ = [
    "HaloKeplerLightCurve",
    "HaloLightCurve",
    "HaloQuality",
    "HaloTessLightCurve",
    "PixelRepairs",
    "column_orthogonal_smear_weights",
    "compute_coherent_flux_err",
    "extract_halo_lightcurve",
    "write_lightcurve_fits",
    "plot_diagnostics",
]

_ERR_CHUNK_CADENCES: int = 8192
_F32_EPS: float = float(np.finfo(np.float32).eps)
_DAY_TO_MUHZ: float = 1e6 / 86400.0
_MASK_CONFIG_FIELDS: frozenset[str] = frozenset(f.name for f in dataclasses.fields(MaskConfig))
_OPTIM_CONFIG_FIELDS: frozenset[str] = frozenset(f.name for f in dataclasses.fields(OptimConfig))


def _set_header_card(header: fits.Header, key: str, value: Any, comment: str) -> bool:
    """Set ``header[key] = (value, comment)`` as a plain Python value; skip non-finite floats.

    Returns whether the card was written (FITS headers cannot hold NaN or inf).
    """
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return False
    header[key] = (value, comment)
    return True


def write_lightcurve_fits(
    lc: Any, path: str | os.PathLike[str], weightmap: Any = None, *, overwrite: bool = True
) -> Path:
    """Write a ``HALOCVER = 1`` FITS file, then add the pixel-eligibility and superpixel cards.

    Calls :func:`halophot._contract.write_lightcurve_fits`, which owns the file layout,
    and appends the scalar summary of what the masks removed and where the weight went
    (``lc.meta["ELIGIBILITY"]``, see :mod:`halophot.eligibility`) to the primary header.
    When ``superpixels="contained"`` was used, also appends the primary ``SP*`` cards,
    the ``FLUX_ERR_EMP`` column, and the ``SUPERPIXELS`` binary table extension.
    Non-finite values are skipped because FITS headers cannot hold them.
    """
    out = _write_contract_fits(lc, path, weightmap, overwrite=overwrite)
    meta = getattr(lc, "meta", None)
    cards = meta.get("ELIGIBILITY") if isinstance(meta, Mapping) else None
    has_sp = isinstance(meta, Mapping) and (
        meta.get("SPMODE", "none") == "contained" or meta.get("SUPERPIXEL_REPORT") is not None
    )
    if cards or has_sp:
        with fits.open(out) as on_disk:
            hdul = fits.HDUList([hdu.copy() for hdu in on_disk])
        changed = False
        for key, value in (cards or {}).items():
            changed |= _set_header_card(hdul[0].header, key, value, "halophot pixel eligibility")
        if has_sp and _add_superpixel_diagnostics(lc, hdul):
            changed = True
        if changed:
            hdul.writeto(out, overwrite=True)
    return Path(out)


_IN_WRITE_FITS = threading.local()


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


# Solver diagnostics stored in ``lc.meta`` and written to the primary header.
_SOLVER_HEADER_CARDS: tuple[tuple[str, str], ...] = (
    ("HALOCONV", "Halo solver met its KKT tolerance"),
    ("HALOEXIT", "Why the solver stopped (kkt = converged)"),
    ("HALONIT", "Solver steps in the final pass"),
    ("HALOKKT", "Final KKT gap (optimal if <= HALOKTOL)"),
    ("HALOKTOL", "KKT tolerance the solver had to reach"),
    ("HALOLINI", "Objective at the start of the final pass"),
    ("HALOLFIN", "Objective at the end of the final pass"),
    ("HALONPAS", "Solver passes (2 = refit after sigma clip)"),
    ("HALO1CNV", "Pass 1 met its KKT tolerance"),
    ("HALO1EXT", "Why pass 1 stopped"),
    ("HALO1NIT", "Solver steps in pass 1"),
    ("HALO1KKT", "Pass 1 final KKT gap"),
    ("HALO1LIN", "Objective at the cold start of pass 1"),
    ("HALO1LFN", "Objective at the end of pass 1"),
    ("HALONSEG", "Segments fitted; solver cards = worst one"),
    ("NCRPIX", "Halo pixel samples repaired (cosmic rays)"),
)
_HALO_QUALITY_COMMENT = (
    "HALO_QUALITY bits: 1 glare, 2 cosmic-ray cadence, 4 sigma-clip outlier, "
    "8 pixel repaired, 16 excluded on input, 32 dropped (cause not stated), "
    "64 bad halo pixel, 128 pointing outlier, 256 superpixel envelope excursion"
)
# Which ``HaloMaskResult`` field reports which kind of dropped cadence.
_MASK_STEP_BITS: tuple[tuple[str, HaloQuality], ...] = (
    ("pointing_cadence_mask", HaloQuality.POINTING_OUTLIER),
    ("glare_cadence_mask", HaloQuality.GLARE),
    ("glitch_cadence_mask", HaloQuality.PIXEL_GLITCH),
    ("cosmic_ray_cadence_mask", HaloQuality.COSMIC_RAY_CADENCE),
)
# Worst first, to pick which segment's solver diagnostics describe a stitched light curve.
_EXIT_SEVERITY: tuple[str, ...] = ("failed", "maxiter", "line_search", "stagnation", "kkt", "lp_optimal")


def _solver_meta(fit: HaloFitResult) -> dict[str, Any]:
    """Flatten a fit's solver diagnostics into FITS-ready ``lc.meta`` entries."""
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
        meta.update(
            HALO1CNV=bool(fit.pass1.converged),
            HALO1EXT=str(fit.pass1.exit_reason),
            HALO1NIT=int(fit.pass1.n_steps),
            HALO1KKT=float(fit.pass1.kkt_gap),
            HALO1LIN=float(fit.pass1.loss_init),
            HALO1LFN=float(fit.pass1.loss_final),
        )
    return meta


def _segmented_superpixel_hdu(reports: tuple[SuperpixelReport, ...]) -> fits.BinTableHDU:
    """Concatenate per-segment ``SUPERPIXELS`` tables, adding a 1-based ``SEGMENT`` column."""
    hdus = [rep.to_fits_hdu() for rep in reports]
    cols = [
        fits.Column(
            name=c.name,
            format=c.format,
            array=np.concatenate([np.asarray(h.data[c.name]) for h in hdus]),
        )
        for c in hdus[0].columns
    ]
    seg = np.concatenate([np.full(len(h.data), i + 1, dtype=np.int32) for i, h in enumerate(hdus)])
    cols.insert(0, fits.Column(name="SEGMENT", format="J", array=seg))
    return fits.BinTableHDU.from_columns(cols, name="SUPERPIXELS")


def _add_superpixel_diagnostics(lc: Any, hdul: fits.HDUList) -> bool:
    """Append primary ``SP*`` cards, ``FLUX_ERR_EMP``, and ``SUPERPIXELS`` HDU idempotently."""
    meta = getattr(lc, "meta", None)
    if not isinstance(meta, Mapping):
        return False
    sp_report = meta.get("SUPERPIXEL_REPORT")
    sp_mode = meta.get("SPMODE", "none")
    if sp_mode != "contained" and sp_report is None:
        return False

    # Values in lc.meta (e.g. the stitched multi-segment maxima) override the report's own.
    if isinstance(sp_report, SuperpixelReport):
        sp_cards = [
            (key, meta.get(key, value), comment)
            for key, (value, comment) in sp_report.header_cards().items()
        ]
    else:
        sp_cards = [
            (key, meta[key], comment)
            for key, comment in _SP_HEADER_COMMENTS.items()
            if meta.get(key) is not None
        ]
    changed = False
    for key, value, comment in sp_cards:
        changed |= _set_header_card(hdul[0].header, key, value, comment)

    colnames_map = {str(c).lower(): str(c) for c in (getattr(lc, "colnames", ()) or ())}
    table = hdul[1] if len(hdul) > 1 else None
    if "flux_err_empirical" in colnames_map and isinstance(table, fits.BinTableHDU):
        present = {c.name.upper() for c in table.columns}
        if "FLUX_ERR_EMP" not in present:
            raw_emp = lc[colnames_map["flux_err_empirical"]]
            arr_emp = np.asarray(getattr(raw_emp, "value", raw_emp), dtype=np.float64).ravel()
            if arr_emp.size == len(table.data):
                fe_unit = table.columns["FLUX_ERR"].unit if "FLUX_ERR" in present else None
                col_emp = fits.Column("FLUX_ERR_EMP", "D", unit=fe_unit, array=arr_emp)
                header = table.header.copy()
                hdul[1] = fits.BinTableHDU.from_columns(
                    table.columns + fits.ColDefs([col_emp]), header, name=table.name
                )
                changed = True

    seg_reports = meta.get("SUPERPIXEL_SEGMENT_REPORTS")
    if isinstance(sp_report, SuperpixelReport) and "SUPERPIXELS" not in hdul:
        hdul.append(sp_report.to_fits_hdu())
        changed = True
    elif seg_reports and "SUPERPIXELS" not in hdul:
        hdul.append(_segmented_superpixel_hdu(tuple(seg_reports)))
        changed = True

    return changed


def _add_halo_diagnostics(lc: Any, hdul: fits.HDUList) -> bool:
    """Add the solver cards and the ``HALO_QUALITY`` column to ``hdul``; return whether it changed.

    The shared ``HALOCVER = 1`` writer only emits the columns and keywords the
    three packages agree on. These are halophot's own extras, appended here so
    that the shared contract module stays untouched.
    """
    changed = False
    meta = getattr(lc, "meta", None)
    if isinstance(meta, Mapping):
        for key, comment in _SOLVER_HEADER_CARDS:
            value = meta.get(key)
            if value is None or (isinstance(value, float) and not np.isfinite(value)):
                continue  # FITS cannot store NaN or Inf in a header card
            hdul[0].header[key] = (value, comment)
            changed = True
    colnames = {str(c).lower() for c in (getattr(lc, "colnames", ()) or ())}
    table = hdul[1] if len(hdul) > 1 else None
    if "halo_quality" in colnames and isinstance(table, fits.BinTableHDU):
        flags = np.asarray(getattr(lc["halo_quality"], "value", lc["halo_quality"]))
        present = {c.name.upper() for c in table.columns}
        if "HALO_QUALITY" not in present and flags.size == len(table.data):
            column = fits.Column("HALO_QUALITY", "J", array=flags.astype(np.int32))
            header = table.header.copy()
            hdul[1] = fits.BinTableHDU.from_columns(
                table.columns + fits.ColDefs([column]), header, name=table.name
            )
            hdul[1].header["COMMENT"] = _HALO_QUALITY_COMMENT
            changed = True
    if _add_superpixel_diagnostics(lc, hdul):
        changed = True
    return changed


def _write_halo_fits(
    lc: Any, path: str | os.PathLike[str], *, overwrite: bool
) -> fits.HDUList:
    """Write ``lc`` with the shared contract writer, then append halophot's diagnostics."""
    write_lightcurve_fits(lc, path, overwrite=overwrite)
    with fits.open(path) as on_disk:
        hdul = fits.HDUList([hdu.copy() for hdu in on_disk])
    if _add_halo_diagnostics(lc, hdul):
        hdul.writeto(path, overwrite=True)
    return hdul


class HaloLightCurve(lk.LightCurve):
    """``lightkurve.LightCurve`` subclass whose ``.to_fits()`` preserves ``HALOCVER = 1`` extensions.

    Delegates :meth:`to_fits` to :func:`~halophot._contract.write_lightcurve_fits`
    so ``WEIGHTMAP``, ``WEIGHTMAP_ERR``, ``SPLIT_TIMES``, ``SEGMENT_SCALES``,
    ``INLIER_MASK``, ``POS_CORR1``/``POS_CORR2``, and physical rate units
    round-trip losslessly, then appends halophot's own diagnostics: the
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
        """Write or return a ``HALOCVER = 1`` FITS ``HDUList`` preserving halo extensions."""
        if getattr(_IN_WRITE_FITS, "active", False):
            return super().to_fits(path=path, overwrite=overwrite, **kwargs)
        _IN_WRITE_FITS.active = True
        try:
            if path is not None:
                return _write_halo_fits(self, path, overwrite=overwrite)
            with tempfile.TemporaryDirectory() as tmpdir:
                return _write_halo_fits(self, Path(tmpdir) / "halo_lc.fits", overwrite=True)
        finally:
            _IN_WRITE_FITS.active = False


class HaloTessLightCurve(HaloLightCurve, lk.TessLightCurve):
    """``TessLightCurve`` subclass preserving ``HALOCVER = 1`` extensions in ``.to_fits()``."""


class HaloKeplerLightCurve(HaloLightCurve, lk.KeplerLightCurve):
    """``KeplerLightCurve`` subclass preserving ``HALOCVER = 1`` extensions in ``.to_fits()``."""


def column_orthogonal_smear_weights(
    col_weights: np.ndarray,
    bkg_order: int | None,
    *,
    valid_cols: np.ndarray | None = None,
) -> np.ndarray:
    """Compute ``g_perp = (I - Pi_{<= d}^{col}) g`` in ``float64``.

    When ``valid_cols`` is provided (boolean ``(nx,)``), restricts the Chebyshev
    polynomial projection strictly to ``valid_cols`` and leaves masked columns
    unchanged (so zero-weight ``SMEAR_ERR = NaN`` columns never acquire spurious
    projection weight).
    """
    g = np.asarray(col_weights, dtype=np.float64)
    if g.ndim != 1:
        raise ValueError(f"col_weights must be 1D (nx,), got shape {g.shape}.")
    nx = g.shape[0]
    if bkg_order is None or bkg_order < 0 or nx == 0:
        return g.copy()

    if valid_cols is None:
        mask = np.ones(nx, dtype=bool)
    else:
        mask = np.asarray(valid_cols, dtype=bool)
        if mask.shape != (nx,):
            raise ValueError(f"valid_cols shape {mask.shape} does not match ({nx},).")

    n_valid = int(np.count_nonzero(mask))
    out = g.copy()
    if n_valid == 0:
        return out
    if bkg_order >= n_valid - 1:
        out[mask] = 0.0
        return out

    xi = np.linspace(-1.0, 1.0, nx, dtype=np.float64)[mask]
    vander = np.polynomial.chebyshev.chebvander(xi, int(bkg_order))
    q_mat, _ = np.linalg.qr(vander, mode="reduced")
    g_sub = g[mask]
    out[mask] = g_sub - q_mat @ (q_mat.T @ g_sub)
    return out


def _safe_tpf_attr(tpf: Any, name: str, default: Any = None) -> Any:
    """Read a ``TargetPixelFile`` property safely, returning ``default`` on ``AttributeError`` or ``KeyError``."""
    try:
        return getattr(tpf, name)
    except (AttributeError, KeyError):
        return default


# TESS cadence QUALITY bits excluded before halo fitting (SPOC SDPDD names): attitude tweak (1),
# safe mode (2), coarse point (4), Earth point (8), Argabrightening (16), reaction-wheel desat
# (32), manual exclude (128), discontinuity (256), collateral cosmic ray (1024), stray light
# (2048) and scattered light (4096). Bits 64 (aperture cosmic ray) and 32768 (insufficient
# targets) are deliberately kept: they flag 6-23% of ordinary 20-s frames.
_TESS_EXCLUDE_CADENCE_QUALITY: int = 1 | 2 | 4 | 8 | 16 | 32 | 128 | 256 | 1024 | 2048 | 4096


def _cadence_quality_mask(
    tpf_obj: Any | None, times_all: np.ndarray, mission_val: Any
) -> np.ndarray:
    """Finite-time cadence mask, also dropping flagged *TESS* ``QUALITY`` cadences.

    The ``QUALITY`` cut is skipped if it would leave fewer than 10 finite cadences.
    """
    cad_mask = np.isfinite(times_all)
    if tpf_obj is None or str(mission_val or "").strip().upper() != "TESS":
        return cad_mask
    q_raw = _safe_tpf_attr(tpf_obj, "quality")
    if q_raw is None:
        return cad_mask
    q_arr = np.asarray(getattr(q_raw, "value", q_raw))
    if q_arr.shape != times_all.shape or not np.issubdtype(q_arr.dtype, np.integer):
        return cad_mask
    keep = cad_mask & ((q_arr.astype(np.int64) & _TESS_EXCLUDE_CADENCE_QUALITY) == 0)
    return keep if int(np.sum(keep)) >= 10 else cad_mask


def _header_crmiten(tpf_obj: Any | None) -> bool | None:
    """Return the ``CRMITEN`` header flag (on-board cosmic-ray mitigation), or ``None``."""
    if tpf_obj is None:
        return None
    raw = _header_get_first(tpf_obj, ("CRMITEN",))
    return bool(raw) if isinstance(raw, bool | np.bool_) else None


def _finite_smear_cols(se_arr: np.ndarray) -> np.ndarray:
    """Identify columns with finite ``SMEAR_ERR`` on valid cadences."""
    finite_rows = np.any(np.isfinite(se_arr), axis=1)
    if np.any(finite_rows):
        all_fin = np.all(np.isfinite(se_arr[finite_rows]), axis=0)
        if np.any(all_fin):
            return all_fin
    return np.any(np.isfinite(se_arr), axis=0)


def _compute_bg_irls_weights(
    fe_bg: np.ndarray,
    bkg_bg_sq_clean: np.ndarray,
    se_bg_sq_clean: np.ndarray,
    nan_chol: np.ndarray,
    *,
    flux_bg: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct Tukey M-estimator score-derivative ``rho''`` and secant ``psi`` weights."""
    valid_bg = np.isfinite(fe_bg) & (fe_bg > 0.0) & (~nan_chol[:, None])
    fe_bg_sq = np.square(fe_bg)
    ulp_bg = np.where(
        (bkg_bg_sq_clean > 0.0) & np.isfinite(fe_bg_sq) & (fe_bg_sq > 0.0),
        0.5 * _F32_EPS * fe_bg_sq,
        0.0,
    )
    u_var_bg = np.maximum(
        fe_bg_sq - bkg_bg_sq_clean,
        np.maximum(se_bg_sq_clean, np.maximum(ulp_bg, 1e-12)),
    )
    w_raw = np.where(valid_bg, 1.0 / u_var_bg, 0.0)
    psi = np.ones_like(w_raw)
    rho2 = np.ones_like(w_raw)
    if flux_bg is not None:
        fin_f = valid_bg & np.isfinite(flux_bg)
        z_signed = np.where(fin_f, flux_bg / np.sqrt(u_var_bg), np.nan)
        has_z = np.any(np.isfinite(z_signed), axis=1)
        tau = np.ones((fe_bg.shape[0], 1), dtype=np.float64)
        if np.any(has_z):
            z_sub = z_signed[has_z]
            med_z = np.nanmedian(z_sub, axis=1, keepdims=True)
            mad_z = 1.482602218505602 * np.nanmedian(np.abs(z_sub - med_z), axis=1, keepdims=True)
            tau[has_z] = np.maximum(1.0, mad_z)
        u_tukey = np.where(fin_f, np.abs(z_signed) / (4.685 * tau), 0.0)
        q_tukey = np.square(u_tukey)
        in_tukey = u_tukey < 1.0
        fallback_val = np.where(~np.isfinite(flux_bg), 0.0, 1.0)
        psi = np.where(fin_f, np.where(in_tukey, np.square(1.0 - q_tukey), 0.0), fallback_val)
        rho2 = np.where(
            fin_f,
            np.where(in_tukey, (1.0 - q_tukey) * (1.0 - 5.0 * q_tukey), 0.0),
            fallback_val,
        )
    return w_raw * rho2, rho2, w_raw * psi, psi


def _compute_bkg_overlap_crosscov(
    *,
    fe_view: np.ndarray,
    flux_view: np.ndarray | None,
    se_arr: np.ndarray | None,
    sv_arr: np.ndarray | None,
    chol_arr: np.ndarray,
    basis_arr: np.ndarray,
    bg_bool: np.ndarray,
    rows_h: np.ndarray,
    cols_h: np.ndarray,
    w_star: np.ndarray,
    phi_halo: np.ndarray,
    phi_w: np.ndarray,
    pix_var: np.ndarray,
    bkg_coh: np.ndarray,
    flux_scale: float,
    flux_err_scale: float,
) -> np.ndarray:
    """Return Cauchy-Schwarz-bounded ``2 * sum_{i in Omega_halo cap Omega_bg} w_i sigma_pix^2 w_bg (phi_i^T G_t^{-1} phi_w)``."""
    n_cad = chol_arr.shape[0]
    ny, nx = bg_bool.shape
    bg_rows, bg_cols = np.where(bg_bool)
    bg_idx_grid = np.full((ny, nx), -1, dtype=np.intp)
    bg_idx_grid[bg_rows, bg_cols] = np.arange(bg_rows.size, dtype=np.intp)
    ov_bg_idx = bg_idx_grid[rows_h, cols_h]
    ov_mask = ov_bg_idx >= 0
    ov_b = ov_bg_idx[ov_mask]
    rows_ov, cols_ov = rows_h[ov_mask], cols_h[ov_mask]
    w_ov = w_star[ov_mask]
    phi_ov = phi_halo[:, ov_mask]
    phi_bg = basis_arr[:, bg_rows, bg_cols]
    n_basis = basis_arr.shape[0]

    gram_ols = phi_bg @ phi_bg.T
    ols_ev, ols_vec = np.linalg.eigh(0.5 * (gram_ols + gram_ols.T))
    ols_max = float(ols_ev[-1]) if ols_ev.size > 0 else 0.0
    if ols_max > 0.0 and int(np.sum(ols_ev > 1e-12 * ols_max)) == n_basis:
        u_ols = ols_vec @ ((ols_vec.T @ phi_w) / ols_ev)
        ols_proj_ov: np.ndarray | None = u_ols @ phi_ov
    else:
        ols_proj_ov = None

    cross_two = np.zeros(n_cad, dtype=np.float64)
    for start in range(0, n_cad, _ERR_CHUNK_CADENCES):
        stop = min(start + _ERR_CHUNK_CADENCES, n_cad)
        chol_sub = chol_arr[start:stop]
        nan_chol = np.all(np.isnan(chol_sub), axis=(1, 2))
        fe_bg = np.asarray(fe_view[start:stop, bg_rows, bg_cols], dtype=np.float64)
        if flux_err_scale != 1.0:
            fe_bg = fe_bg * flux_err_scale
        flux_bg = (
            np.asarray(flux_view[start:stop, bg_rows, bg_cols], dtype=np.float64) * flux_scale
            if flux_view is not None
            else None
        )
        se_bg_sq = (
            np.square(se_arr[start:stop][:, bg_cols])
            if se_arr is not None
            else np.zeros_like(fe_bg)
        )
        se_bg_sq_clean = np.where(np.isfinite(se_bg_sq), se_bg_sq, 0.0)
        lt_phi_bg = np.einsum("tqp,qm->tpm", chol_sub, phi_bg)
        bkg_bg_sq = np.sum(np.square(lt_phi_bg), axis=1)
        bkg_bg_sq_clean = np.where(np.isfinite(bkg_bg_sq), bkg_bg_sq, 0.0)
        w_rho2, rho2_bg, w_psi, _ = _compute_bg_irls_weights(
            fe_bg, bkg_bg_sq_clean, se_bg_sq_clean, nan_chol, flux_bg=flux_bg
        )

        h_rho2 = np.einsum("pm,tm,qm->tpq", phi_bg, w_rho2, phi_bg)
        h_ev, h_vec = np.linalg.eigh(0.5 * (h_rho2 + np.swapaxes(h_rho2, -1, -2)))
        h_max = np.max(h_ev, axis=-1, keepdims=True)
        h_cut = np.maximum(1e-12 * h_max, 0.0)
        h_spd = (h_max[:, 0] > 0.0) & (np.sum(h_ev > h_cut, axis=-1) == n_basis)
        h_inv = np.where((h_max > 0.0) & (h_ev > h_cut), 1.0 / np.where(h_ev > h_cut, h_ev, 1.0), 0.0)
        u_rho2 = np.einsum("tpi,ti,tqi,q->tp", h_vec, h_inv, h_vec, phi_w)

        gram = np.einsum("pm,tm,qm->tpq", phi_bg, w_psi, phi_bg)
        evals, evecs = np.linalg.eigh(0.5 * (gram + np.swapaxes(gram, -1, -2)))
        max_ev = np.max(evals, axis=-1, keepdims=True)
        cutoff = np.maximum(1e-12 * max_ev, 0.0)
        safe_ev = np.where(evals > cutoff, evals, 1.0)
        inv_evals = np.where((max_ev > 0.0) & (evals > cutoff), 1.0 / safe_ev, 0.0)
        full_rank = (max_ev[:, 0] > 0.0) & (np.sum(evals > cutoff, axis=-1) == n_basis)
        u_psi = np.einsum("tpi,ti,tqi,q->tp", evecs, inv_evals, evecs, phi_w)

        fe_ov_sq = np.square(fe_bg[:, ov_b])
        bkg_ov_sq = bkg_bg_sq[:, ov_b]
        smear_ov_sq = se_bg_sq_clean[:, ov_b]
        sigma_sub_ov = np.maximum(fe_ov_sq - np.where(np.isfinite(bkg_ov_sq), bkg_ov_sq, 0.0), 0.0)
        has_sub_ov = (smear_ov_sq > 0.0) | (np.isfinite(bkg_ov_sq) & (bkg_ov_sq > 0.0))
        ulp_ov = np.where(
            has_sub_ov & np.isfinite(fe_ov_sq) & (fe_ov_sq > 0.0),
            0.5 * _F32_EPS * fe_ov_sq,
            0.0,
        )
        raw_ov_sq = sigma_sub_ov - smear_ov_sq
        sigma_pix_ov_sq = np.maximum(raw_ov_sq, ulp_ov)
        if sv_arr is not None:
            sv_ov = (
                sv_arr[rows_ov, cols_ov][None, :]
                if sv_arr.ndim == 2
                else sv_arr[start:stop, rows_ov, cols_ov]
            )
            sv_clean = np.where(np.isfinite(sv_ov) & (sv_ov > 0.0), sv_ov, 0.0)
            sigma_pix_ov_sq = np.where(
                has_sub_ov & (raw_ov_sq <= 4.0 * ulp_ov),
                np.maximum(ulp_ov, sv_clean),
                sigma_pix_ov_sq,
            )

        u_eff = np.where(h_spd[:, None], u_rho2, u_psi)
        w_eff = np.where(h_spd[:, None], w_rho2, w_psi)
        proj_ov = u_eff @ phi_ov
        wls_cross = np.sum(
            w_ov[None, :] * sigma_pix_ov_sq * w_eff[:, ov_b] * proj_ov,
            axis=1,
        )
        if ols_proj_ov is not None:
            ols_cross = np.sum(
                w_ov[None, :] * sigma_pix_ov_sq * rho2_bg[:, ov_b] * ols_proj_ov[None, :],
                axis=1,
            )
        else:
            ols_cross = np.zeros(stop - start, dtype=np.float64)
        cross_chunk = np.where(h_spd | full_rank, wls_cross, ols_cross)
        cross_chunk[nan_chol] = 0.0
        cross_two[start:stop] = 2.0 * cross_chunk

    cs_bound = 2.0 * np.sqrt(np.maximum(pix_var, 0.0) * np.maximum(bkg_coh, 0.0))
    return np.where(
        np.isfinite(cs_bound),
        np.clip(cross_two, -cs_bound, cs_bound),
        cross_two,
    )


@dataclasses.dataclass(frozen=True)
class PixelRepairs:
    """Record of pixel samples replaced by a straight line between two neighbouring cadences.

    Entry ``k`` says that pixel ``pixel[k]`` at cadence ``cadence[k]`` was set to
    ``coef_a[k] * x[src_a[k]] + coef_b[k] * x[src_b[k]]``, where ``x`` is the
    same pixel at the two neighbouring cadences ``src_a[k]`` and ``src_b[k]``.
    The indices refer to whichever array was repaired: the ``(M, N)`` active
    halo pixels as returned by the repair, or the full cube after
    :meth:`in_cube` (flat pixel index ``row * nx + col``, cube cadences).
    """

    pixel: np.ndarray
    cadence: np.ndarray
    src_a: np.ndarray
    src_b: np.ndarray
    coef_a: np.ndarray
    coef_b: np.ndarray

    @property
    def count(self) -> int:
        """Number of repaired pixel samples."""
        return int(self.pixel.size)

    def in_cube(
        self, rows: np.ndarray, cols: np.ndarray, cadence_index: np.ndarray, nx: int
    ) -> PixelRepairs:
        """Re-express active-array indices as full-cube indices.

        ``rows``/``cols`` give each active pixel's position in the stamp and
        ``cadence_index`` gives each active cadence's index in the cube.
        """
        return PixelRepairs(
            pixel=rows[self.pixel] * int(nx) + cols[self.pixel],
            cadence=cadence_index[self.cadence],
            src_a=cadence_index[self.src_a],
            src_b=cadence_index[self.src_b],
            coef_a=self.coef_a,
            coef_b=self.coef_b,
        )


def _concat_repairs(parts: list[PixelRepairs]) -> PixelRepairs:
    """Join repair records (an empty list gives an empty record)."""
    def _join(name: str, dtype: type) -> np.ndarray:
        if not parts:
            return np.empty(0, dtype=dtype)
        return np.concatenate([np.asarray(getattr(part, name), dtype=dtype) for part in parts])

    return PixelRepairs(
        pixel=_join("pixel", np.int64),
        cadence=_join("cadence", np.int64),
        src_a=_join("src_a", np.int64),
        src_b=_join("src_b", np.int64),
        coef_a=_join("coef_a", np.float64),
        coef_b=_join("coef_b", np.float64),
    )


def _repairs_on_weighted_pixels(
    repairs: PixelRepairs | None, rows_h: np.ndarray, cols_h: np.ndarray, nx: int, ny: int
) -> PixelRepairs | None:
    """Keep the repairs that fall on weighted halo pixels, indexed like ``rows_h``/``cols_h``."""
    if repairs is None or repairs.count == 0:
        return None
    position = np.full(ny * nx, -1, dtype=np.int64)
    position[rows_h * nx + cols_h] = np.arange(rows_h.size)
    halo_index = position[np.asarray(repairs.pixel, dtype=np.int64)]
    keep = halo_index >= 0
    if not np.any(keep):
        return None
    return PixelRepairs(
        pixel=halo_index[keep],
        cadence=np.asarray(repairs.cadence, dtype=np.int64)[keep],
        src_a=np.asarray(repairs.src_a, dtype=np.int64)[keep],
        src_b=np.asarray(repairs.src_b, dtype=np.int64)[keep],
        coef_a=np.asarray(repairs.coef_a, dtype=np.float64)[keep],
        coef_b=np.asarray(repairs.coef_b, dtype=np.float64)[keep],
    )


def _gather_at(
    values: np.ndarray, start: int, cadence: np.ndarray, pixel: np.ndarray, out: np.ndarray
) -> None:
    """Copy ``values[cadence - start, pixel]`` into ``out`` for the entries in this chunk.

    ``values`` holds the cadences ``start .. start + len(values)``; entries of
    ``cadence`` outside that range are left for another chunk.
    """
    here = np.flatnonzero((cadence >= start) & (cadence < start + values.shape[0]))
    out[here] = values[cadence[here] - start, pixel[here]]


@in_float64
def compute_coherent_flux_err(
    weightmap_2d: np.ndarray,
    *,
    flux_err: np.ndarray | None,
    flux: np.ndarray | None = None,
    smear_err: np.ndarray | None = None,
    bkg_cov: BkgCovariance | None = None,
    flux_bkg_err: np.ndarray | None = None,
    bg_mask: np.ndarray | None = None,
    shot_var: np.ndarray | None = None,
    bkgsub: bool = True,
    bkg_order: int | None = None,
    norm_factor: float = 1.0,
    flux_scale: float = 1.0,
    flux_err_scale: float = 1.0,
    flux_bkg_err_scale: float = 1.0,
    repairs: PixelRepairs | None = None,
) -> np.ndarray:
    """Propagate coherent halo light-curve uncertainties ``sigma_{f,t}`` in ``float64``.

    Combines uncorrelated pixel noise (with a ``float32``-ULP + physical detector
    ``shot_var`` floor), exact per-cadence WLS oblique column-smear sensitivity
    (falling back to finite-``SMEAR_ERR``-restricted Chebyshev orthogonal
    projection), and ``BKG_CHOL`` / ``BKG_BASIS`` background covariance (including
    the exact Gauss-Markov pixel-background overlap cross-covariance) without
    double-counting or copying full 3D error cubes to ``float64``.

    ``SMEAR_ERR`` is per-cadence smear noise only. Since ``mundey``
    ``SMEARVER = 3`` the static flank-clamp smear pedestal on bleed columns is
    no longer folded into it: that systematic is reported once, as the
    primary-header scalar ``SMEARPED`` (e-/s), and is not part of the
    ``flux_err`` returned here.

    ``repairs`` lists halo pixel samples that were replaced by a straight line
    between two neighbouring cadences (see :class:`PixelRepairs`, with
    ``pixel`` the flat index ``row * nx + col`` and cadences indexing the
    cube). For those samples the uncorrelated pixel variance is the one the
    interpolation implies, ``coef_a**2 * var[src_a] + coef_b**2 * var[src_b]``,
    instead of the struck sample's own ``flux_err``. The smear and background
    terms are left at the repaired cadence's own values, which change slowly
    between neighbouring cadences.
    """
    w2d = np.asarray(weightmap_2d, dtype=np.float64)
    if w2d.ndim != 2:
        raise ValueError(f"weightmap_2d must be 2D (ny, nx), got shape {w2d.shape}.")
    ny, nx = w2d.shape
    w_clean = np.where(np.isfinite(w2d) & (w2d > 0.0), w2d, 0.0)
    rows_h, cols_h = np.where(w_clean > 0.0)
    w_star = w_clean[rows_h, cols_h]

    n_cad: int | None = None
    for arr_cand in (
        flux_err,
        smear_err,
        None if bkg_cov is None else bkg_cov.chol,
        flux_bkg_err,
    ):
        if arr_cand is not None:
            n_cad = int(np.asarray(arr_cand).shape[0])
            break
    if n_cad is None:
        raise ValueError("At least one per-cadence uncertainty array must be provided.")
    if w_star.size == 0:
        return np.full(n_cad, np.nan, dtype=np.float64)

    fe_view: np.ndarray | None = None
    if flux_err is not None:
        fe_view = np.asarray(flux_err)
        if fe_view.shape != (n_cad, ny, nx):
            raise ValueError(f"flux_err shape {fe_view.shape} does not match {(n_cad, ny, nx)}.")

    fl_view: np.ndarray | None = None
    if flux is not None and bkgsub:
        fl_cand = np.asarray(flux)
        if fl_cand.shape != (n_cad, ny, nx):
            raise ValueError(f"flux shape {fl_cand.shape} does not match {(n_cad, ny, nx)}.")
        fl_view = fl_cand

    se_arr: np.ndarray | None = None
    if smear_err is not None:
        se_arr = np.asarray(smear_err, dtype=np.float64)
        if se_arr.shape != (n_cad, nx):
            raise ValueError(f"smear_err shape {se_arr.shape} does not match {(n_cad, nx)}.")

    fbe_view: np.ndarray | None = None
    if flux_bkg_err is not None:
        fbe_view = np.asarray(flux_bkg_err)
        if fbe_view.shape != (n_cad, ny, nx):
            raise ValueError(f"flux_bkg_err shape {fbe_view.shape} does not match {(n_cad, ny, nx)}.")

    bg_bool: np.ndarray | None = None
    if bg_mask is not None:
        bg_bool = np.asarray(bg_mask, dtype=bool)
        if bg_bool.shape != (ny, nx):
            raise ValueError(f"bg_mask shape {bg_bool.shape} does not match {(ny, nx)}.")

    sv_arr: np.ndarray | None = None
    if shot_var is not None:
        sv_arr = np.asarray(shot_var, dtype=np.float64)
        if sv_arr.shape not in ((ny, nx), (n_cad, ny, nx)):
            raise ValueError(
                f"shot_var shape {sv_arr.shape} does not match {(ny, nx)} or {(n_cad, ny, nx)}."
            )

    chol_arr: np.ndarray | None = None
    basis_arr: np.ndarray | None = None
    phi_halo: np.ndarray | None = None
    if bkg_cov is not None and bkgsub:
        chol_arr = np.asarray(bkg_cov.chol, dtype=np.float64)
        basis_arr = np.asarray(bkg_cov.basis, dtype=np.float64)
        if chol_arr.shape[0] != n_cad or basis_arr.shape[1:] != (ny, nx):
            raise ValueError(
                f"bkg_cov shapes are inconsistent with {(n_cad, ny, nx)}: "
                f"chol={chol_arr.shape}, basis={basis_arr.shape}."
            )
        phi_halo = basis_arr[:, rows_h, cols_h]

    w_sq = np.square(w_star)
    var_total = np.zeros(n_cad, dtype=np.float64)
    pix_var_total = np.zeros(n_cad, dtype=np.float64)

    # Repaired samples need three pixel variances each: the struck sample's own
    # (to take out) and its two neighbours' (to put the interpolation in).
    rep = _repairs_on_weighted_pixels(repairs, rows_h, cols_h, nx, ny)
    if rep is not None:
        var_struck = np.full(rep.count, np.nan, dtype=np.float64)
        var_src_a = np.full(rep.count, np.nan, dtype=np.float64)
        var_src_b = np.full(rep.count, np.nan, dtype=np.float64)

    # 1. Uncorrelated pixel-noise term in bounded chunks.
    if fe_view is not None:
        for start in range(0, n_cad, _ERR_CHUNK_CADENCES):
            stop = min(start + _ERR_CHUNK_CADENCES, n_cad)
            fe_sub = np.asarray(fe_view[start:stop, rows_h, cols_h], dtype=np.float64)
            if flux_err_scale != 1.0:
                fe_sub = fe_sub * flux_err_scale
            fe_sq = np.square(fe_sub)

            smear_pix_sq: np.ndarray | float = (
                np.square(se_arr[start:stop][:, cols_h]) if se_arr is not None else 0.0
            )
            if isinstance(smear_pix_sq, np.ndarray):
                smear_pix_sq = np.where(np.isfinite(smear_pix_sq), smear_pix_sq, 0.0)

            if chol_arr is not None and phi_halo is not None:
                chol_sub = chol_arr[start:stop]
                lt_phi = np.einsum("tqp,qm->tpm", chol_sub, phi_halo)
                bkg_pix_sq: np.ndarray | float = np.sum(np.square(lt_phi), axis=1)
                nan_chol = np.all(np.isnan(chol_sub), axis=(1, 2))
                bkg_pix_sq = np.where(nan_chol[:, None], np.nan, bkg_pix_sq)
            elif bkgsub and fbe_view is not None:
                fbe_sub = np.asarray(fbe_view[start:stop, rows_h, cols_h], dtype=np.float64)
                if flux_bkg_err_scale != 1.0:
                    fbe_sub = fbe_sub * flux_bkg_err_scale
                bkg_pix_sq = np.where(np.isfinite(fbe_sub), np.square(fbe_sub), 0.0)
            else:
                bkg_pix_sq = 0.0

            sigma_sub_sq = np.maximum(fe_sq - bkg_pix_sq, 0.0)
            has_subtracted = (smear_pix_sq > 0.0) | (np.isfinite(bkg_pix_sq) & (bkg_pix_sq > 0.0))
            ulp_floor = np.where(
                has_subtracted & np.isfinite(fe_sq) & (fe_sq > 0.0),
                0.5 * _F32_EPS * fe_sq,
                0.0,
            )
            raw_pix_sq = sigma_sub_sq - smear_pix_sq
            sigma_pix_sq = np.maximum(raw_pix_sq, ulp_floor)
            if sv_arr is not None:
                sv_sub = (
                    sv_arr[rows_h, cols_h][None, :]
                    if sv_arr.ndim == 2
                    else sv_arr[start:stop, rows_h, cols_h]
                )
                sv_clean = np.where(np.isfinite(sv_sub) & (sv_sub > 0.0), sv_sub, 0.0)
                cancelled = has_subtracted & (raw_pix_sq <= 4.0 * ulp_floor)
                sigma_pix_sq = np.where(cancelled, np.maximum(ulp_floor, sv_clean), sigma_pix_sq)

            bad_cad = np.any(~np.isfinite(fe_sub), axis=1)
            if isinstance(bkg_pix_sq, np.ndarray):
                bad_cad |= np.any(~np.isfinite(bkg_pix_sq), axis=1)
            pix_term = sigma_pix_sq @ w_sq
            pix_term[bad_cad] = np.nan
            pix_var_total[start:stop] = pix_term
            if rep is not None:
                _gather_at(sigma_pix_sq, start, rep.cadence, rep.pixel, var_struck)
                _gather_at(sigma_pix_sq, start, rep.src_a, rep.pixel, var_src_a)
                _gather_at(sigma_pix_sq, start, rep.src_b, rep.pixel, var_src_b)

        if rep is not None:
            # A repaired sample is a weighted sum of two neighbours, so its
            # variance is the weighted sum of theirs, not the struck sample's.
            var_interp = np.square(rep.coef_a) * var_src_a + np.square(rep.coef_b) * var_src_b
            usable = np.isfinite(var_interp) & np.isfinite(var_struck)
            change = np.where(usable, (var_interp - var_struck) * w_sq[rep.pixel], 0.0)
            np.add.at(pix_var_total, rep.cadence, change)
        var_total += pix_var_total

    # 2. Column-coherent smear term.
    if se_arr is not None:
        col_g = np.sum(w_clean, axis=0)
        valid_se_cols = _finite_smear_cols(se_arr)
        use_oblique = (
            bkgsub
            and chol_arr is not None
            and basis_arr is not None
            and phi_halo is not None
            and bg_bool is not None
            and int(np.count_nonzero(bg_bool)) >= basis_arr.shape[0]
        )
        if use_oblique:
            assert chol_arr is not None and basis_arr is not None
            assert phi_halo is not None and bg_bool is not None
            bg_rows, bg_cols = np.where(bg_bool)
            m_bg = bg_rows.size
            n_basis = basis_arr.shape[0]
            phi_bg = basis_arr[:, bg_rows, bg_cols]
            phi_w = phi_halo @ w_star
            col_inc = np.zeros((m_bg, nx), dtype=np.float64)
            col_inc[np.arange(m_bg), bg_cols] = 1.0

            gram_ols = phi_bg @ phi_bg.T
            ols_ev, ols_vec = np.linalg.eigh(0.5 * (gram_ols + gram_ols.T))
            ols_max = float(ols_ev[-1]) if ols_ev.size > 0 else 0.0
            if ols_max > 0.0 and int(np.sum(ols_ev > 1e-12 * ols_max)) == n_basis:
                u_ols = ols_vec @ ((ols_vec.T @ phi_w) / ols_ev)
                g_fallback_1d = col_g - u_ols @ (phi_bg @ col_inc)
            else:
                g_fallback_1d = column_orthogonal_smear_weights(
                    col_g, bkg_order, valid_cols=valid_se_cols
                )

            for start in range(0, n_cad, _ERR_CHUNK_CADENCES):
                stop = min(start + _ERR_CHUNK_CADENCES, n_cad)
                se_chunk = se_arr[start:stop]
                chol_sub = chol_arr[start:stop]
                nan_chol = np.all(np.isnan(chol_sub), axis=(1, 2))

                if fe_view is not None:
                    se_bg_sq = np.square(se_chunk[:, bg_cols])
                    se_bg_sq_clean = np.where(np.isfinite(se_bg_sq), se_bg_sq, 0.0)
                    fe_bg = np.asarray(fe_view[start:stop, bg_rows, bg_cols], dtype=np.float64)
                    if flux_err_scale != 1.0:
                        fe_bg = fe_bg * flux_err_scale
                    flux_bg = (
                        np.asarray(fl_view[start:stop, bg_rows, bg_cols], dtype=np.float64)
                        * flux_scale
                        if fl_view is not None
                        else None
                    )
                    lt_phi_bg = np.einsum("tqp,qm->tpm", chol_sub, phi_bg)
                    bkg_bg_sq = np.sum(np.square(lt_phi_bg), axis=1)
                    bkg_bg_sq_clean = np.where(np.isfinite(bkg_bg_sq), bkg_bg_sq, 0.0)
                    w_rho2, _, w_psi, _ = _compute_bg_irls_weights(
                        fe_bg, bkg_bg_sq_clean, se_bg_sq_clean, nan_chol, flux_bg=flux_bg
                    )

                    h_rho2 = np.einsum("pm,tm,qm->tpq", phi_bg, w_rho2, phi_bg)
                    h_ev, h_vec = np.linalg.eigh(0.5 * (h_rho2 + np.swapaxes(h_rho2, -1, -2)))
                    h_max = np.max(h_ev, axis=-1, keepdims=True)
                    h_cut = np.maximum(1e-12 * h_max, 0.0)
                    h_spd = (h_max[:, 0] > 0.0) & (np.sum(h_ev > h_cut, axis=-1) == n_basis)
                    h_inv = np.where(
                        (h_max > 0.0) & (h_ev > h_cut),
                        1.0 / np.where(h_ev > h_cut, h_ev, 1.0),
                        0.0,
                    )
                    u_rho2 = np.einsum("tpi,ti,tqi,q->tp", h_vec, h_inv, h_vec, phi_w)

                    gram = np.einsum("pm,tm,qm->tpq", phi_bg, w_psi, phi_bg)
                    evals, evecs = np.linalg.eigh(0.5 * (gram + np.swapaxes(gram, -1, -2)))
                    max_ev = np.max(evals, axis=-1, keepdims=True)
                    cutoff = np.maximum(1e-12 * max_ev, 0.0)
                    safe_ev = np.where(evals > cutoff, evals, 1.0)
                    inv_evals = np.where((max_ev > 0.0) & (evals > cutoff), 1.0 / safe_ev, 0.0)
                    full_rank = (max_ev[:, 0] > 0.0) & (np.sum(evals > cutoff, axis=-1) == n_basis)
                    u_psi = np.einsum("tpi,ti,tqi,q->tp", evecs, inv_evals, evecs, phi_w)

                    u_t = np.where(h_spd[:, None], u_rho2, u_psi)
                    w_eff = np.where(h_spd[:, None], w_rho2, w_psi)
                    rhs_cols = np.einsum("pm,tm,mc->tpc", phi_bg, w_eff, col_inc)
                    g_tilde_wls = col_g[None, :] - np.einsum("tp,tpc->tc", u_t, rhs_cols)
                    g_tilde = np.where((h_spd | full_rank)[:, None], g_tilde_wls, g_fallback_1d[None, :])
                else:
                    g_tilde = np.broadcast_to(g_fallback_1d[None, :], (stop - start, nx))

                active_t = np.abs(g_tilde) > 0.0
                se_sq_safe = np.where(active_t & np.isfinite(se_chunk), np.square(se_chunk), 0.0)
                smear_term = np.sum(np.square(g_tilde) * se_sq_safe, axis=1)
                bad_se = np.any(active_t & ~np.isfinite(se_chunk), axis=1) | nan_chol
                smear_term[bad_se] = np.nan
                var_total[start:stop] += smear_term
        else:
            eff_order = bkg_order if bkgsub else None
            g_perp = column_orthogonal_smear_weights(col_g, eff_order, valid_cols=valid_se_cols)
            active_cols = np.abs(g_perp) > 0.0
            if np.any(active_cols):
                se_act = se_arr[:, active_cols]
                smear_term = np.square(se_act) @ np.square(g_perp[active_cols])
                smear_term[np.any(~np.isfinite(se_act), axis=1)] = np.nan
                var_total += smear_term

    # 3. Coherent background covariance term (with exact WLS overlap cross-covariance
    #    whenever active halo pixels overlap bg_mask, e.g. under BKG_USED fallback).
    if chol_arr is not None and phi_halo is not None:
        phi_w = phi_halo @ w_star
        lt_phi_w = np.einsum("tqp,q->tp", chol_arr, phi_w)
        bkg_coh = np.sum(np.square(lt_phi_w), axis=1)
        bkg_coh[np.all(np.isnan(chol_arr), axis=(1, 2))] = np.nan
        var_total += bkg_coh

        has_bg_overlap = (
            fe_view is not None
            and basis_arr is not None
            and bg_bool is not None
            and int(np.count_nonzero(bg_bool)) >= basis_arr.shape[0]
            and bool(np.any(bg_bool[rows_h, cols_h]))
        )
        if has_bg_overlap:
            assert fe_view is not None and basis_arr is not None and bg_bool is not None
            var_total -= _compute_bkg_overlap_crosscov(
                fe_view=fe_view,
                flux_view=fl_view,
                se_arr=se_arr,
                sv_arr=sv_arr,
                chol_arr=chol_arr,
                basis_arr=basis_arr,
                bg_bool=bg_bool,
                rows_h=rows_h,
                cols_h=cols_h,
                w_star=w_star,
                phi_halo=phi_halo,
                phi_w=phi_w,
                pix_var=pix_var_total,
                bkg_coh=bkg_coh,
                flux_scale=flux_scale,
                flux_err_scale=flux_err_scale,
            )
    elif bkgsub and fbe_view is not None:
        for start in range(0, n_cad, _ERR_CHUNK_CADENCES):
            stop = min(start + _ERR_CHUNK_CADENCES, n_cad)
            fbe_sub = np.asarray(fbe_view[start:stop, rows_h, cols_h], dtype=np.float64)
            if flux_bkg_err_scale != 1.0:
                fbe_sub = fbe_sub * flux_bkg_err_scale
            fbe_clean = np.where(np.isfinite(fbe_sub), np.maximum(fbe_sub, 0.0), 0.0)
            var_total[start:stop] += np.square(fbe_clean @ w_star)

    scale = abs(float(norm_factor))
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"norm_factor must be finite and non-zero, got {norm_factor!r}.")

    return np.sqrt(np.maximum(var_total, 0.0)) / scale


def _raw_view(val: Any) -> np.ndarray:
    """Return a zero-copy native array view (preserving ``float32`` on large TPFs)."""
    return np.asarray(val.value if hasattr(val, "value") else val)


def _is_photon_rate_unit(unit_obj: Any) -> bool:
    if unit_obj is None or unit_obj == u.dimensionless_unscaled:
        return True
    if unit_obj in (u.electron / u.s, u.count / u.s):
        return True
    text = str(unit_obj).strip().lower().replace(" ", "")
    return text in (
        "electron/s",
        "electrons/s",
        "e-/s",
        "count/s",
        "counts/s",
        "ct/s",
        "adu/s",
        "electron*s**-1",
        "count*s**-1",
    )


def _header_get_first(tpf_obj: Any, keys: tuple[str, ...]) -> Any:
    hdul = getattr(tpf_obj, "hdu", None)
    headers: list[Any] = []
    if hdul is not None:
        if len(hdul) > 1:
            headers.append(hdul[1].header)
        if len(hdul) > 0:
            headers.append(hdul[0].header)
    meta = getattr(tpf_obj, "meta", None)
    if meta is not None:
        headers.append(meta)
    for hdr in headers:
        if hasattr(hdr, "get"):
            for k in keys:
                val = hdr.get(k)
                if val is not None:
                    return val
    return None


def _compute_detector_shot_var(
    tpf_obj: Any | None,
    flux_view: np.ndarray,
    flux_bkg_view: np.ndarray | None,
    active_cad: np.ndarray,
    rows_h: np.ndarray,
    cols_h: np.ndarray,
    *,
    bkgsub: bool,
    dt_days: float,
    flux_scale: float = 1.0,
    bkg_scale: float = 1.0,
    mean_halo_rate: np.ndarray | None = None,
) -> np.ndarray:
    """Compute physical detector ``shot_var`` floor including sky, smear, read noise, and CRMITEN.

    ``mean_halo_rate`` (one value per halo pixel) replaces the time-mean rate
    measured from ``flux_view``. Pass the mean of the cosmic-ray-repaired
    pixels so the floor describes the same data as the light curve.
    """
    ny, nx = flux_view.shape[1], flux_view.shape[2]
    exp_sec = (
        _resolve_cadence_exposure_sec(tpf_obj, dt_days)
        if tpf_obj is not None
        else max(float(dt_days) * 86400.0, 1.0)
    )

    act_idx = np.flatnonzero(active_cad)
    sum_p = np.zeros(rows_h.size, dtype=np.float64)
    sum_b = np.zeros(rows_h.size, dtype=np.float64)
    cnt_b = np.zeros(rows_h.size, dtype=np.int64)
    col_sum_unsub = np.zeros(nx, dtype=np.float64)
    col_cnt = 0

    for start in range(0, act_idx.size, _ERR_CHUNK_CADENCES):
        idx_c = act_idx[start : start + _ERR_CHUNK_CADENCES]
        p_c = np.asarray(flux_view[idx_c][:, rows_h, cols_h], dtype=np.float64) * flux_scale
        sum_p += np.sum(p_c, axis=0)
        if bkgsub and flux_bkg_view is not None:
            b_c = np.asarray(flux_bkg_view[idx_c][:, rows_h, cols_h], dtype=np.float64) * bkg_scale
            fin_b = np.isfinite(b_c)
            sum_b += np.sum(np.where(fin_b, b_c, 0.0), axis=0)
            cnt_b += np.sum(fin_b, axis=0)

        # Estimate column-summed unsubtracted flux on a bounded stride for smear shot noise.
        stride_c = idx_c[:: max(1, idx_c.size // 32)]
        frame_c = np.asarray(flux_view[stride_c], dtype=np.float64) * flux_scale
        if bkgsub and flux_bkg_view is not None:
            bf_c = np.asarray(flux_bkg_view[stride_c], dtype=np.float64) * bkg_scale
            frame_c = np.where(np.isfinite(bf_c), frame_c + np.maximum(bf_c, 0.0), frame_c)
        col_sum_unsub += np.sum(np.where(np.isfinite(frame_c), np.maximum(frame_c, 0.0), 0.0), axis=(0, 1))
        col_cnt += stride_c.size

    mean_p = sum_p / max(float(act_idx.size), 1.0)
    if mean_halo_rate is not None:
        mean_p = np.asarray(mean_halo_rate, dtype=np.float64)
    mean_b = np.where(cnt_b > 0, sum_b / np.maximum(cnt_b, 1), 0.0)
    mean_col_unsub = col_sum_unsub / max(float(col_cnt), 1.0)

    mission_upper = (
        str(_safe_tpf_attr(tpf_obj, "mission", "") or "").upper() if tpf_obj is not None else ""
    )
    if mission_upper == "TESS":
        rt_raw = _header_get_first(tpf_obj, ("READTIME",)) if tpf_obj is not None else None
        it_raw = _header_get_first(tpf_obj, ("INT_TIME",)) if tpf_obj is not None else None
        try:
            readtime = float(rt_raw) if rt_raw is not None and not isinstance(rt_raw, bool) else np.nan
        except (TypeError, ValueError):
            readtime = np.nan
        try:
            int_time = float(it_raw) if it_raw is not None and not isinstance(it_raw, bool) else np.nan
        except (TypeError, ValueError):
            int_time = np.nan
        if not np.isfinite(readtime) or readtime <= 0.0:
            readtime = 0.02
        if not np.isfinite(int_time) or int_time <= 0.0:
            int_time = 1.98
        f_transfer = readtime / (int_time * 2058.0)
    elif mission_upper in ("KEPLER", "K2"):
        deadc_raw = _header_get_first(tpf_obj, ("DEADC",)) if tpf_obj is not None else None
        try:
            deadc = float(deadc_raw) if deadc_raw is not None and not isinstance(deadc_raw, bool) else np.nan
        except (TypeError, ValueError):
            deadc = np.nan
        f_transfer = (1.0 - deadc) / (1024.0 * deadc) if (np.isfinite(deadc) and 0.0 < deadc < 1.0) else 0.0
    else:
        f_transfer = 0.0
    smear_rate_act = f_transfer * mean_col_unsub[cols_h]

    rn_raw = _header_get_first(tpf_obj, ("READNOIS", "READNOISE")) if tpf_obj is not None else None
    try:
        read_noise = float(rn_raw) if rn_raw is not None and not isinstance(rn_raw, bool) else np.nan
    except (TypeError, ValueError):
        read_noise = np.nan
    if not np.isfinite(read_noise) or read_noise < 0.0:
        read_noise = 0.0

    nf_raw = _header_get_first(tpf_obj, ("NUM_FRM", "NREADOUT")) if tpf_obj is not None else None
    try:
        n_frm = float(nf_raw) if nf_raw is not None and not isinstance(nf_raw, bool) else np.nan
    except (TypeError, ValueError):
        n_frm = np.nan
    if not np.isfinite(n_frm) or n_frm < 1.0:
        n_frm = max(round(exp_sec / 2.0), 1.0) if mission_upper == "TESS" else 1.0

    crmiten_raw = _header_get_first(tpf_obj, ("CRMITEN",)) if tpf_obj is not None else None
    crmiten = bool(crmiten_raw) if isinstance(crmiten_raw, bool | np.bool_) else False
    cr_scale = 1.0
    if crmiten:
        blksz_raw = _header_get_first(tpf_obj, ("CRBLKSZ",)) if tpf_obj is not None else None
        try:
            blksz = int(blksz_raw) if blksz_raw is not None and not isinstance(blksz_raw, bool) else 10
        except (TypeError, ValueError):
            blksz = 10
        eff_blk = min(max(blksz, 3), max(int(round(n_frm)), 3))
        if eff_blk > 2:
            cr_scale = float(eff_blk) / float(eff_blk - 2)

    total_rate = np.maximum(mean_p, 0.0) + np.maximum(mean_b, 0.0) + np.maximum(smear_rate_act, 0.0)
    read_var = (n_frm * (read_noise**2)) / max(exp_sec**2, 1.0)
    shot_var_act = cr_scale * (total_rate / max(exp_sec, 1.0) + read_var)

    shot_var_2d = np.zeros((ny, nx), dtype=np.float64)
    shot_var_2d[rows_h, cols_h] = shot_var_act
    return shot_var_2d


def _compute_weighted_centroids(
    flux_view: np.ndarray,
    rows_h: np.ndarray,
    cols_h: np.ndarray,
    w_star: np.ndarray,
    *,
    col_offset: float = 0.0,
    row_offset: float = 0.0,
    flux_scale: float = 1.0,
    repaired_pixels: np.ndarray | None = None,
    repaired_columns: np.ndarray | None = None,
    repaired_cadences: np.ndarray | None = None,
    repaired_pixel_offset: int = 0,
) -> tuple[u.Quantity, u.Quantity]:
    """Compute positive-flux, weightmap-weighted centroids in bounded chunks.

    ``flux_view`` holds the original pixels. Where cosmic-ray hits were
    repaired, pass the repaired ``(M, N)`` halo pixels (already in rate units)
    as ``repaired_pixels``, the columns of that array to use as
    ``repaired_columns`` and their cube cadence indices as
    ``repaired_cadences``; those cadences are then recomputed from the
    repaired values, so the centroid describes the same pixels as the flux.
    """
    n_cad = flux_view.shape[0]
    col_coords = col_offset + cols_h.astype(np.float64)
    row_coords = row_offset + rows_h.astype(np.float64)
    w_sum = float(np.sum(w_star))
    fallback_col = float(np.dot(w_star, col_coords) / w_sum) if w_sum > 0.0 else np.nan
    fallback_row = float(np.dot(w_star, row_coords) / w_sum) if w_sum > 0.0 else np.nan

    def _centroid(f_act: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Centroid of ``(n, M)`` halo pixel rates, one row per cadence."""
        fin_act = np.isfinite(f_act)
        any_fin = np.any(fin_act, axis=1)
        pw = np.where(fin_act, np.maximum(f_act, 0.0), 0.0) * w_star[None, :]
        denom = np.sum(pw, axis=1)
        pos = denom > 0.0
        safe_denom = np.where(pos, denom, 1.0)
        col = np.where(pos, (pw @ col_coords) / safe_denom, np.where(any_fin, fallback_col, np.nan))
        row = np.where(pos, (pw @ row_coords) / safe_denom, np.where(any_fin, fallback_row, np.nan))
        return col, row

    cent_col = np.full(n_cad, np.nan, dtype=np.float64)
    cent_row = np.full(n_cad, np.nan, dtype=np.float64)
    for start in range(0, n_cad, _ERR_CHUNK_CADENCES):
        stop = min(start + _ERR_CHUNK_CADENCES, n_cad)
        f_act = np.asarray(flux_view[start:stop, rows_h, cols_h], dtype=np.float64) * flux_scale
        cent_col[start:stop], cent_row[start:stop] = _centroid(f_act)

    if repaired_pixels is not None and repaired_columns is not None and repaired_cadences is not None:
        for start in range(0, repaired_columns.size, _ERR_CHUNK_CADENCES):
            cols_here = repaired_columns[start : start + _ERR_CHUNK_CADENCES]
            cads_here = repaired_cadences[start : start + _ERR_CHUNK_CADENCES]
            if repaired_pixel_offset > 0:
                f_rep = (
                    np.asarray(flux_view[cads_here][:, rows_h, cols_h], dtype=np.float64)
                    * flux_scale
                )
                f_rep[:, repaired_pixel_offset:] = repaired_pixels[:, cols_here].T
                cent_col[cads_here], cent_row[cads_here] = _centroid(f_rep)
            else:
                cent_col[cads_here], cent_row[cads_here] = _centroid(
                    repaired_pixels[:, cols_here].T
                )

    return u.Quantity(cent_col, unit=u.pixel), u.Quantity(cent_row, unit=u.pixel)


def _construct_halo_lightcurve(
    tpf: TargetPixelFile | None,
    *,
    time_obj: Time,
    flux: np.ndarray | u.Quantity,
    flux_err: np.ndarray | u.Quantity,
    inlier_mask: np.ndarray,
    centroid_col: u.Quantity,
    centroid_row: u.Quantity,
    extra_meta: dict[str, Any],
    halo_quality: np.ndarray | None = None,
) -> HaloLightCurve:
    """Build a ``HaloTessLightCurve``, ``HaloKeplerLightCurve``, or ``HaloLightCurve``."""
    base_meta = dict(tpf.meta) if (tpf is not None and getattr(tpf, "meta", None) is not None) else {}
    base_meta.pop("FILENAME", None)
    base_meta.pop("filename", None)
    base_meta.update(extra_meta)

    if tpf is None:
        lc: HaloLightCurve = HaloLightCurve(
            time=time_obj,
            flux=flux,
            flux_err=flux_err,
            centroid_col=centroid_col,
            centroid_row=centroid_row,
            meta=base_meta,
        )
        lc["inlier_mask"] = np.asarray(inlier_mask, dtype=bool)
        if halo_quality is not None:
            lc["halo_quality"] = np.asarray(halo_quality, dtype=np.int32)
        return lc

    mission_upper = str(_safe_tpf_attr(tpf, "mission", "") or "").upper()
    common_keys: dict[str, Any] = {
        "centroid_col": centroid_col,
        "centroid_row": centroid_row,
        "quality": _safe_tpf_attr(tpf, "quality"),
        "cadenceno": _safe_tpf_attr(tpf, "cadenceno"),
        "ra": _safe_tpf_attr(tpf, "ra"),
        "dec": _safe_tpf_attr(tpf, "dec"),
        "label": getattr(tpf, "get_keyword", lambda k: None)("OBJECT"),
        "targetid": _safe_tpf_attr(tpf, "targetid"),
        "mission": _safe_tpf_attr(tpf, "mission"),
        "meta": base_meta,
    }

    if isinstance(tpf, TessTargetPixelFile) or mission_upper == "TESS":
        lc = HaloTessLightCurve(
            time=time_obj,
            flux=flux,
            flux_err=flux_err,
            sector=_safe_tpf_attr(tpf, "sector"),
            camera=_safe_tpf_attr(tpf, "camera"),
            ccd=_safe_tpf_attr(tpf, "ccd"),
            **common_keys,
        )
    elif isinstance(tpf, KeplerTargetPixelFile) or mission_upper in ("KEPLER", "K2"):
        lc = HaloKeplerLightCurve(
            time=time_obj,
            flux=flux,
            flux_err=flux_err,
            channel=_safe_tpf_attr(tpf, "channel"),
            campaign=_safe_tpf_attr(tpf, "campaign"),
            quarter=_safe_tpf_attr(tpf, "quarter"),
            **common_keys,
        )
    else:
        lc = HaloLightCurve(
            time=time_obj,
            flux=flux,
            flux_err=flux_err,
            centroid_col=centroid_col,
            centroid_row=centroid_row,
            meta=base_meta,
        )

    pc1_val = _safe_tpf_attr(tpf, "pos_corr1")
    pc2_val = _safe_tpf_attr(tpf, "pos_corr2")
    if pc1_val is not None:
        lc["pos_corr1"] = pc1_val
    if pc2_val is not None:
        lc["pos_corr2"] = pc2_val
    lc["inlier_mask"] = np.asarray(inlier_mask, dtype=bool)
    if halo_quality is not None:
        lc["halo_quality"] = np.asarray(halo_quality, dtype=np.int32)
    return lc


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
    """Build the per-cadence :class:`HaloQuality` bit column.

    ``input_ok`` is the cadence mask handed to the masking stage and
    ``mask_res`` is what it returned. ``inlier_active`` and ``repaired_active``
    are boolean, one entry per active cadence (``act_idx``).

    Each cut the masking stage reports (``pointing_cadence_mask``,
    ``glare_cadence_mask``, ``glitch_cadence_mask``, ``cosmic_ray_cadence_mask``:
    ``True`` where that step dropped the cadence) gets its own bit. A dropped
    cadence that none of them accounts for is flagged ``MASK_DROPPED``, so a
    missing cadence is never left without a reason.
    """
    flags = np.zeros(n_cad, dtype=np.int32)
    explained = ~np.asarray(input_ok, dtype=bool)
    flags[explained] |= int(HaloQuality.INPUT_EXCLUDED)
    for attr, bit in _MASK_STEP_BITS:
        step_dropped = getattr(mask_res, attr, None)
        if step_dropped is not None:
            step_dropped = np.asarray(step_dropped, dtype=bool)
            flags[step_dropped] |= int(bit)
            explained = explained | step_dropped
    sp_inv = (
        np.asarray(superpixel_invalid_mask, dtype=bool)
        if superpixel_invalid_mask is not None
        else np.zeros(n_cad, dtype=bool)
    )
    sp_gl = (
        np.asarray(superpixel_glitch_mask, dtype=bool)
        if superpixel_glitch_mask is not None
        else np.zeros(n_cad, dtype=bool)
    )
    if np.any(sp_inv):
        flags[sp_inv] |= int(HaloQuality.SUPERPIXEL_INVALID)
        explained = explained | sp_inv
    if np.any(sp_gl):
        flags[sp_gl] |= int(HaloQuality.PIXEL_GLITCH)
        explained = explained | sp_gl
    dropped = ~(np.asarray(mask_res.cadence_mask, dtype=bool) & ~sp_inv & ~sp_gl)
    flags[dropped & ~explained] |= int(HaloQuality.MASK_DROPPED)
    flags[act_idx[~np.asarray(inlier_active, dtype=bool)]] |= int(HaloQuality.SIGCLIP_OUTLIER)
    flags[act_idx[np.asarray(repaired_active, dtype=bool)]] |= int(HaloQuality.PIXEL_REPAIRED)
    return flags


def _least_converged_solver_meta(seg_lcs: list[HaloLightCurve]) -> dict[str, Any]:
    """Solver cards for a stitched light curve: those of its least-converged segment.

    ``HALOCONV`` is true only if every segment converged, ``HALONSEG`` counts
    the segments and ``NCRPIX`` is their total. The other cards are copied from
    the segment with the worst exit reason (ties broken by the larger ratio of
    KKT gap to tolerance), so a poor segment cannot hide behind a good one.
    """
    def _badness(meta: Mapping[str, Any]) -> tuple[int, float]:
        reason = str(meta.get("HALOEXIT", "kkt"))
        rank = _EXIT_SEVERITY.index(reason) if reason in _EXIT_SEVERITY else 0
        tol = float(meta.get("HALOKTOL", 0.0) or 0.0)
        ratio = float(meta.get("HALOKKT", 0.0) or 0.0) / tol if tol > 0.0 else 0.0
        return (-rank, ratio)

    metas = [seg.meta for seg in seg_lcs if "HALOEXIT" in seg.meta]
    if not metas:
        return {}
    solver_keys = {key for key, _ in _SOLVER_HEADER_CARDS}
    worst = max(metas, key=_badness)
    merged = {key: worst[key] for key in solver_keys if key in worst}
    merged["HALOCONV"] = all(bool(meta.get("HALOCONV", False)) for meta in metas)
    merged["HALONSEG"] = len(seg_lcs)
    if any("NCRPIX" in meta for meta in metas):
        merged["NCRPIX"] = int(sum(int(meta.get("NCRPIX", 0)) for meta in metas))
    return merged


def _staggered_subsample(
    rows_all: np.ndarray,
    cols_all: np.ndarray,
    sub: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Subsample active pixels on a 2D staggered grid ``(r + c) % sub == 0``."""
    if sub <= 1:
        return rows_all, cols_all
    keep = ((rows_all + cols_all) % sub) == 0
    if not np.any(keep):
        keep = (np.arange(rows_all.size) % sub) == 0
    return rows_all[keep], cols_all[keep]


def _resolve_configs(
    mask_config: MaskConfig | None,
    optim_config: OptimConfig | None,
    *,
    aperture_mask: str | np.ndarray | None,
    objective: str | Callable[..., Any] | None,
    lag: int | None,
    sigclip: bool | None,
    compute_uncertainty: bool | None,
    superpixels: str | None = None,
    extra_kwargs: dict[str, Any],
) -> tuple[MaskConfig, OptimConfig]:
    """Merge explicit top-level args and forwarded config overrides into ``(MaskConfig, OptimConfig)``."""
    m_over: dict[str, Any] = {}
    o_over: dict[str, Any] = {}
    for k, v in extra_kwargs.items():
        if k == "deathstar":
            warnings.warn(
                "deathstar is deprecated; use remove_contaminants instead.",
                DeprecationWarning,
                stacklevel=4,
            )
            m_over.setdefault("remove_contaminants", bool(v))
        elif k in _MASK_CONFIG_FIELDS:
            m_over[k] = v
        elif k in _OPTIM_CONFIG_FIELDS:
            o_over[k] = v
        else:
            raise TypeError(f"extract_halo_lightcurve() got an unexpected keyword argument {k!r}")

    if aperture_mask is not None:
        m_over["aperture_mask"] = aperture_mask
    if superpixels is not None:
        m_over["superpixels"] = superpixels
    if objective is not None:
        o_over["objective"] = objective
    if lag is not None:
        o_over["lag"] = lag
    if sigclip is not None:
        o_over["sigclip"] = sigclip
    if compute_uncertainty is not None:
        o_over["compute_uncertainty"] = compute_uncertainty

    m_cfg = dataclasses.replace(mask_config or MaskConfig(), **m_over)
    o_cfg = dataclasses.replace(optim_config or OptimConfig(), **o_over)
    return m_cfg, o_cfg


def _coerce_input(
    tpf: Any,
    times: np.ndarray | Time | None,
) -> tuple[TargetPixelFile | None, np.ndarray, Time, Any]:
    """Coerce a ``TargetPixelFile``, FITS path/``HDUList``, or raw 3D ``ndarray``."""
    if isinstance(tpf, TargetPixelFile):
        time_obj = Time(tpf.time.value, format=tpf.time.format, scale=tpf.time.scale)
        return tpf, _raw_view(tpf.flux), time_obj, getattr(tpf.flux, "unit", None)
    if isinstance(tpf, str | os.PathLike | fits.HDUList):
        loaded = lk.read(tpf)
        if not isinstance(loaded, TargetPixelFile):
            raise TypeError(
                f"Input resolved to {type(loaded).__name__}, not a lightkurve.TargetPixelFile."
            )
        time_obj = Time(loaded.time.value, format=loaded.time.format, scale=loaded.time.scale)
        return loaded, _raw_view(loaded.flux), time_obj, getattr(loaded.flux, "unit", None)

    flux_unit = getattr(tpf, "unit", None)
    flux_view = _raw_view(tpf)
    if flux_view.ndim != 3:
        raise TypeError(
            "Expected a lightkurve.TargetPixelFile, FITS path, or 3D (N_cad, ny, nx) array; "
            f"got {type(tpf).__name__} with ndim={flux_view.ndim}."
        )
    n_cad = flux_view.shape[0]
    if times is None:
        t_vals = np.arange(n_cad, dtype=np.float64) * (1.0 / 48.0)
        time_obj = Time(t_vals, format="btjd", scale="tdb")
    elif isinstance(times, Time):
        time_obj = times
    else:
        t_vals = np.asarray(times, dtype=np.float64)
        if t_vals.shape != (n_cad,):
            raise ValueError(f"times shape {t_vals.shape} does not match ({n_cad},).")
        fmt = "jd" if (np.any(np.isfinite(t_vals)) and float(np.nanmedian(t_vals)) > 2.4e6) else "btjd"
        time_obj = Time(t_vals, format=fmt, scale="tdb")
    return None, flux_view, time_obj, flux_unit


def _compute_segment_ref_fluxes(
    tpf_obj: TargetPixelFile | None,
    flux_view: np.ndarray,
    times_all: np.ndarray,
    seg_wmaps: list[np.ndarray],
    *,
    mask_cfg: MaskConfig,
    flux_scale: float,
    flux_bkg_view: np.ndarray | None,
    bkg_scale: float,
    bkgsub: bool,
) -> list[float]:
    """Compute unsaturated full-sector median reference fluxes row-by-row for split anchoring."""
    n_cad, ny, nx = flux_view.shape
    clean_cad = np.isfinite(times_all)
    if tpf_obj is not None:
        pc1_attr = _safe_tpf_attr(tpf_obj, "pos_corr1")
        pc2_attr = _safe_tpf_attr(tpf_obj, "pos_corr2")
        pc1 = _raw_view(pc1_attr) if pc1_attr is not None else None
        pc2 = _raw_view(pc2_attr) if pc2_attr is not None else None
        if pc1 is not None and pc2 is not None and pc1.shape == (n_cad,) and pc2.shape == (n_cad,):
            fin_pc = np.isfinite(pc1[clean_cad]) & np.isfinite(pc2[clean_cad])
            if np.sum(fin_pc) >= 0.8 * np.sum(clean_cad):
                xc = float(np.nanmedian(pc1[clean_cad]))
                yc = float(np.nanmedian(pc2[clean_cad]))
                good_p = fin_pc & (np.hypot(pc1[clean_cad] - xc, pc2[clean_cad] - yc) < 5.0)
                clean_cad[np.flatnonzero(clean_cad)[~good_p]] = False
    if not np.any(clean_cad):
        clean_cad = np.isfinite(times_all)
    clean_idx = np.flatnonzero(clean_cad)

    if mask_cfg.auto_sat_level is not None:
        lvl = float(mask_cfg.auto_sat_level)
        sat_cut = lvl if lvl > 0.0 else np.inf
    elif mask_cfg.thresh < 0.0:
        m_up = (
            str(_safe_tpf_attr(tpf_obj, "mission", "") or "").upper()
            if tpf_obj is not None
            else ""
        )
        sat_cut = KEPLER_SAT_RATE_E_PER_S if m_up in ("KEPLER", "K2") else TESS_SAT_RATE_E_PER_S
    else:
        max_val = -np.inf
        for start in range(0, clean_idx.size, _ERR_CHUNK_CADENCES):
            ch = np.asarray(flux_view[clean_idx[start : start + _ERR_CHUNK_CADENCES]], dtype=np.float64) * flux_scale
            fin = ch[np.isfinite(ch)]
            if fin.size > 0:
                max_val = max(max_val, float(np.max(fin)))
        sat_cut = float(mask_cfg.thresh) * max_val if np.isfinite(max_val) else np.inf

    med_img = np.zeros((ny, nx), dtype=np.float64)
    keep_saturated = mask_cfg.superpixels == "contained"
    for r in range(ny):
        strip = np.asarray(flux_view[clean_idx, r, :], dtype=np.float64) * flux_scale
        if bkgsub and flux_bkg_view is not None:
            b_strip = np.asarray(flux_bkg_view[clean_idx, r, :], dtype=np.float64) * bkg_scale
            unsub = np.where(np.isfinite(b_strip), strip + b_strip, strip)
        else:
            unsub = strip
            if keep_saturated and flux_bkg_view is not None:
                b_strip = np.asarray(flux_bkg_view[clean_idx, r, :], dtype=np.float64) * bkg_scale
                strip = strip - b_strip
        if not keep_saturated and np.isfinite(sat_cut):
            strip = np.where(unsub >= sat_cut, np.nan, strip)
        any_f = np.any(np.isfinite(strip), axis=0)
        if np.any(any_f):
            med_img[r, any_f] = np.nanmedian(strip[:, any_f], axis=0)

    return [float(np.sum(wm * med_img)) for wm in seg_wmaps]


def _stitch_halo_segments(
    seg_lcs: list[HaloLightCurve],
    seg_wmaps: list[np.ndarray],
    seg_werrs: list[np.ndarray],
    split_arr: np.ndarray,
    seg_scales: list[float],
    *,
    normalize: bool,
    compute_uncertainty: bool,
) -> HaloLightCurve:
    """Concatenate per-segment ``HaloLightCurve`` objects preserving class, ``inlier_mask``, and meta."""
    lc_cls = type(seg_lcs[0])
    inliers_cat = np.concatenate([np.asarray(seg["inlier_mask"], dtype=bool) for seg in seg_lcs])
    stitched_base = lk.LightCurveCollection([seg.copy() for seg in seg_lcs]).stitch(corrector_func=None)
    stitched_base.meta = dict(stitched_base.meta)
    stitched_base.meta["WEIGHTMAP"] = np.stack(seg_wmaps, axis=0)
    stitched_base.meta["SPLIT_TIMES"] = split_arr.tolist()
    if not normalize and len(seg_lcs) > 1:
        stitched_base.meta["SEGMENT_SCALES"] = seg_scales
    if compute_uncertainty and seg_werrs:
        stitched_base.meta["WEIGHTMAP_ERR"] = np.stack(seg_werrs, axis=0)
    stitched_base["inlier_mask"] = inliers_cat
    if all("halo_quality" in seg.colnames for seg in seg_lcs):
        stitched_base["halo_quality"] = np.concatenate(
            [np.asarray(seg["halo_quality"], dtype=np.int32) for seg in seg_lcs]
        )
    if all("flux_err_empirical" in seg.colnames for seg in seg_lcs):
        emp_unit = getattr(seg_lcs[0]["flux_err_empirical"], "unit", None)
        emp_cat = np.concatenate(
            [
                np.asarray(
                    getattr(seg["flux_err_empirical"], "value", seg["flux_err_empirical"]),
                    dtype=np.float64,
                )
                for seg in seg_lcs
            ]
        )
        if emp_unit is not None and emp_unit != u.dimensionless_unscaled:
            stitched_base["flux_err_empirical"] = u.Quantity(emp_cat, unit=emp_unit)
        else:
            stitched_base["flux_err_empirical"] = emp_cat
    if "SPMODE" in seg_lcs[0].meta:
        for sp_key in _SP_HEADER_COMMENTS:
            if sp_key in seg_lcs[0].meta:
                stitched_base.meta[sp_key] = seg_lcs[0].meta[sp_key]
        for max_key in ("SPSIGHF", "SPSIGPH", "SPOOS12", "SPOOS21"):
            vals = [
                float(seg.meta[max_key])
                for seg in seg_lcs
                if max_key in seg.meta and np.isfinite(float(seg.meta[max_key]))
            ]
            if vals:
                stitched_base.meta[max_key] = float(max(vals))
        sig_hf = stitched_base.meta.get("SPSIGHF")
        sig_ph = stitched_base.meta.get("SPSIGPH")
        if sig_hf is not None and sig_ph is not None and float(sig_ph) > 0.0:
            # Same definition as the single-segment card: SPSCATF = SPSIGHF / SPSIGPH.
            stitched_base.meta["SPSCATF"] = float(sig_hf) / float(sig_ph)
        stitched_base.meta["SPNINV"] = int(sum(int(seg.meta.get("SPNINV", 0)) for seg in seg_lcs))
        if len(seg_lcs) > 1:
            seg_reports = tuple(
                seg.meta["SUPERPIXEL_REPORT"]
                for seg in seg_lcs
                if seg.meta.get("SUPERPIXEL_REPORT") is not None
            )
            stitched_base.meta.pop("SUPERPIXEL_REPORT", None)
            if seg_reports:
                # One SUPERPIXELS row block per segment (SEGMENT column).
                stitched_base.meta["SUPERPIXEL_SEGMENT_REPORTS"] = seg_reports
    solver_keys = {key for key, _ in _SOLVER_HEADER_CARDS}
    for key in solver_keys & set(stitched_base.meta):
        del stitched_base.meta[key]  # stitch() keeps the first segment's cards
    stitched_base.meta.update(_least_converged_solver_meta(seg_lcs))
    if not isinstance(stitched_base, HaloLightCurve):
        stitched_base.__class__ = lc_cls
    return stitched_base  # type: ignore[return-value]


def _extract_split_lightcurve(
    tpf_obj: TargetPixelFile | None,
    flux_view: np.ndarray,
    time_obj: Time,
    times_all: np.ndarray,
    fin_times: np.ndarray,
    split_times: np.ndarray | list[float] | tuple[float, ...],
    *,
    flux_err: np.ndarray | None,
    w_init: np.ndarray | None,
    normalize: bool,
    mask_cfg: MaskConfig,
    optim_cfg: OptimConfig,
    flux_unit_raw: Any,
    convert_counts: bool,
    exp_sec: float,
    flux_scale: float,
) -> HaloLightCurve:
    """Split a TPF or 3D cube at ``split_times``, fit each segment, anchor scales, and stitch."""
    n_cad = flux_view.shape[0]
    split_arr = np.sort(np.asarray(split_times, dtype=np.float64).ravel())
    if split_arr.size < 1 or not np.all(np.isfinite(split_arr)):
        raise ValueError("split_times must contain at least one finite timestamp.")
    t_min, t_max = float(np.min(fin_times)), float(np.max(fin_times))
    if split_arr[0] <= t_min or split_arr[-1] >= t_max:
        raise ValueError(
            f"All split_times {split_arr.tolist()} must lie strictly inside ({t_min}, {t_max})."
        )
    split_indices = [int(np.min(np.where(np.isfinite(times_all) & (times_all > st)))) for st in split_arr]
    if split_indices[0] <= 0 or split_indices[-1] >= n_cad:
        raise ValueError(f"split_times map to boundary indices {split_indices} outside (0, {n_cad}).")
    if len(set(split_indices)) != len(split_indices):
        raise ValueError(f"split_times map to duplicate cadence indices {split_indices}.")
    if w_init is not None and np.asarray(w_init).ndim == 1:
        raise ValueError("When split_times is provided, w_init must be None or 2D (ny, nx).")

    boundaries: list[int | None] = [None, *split_indices, None]
    seg_lcs: list[HaloLightCurve] = []
    seg_wmaps: list[np.ndarray] = []
    seg_werrs: list[np.ndarray] = []
    for low, high in zip(boundaries[:-1], boundaries[1:], strict=True):
        sl = slice(low, high)
        if tpf_obj is not None:
            seg_in: Any = tpf_obj[sl]
            seg_times = None
            seg_fe = None
        else:
            seg_in = flux_view[sl]
            seg_times = time_obj[sl]
            seg_fe = None if flux_err is None else _raw_view(flux_err)[sl]
        lc_seg = extract_halo_lightcurve(
            seg_in,
            split_times=None,
            normalize=normalize,
            w_init=w_init,
            times=seg_times,
            flux_err=seg_fe,
            mask_config=mask_cfg,
            optim_config=optim_cfg,
        )
        seg_wmaps.append(np.asarray(lc_seg.meta["WEIGHTMAP"], dtype=np.float64))
        if optim_cfg.compute_uncertainty and "WEIGHTMAP_ERR" in lc_seg.meta:
            seg_werrs.append(np.asarray(lc_seg.meta["WEIGHTMAP_ERR"], dtype=np.float64))
        seg_lcs.append(lc_seg)

    seg_scales = [1.0] * len(seg_lcs)
    if not normalize and len(seg_lcs) > 1:
        bkgsub_full = read_bkgsub_state(tpf_obj, warn_legacy_mundey=False) if tpf_obj is not None else False
        fb_view: np.ndarray | None = None
        fb_scale = 1.0
        fb_attr_split = _safe_tpf_attr(tpf_obj, "flux_bkg") if tpf_obj is not None else None
        if tpf_obj is not None and fb_attr_split is not None:
            fb_cand_split = _raw_view(fb_attr_split)
            fb_unit = _resolve_tpf_column_unit(
                tpf_obj, "FLUX_BKG", getattr(fb_attr_split, "unit", flux_unit_raw)
            )
            if convert_counts and _is_integrated_count_unit(fb_unit):
                fb_scale = 1.0 / exp_sec
            if np.any(np.isfinite(fb_cand_split) & (fb_cand_split != 0.0)):
                fb_view = fb_cand_split
        seg_refs = _compute_segment_ref_fluxes(
            tpf_obj,
            flux_view,
            times_all,
            seg_wmaps,
            mask_cfg=mask_cfg,
            flux_scale=flux_scale,
            flux_bkg_view=fb_view,
            bkg_scale=fb_scale,
            bkgsub=bkgsub_full,
        )
        valid_refs = [rf for rf in seg_refs if np.isfinite(rf) and rf > 1e-30]
        if valid_refs:
            f_ref = float(np.mean(valid_refs))
            if np.isfinite(f_ref) and f_ref > 1e-30:
                anchored: list[HaloLightCurve] = []
                seg_scales = []
                for lc_s, rf_s in zip(seg_lcs, seg_refs, strict=True):
                    lc_c = lc_s.copy()
                    if np.isfinite(rf_s) and rf_s > 1e-30:
                        scale_s = f_ref / rf_s
                        lc_c.flux = lc_c.flux * scale_s
                        lc_c.flux_err = lc_c.flux_err * scale_s
                        if "flux_err_empirical" in lc_c.colnames:
                            lc_c["flux_err_empirical"] = lc_c["flux_err_empirical"] * scale_s
                        seg_scales.append(float(scale_s))
                    else:
                        seg_scales.append(1.0)
                    anchored.append(lc_c)
                seg_lcs = anchored

    return _stitch_halo_segments(
        seg_lcs,
        seg_wmaps,
        seg_werrs,
        split_arr,
        seg_scales,
        normalize=normalize,
        compute_uncertainty=optim_cfg.compute_uncertainty,
    )


def _load_tpf_auxiliary_views(
    tpf_obj: TargetPixelFile | None,
    flux_view: np.ndarray,
    *,
    flux_err: np.ndarray | None,
    flux_unit_raw: Any,
    convert_counts: bool,
    exp_sec: float,
    flux_scale: float,
    mask_cfg: MaskConfig,
) -> dict[str, Any]:
    """Read native float32 auxiliary views and ``HALOCVER=1`` metadata without full-cube copies."""
    _, ny, nx = flux_view.shape
    flux_err_view: np.ndarray | None = None
    flux_err_scale = 1.0
    fe_attr = _safe_tpf_attr(tpf_obj, "flux_err") if tpf_obj is not None else None
    if tpf_obj is not None and fe_attr is not None:
        fe_cand = _raw_view(fe_attr)
        fe_unit = _resolve_tpf_column_unit(
            tpf_obj, "FLUX_ERR", getattr(fe_attr, "unit", flux_unit_raw)
        )
        if convert_counts and _is_integrated_count_unit(fe_unit):
            flux_err_scale = 1.0 / exp_sec
        if np.any(np.isfinite(fe_cand) & (fe_cand > 0.0)):
            flux_err_view = fe_cand
    elif flux_err is not None:
        fe_cand = _raw_view(flux_err)
        if np.any(np.isfinite(fe_cand) & (fe_cand > 0.0)):
            flux_err_view = fe_cand

    flux_bkg_view: np.ndarray | None = None
    flux_bkg_scale = 1.0
    fb_attr = _safe_tpf_attr(tpf_obj, "flux_bkg") if tpf_obj is not None else None
    if tpf_obj is not None and fb_attr is not None:
        fb_cand = _raw_view(fb_attr)
        fb_unit = _resolve_tpf_column_unit(
            tpf_obj, "FLUX_BKG", getattr(fb_attr, "unit", flux_unit_raw)
        )
        if convert_counts and _is_integrated_count_unit(fb_unit):
            flux_bkg_scale = 1.0 / exp_sec
        if np.any(np.isfinite(fb_cand) & (fb_cand != 0.0)):
            flux_bkg_view = fb_cand

    flux_bkg_err_view: np.ndarray | None = None
    flux_bkg_err_scale = 1.0
    fbe_attr = _safe_tpf_attr(tpf_obj, "flux_bkg_err") if tpf_obj is not None else None
    if tpf_obj is not None and fbe_attr is not None:
        fbe_cand = _raw_view(fbe_attr)
        fbe_unit = _resolve_tpf_column_unit(
            tpf_obj, "FLUX_BKG_ERR", getattr(fbe_attr, "unit", flux_unit_raw)
        )
        if convert_counts and _is_integrated_count_unit(fbe_unit):
            flux_bkg_err_scale = 1.0 / exp_sec
        if np.any(np.isfinite(fbe_cand) & (fbe_cand > 0.0)):
            flux_bkg_err_view = fbe_cand

    if tpf_obj is None:
        return {
            "flux_err_view": flux_err_view,
            "flux_err_scale": flux_err_scale,
            "flux_bkg_view": flux_bkg_view,
            "flux_bkg_scale": flux_bkg_scale,
            "flux_bkg_err_view": flux_bkg_err_view,
            "flux_bkg_err_scale": flux_bkg_err_scale,
            "pq_2d": np.zeros((ny, nx), dtype=np.uint16),
            "bkgsub": False,
            "bkg_order": None,
            "smear_err_2d": None,
            "bkg_cov": None,
            "pc1": None,
            "pc2": None,
            "tgt_coord": None,
            "resolved_tmag": mask_cfg.target_mag,
            "wcs_obj": None,
            "obs_time_obj": None,
            "mission_val": None,
        }

    pq_2d = read_pixel_quality(tpf_obj)
    bkgsub = read_bkgsub_state(tpf_obj, warn_legacy_mundey=True)
    bkg_order = infer_bkg_poly_order(tpf_obj)
    smear_err_2d = read_smear_err(tpf_obj, quality_mask=True)
    if convert_counts and smear_err_2d is not None:
        se_unit = _resolve_tpf_column_unit(tpf_obj, "SMEAR_ERR", flux_unit_raw)
        if _is_integrated_count_unit(se_unit):
            smear_err_2d = smear_err_2d / exp_sec
    bkg_cov = read_bkg_covariance(tpf_obj, quality_mask=True)
    if convert_counts and bkg_cov is not None:
        chol_unit = _resolve_tpf_column_unit(
            tpf_obj, "BKG_CHOL", _resolve_hdu_unit(tpf_obj, "BKG_CHOL", flux_unit_raw)
        )
        if _is_integrated_count_unit(chol_unit):
            bkg_cov = BkgCovariance(chol=bkg_cov.chol / exp_sec, basis=bkg_cov.basis)

    pc1_aux = _safe_tpf_attr(tpf_obj, "pos_corr1")
    pc2_aux = _safe_tpf_attr(tpf_obj, "pos_corr2")
    pc1 = _raw_view(pc1_aux) if pc1_aux is not None else None
    pc2 = _raw_view(pc2_aux) if pc2_aux is not None else None
    ra_aux = _safe_tpf_attr(tpf_obj, "ra")
    dec_aux = _safe_tpf_attr(tpf_obj, "dec")
    tgt_coord = (
        (float(ra_aux), float(dec_aux))
        if ra_aux is not None and dec_aux is not None
        else None
    )
    mission_aux = _safe_tpf_attr(tpf_obj, "mission")
    resolved_tmag = (
        mask_cfg.target_mag
        if mask_cfg.target_mag is not None
        else _estimate_target_mag(
            tpf=tpf_obj,
            flux=flux_view,
            mission=mission_aux,
            flux_scale=flux_scale,
        )
    )
    return {
        "flux_err_view": flux_err_view,
        "flux_err_scale": flux_err_scale,
        "flux_bkg_view": flux_bkg_view,
        "flux_bkg_scale": flux_bkg_scale,
        "flux_bkg_err_view": flux_bkg_err_view,
        "flux_bkg_err_scale": flux_bkg_err_scale,
        "pq_2d": pq_2d,
        "bkgsub": bkgsub,
        "bkg_order": bkg_order,
        "smear_err_2d": smear_err_2d,
        "bkg_cov": bkg_cov,
        "pc1": pc1,
        "pc2": pc2,
        "tgt_coord": tgt_coord,
        "resolved_tmag": resolved_tmag,
        "wcs_obj": _resolve_tpf_wcs(tpf_obj),
        "obs_time_obj": _resolve_tpf_obs_time(tpf_obj),
        "mission_val": mission_aux,
    }


def _parse_aperture_mask_and_annulus(
    tpf_obj: TargetPixelFile | None,
    ny: int,
    nx: int,
    mask_cfg: MaskConfig,
) -> np.ndarray:
    """Resolve ``aperture_mask`` (string or 2D array) and optional radial annulus ``rr``."""
    if tpf_obj is not None:
        parsed_ap = np.asarray(tpf_obj._parse_aperture_mask(mask_cfg.aperture_mask), dtype=bool)
    elif isinstance(mask_cfg.aperture_mask, str):
        if mask_cfg.aperture_mask != "all":
            raise ValueError(
                f"String aperture_mask={mask_cfg.aperture_mask!r} requires a TargetPixelFile; "
                "pass 'all' or a 2D boolean mask for raw 3D arrays."
            )
        parsed_ap = np.ones((ny, nx), dtype=bool)
    else:
        parsed_ap = np.asarray(mask_cfg.aperture_mask, dtype=bool)

    if mask_cfg.rr is not None:
        rmin, rmax = float(mask_cfg.rr[0]), float(mask_cfg.rr[1])
        xx, yy = np.meshgrid(np.arange(nx, dtype=np.float64) - nx / 2.0, np.arange(ny, dtype=np.float64) - ny / 2.0)
        rad = np.hypot(xx, yy)
        parsed_ap = parsed_ap & (rad >= rmin) & (rad <= rmax)
    return parsed_ap


def _resolve_w_init_vector(
    w_init: np.ndarray | None,
    rows_h: np.ndarray,
    cols_h: np.ndarray,
    ny: int,
    nx: int,
) -> np.ndarray | None:
    """Validate and extract 1D ``(M,)`` initial simplex weights from 1D or 2D ``w_init``."""
    if w_init is None:
        return None
    w_arr = np.asarray(w_init, dtype=np.float64)
    if w_arr.ndim == 2:
        if w_arr.shape != (ny, nx):
            raise ValueError(f"2D w_init shape {w_arr.shape} does not match {(ny, nx)}.")
        ext = np.where(
            np.isfinite(w_arr[rows_h, cols_h]) & (w_arr[rows_h, cols_h] > 0.0),
            w_arr[rows_h, cols_h],
            0.0,
        )
        s_ext = float(np.sum(ext))
        return ext / s_ext if s_ext > 0.0 else None
    if w_arr.ndim == 1:
        if w_arr.shape != (rows_h.size,):
            raise ValueError(f"1D w_init shape {w_arr.shape} does not match ({rows_h.size},).")
        return w_arr
    raise ValueError(f"w_init must be 1D (M,) or 2D (ny, nx), got shape {w_arr.shape}.")


def _localized_strong_pixels(
    prev: np.ndarray, cur: np.ndarray, nxt: np.ndarray, sigma1: np.ndarray
) -> np.ndarray:
    """``(M, T)`` pixels struck by a cosmic ray at cadences where the stamp does not move.

    Same test as :func:`halophot.masking._impulse_hits`, transposed to the
    ``(pixel, cadence)`` layout: ``delta = cur - (prev + nxt) / 2`` must exceed
    ``max(10 sigma, 120 e-/s, 25%`` of the neighbours``)`` while fewer than 25%
    of pixels exceed ``4 sigma``, so coherent flares and eclipses never match.
    """
    delta = cur - 0.5 * (prev + nxt)
    neigh = np.maximum(np.abs(prev), np.abs(nxt))
    sig = sigma1[:, None]
    with np.errstate(invalid="ignore"):
        strong = delta > np.maximum(np.maximum(10.0 * sig, 120.0), 0.25 * neigh)
        jumping = delta > 4.0 * sig
    n_fin = np.sum(np.isfinite(delta), axis=0)
    localized = np.sum(jumping, axis=0) / np.maximum(n_fin, 1) < 0.25
    return strong & localized[None, :]


def _repair_fast_cosmic_ray_pixels(
    pixels_active: np.ndarray, times_active: np.ndarray, dt_days: float
) -> PixelRepairs:
    """Repair localized cosmic-ray hits in ``(M, N)`` halo pixels in place; return what changed.

    On a 2,600-pixel 20-s stamp a cosmic ray strikes somewhere in most frames,
    so only the struck pixels are fixed instead of dropping the cadence. Hits
    split over two contiguous cadences are tested first (``min(x[t], x[t+1])``
    against ``x[t-1]`` and ``x[t+2]``) and replaced by the straight line between
    those neighbours; single hits are then replaced by ``(x[t-1] + x[t+1]) / 2``.
    Contiguity uses ``times_active`` (steps up to ``2.5 dt_days``) and the white
    noise is the lag-1 ``MAD`` per pixel, as in the cadence-level scan.

    The returned :class:`PixelRepairs` lists every replaced sample with the two
    neighbouring cadences and weights it was built from, so the errors and
    centroids can follow the same repair. A neighbour that was itself repaired
    is recorded as an ordinary neighbour (three consecutive hits in one pixel
    are rare, and its own larger error then errs on the safe side).
    """
    m, n = pixels_active.shape
    if n < 4 or m == 0:
        return _concat_repairs([])
    step_ok = _contiguous_steps(np.arange(n), dt_days=dt_days, times=times_active, n_cad=n)
    pairs = np.flatnonzero(step_ok)
    if pairs.size == 0:
        return _concat_repairs([])
    if pairs.size > _CR_SIGMA_PAIRS:
        pairs = pairs[np.linspace(0, pairs.size - 1, _CR_SIGMA_PAIRS).astype(np.int64)]
    diffs = (pixels_active[:, pairs + 1] - pixels_active[:, pairs]).T
    med = _safe_col_nanmedian(diffs)
    sigma1 = np.nan_to_num(_safe_col_nanmedian(np.abs(diffs - med)) / _LAG1_GAUSS_MAD_SCALE, nan=0.0)

    split = np.zeros(n, dtype=bool)
    split[1:-2] = step_ok[:-2] & step_ok[1:-1] & step_ok[2:]
    single = np.zeros(n, dtype=bool)
    single[1:-1] = step_ok[:-1] & step_ok[1:]
    chunk = int(np.clip(_CR_CHUNK_ELEMENTS // m, 16, _ERR_CHUNK_CADENCES))
    found: list[PixelRepairs] = []

    def _record(hit: np.ndarray, t: np.ndarray, offset: int, a: int, b: int, ca: float, cb: float) -> None:
        """Note samples ``t + offset`` of the hit pixels, built from cadences ``t + a`` and ``t + b``."""
        pix, col = np.nonzero(hit)
        centre = t[col]
        weights = np.ones(pix.size, dtype=np.float64)
        found.append(PixelRepairs(pix, centre + offset, centre + a, centre + b, ca * weights, cb * weights))

    for s0 in range(0, n, chunk):  # Two-cadence hits first, so a half-repaired pair is never used
        s1 = min(s0 + chunk, n)
        t = np.arange(s0, s1)[split[s0:s1]]
        if t.size:
            base0, base3 = pixels_active[:, t - 1], pixels_active[:, t + 2]
            pair_min = np.minimum(pixels_active[:, t], pixels_active[:, t + 1])
            hit = _localized_strong_pixels(base0, pair_min, base3, sigma1)
            if np.any(hit):
                step = (base3 - base0) / 3.0
                pixels_active[:, t] = np.where(hit, base0 + step, pixels_active[:, t])
                pixels_active[:, t + 1] = np.where(hit, base0 + 2.0 * step, pixels_active[:, t + 1])
                # A third and two thirds of the way from x[t-1] to x[t+2].
                _record(hit, t, 0, -1, 2, 2.0 / 3.0, 1.0 / 3.0)
                _record(hit, t, 1, -1, 2, 1.0 / 3.0, 2.0 / 3.0)
    for s0 in range(0, n, chunk):
        s1 = min(s0 + chunk, n)
        t = np.arange(s0, s1)[single[s0:s1]]
        if t.size:
            prev, cur, nxt = pixels_active[:, t - 1], pixels_active[:, t], pixels_active[:, t + 1]
            hit = _localized_strong_pixels(prev, cur, nxt, sigma1)
            if np.any(hit):
                pixels_active[:, t] = np.where(hit, 0.5 * (prev + nxt), cur)
                _record(hit, t, 0, -1, 1, 0.5, 0.5)
    return _concat_repairs(found)


def _resolve_superpixel_w_init_vector(
    w_init: np.ndarray | None,
    offered_units: tuple[Any, ...],
    rows_h: np.ndarray,
    cols_h: np.ndarray,
    ny: int,
    nx: int,
) -> np.ndarray | None:
    """Validate and extract 1D ``(K + M,)`` physical initial simplex weights."""
    if w_init is None:
        return None
    w_arr = np.asarray(w_init, dtype=np.float64)
    n_total = len(offered_units) + int(rows_h.size)
    if w_arr.ndim == 2:
        if w_arr.shape != (ny, nx):
            raise ValueError(f"2D w_init shape {w_arr.shape} does not match {(ny, nx)}.")
        u_w = np.array(
            [
                float(np.nanmean(w_arr[unit.row_lo : unit.row_hi + 1, unit.col]))
                for unit in offered_units
            ],
            dtype=np.float64,
        )
        h_w = w_arr[rows_h, cols_h] if rows_h.size > 0 else np.empty(0, dtype=np.float64)
        ext = np.concatenate([u_w, h_w])
        ext = np.where(np.isfinite(ext) & (ext > 0.0), ext, 0.0)
        s_ext = float(np.sum(ext))
        return ext / s_ext if s_ext > 0.0 else None
    if w_arr.ndim == 1:
        if w_arr.shape != (n_total,):
            raise ValueError(f"1D w_init shape {w_arr.shape} does not match ({n_total},).")
        return w_arr
    raise ValueError(f"w_init must be 1D ({n_total},) or 2D {(ny, nx)}, got shape {w_arr.shape}.")


def _extract_contained_superpixels_lightcurve(
    *,
    tpf_obj: TargetPixelFile | None,
    flux_view: np.ndarray,
    time_obj: Time,
    times_all: np.ndarray,
    aux: dict[str, Any],
    mask_res: Any,
    input_cad_ok: np.ndarray,
    crmiten: bool | None,
    mask_cfg: MaskConfig,
    optim_cfg: OptimConfig,
    sub_int: int,
    dt_days: float,
    flux_scale: float,
    eff_flux_unit: Any,
    normalize: bool,
    w_init: np.ndarray | None,
) -> HaloLightCurve:
    """Extract a halo light curve in ``superpixels='contained'`` mode."""
    if tpf_obj is not None and not aux["bkgsub"]:
        raise ValueError(
            "superpixels='contained' requires a background-subtracted FLUX (BKGSUB=True): "
            "the coherent background variance of a column sum is only propagated for "
            "background-subtracted input."
        )
    n_cad, ny, nx = flux_view.shape
    bg_mask_2d = (aux["pq_2d"] & np.uint16(PixelQuality.BKG_USED)) != 0

    shot_var_all: np.ndarray | None = None
    if _is_photon_rate_unit(eff_flux_unit):
        sv_mask = np.asarray(mask_res.pixel_mask, dtype=bool).copy()
        sat_cols_mask = np.any(mask_res.saturated_mask, axis=0)
        if np.any(sat_cols_mask):
            sv_mask[:, sat_cols_mask] = True
        sv_rows, sv_cols = np.where(sv_mask)
        if sv_rows.size > 0:
            shot_var_all = _compute_detector_shot_var(
                tpf_obj,
                flux_view,
                aux["flux_bkg_view"],
                mask_res.cadence_mask,
                sv_rows,
                sv_cols,
                bkgsub=aux["bkgsub"],
                dt_days=dt_days,
                flux_scale=flux_scale,
                bkg_scale=aux["flux_bkg_scale"],
            )

    sp_report, eff_pixel_mask, sp_invalid_cad, sp_glitch_cad = build_superpixel_units(
        flux_view,
        good_cadence_mask=mask_res.cadence_mask,
        halo_pixel_mask=mask_res.pixel_mask,
        tpf_obj=tpf_obj,
        flux_bkg_view=aux["flux_bkg_view"],
        flux_err_view=aux["flux_err_view"],
        flux_bkg_err_view=aux["flux_bkg_err_view"],
        smear_err_2d=aux["smear_err_2d"],
        bkg_cov=aux["bkg_cov"],
        bg_mask_2d=bg_mask_2d if np.any(bg_mask_2d) else None,
        bkg_order=aux["bkg_order"],
        shot_var_2d=shot_var_all,
        bkgsub=aux["bkgsub"],
        dt_days=dt_days,
        flux_scale=flux_scale,
        flux_bkg_scale=aux["flux_bkg_scale"],
        flux_err_scale=aux["flux_err_scale"],
        flux_bkg_err_scale=aux["flux_bkg_err_scale"],
        sky_level=mask_cfg.sky_level,
        full_well_rate=mask_cfg.full_well_rate,
        pos_corr1=aux["pc1"],
        pos_corr2=aux["pc2"],
        pixel_quality_2d=aux["pq_2d"],
    )

    offered_units = tuple(u for u in sp_report.units if u.offered)
    k_units = len(offered_units)
    rows_all, cols_all = np.where(eff_pixel_mask)
    rows_h, cols_h = _staggered_subsample(rows_all, cols_all, sub_int)
    if k_units + rows_h.size < 1:
        raise ValueError("No offered superpixel units or halo pixels remained after subsampling.")

    has_any_err = (
        aux["flux_err_view"] is not None
        or aux["smear_err_2d"] is not None
        or aux["bkg_cov"] is not None
        or aux["flux_bkg_err_view"] is not None
    )

    if k_units == 0:
        # Zero offered units: keep active_cad and halo-only optimise_halo bit-identical to "none".
        active_cad = mask_res.cadence_mask
        act_idx = np.flatnonzero(active_cad)
        pixels_active = np.empty((rows_h.size, act_idx.size), dtype=np.float64)
        for start in range(0, act_idx.size, _ERR_CHUNK_CADENCES):
            stop = min(start + _ERR_CHUNK_CADENCES, act_idx.size)
            ch = np.asarray(flux_view[act_idx[start:stop]][:, rows_h, cols_h], dtype=np.float64)
            if flux_scale != 1.0:
                ch = ch * flux_scale
            pixels_active[:, start:stop] = ch.T
        times_active = times_all[act_idx]

        repairs: PixelRepairs | None = None
        if (
            mask_cfg.mask_cosmic_rays
            and pixels_active.shape[0] >= 5
            and (0.0 < dt_days <= _CR_FAST_CADENCE_DAYS or crmiten is False)
        ):
            repairs = _repair_fast_cosmic_ray_pixels(pixels_active, times_active, dt_days)
        any_repaired = repairs is not None and repairs.count > 0
        repaired_active = np.zeros(act_idx.size, dtype=bool)
        if repairs is not None:
            repaired_active[repairs.cadence] = True

        w_init_vec = _resolve_w_init_vector(w_init, rows_h, cols_h, ny, nx)
        fit = optimise_halo(pixels_active, times_active, w_init=w_init_vec, config=optim_cfg)

        p_bar_h = np.maximum(np.mean(pixels_active, axis=1), 0.0)
        c_denom = float(np.dot(fit.weights, p_bar_h))
        contrib = (
            (fit.weights * p_bar_h) / c_denom
            if (np.isfinite(c_denom) and c_denom > 0.0)
            else fit.weights.copy()
        )
        design_active = pixels_active
        weightmap_2d = np.zeros((ny, nx), dtype=np.float64)
        weightmap_2d[rows_h, cols_h] = fit.weights
        rows_w, cols_w, w_pix = rows_h, cols_h, fit.weights
        n_unit_pix = 0
        eff_sp_inv: np.ndarray | None = None
        eff_sp_gl: np.ndarray | None = None
    else:
        active_cad = mask_res.cadence_mask & ~sp_invalid_cad & ~sp_glitch_cad
        act_idx = np.flatnonzero(active_cad)
        if act_idx.size < 2:
            raise ValueError(
                "Fewer than 2 valid cadences remained after superpixel validity filtering."
            )
        times_active = times_all[act_idx]
        units_active = extract_offered_unit_series(
            flux_view,
            sp_report.units,
            act_idx,
            flux_bkg_view=aux["flux_bkg_view"],
            bkgsub=aux["bkgsub"],
            flux_scale=flux_scale,
            flux_bkg_scale=aux["flux_bkg_scale"],
            chunk_cadences=_ERR_CHUNK_CADENCES,
        )
        pixels_active = np.empty((rows_h.size, act_idx.size), dtype=np.float64)
        if rows_h.size > 0:
            for start in range(0, act_idx.size, _ERR_CHUNK_CADENCES):
                stop = min(start + _ERR_CHUNK_CADENCES, act_idx.size)
                idx_sl = act_idx[start:stop]
                ch = np.asarray(flux_view[idx_sl][:, rows_h, cols_h], dtype=np.float64)
                if flux_scale != 1.0:
                    ch = ch * flux_scale
                if not aux["bkgsub"] and aux["flux_bkg_view"] is not None:
                    b_ch = np.asarray(
                        aux["flux_bkg_view"][idx_sl][:, rows_h, cols_h], dtype=np.float64
                    )
                    if aux["flux_bkg_scale"] != 1.0:
                        b_ch = b_ch * aux["flux_bkg_scale"]
                    ch = ch - b_ch
                pixels_active[:, start:stop] = ch.T

        repairs = None
        if (
            mask_cfg.mask_cosmic_rays
            and pixels_active.shape[0] >= 5
            and (0.0 < dt_days <= _CR_FAST_CADENCE_DAYS or crmiten is False)
        ):
            repairs = _repair_fast_cosmic_ray_pixels(pixels_active, times_active, dt_days)
        any_repaired = repairs is not None and repairs.count > 0
        repaired_active = np.zeros(act_idx.size, dtype=bool)
        if repairs is not None:
            repaired_active[repairs.cadence] = True

        design_active = np.vstack([units_active, pixels_active])
        w_init_phys = _resolve_superpixel_w_init_vector(
            w_init, offered_units, rows_h, cols_h, ny, nx
        )
        fit, contrib = solve_in_contribution_space(
            design_active, times_active, w_init_phys=w_init_phys, config=optim_cfg
        )

        weightmap_2d = np.zeros((ny, nx), dtype=np.float64)
        for k_idx, unit in enumerate(offered_units):
            weightmap_2d[unit.row_lo : unit.row_hi + 1, unit.col] = fit.weights[k_idx]
        if rows_h.size > 0:
            weightmap_2d[rows_h, cols_h] = fit.weights[k_units:]

        unit_rows_list = [
            np.arange(unit.row_lo, unit.row_hi + 1, dtype=np.intp) for unit in offered_units
        ]
        unit_cols_list = [np.full(unit.n_rows, unit.col, dtype=np.intp) for unit in offered_units]
        unit_w_list = [
            np.full(unit.n_rows, fit.weights[k_idx], dtype=np.float64)
            for k_idx, unit in enumerate(offered_units)
        ]
        rows_w = np.concatenate([*unit_rows_list, rows_h])
        cols_w = np.concatenate([*unit_cols_list, cols_h])
        w_pix = np.concatenate([*unit_w_list, fit.weights[k_units:]])
        n_unit_pix = int(rows_w.size - rows_h.size)
        eff_sp_inv = sp_invalid_cad
        eff_sp_gl = sp_glitch_cad

    inlier_cad_mask = np.zeros(n_cad, dtype=bool)
    inlier_cad_mask[act_idx[fit.inlier_mask]] = True
    norm_idx = fit.inlier_mask if np.any(fit.inlier_mask) else np.ones(act_idx.size, dtype=bool)

    mean_flux_norm = float(np.mean(fit.raw_flux[norm_idx]))
    if not np.isfinite(mean_flux_norm) or abs(mean_flux_norm) <= 1e-30:
        mean_flux_norm = 1.0
    norm_scale = mean_flux_norm if normalize else 1.0

    lc_flux = np.full(n_cad, np.nan, dtype=np.float64)
    lc_flux[act_idx] = fit.raw_flux / norm_scale

    shot_var_2d: np.ndarray | None = None
    if _is_photon_rate_unit(eff_flux_unit):
        mean_rate_w: np.ndarray | None = None
        if any_repaired:
            if k_units == 0:
                mean_rate_w = np.mean(pixels_active, axis=1)
            else:
                u_sum = np.zeros(n_unit_pix, dtype=np.float64)
                u_rows, u_cols = rows_w[:n_unit_pix], cols_w[:n_unit_pix]
                for start in range(0, act_idx.size, _ERR_CHUNK_CADENCES):
                    stop = min(start + _ERR_CHUNK_CADENCES, act_idx.size)
                    u_ch = (
                        np.asarray(
                            flux_view[act_idx[start:stop]][:, u_rows, u_cols], dtype=np.float64
                        )
                        * flux_scale
                    )
                    u_sum += np.sum(u_ch, axis=0)
                mean_u_rate = u_sum / max(float(act_idx.size), 1.0)
                mean_h_rate = np.mean(pixels_active, axis=1)
                if not aux["bkgsub"] and aux["flux_bkg_view"] is not None and rows_h.size > 0:
                    b_sum = np.zeros(rows_h.size, dtype=np.float64)
                    for start in range(0, act_idx.size, _ERR_CHUNK_CADENCES):
                        stop = min(start + _ERR_CHUNK_CADENCES, act_idx.size)
                        b_ch = (
                            np.asarray(
                                aux["flux_bkg_view"][act_idx[start:stop]][:, rows_h, cols_h],
                                dtype=np.float64,
                            )
                            * aux["flux_bkg_scale"]
                        )
                        b_sum += np.sum(np.where(np.isfinite(b_ch), b_ch, 0.0), axis=0)
                    mean_h_rate = mean_h_rate + b_sum / max(float(act_idx.size), 1.0)
                mean_rate_w = np.concatenate([mean_u_rate, mean_h_rate])
        shot_var_2d = _compute_detector_shot_var(
            tpf_obj,
            flux_view,
            aux["flux_bkg_view"],
            active_cad,
            rows_w,
            cols_w,
            bkgsub=aux["bkgsub"],
            dt_days=dt_days,
            flux_scale=flux_scale,
            bkg_scale=aux["flux_bkg_scale"],
            mean_halo_rate=mean_rate_w,
        )

    if has_any_err:
        lc_flux_err = compute_coherent_flux_err(
            weightmap_2d,
            flux_err=aux["flux_err_view"],
            flux=flux_view,
            smear_err=aux["smear_err_2d"],
            bkg_cov=aux["bkg_cov"],
            flux_bkg_err=aux["flux_bkg_err_view"],
            bg_mask=bg_mask_2d if np.any(bg_mask_2d) else None,
            shot_var=shot_var_2d,
            bkgsub=aux["bkgsub"],
            bkg_order=aux["bkg_order"],
            norm_factor=norm_scale,
            flux_scale=flux_scale,
            flux_err_scale=aux["flux_err_scale"],
            flux_bkg_err_scale=aux["flux_bkg_err_scale"],
            repairs=repairs.in_cube(rows_h, cols_h, act_idx, nx) if any_repaired else None,
        )
        lc_flux_err[~active_cad] = np.nan
    else:
        lc_flux_err = np.full(n_cad, np.nan, dtype=np.float64)

    cent_col, cent_row = _compute_weighted_centroids(
        flux_view,
        rows_w,
        cols_w,
        w_pix,
        col_offset=float(_safe_tpf_attr(tpf_obj, "column", 0) or 0) if tpf_obj is not None else 0.0,
        row_offset=float(_safe_tpf_attr(tpf_obj, "row", 0) or 0) if tpf_obj is not None else 0.0,
        flux_scale=flux_scale,
        repaired_pixels=pixels_active if any_repaired else None,
        repaired_columns=np.flatnonzero(repaired_active) if any_repaired else None,
        repaired_cadences=act_idx[repaired_active] if any_repaired else None,
        repaired_pixel_offset=n_unit_pix if any_repaired else 0,
    )

    obj_label = (
        optim_cfg.objective
        if isinstance(optim_cfg.objective, str)
        else getattr(optim_cfg.objective, "__name__", "custom")
    )
    extra_meta: dict[str, Any] = {
        "WEIGHTMAP": weightmap_2d,
        "HALO_OBJ": str(obj_label)[:32],
        "HALO_LAG": int(optim_cfg.lag),
        "BKGSUB": bool(aux["bkgsub"]),
    }
    if aux["bkg_order"] is not None:
        extra_meta["BKG_ORD"] = int(aux["bkg_order"])
    if repairs is not None:
        extra_meta["NCRPIX"] = repairs.count

    eligibility = mask_res.eligibility
    if eligibility is not None:
        cards = dict(eligibility.header_cards())
        w_halo = fit.weights[k_units:]
        if rows_h.size > 0 and float(np.sum(w_halo)) > 0.0:
            cards.update(
                weight_diagnostics(
                    w_halo,
                    rows_h,
                    cols_h,
                    eligibility,
                    eff_pixel_mask,
                    np.mean(pixels_active, axis=1),
                    lightcurve=lc_flux,
                    pos_corr=(aux["pc1"], aux["pc2"]),
                )
            )
        extra_meta["ELIGIBILITY"] = cards

    extra_meta.update(_solver_meta(fit))
    if optim_cfg.compute_uncertainty and fit.weight_std is not None:
        werr_2d = (
            np.full((ny, nx), np.nan, dtype=np.float64)
            if np.all(np.isnan(fit.weight_std))
            else np.zeros((ny, nx), dtype=np.float64)
        )
        for k_idx, unit in enumerate(offered_units):
            werr_2d[unit.row_lo : unit.row_hi + 1, unit.col] = fit.weight_std[k_idx]
        if rows_h.size > 0:
            werr_2d[rows_h, cols_h] = fit.weight_std[k_units:]
        extra_meta["WEIGHTMAP_ERR"] = werr_2d

    lc_flux_norm = np.full(n_cad, np.nan, dtype=np.float64)
    lc_flux_norm[act_idx] = fit.raw_flux / mean_flux_norm
    lc_flux_err_rel = lc_flux_err / (1.0 if normalize else mean_flux_norm)
    halo_med_flux_sum = (
        float(np.sum(np.maximum(np.median(pixels_active, axis=1), 0.0))) if rows_h.size > 0 else 0.0
    )
    sp_report = finalize_superpixel_report(
        sp_report,
        design_active=design_active,
        times_active=times_active,
        raw_weights=fit.weights,
        contributions=contrib,
        lc_flux_norm=lc_flux_norm,
        lc_flux_err_rel=lc_flux_err_rel,
        act_idx=act_idx,
        n_halo_pixels=int(rows_h.size),
        halo_med_flux_sum_e_per_s=halo_med_flux_sum,
        optim_config=optim_cfg,
        pos_corr1=aux["pc1"],
        pos_corr2=aux["pc2"],
        dt_days=dt_days,
    )
    extra_meta["SUPERPIXEL_REPORT"] = sp_report
    extra_meta.update({k: v for k, (v, _) in sp_report.header_cards().items()})

    if not normalize and eff_flux_unit is not None and eff_flux_unit != u.dimensionless_unscaled:
        flux_arg: np.ndarray | u.Quantity = u.Quantity(lc_flux, unit=eff_flux_unit)
        err_arg: np.ndarray | u.Quantity = u.Quantity(lc_flux_err, unit=eff_flux_unit)
    else:
        flux_arg = lc_flux
        err_arg = lc_flux_err

    lc = _construct_halo_lightcurve(
        tpf_obj,
        time_obj=time_obj,
        flux=flux_arg,
        flux_err=err_arg,
        inlier_mask=inlier_cad_mask,
        centroid_col=cent_col,
        centroid_row=cent_row,
        extra_meta=extra_meta,
        halo_quality=_halo_quality_flags(
            n_cad,
            input_ok=input_cad_ok,
            mask_res=mask_res,
            act_idx=act_idx,
            inlier_active=fit.inlier_mask,
            repaired_active=repaired_active,
            superpixel_invalid_mask=eff_sp_inv,
            superpixel_glitch_mask=eff_sp_gl,
        ),
    )

    emp_scale = (
        max(float(sp_report.scatter_factor), 1.0) if np.isfinite(sp_report.scatter_factor) else 1.0
    )
    emp_vals = lc_flux_err * emp_scale
    if not normalize and eff_flux_unit is not None and eff_flux_unit != u.dimensionless_unscaled:
        lc["flux_err_empirical"] = u.Quantity(emp_vals, unit=eff_flux_unit)
    else:
        lc["flux_err_empirical"] = emp_vals
    return lc


@in_float64
def extract_halo_lightcurve(
    tpf: Any,
    *,
    aperture_mask: str | np.ndarray | None = None,
    split_times: np.ndarray | list[float] | tuple[float, ...] | None = None,
    objective: str | Callable[..., Any] | None = None,
    lag: int | None = None,
    sigclip: bool | None = None,
    normalize: bool = True,
    compute_uncertainty: bool | None = None,
    superpixels: str | None = None,
    w_init: np.ndarray | None = None,
    times: np.ndarray | Time | None = None,
    flux_err: np.ndarray | None = None,
    mask_config: MaskConfig | None = None,
    optim_config: OptimConfig | None = None,
    legacy_tv: bool | None = None,
    **kwargs: Any,
) -> HaloLightCurve:
    """Extract a halo-photometry :class:`HaloLightCurve` with coherent ``flux_err``.

    The light curve is a non-negative weighted sum of the eligible halo pixels
    (weights sum to one) chosen to minimise its total variation; see
    :class:`MaskConfig` for how pixels become eligible and :class:`OptimConfig`
    for the solver.

    Parameters
    ----------
    tpf : TargetPixelFile, str, path-like, HDUList or ndarray
        A ``lightkurve.TargetPixelFile``, a TPF FITS path / ``HDUList``, or a raw 3D
        ``(N_cad, ny, nx)`` array of background-subtracted flux. A raw array should
        come with ``times`` and needs either ``sky_level`` or ``halo_fraction=None``
        (the halo-bearing floor needs the sky, which a target pixel file supplies in
        ``FLUX_BKG``); without one of those a ``ValueError`` is raised.
    aperture_mask : str or ndarray, optional
        Overrides ``MaskConfig.aperture_mask``.
    split_times : array-like of float, optional
        Times strictly inside the observation at which to split it; each segment
        is fitted separately and the segments are stitched (``WEIGHTMAP`` then has
        one map per segment, plus ``SPLIT_TIMES`` and ``SEGMENT_SCALES``).
    objective : str or callable, optional
        A name in :data:`~halophot.OBJECTIVES` or a custom JAX function (see
        :func:`optimise_halo`). Overrides ``OptimConfig.objective``.
    lag : int, optional
        Overrides ``OptimConfig.lag``.
    sigclip : bool, optional
        Overrides ``OptimConfig.sigclip`` (default ``False``): leave local flux
        outliers out of the weight fit and mark them in ``inlier_mask``.
    normalize : bool, default True
        If ``True`` the flux is divided by its mean (unit-mean light curve); if
        ``False`` it is the weighted sum of the pixel fluxes in their own units.
    compute_uncertainty : bool, optional
        Overrides ``OptimConfig.compute_uncertainty``: orbit block-jackknife weight
        uncertainties (``WEIGHTMAP_ERR``).
    superpixels : {"none", "contained"}, optional
        Overrides ``MaskConfig.superpixels``. ``"contained"`` is the opt-in
        contained-column superpixel mode for *TESS* 20-s and 2-min data; it
        cannot be combined with ``solver="lp"``.
    w_init : ndarray, optional
        Initial weights, ``(M,)`` for the fitted pixels or ``(ny, nx)``.
    times : array-like or astropy ``Time``, optional
        Times of the cadences, in days, for a raw array (``btjd`` unless the
        median exceeds 2.4e6, then ``jd``). Without it, a spacing of
        1/48 day (30 minutes) is assumed.
    flux_err : ndarray, optional
        Per-pixel flux uncertainties, shape ``(N_cad, ny, nx)``, for a raw array.
    mask_config, optim_config : MaskConfig, OptimConfig, optional
        Whole configuration objects. Any field of either may instead be given
        as a keyword argument (for example ``solver="lp"``,
        ``halo_fraction=0.05``, ``sky_level=20.0``, ``maxiter=300``); a keyword
        overrides the field in the config object.
    legacy_tv : bool, optional
        Deprecated, has no effect.

    Returns
    -------
    HaloLightCurve
        Columns ``time``, ``flux``, ``flux_err``, ``centroid_col``, ``centroid_row``,
        ``inlier_mask`` and ``halo_quality`` (plus ``flux_err_empirical`` in
        contained-column mode). ``lc.meta`` holds ``WEIGHTMAP`` and the solver
        outcome (``HALOCONV``, ``HALOEXIT``, ...); ``HALOCONV = False`` is the
        expected result on long light curves and is not a measure of accuracy.

    Raises
    ------
    ValueError
        For unsupported option combinations, among them ``solver="lp"`` with
        ``sigclip=True``, ``lag != 1``, a non-``"tv"`` objective,
        ``compute_uncertainty=True`` or ``superpixels="contained"``, and for a
        missing sky level (see ``tpf``).
    """
    if legacy_tv is not None:
        warnings.warn(
            "legacy_tv is deprecated and has no effect; halophot now optimizes "
            "physical simplex weights directly.",
            DeprecationWarning,
            stacklevel=3,
        )

    mask_cfg, optim_cfg = _resolve_configs(
        mask_config,
        optim_config,
        aperture_mask=aperture_mask,
        objective=objective,
        lag=lag,
        sigclip=sigclip,
        compute_uncertainty=compute_uncertainty,
        superpixels=superpixels,
        extra_kwargs=kwargs,
    )
    if isinstance(mask_cfg.sub, bool) or int(mask_cfg.sub) < 1:
        raise ValueError(f"sub must be an integer >= 1, got {mask_cfg.sub!r}.")
    sub_int = int(mask_cfg.sub)

    tpf_obj, flux_view, time_obj, flux_unit_attr = _coerce_input(tpf, times)
    n_cad, ny, nx = flux_view.shape
    if n_cad < 2:
        raise ValueError(f"Input must have at least 2 cadences, got {n_cad}.")

    times_all = np.asarray(time_obj.value, dtype=np.float64)
    fin_times = times_all[np.isfinite(times_all)]
    if fin_times.size < 2:
        raise ValueError("Input contains fewer than 2 finite timestamps.")
    pos_diffs = np.diff(fin_times)
    pos_diffs = pos_diffs[pos_diffs > 0.0]
    dt_days = float(np.median(pos_diffs)) if pos_diffs.size > 0 else (1.0 / 48.0)

    flux_unit_raw = (
        _resolve_tpf_column_unit(tpf_obj, "FLUX", flux_unit_attr)
        if tpf_obj is not None
        else flux_unit_attr
    )
    convert_counts = _is_integrated_count_unit(flux_unit_raw)
    exp_sec = _resolve_cadence_exposure_sec(tpf_obj, dt_days) if (convert_counts and tpf_obj is not None) else 1.0
    flux_scale = (1.0 / exp_sec) if convert_counts else 1.0
    eff_flux_unit = _integrated_to_rate_unit(flux_unit_raw) if convert_counts else flux_unit_attr

    if mask_cfg.superpixels != "none":
        mission_pre = _safe_tpf_attr(tpf_obj, "mission") if tpf_obj is not None else None
        validate_superpixel_mode(
            mask_cfg.superpixels,
            mission=mission_pre,
            dt_days=dt_days,
            solver=optim_cfg.solver,
        )

    if split_times is not None:
        return _extract_split_lightcurve(
            tpf_obj,
            flux_view,
            time_obj,
            times_all,
            fin_times,
            split_times,
            flux_err=flux_err,
            w_init=w_init,
            normalize=normalize,
            mask_cfg=mask_cfg,
            optim_cfg=optim_cfg,
            flux_unit_raw=flux_unit_raw,
            convert_counts=convert_counts,
            exp_sec=exp_sec,
            flux_scale=flux_scale,
        )

    parsed_ap = _parse_aperture_mask_and_annulus(tpf_obj, ny, nx, mask_cfg)
    aux = _load_tpf_auxiliary_views(
        tpf_obj,
        flux_view,
        flux_err=flux_err,
        flux_unit_raw=flux_unit_raw,
        convert_counts=convert_counts,
        exp_sec=exp_sec,
        flux_scale=flux_scale,
        mask_cfg=mask_cfg,
    )
    if mask_cfg.superpixels != "none":
        # Checked again now that the mission is also read from the FITS headers (the early
        # check above only sees the TPF attribute); split runs re-enter here per segment.
        validate_superpixel_mode(
            mask_cfg.superpixels,
            mission=aux["mission_val"],
            dt_days=dt_days,
            solver=optim_cfg.solver,
        )

    crmiten = _header_crmiten(tpf_obj)
    input_cad_ok = _cadence_quality_mask(tpf_obj, times_all, aux["mission_val"])
    mask_res = build_halo_masks(
        flux_view,
        flux_err=aux["flux_err_view"],
        flux_bkg=aux["flux_bkg_view"],
        bkgsub=aux["bkgsub"],
        pixel_quality=aux["pq_2d"],
        aperture_mask=parsed_ap,
        cadence_quality_mask=input_cad_ok,
        pos_corr1=aux["pc1"],
        pos_corr2=aux["pc2"],
        wcs=aux["wcs_obj"],
        target_coord=aux["tgt_coord"],
        target_mag=aux["resolved_tmag"],
        obs_time=aux["obs_time_obj"],
        mission=aux["mission_val"],
        dt_days=dt_days,
        flux_scale=flux_scale,
        flux_err_scale=aux["flux_err_scale"],
        flux_bkg_scale=aux["flux_bkg_scale"],
        times=times_all,
        crmiten=crmiten,
        config=mask_cfg,
    )

    if mask_cfg.superpixels == "contained":
        return _extract_contained_superpixels_lightcurve(
            tpf_obj=tpf_obj,
            flux_view=flux_view,
            time_obj=time_obj,
            times_all=times_all,
            aux=aux,
            mask_res=mask_res,
            input_cad_ok=input_cad_ok,
            crmiten=crmiten,
            mask_cfg=mask_cfg,
            optim_cfg=optim_cfg,
            sub_int=sub_int,
            dt_days=dt_days,
            flux_scale=flux_scale,
            eff_flux_unit=eff_flux_unit,
            normalize=normalize,
            w_init=w_init,
        )

    rows_all, cols_all = np.where(mask_res.pixel_mask)
    rows_h, cols_h = _staggered_subsample(rows_all, cols_all, sub_int)
    if rows_h.size < 1:
        raise ValueError("No halo pixels remained after subsampling.")

    # Extract ONLY active halo pixels (M, N_good) into float64!
    active_cad = mask_res.cadence_mask
    act_idx = np.flatnonzero(active_cad)
    pixels_active = np.empty((rows_h.size, act_idx.size), dtype=np.float64)
    for start in range(0, act_idx.size, _ERR_CHUNK_CADENCES):
        stop = min(start + _ERR_CHUNK_CADENCES, act_idx.size)
        ch = np.asarray(flux_view[act_idx[start:stop]][:, rows_h, cols_h], dtype=np.float64)
        if flux_scale != 1.0:
            ch = ch * flux_scale
        pixels_active[:, start:stop] = ch.T
    times_active = times_all[act_idx]

    # Cosmic-ray hits are repaired in ``pixels_active`` only. ``repairs`` remembers
    # every repaired sample so the errors and centroids below use the same pixels.
    repairs: PixelRepairs | None = None
    if (
        mask_cfg.mask_cosmic_rays
        and pixels_active.shape[0] >= 5
        and (0.0 < dt_days <= _CR_FAST_CADENCE_DAYS or crmiten is False)
    ):
        repairs = _repair_fast_cosmic_ray_pixels(pixels_active, times_active, dt_days)
    any_repaired = repairs is not None and repairs.count > 0
    repaired_active = np.zeros(act_idx.size, dtype=bool)
    if repairs is not None:
        repaired_active[repairs.cadence] = True

    w_init_vec = _resolve_w_init_vector(w_init, rows_h, cols_h, ny, nx)
    fit = optimise_halo(pixels_active, times_active, w_init=w_init_vec, config=optim_cfg)

    weightmap_2d = np.zeros((ny, nx), dtype=np.float64)
    weightmap_2d[rows_h, cols_h] = fit.weights

    # Exclude !inlier_mask ONLY during optimization & baseline normalization; preserve all finite cadences.
    inlier_cad_mask = np.zeros(n_cad, dtype=bool)
    inlier_cad_mask[act_idx[fit.inlier_mask]] = True
    norm_idx = fit.inlier_mask if np.any(fit.inlier_mask) else np.ones(act_idx.size, dtype=bool)

    mean_flux_norm = float(np.mean(fit.raw_flux[norm_idx]))
    if not np.isfinite(mean_flux_norm) or abs(mean_flux_norm) <= 1e-30:
        mean_flux_norm = 1.0
    norm_scale = mean_flux_norm if normalize else 1.0

    lc_flux = np.full(n_cad, np.nan, dtype=np.float64)
    lc_flux[act_idx] = fit.raw_flux / norm_scale

    shot_var_2d: np.ndarray | None = None
    if _is_photon_rate_unit(eff_flux_unit):
        shot_var_2d = _compute_detector_shot_var(
            tpf_obj,
            flux_view,
            aux["flux_bkg_view"],
            active_cad,
            rows_h,
            cols_h,
            bkgsub=aux["bkgsub"],
            dt_days=dt_days,
            flux_scale=flux_scale,
            bkg_scale=aux["flux_bkg_scale"],
            mean_halo_rate=np.mean(pixels_active, axis=1) if any_repaired else None,
        )

    bg_mask_2d = (aux["pq_2d"] & np.uint16(PixelQuality.BKG_USED)) != 0
    has_any_err = (
        aux["flux_err_view"] is not None
        or aux["smear_err_2d"] is not None
        or aux["bkg_cov"] is not None
        or aux["flux_bkg_err_view"] is not None
    )
    if has_any_err:
        lc_flux_err = compute_coherent_flux_err(
            weightmap_2d,
            flux_err=aux["flux_err_view"],
            flux=flux_view,
            smear_err=aux["smear_err_2d"],
            bkg_cov=aux["bkg_cov"],
            flux_bkg_err=aux["flux_bkg_err_view"],
            bg_mask=bg_mask_2d if np.any(bg_mask_2d) else None,
            shot_var=shot_var_2d,
            bkgsub=aux["bkgsub"],
            bkg_order=aux["bkg_order"],
            norm_factor=norm_scale,
            flux_scale=flux_scale,
            flux_err_scale=aux["flux_err_scale"],
            flux_bkg_err_scale=aux["flux_bkg_err_scale"],
            repairs=repairs.in_cube(rows_h, cols_h, act_idx, nx) if any_repaired else None,
        )
        lc_flux_err[~active_cad] = np.nan
    else:
        lc_flux_err = np.full(n_cad, np.nan, dtype=np.float64)

    cent_col, cent_row = _compute_weighted_centroids(
        flux_view,
        rows_h,
        cols_h,
        fit.weights,
        col_offset=float(_safe_tpf_attr(tpf_obj, "column", 0) or 0) if tpf_obj is not None else 0.0,
        row_offset=float(_safe_tpf_attr(tpf_obj, "row", 0) or 0) if tpf_obj is not None else 0.0,
        flux_scale=flux_scale,
        repaired_pixels=pixels_active if any_repaired else None,
        repaired_columns=np.flatnonzero(repaired_active) if any_repaired else None,
        repaired_cadences=act_idx[repaired_active] if any_repaired else None,
    )

    obj_label = (
        optim_cfg.objective
        if isinstance(optim_cfg.objective, str)
        else getattr(optim_cfg.objective, "__name__", "custom")
    )
    extra_meta: dict[str, Any] = {
        "WEIGHTMAP": weightmap_2d,
        "HALO_OBJ": str(obj_label)[:32],
        "HALO_LAG": int(optim_cfg.lag),
        "BKGSUB": bool(aux["bkgsub"]),
    }
    if aux["bkg_order"] is not None:
        extra_meta["BKG_ORD"] = int(aux["bkg_order"])
    if repairs is not None:
        extra_meta["NCRPIX"] = repairs.count
    eligibility = mask_res.eligibility
    if eligibility is not None:
        # Reported, never tuned to: what the masks removed and where the weight went.
        cards = dict(eligibility.header_cards())
        cards.update(
            weight_diagnostics(
                fit.weights,
                rows_h,
                cols_h,
                eligibility,
                mask_res.pixel_mask,
                np.mean(pixels_active, axis=1),
                lightcurve=lc_flux,
                pos_corr=(aux["pc1"], aux["pc2"]),
            )
        )
        extra_meta["ELIGIBILITY"] = cards
    extra_meta.update(_solver_meta(fit))
    if optim_cfg.compute_uncertainty and fit.weight_std is not None:
        werr_2d = (
            np.full((ny, nx), np.nan, dtype=np.float64)
            if np.all(np.isnan(fit.weight_std))
            else np.zeros((ny, nx), dtype=np.float64)
        )
        werr_2d[rows_h, cols_h] = fit.weight_std
        extra_meta["WEIGHTMAP_ERR"] = werr_2d

    if not normalize and eff_flux_unit is not None and eff_flux_unit != u.dimensionless_unscaled:
        flux_arg: np.ndarray | u.Quantity = u.Quantity(lc_flux, unit=eff_flux_unit)
        err_arg: np.ndarray | u.Quantity = u.Quantity(lc_flux_err, unit=eff_flux_unit)
    else:
        flux_arg = lc_flux
        err_arg = lc_flux_err

    return _construct_halo_lightcurve(
        tpf_obj,
        time_obj=time_obj,
        flux=flux_arg,
        flux_err=err_arg,
        inlier_mask=inlier_cad_mask,
        centroid_col=cent_col,
        centroid_row=cent_row,
        extra_meta=extra_meta,
        halo_quality=_halo_quality_flags(
            n_cad,
            input_ok=input_cad_ok,
            mask_res=mask_res,
            act_idx=act_idx,
            inlier_active=fit.inlier_mask,
            repaired_active=repaired_active,
        ),
    )


def plot_diagnostics(
    lc: lk.LightCurve,
    tpf: Any | None = None,
    *,
    save_path: str | os.PathLike[str] | None = None,
):
    """Plot a multi-panel diagnostic figure for an extracted halo light curve.

    Displays the median flux stamp (when ``tpf`` is supplied), the native
    ``(ny, nx)`` halo ``WEIGHTMAP`` with colour bar, the extracted light curve
    (highlighting ``sigclip`` outliers from ``lc['inlier_mask']``), and the
    Lomb-Scargle amplitude power spectrum.
    """
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    t_vals = np.asarray(lc.time.value, dtype=np.float64)
    f_raw = lc.flux.value if hasattr(lc.flux, "value") else np.asarray(lc.flux)
    f_vals = np.asarray(f_raw, dtype=np.float64)
    f_unit = getattr(lc.flux, "unit", None)
    unit_str = (
        f" ({f_unit})"
        if f_unit is not None and f_unit != u.dimensionless_unscaled
        else " (relative)"
    )

    wmap_raw = lc.meta.get("WEIGHTMAP")
    wmap_2d: np.ndarray | None = None
    n_splits = 1
    if wmap_raw is not None:
        wm_arr = np.asarray(wmap_raw, dtype=np.float64)
        if wm_arr.ndim == 3:
            n_splits = wm_arr.shape[0]
            wmap_2d = np.nanmean(wm_arr, axis=0)
        elif wm_arr.ndim == 2:
            wmap_2d = wm_arr

    has_tpf = tpf is not None
    if has_tpf:
        fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0), constrained_layout=True)
        ax_flux_map, ax_wmap, ax_lc, ax_pg = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    else:
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), constrained_layout=True)
        ax_flux_map = None
        ax_wmap, ax_lc, ax_pg = axes[0], axes[1], axes[2]

    if ax_flux_map is not None:
        tpf_flux = _raw_view(tpf.flux) if hasattr(tpf, "flux") else _raw_view(tpf)
        stride = max(1, tpf_flux.shape[0] // 256)
        med_img = np.nanmedian(np.asarray(tpf_flux[::stride], dtype=np.float64), axis=0)
        pos = np.isfinite(med_img) & (med_img > 0.0)
        log_img = np.where(pos, np.log10(np.where(pos, med_img, 1.0)), np.nan)
        cmap_f = mpl.colormaps["inferno"].with_extremes(bad="0.15")
        im_f = ax_flux_map.imshow(log_img, origin="lower", cmap=cmap_f, aspect="auto")
        fig.colorbar(im_f, ax=ax_flux_map, label=r"$\log_{10}$ Median Flux (e$^-$/s)")
        ax_flux_map.set_xlabel("Column (pix)")
        ax_flux_map.set_ylabel("Row (pix)")
        ax_flux_map.set_title("Median Stamp Flux")

    if wmap_2d is not None:
        pos_w = np.isfinite(wmap_2d) & (wmap_2d > 0.0)
        log_w = np.where(pos_w, np.log10(np.where(pos_w, wmap_2d, 1.0)), np.nan)
        cmap_w = mpl.colormaps["viridis"].with_extremes(bad="0.15")
        vmin_w: float | None = None
        vmax_w: float | None = None
        if np.any(pos_w):
            vmax_w = float(np.nanmax(log_w))
            vmin_w = max(float(np.nanmin(log_w)), vmax_w - 6.0)
        im_w = ax_wmap.imshow(
            log_w, origin="lower", cmap=cmap_w, aspect="auto", vmin=vmin_w, vmax=vmax_w
        )
        fig.colorbar(im_w, ax=ax_wmap, label=r"$\log_{10}$ Weight")
        title_w = "Halo Weightmap" if n_splits == 1 else f"Mean Halo Weightmap ({n_splits} splits)"
        ax_wmap.set_title(title_w)
    else:
        ax_wmap.text(0.5, 0.5, "No WEIGHTMAP", ha="center", va="center", transform=ax_wmap.transAxes)
        ax_wmap.set_title("Halo Weightmap")
    ax_wmap.set_xlabel("Column (pix)")
    ax_wmap.set_ylabel("Row (pix)")

    fin = np.isfinite(t_vals) & np.isfinite(f_vals)
    if "inlier_mask" in lc.colnames:
        inl = np.asarray(lc["inlier_mask"], dtype=bool)
        good = fin & inl
        clipped = fin & (~inl)
    else:
        good = fin
        clipped = np.zeros_like(fin, dtype=bool)

    if np.any(good):
        ax_lc.plot(t_vals[good], f_vals[good], ".", ms=2.5, alpha=0.8, label="Inliers")
    if np.any(clipped):
        ax_lc.plot(t_vals[clipped], f_vals[clipped], "x", color="tab:red", ms=4.5, label="Clipped (opt)")
        ax_lc.legend(loc="best", fontsize=8)
    ax_lc.set_xlabel(f"Time ({lc.time.format.upper()}, d)")
    ax_lc.set_ylabel(f"Flux{unit_str}")
    ax_lc.set_title(f"Halo Light Curve ({lc.meta.get('HALO_OBJ', 'tv')})")

    if np.sum(good) >= 8:
        t_g = t_vals[good]
        f_g = f_vals[good]
        med_g = float(np.median(f_g))
        rel_g = (f_g / med_g - 1.0) if abs(med_g) > 1e-30 else (f_g - med_g)
        span = max(float(t_g[-1] - t_g[0]), 1e-3)
        dt_g = float(np.median(np.diff(t_g)))
        f_nyq = 0.5 / max(dt_g, 1e-5)
        ls = LombScargle(t_g, rel_g, normalization="psd")
        spp = 2 if span * f_nyq > 5000.0 else 5
        freq, power = ls.autopower(
            minimum_frequency=1.0 / span,
            maximum_frequency=f_nyq,
            samples_per_peak=spp,
        )
        if freq.size > 1 and np.sum(power) > 0.0:
            df_muhz = float(np.mean(np.diff(freq * _DAY_TO_MUHZ)))
            psd = power * (float(np.std(rel_g * 1e6)) ** 2 / (float(np.sum(power)) * max(df_muhz, 1e-30)))
            ax_pg.plot(freq * _DAY_TO_MUHZ, psd, lw=0.8, color="0.3")
            ax_pg.set_yscale("log")
    ax_pg.set_xlabel(r"Frequency ($\mu$Hz)")
    ax_pg.set_ylabel(r"PSD (ppm$^2/\mu$Hz)")
    ax_pg.set_title("Lomb-Scargle Power Spectrum")

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
