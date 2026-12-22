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
from .cosmic_rays import FAST_CADENCE_DAYS, PixelRepairs, repair_cosmic_rays
from .eligibility import weight_diagnostics
from .masking import MaskConfig, build_halo_masks
from .noise import column_orthogonal_smear_weights, compute_coherent_flux_err
from .observation import KEPLER_SAT_RATE_E_PER_S, TESS_SAT_RATE_E_PER_S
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
from .tpf import (
    column_unit,
    estimate_target_mag,
    extension_unit,
    integration_seconds,
    is_integrated_unit,
    median_time,
    rate_unit,
    tpf_attribute,
    tpf_wcs,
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
    q_raw = tpf_attribute(tpf_obj, "quality")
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
        integration_seconds(tpf_obj, dt_days)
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
        str(tpf_attribute(tpf_obj, "mission", "") or "").upper() if tpf_obj is not None else ""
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

    mission_upper = str(tpf_attribute(tpf, "mission", "") or "").upper()
    common_keys: dict[str, Any] = {
        "centroid_col": centroid_col,
        "centroid_row": centroid_row,
        "quality": tpf_attribute(tpf, "quality"),
        "cadenceno": tpf_attribute(tpf, "cadenceno"),
        "ra": tpf_attribute(tpf, "ra"),
        "dec": tpf_attribute(tpf, "dec"),
        "label": getattr(tpf, "get_keyword", lambda k: None)("OBJECT"),
        "targetid": tpf_attribute(tpf, "targetid"),
        "mission": tpf_attribute(tpf, "mission"),
        "meta": base_meta,
    }

    if isinstance(tpf, TessTargetPixelFile) or mission_upper == "TESS":
        lc = HaloTessLightCurve(
            time=time_obj,
            flux=flux,
            flux_err=flux_err,
            sector=tpf_attribute(tpf, "sector"),
            camera=tpf_attribute(tpf, "camera"),
            ccd=tpf_attribute(tpf, "ccd"),
            **common_keys,
        )
    elif isinstance(tpf, KeplerTargetPixelFile) or mission_upper in ("KEPLER", "K2"):
        lc = HaloKeplerLightCurve(
            time=time_obj,
            flux=flux,
            flux_err=flux_err,
            channel=tpf_attribute(tpf, "channel"),
            campaign=tpf_attribute(tpf, "campaign"),
            quarter=tpf_attribute(tpf, "quarter"),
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

    pc1_val = tpf_attribute(tpf, "pos_corr1")
    pc2_val = tpf_attribute(tpf, "pos_corr2")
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
        pc1_attr = tpf_attribute(tpf_obj, "pos_corr1")
        pc2_attr = tpf_attribute(tpf_obj, "pos_corr2")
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
            str(tpf_attribute(tpf_obj, "mission", "") or "").upper()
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
        fb_attr_split = tpf_attribute(tpf_obj, "flux_bkg") if tpf_obj is not None else None
        if tpf_obj is not None and fb_attr_split is not None:
            fb_cand_split = _raw_view(fb_attr_split)
            fb_unit = column_unit(
                tpf_obj, "FLUX_BKG", getattr(fb_attr_split, "unit", flux_unit_raw)
            )
            if convert_counts and is_integrated_unit(fb_unit):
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
    fe_attr = tpf_attribute(tpf_obj, "flux_err") if tpf_obj is not None else None
    if tpf_obj is not None and fe_attr is not None:
        fe_cand = _raw_view(fe_attr)
        fe_unit = column_unit(
            tpf_obj, "FLUX_ERR", getattr(fe_attr, "unit", flux_unit_raw)
        )
        if convert_counts and is_integrated_unit(fe_unit):
            flux_err_scale = 1.0 / exp_sec
        if np.any(np.isfinite(fe_cand) & (fe_cand > 0.0)):
            flux_err_view = fe_cand
    elif flux_err is not None:
        fe_cand = _raw_view(flux_err)
        if np.any(np.isfinite(fe_cand) & (fe_cand > 0.0)):
            flux_err_view = fe_cand

    flux_bkg_view: np.ndarray | None = None
    flux_bkg_scale = 1.0
    fb_attr = tpf_attribute(tpf_obj, "flux_bkg") if tpf_obj is not None else None
    if tpf_obj is not None and fb_attr is not None:
        fb_cand = _raw_view(fb_attr)
        fb_unit = column_unit(
            tpf_obj, "FLUX_BKG", getattr(fb_attr, "unit", flux_unit_raw)
        )
        if convert_counts and is_integrated_unit(fb_unit):
            flux_bkg_scale = 1.0 / exp_sec
        if np.any(np.isfinite(fb_cand) & (fb_cand != 0.0)):
            flux_bkg_view = fb_cand

    flux_bkg_err_view: np.ndarray | None = None
    flux_bkg_err_scale = 1.0
    fbe_attr = tpf_attribute(tpf_obj, "flux_bkg_err") if tpf_obj is not None else None
    if tpf_obj is not None and fbe_attr is not None:
        fbe_cand = _raw_view(fbe_attr)
        fbe_unit = column_unit(
            tpf_obj, "FLUX_BKG_ERR", getattr(fbe_attr, "unit", flux_unit_raw)
        )
        if convert_counts and is_integrated_unit(fbe_unit):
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
        se_unit = column_unit(tpf_obj, "SMEAR_ERR", flux_unit_raw)
        if is_integrated_unit(se_unit):
            smear_err_2d = smear_err_2d / exp_sec
    bkg_cov = read_bkg_covariance(tpf_obj, quality_mask=True)
    if convert_counts and bkg_cov is not None:
        chol_unit = column_unit(
            tpf_obj, "BKG_CHOL", extension_unit(tpf_obj, "BKG_CHOL", flux_unit_raw)
        )
        if is_integrated_unit(chol_unit):
            bkg_cov = BkgCovariance(chol=bkg_cov.chol / exp_sec, basis=bkg_cov.basis)

    pc1_aux = tpf_attribute(tpf_obj, "pos_corr1")
    pc2_aux = tpf_attribute(tpf_obj, "pos_corr2")
    pc1 = _raw_view(pc1_aux) if pc1_aux is not None else None
    pc2 = _raw_view(pc2_aux) if pc2_aux is not None else None
    ra_aux = tpf_attribute(tpf_obj, "ra")
    dec_aux = tpf_attribute(tpf_obj, "dec")
    tgt_coord = (
        (float(ra_aux), float(dec_aux))
        if ra_aux is not None and dec_aux is not None
        else None
    )
    mission_aux = tpf_attribute(tpf_obj, "mission")
    resolved_tmag = (
        mask_cfg.target_mag
        if mask_cfg.target_mag is not None
        else estimate_target_mag(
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
        "wcs_obj": tpf_wcs(tpf_obj),
        "obs_time_obj": median_time(tpf_obj),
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
            and (0.0 < dt_days <= FAST_CADENCE_DAYS or crmiten is False)
        ):
            repairs = repair_cosmic_rays(pixels_active, times_active, dt_days)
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
            and (0.0 < dt_days <= FAST_CADENCE_DAYS or crmiten is False)
        ):
            repairs = repair_cosmic_rays(pixels_active, times_active, dt_days)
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
        col_offset=float(tpf_attribute(tpf_obj, "column", 0) or 0) if tpf_obj is not None else 0.0,
        row_offset=float(tpf_attribute(tpf_obj, "row", 0) or 0) if tpf_obj is not None else 0.0,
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
        column_unit(tpf_obj, "FLUX", flux_unit_attr)
        if tpf_obj is not None
        else flux_unit_attr
    )
    convert_counts = is_integrated_unit(flux_unit_raw)
    exp_sec = integration_seconds(tpf_obj, dt_days) if (convert_counts and tpf_obj is not None) else 1.0
    flux_scale = (1.0 / exp_sec) if convert_counts else 1.0
    eff_flux_unit = rate_unit(flux_unit_raw) if convert_counts else flux_unit_attr

    if mask_cfg.superpixels != "none":
        mission_pre = tpf_attribute(tpf_obj, "mission") if tpf_obj is not None else None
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
        and (0.0 < dt_days <= FAST_CADENCE_DAYS or crmiten is False)
    ):
        repairs = repair_cosmic_rays(pixels_active, times_active, dt_days)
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
        col_offset=float(tpf_attribute(tpf_obj, "column", 0) or 0) if tpf_obj is not None else 0.0,
        row_offset=float(tpf_attribute(tpf_obj, "row", 0) or 0) if tpf_obj is not None else 0.0,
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
