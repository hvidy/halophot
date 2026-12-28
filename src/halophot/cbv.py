"""Cotrending basis vectors (CBVs) for removing shared systematics from halo light curves.

* :func:`build_ensemble_cbvs`: SVD basis from nearby same-module stars (e.g. a *K2* ensemble).
* :func:`load_tess_spoc_cbvs`: offline reader for *TESS* SPOC ``*-cbv.fits`` files.
* :func:`cotrend_lightcurve`: robust ridge fit of ``[1, V_1, ..., V_K]`` that subtracts
  only the CBV part, preserving the flux scale and astrophysical signal.

Example: ``cotrend_lightcurve(lc, load_tess_spoc_cbvs(path, cadenceno=lc.cadenceno.value))``.
"""

from __future__ import annotations

import contextlib
import os
import re
from typing import Any

import numpy as np
from astropy.io import fits

from ._warn import warn_user
from .observation import robust_sigma, typical_step

__all__ = ["build_ensemble_cbvs", "cotrend_lightcurve", "load_tess_spoc_cbvs"]


def build_ensemble_cbvs(flux_matrix: np.ndarray, *, n_components: int = 4) -> np.ndarray:
    """Build ``(K, N_cad)`` orthonormal CBVs from an ensemble of ``(N_stars, N_cad)`` light curves.

    Each star is divided by its median and standardized by ``1.4826 * MAD`` so
    that no single bright or noisy star dominates. Missing cadences are filled
    with the ensemble median at that cadence, each row is mean-centred (so the
    basis is orthogonal to a constant offset), and the top right singular vectors
    of the standardized matrix are returned (``K = min(n_components, rank)``).
    """
    flux = np.atleast_2d(np.asarray(flux_matrix, dtype=np.float64))
    if flux.ndim != 2 or int(n_components) < 1:
        raise ValueError(f"Need 2D (N_stars, N_cad) flux and n_components >= 1; got {flux.shape}.")

    rows = []
    for star in flux:
        med = np.nanmedian(star) if np.any(np.isfinite(star)) else np.nan
        rel = star / med - 1.0 if (np.isfinite(med) and med != 0.0) else np.full_like(star, np.nan)
        scale = robust_sigma(rel)
        if np.isfinite(scale) and scale > 0.0:
            rows.append((rel - np.nanmedian(rel)) / scale)
    if not rows:
        raise ValueError("No ensemble star has a finite median and non-zero robust scatter.")

    z = np.vstack(rows)
    has_any = np.any(np.isfinite(z), axis=0)
    cad_med = np.zeros(z.shape[1], dtype=np.float64)
    cad_med[has_any] = np.nanmedian(z[:, has_any], axis=0)
    z = np.where(np.isfinite(z), z, cad_med[None, :])
    z -= np.mean(z, axis=1, keepdims=True)

    # The rows of vt are the time series that the stars share, strongest first.
    _, s_vals, vt = np.linalg.svd(z, full_matrices=False)
    tol = s_vals[0] * max(z.shape) * np.finfo(np.float64).eps if s_vals.size else 0.0
    k_eff = min(int(n_components), int(np.sum(s_vals > tol)))
    basis = vt[:k_eff]  # Sign convention: the largest-magnitude entry of each vector is positive
    signs = np.sign(basis[np.arange(k_eff), np.argmax(np.abs(basis), axis=1)])
    return np.asarray(basis * np.where(signs == 0.0, 1.0, signs)[:, None], dtype=np.float64)


def _norm_label(text: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def _find_cbv_hdu(hdul: fits.HDUList, cbv_type: str) -> fits.BinTableHDU:
    """First binary table whose ``CBV_TYPE`` (or an ``EXTNAME`` segment) matches ``cbv_type``."""
    want = _norm_label(cbv_type)
    for hdu in hdul:
        ctype = hdu.header.get("CBV_TYPE")
        labels = {ctype} if ctype is not None else set(str(hdu.name).split("."))
        if isinstance(hdu, fits.BinTableHDU) and want in {_norm_label(lab) for lab in labels}:
            return hdu
    raise ValueError(f"No CBV extension with CBV_TYPE matching {cbv_type!r} was found.")


def _align_columns(native: np.ndarray, src_key: np.ndarray, dst_key: np.ndarray, tol: float) -> np.ndarray:
    """Map ``native[:, j]`` (keyed by ``src_key``) onto ``dst_key``, ``NaN`` where unmatched."""
    out = np.full((native.shape[0], dst_key.size), np.nan, dtype=np.float64)
    fin = np.flatnonzero(np.isfinite(src_key))
    if fin.size == 0:
        return out
    order = fin[np.argsort(src_key[fin], kind="stable")]
    sorted_key = src_key[order]
    pos = np.searchsorted(sorted_key, dst_key)
    right = np.clip(pos, 0, sorted_key.size - 1)
    left = np.clip(pos - 1, 0, sorted_key.size - 1)
    use_left = np.abs(dst_key - sorted_key[left]) <= np.abs(sorted_key[right] - dst_key)
    nearest = np.where(use_left, left, right)
    with np.errstate(invalid="ignore"):
        ok = np.abs(sorted_key[nearest] - dst_key) <= tol
    out[:, ok] = native[:, order[nearest[ok]]]
    return out


def _interp_columns(native: np.ndarray, src_time: np.ndarray, dst_time: np.ndarray) -> np.ndarray:
    """Linearly interpolate each finite CBV row onto ``dst_time`` across steps <= 1.5 cadences."""
    out = np.full((native.shape[0], dst_time.size), np.nan, dtype=np.float64)
    t_fin = np.sort(src_time[np.isfinite(src_time)])
    max_step = 1.5 * typical_step(t_fin, default=0.0)
    if max_step == 0.0:
        return out
    for k, row in enumerate(native):
        ok = np.isfinite(src_time) & np.isfinite(row)
        if np.sum(ok) < 2:
            continue
        order = np.argsort(src_time[ok], kind="stable")
        ts, vs = src_time[ok][order], row[ok][order]
        right = np.clip(np.searchsorted(ts, dst_time, side="right"), 1, ts.size - 1)
        left = right - 1
        with np.errstate(invalid="ignore"):
            exact = (dst_time == ts[left]) | (dst_time == ts[right])
            short = (ts[right] - ts[left] <= max_step) | exact
            inside = (dst_time >= ts[left]) & (dst_time <= ts[right]) & short
        frac = (dst_time[inside] - ts[left[inside]]) / (ts[right[inside]] - ts[left[inside]])
        out[k, inside] = vs[left[inside]] + frac * (vs[right[inside]] - vs[left[inside]])
    return out


def load_tess_spoc_cbvs(
    cbv_fits: str | os.PathLike[str] | fits.HDUList,
    *,
    cadenceno: np.ndarray | None = None,
    time_btjd: np.ndarray | None = None,
    n_components: int = 4,
    cbv_type: str = "SingleScale",
) -> np.ndarray:
    """Read ``VECTOR_1 .. VECTOR_K`` from a *TESS* SPOC CBV file, aligned onto target cadences.

    Cadences are matched exactly on ``cadenceno`` when given, otherwise to the
    nearest CBV ``TIME`` within half a cadence. If ``cadenceno`` matches no CBV
    cadence at all (e.g. a 2-min CBV file paired with a 20-s TPF) and
    ``time_btjd`` is given, each vector is instead interpolated linearly onto
    ``time_btjd`` across CBV steps of at most ``1.5`` median cadences.
    Unmatched or gapped (``GAP``) cadences are ``NaN``. With neither key the
    native ``(K, N_cbv)`` vectors are returned.

    Match by ``cadenceno`` whenever you can, because the two files use different
    clocks. A light curve's ``TIME`` is corrected to the solar-system barycentre,
    but the CBV file's ``TIME`` is spacecraft time (although its header says
    otherwise), up to about 500 s away. So ``time_btjd`` must hold **spacecraft
    times**, despite its name: ``TIME - TIMECORR``, with ``TIMECORR`` taken from
    the target pixel file (``halophot`` light curves do not keep it). Matching by
    ``time_btjd`` alone, when the file has ``CADENCENO``, gives a ``UserWarning``.
    """
    is_hdul = isinstance(cbv_fits, fits.HDUList)
    with contextlib.nullcontext(cbv_fits) if is_hdul else fits.open(cbv_fits, memmap=False) as hdul:
        data = _find_cbv_hdu(hdul, cbv_type).data
        names = {c.upper(): c for c in data.columns.names}
        k_eff = 0
        while k_eff < int(n_components) and f"VECTOR_{k_eff + 1}" in names:
            k_eff += 1
        if k_eff < 1:
            raise ValueError("CBV extension has no VECTOR_1 column (or n_components < 1).")
        native = np.vstack([np.asarray(data[names[f"VECTOR_{k}"]], dtype=np.float64) for k in range(1, k_eff + 1)])
        if "GAP" in names:
            native[:, np.asarray(data[names["GAP"]]).astype(bool)] = np.nan
        keys = {k: np.asarray(data[names[k]], dtype=np.float64) for k in ("CADENCENO", "TIME") if k in names}

    if cadenceno is not None and "CADENCENO" in keys:
        cad = np.asarray(cadenceno, dtype=np.float64)
        matched = np.isin(cad, keys["CADENCENO"][np.isfinite(keys["CADENCENO"])])
        if np.any(matched) or time_btjd is None or "TIME" not in keys:
            return _align_columns(native, keys["CADENCENO"], cad, tol=0.0)
        return _interp_columns(native, keys["TIME"], np.asarray(time_btjd, dtype=np.float64))
    if time_btjd is not None:
        if "CADENCENO" in keys:
            warn_user(
                "load_tess_spoc_cbvs is matching by time_btjd alone. The CBV file's TIME is "
                "spacecraft time, but a light curve's TIME is corrected to the solar-system "
                "barycentre (up to about 500 s away), so this can silently take the wrong rows. "
                "Pass cadenceno= (the light curve's cadence numbers) instead. If those are not in "
                "the file (such as 20-second data), also pass spacecraft times, TIME - TIMECORR, "
                "as time_btjd."
            )
        known = np.sort(keys["TIME"][np.isfinite(keys["TIME"])])
        half = 0.5 * typical_step(known, default=0.0)
        return _align_columns(native, keys["TIME"], np.asarray(time_btjd, dtype=np.float64), tol=half)
    return native


def _ridge_wls(x: np.ndarray, y: np.ndarray, w: np.ndarray, l2_reg: float) -> np.ndarray:
    """Weighted least squares with a ridge penalty on all but the intercept column.

    The penalty is ``l2_reg * mean(diag(X_cbv^T W X_cbv))``, so ``l2_reg`` is dimensionless.
    """
    xtw = x.T * w[None, :]
    gram = xtw @ x
    pen = np.zeros_like(gram)
    if x.shape[1] > 1:
        pen[1:, 1:] = np.eye(x.shape[1] - 1) * float(l2_reg) * float(np.mean(np.diag(gram)[1:]))
    try:
        return np.linalg.solve(gram + pen, xtw @ y)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(gram + pen, xtw @ y, rcond=None)[0]


def cotrend_lightcurve(
    lc: Any,
    cbvs: np.ndarray,
    *,
    l2_reg: float = 1e-3,
    sigma_clip: float = 4.0,
    n_iter: int = 3,
) -> Any:
    """Fit and subtract a CBV systematic from ``lc``, returning a corrected copy.

    The relative flux ``flux / median(flux)`` is fitted with ``[1, V_1, ..., V_K]``
    by ridge-regularized weighted least squares (weights ``1 / flux_err^2``),
    starting from ``lc["inlier_mask"]`` when present and clipping
    ``|resid| > sigma_clip * 1.4826 * MAD`` for ``n_iter`` rounds so eclipses and
    flares do not drag the fit; cadences excluded by ``inlier_mask`` stay out of
    every round. Only the zero-median CBV component is subtracted, and cadences
    where the CBVs are ``NaN`` (``GAP`` or unmatched) keep their flux
    uncorrected rather than becoming ``NaN``. The input flux is kept in
    ``raw_flux``; ``meta["CBV_COEFFS"]``, ``meta["CBV_NCOMP"]`` and
    ``meta["CBV_NGAP"]`` (finite cadences left uncorrected) record the fit.
    """
    flux = np.asarray(getattr(lc.flux, "value", lc.flux), dtype=np.float64)
    basis = np.atleast_2d(np.asarray(cbvs, dtype=np.float64))
    if basis.shape[1] != flux.size:
        raise ValueError(f"cbvs shape {basis.shape} does not match {flux.size} light-curve cadences.")
    k_eff = basis.shape[0]
    med_flux = float(np.nanmedian(flux))
    if not np.isfinite(med_flux) or med_flux == 0.0:
        raise ValueError("Light curve has no finite, non-zero median flux to cotrend.")
    y = flux / med_flux
    valid = np.isfinite(y) & np.all(np.isfinite(basis), axis=0)
    err = np.asarray(getattr(lc.flux_err, "value", lc.flux_err), dtype=np.float64) / abs(med_flux)
    good_err = valid & np.isfinite(err) & (err > 0.0)
    w = np.ones(flux.size, dtype=np.float64)
    if np.any(good_err):
        w[good_err] = err[good_err] ** -2.0
        w[~good_err] = np.median(w[good_err])

    mask = valid
    if "inlier_mask" in getattr(lc, "colnames", []):
        mask = valid & np.asarray(lc["inlier_mask"], dtype=bool)
    mask = mask if np.sum(mask) > k_eff + 1 else valid
    if np.sum(mask) <= k_eff + 1:
        raise ValueError("Too few valid cadences to fit the CBVs.")
    base_mask = mask.copy()  # inlier_mask exclusions persist through every clipping round
    design = np.column_stack([np.ones(flux.size), np.where(valid[None, :], basis, 0.0).T])
    beta = _ridge_wls(design[mask], y[mask], w[mask], l2_reg)
    for _ in range(int(n_iter)):
        resid = y - design @ beta
        scale, centre = robust_sigma(resid[mask]), np.median(resid[mask])
        new_mask = base_mask & (np.abs(resid - centre) <= sigma_clip * scale)
        if not np.isfinite(scale) or scale <= 0.0 or np.sum(new_mask) <= k_eff + 1:
            break
        mask = new_mask
        beta = _ridge_wls(design[mask], y[mask], w[mask], l2_reg)

    beta_cbv = beta[1:]
    basis_ok = np.all(np.isfinite(basis), axis=0)
    systematic = np.where(basis_ok[None, :], basis, 0.0).T @ beta_cbv
    # Remove only the shape of the systematic, not the level of the flux.
    systematic -= np.median(systematic[valid])
    systematic[~basis_ok] = 0.0  # CBV gaps: leave the flux uncorrected rather than NaN
    lc_out = lc.copy()
    lc_out["raw_flux"] = lc.flux.copy()
    lc_out.flux = lc.flux - med_flux * systematic * getattr(lc.flux, "unit", 1.0)
    lc_out.meta["CBV_COEFFS"] = beta_cbv.tolist()
    lc_out.meta["CBV_NCOMP"] = int(k_eff)
    lc_out.meta["CBV_NGAP"] = int(np.sum(~basis_ok & np.isfinite(flux)))
    return lc_out
