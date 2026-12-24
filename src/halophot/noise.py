"""Uncertainty of the light curve, from the uncertainties of its pixels.

The light curve is a weighted sum of pixels. Three kinds of error enter it:

* *pixel noise* is independent from pixel to pixel, so its variances add;
* the *smear correction* has one error per column, shared by every pixel of that column;
* the *background model* has a few coefficients, shared by every pixel of the stamp.

The pixels' ``FLUX_ERR`` contains all three. The shared parts are taken out of it, and each
part is then summed in its own way (:func:`light_curve_error`). The pixels that the
background was fitted to need extra care: their noise enters the light curve a second time,
through the background (:class:`_BackgroundFit`).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from ._contract import BkgCovariance
from .cosmic_rays import PixelRepairs
from .observation import GAUSS_MAD, Cube

#: Cadences handled at once. Changing it can change results in the last digit.
BLOCK: int = 8192
_FLOAT32_EPS = float(np.finfo(np.float32).eps)


def blocks(n: int) -> Iterator[slice]:
    """Successive slices of at most :data:`BLOCK` out of ``n``."""
    for start in range(0, n, BLOCK):
        yield slice(start, min(start + BLOCK, n))


def _finite_or_zero(values: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(values), values, 0.0)


@dataclass(frozen=True)
class NoiseData:
    """The uncertainties that came with one stamp (``None``: not in the file)."""

    n_cadences: int
    #: Total error of every pixel, and the fluxes themselves.
    flux_err: Cube | None = None
    flux: Cube | None = None
    #: ``(cadence, column)`` error of the smear correction.
    smear_err: np.ndarray | None = None
    #: Covariance of the background coefficients, or else a background error per pixel.
    background_cov: BkgCovariance | None = None
    background_err: Cube | None = None
    #: Pixels that the background was fitted to.
    background_pixels: np.ndarray | None = None
    #: Order of the polynomial background.
    background_order: int | None = None
    #: Shot noise of each pixel (or cadence and pixel), as a variance. Used only where the
    #: pixel's own noise is lost in rounding (see ``_random_variance``).
    shot_var: np.ndarray | None = None

    def shot_var_at(self, where: slice, rows: np.ndarray, cols: np.ndarray) -> np.ndarray | None:
        """The shot variance of some pixels, for a block of cadences."""
        if self.shot_var is None:
            return None
        if self.shot_var.ndim == 2:
            return self.shot_var[rows, cols][None, :]
        return self.shot_var[where, rows, cols]


def noise_data(
    *,
    flux_err: Cube | None = None,
    flux: Cube | None = None,
    smear_err: np.ndarray | None = None,
    background_cov: BkgCovariance | None = None,
    background_err: Cube | None = None,
    background_pixels: np.ndarray | None = None,
    background_order: int | None = None,
    shot_var: np.ndarray | None = None,
    background_subtracted: bool = True,
) -> NoiseData:
    """Collect the uncertainties; background errors count only if a background was subtracted."""
    chol = None if background_cov is None else np.asarray(background_cov.chol)
    given = [x for x in (flux_err, smear_err, chol, background_err) if x is not None]
    if not given:
        raise ValueError("At least one per-cadence uncertainty array must be provided.")
    if not background_subtracted:
        flux = background_cov = background_err = background_order = None
    if background_cov is not None:
        background_cov = BkgCovariance(
            chol=np.ascontiguousarray(background_cov.chol, dtype=np.float64),
            basis=np.ascontiguousarray(background_cov.basis, dtype=np.float64),
        )
    return NoiseData(
        n_cadences=int(given[0].shape[0]),
        flux_err=flux_err,
        flux=flux,
        smear_err=None
        if smear_err is None
        else np.ascontiguousarray(smear_err, dtype=np.float64),
        background_cov=background_cov,
        background_err=background_err,
        background_pixels=None
        if background_pixels is None
        else np.asarray(background_pixels, dtype=bool),
        background_order=background_order,
        shot_var=None if shot_var is None else np.asarray(shot_var, dtype=np.float64),
    )


def _check_shapes(noise: NoiseData, stamp: tuple[int, int]) -> None:
    """Raise ``ValueError`` if an array does not fit a weight map of shape ``stamp``."""
    cube = (noise.n_cadences, *stamp)
    expected: dict[str, tuple[Any, tuple[tuple[int, ...], ...]]] = {
        "flux_err": (noise.flux_err, (cube,)),
        "flux": (noise.flux, (cube,)),
        "smear_err": (noise.smear_err, ((noise.n_cadences, stamp[1]),)),
        "flux_bkg_err": (noise.background_err, (cube,)),
        "bg_mask": (noise.background_pixels, (stamp,)),
        "shot_var": (noise.shot_var, (stamp, cube)),
    }
    for name, (array, shapes) in expected.items():
        if array is not None and array.shape not in shapes:
            wanted = " or ".join(str(shape) for shape in shapes)
            raise ValueError(f"{name} shape {array.shape} does not match {wanted}.")
    cov = noise.background_cov
    if cov is not None and (
        cov.chol.shape[0] != noise.n_cadences or cov.basis.shape[1:] != tuple(stamp)
    ):
        raise ValueError(
            f"bkg_cov shapes are inconsistent with {cube}: "
            f"chol={cov.chol.shape}, basis={cov.basis.shape}."
        )


# --------------------------------------------------------------------------- pixel noise


def _random_variance(
    total_sq: np.ndarray,
    background_sq: np.ndarray | float,
    smear_sq: np.ndarray | float,
    shot_var: np.ndarray | None,
) -> np.ndarray:
    """The independent part of the squared ``FLUX_ERR``: the rest after the shared parts.

    ``FLUX_ERR`` is stored in ``float32``, so where the shared parts make up almost all of
    it the difference is rounding error. There the detector's shot noise is used instead.
    """
    # FLUX_ERR^2 = own noise^2 + background^2 + smear^2. Below the rounding error of FLUX_ERR^2 the
    # difference means nothing.
    rest = np.maximum(total_sq - background_sq, 0.0) - smear_sq
    subtracted = (smear_sq > 0.0) | (np.isfinite(background_sq) & (background_sq > 0.0))
    rounding = np.where(
        subtracted & np.isfinite(total_sq) & (total_sq > 0.0), 0.5 * _FLOAT32_EPS * total_sq, 0.0
    )
    variance = np.maximum(rest, rounding)
    if shot_var is not None:
        shot_var = np.where(np.isfinite(shot_var) & (shot_var > 0.0), shot_var, 0.0)
        lost = subtracted & (rest <= 4.0 * rounding)
        variance = np.where(lost, np.maximum(rounding, shot_var), variance)
    return variance


def _background_variance(chol: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """``(cadence, pixel)`` variance of the background model at the pixels of ``basis``."""
    # The coefficients have covariance L L^T (L = chol), so the variance at a pixel is |L^T phi|^2.
    return np.sum(np.square(np.einsum("tqp,qm->tpm", chol, basis)), axis=1)


def _pixel_term(
    noise: NoiseData,
    rows: np.ndarray,
    cols: np.ndarray,
    weights: np.ndarray,
    repairs: PixelRepairs | None,
) -> np.ndarray:
    """Variance of the light curve from pixel noise.

    A sample that was repaired is a weighted sum of its two neighbours in time, so it has the
    weighted sum of their variances instead of its own.
    """
    assert noise.flux_err is not None
    cov, weights_sq = noise.background_cov, np.square(weights)
    basis = None if cov is None else cov.basis[:, rows, cols]
    term = np.zeros(noise.n_cadences)
    if repairs is not None:
        # The variance at each repaired sample, and at the two cadences it was made from.
        cadences = (repairs.cadence, repairs.src_a, repairs.src_b)
        variances = np.full((3, repairs.count), np.nan)

    for where in blocks(noise.n_cadences):
        flux_err = noise.flux_err.read(where, rows, cols)
        smear_sq: np.ndarray | float = 0.0
        if noise.smear_err is not None:
            smear_sq = _finite_or_zero(np.square(noise.smear_err[where][:, cols]))
        background_sq: np.ndarray | float = 0.0
        if cov is not None:
            background_sq = _background_variance(cov.chol[where], basis)
            background_sq = np.where(_no_fit(cov.chol[where])[:, None], np.nan, background_sq)
        elif noise.background_err is not None:
            background_err = noise.background_err.read(where, rows, cols)
            background_sq = np.where(np.isfinite(background_err), np.square(background_err), 0.0)

        shot_var = noise.shot_var_at(where, rows, cols)
        variance = _random_variance(np.square(flux_err), background_sq, smear_sq, shot_var)
        block = variance @ weights_sq
        unknown = np.any(~np.isfinite(flux_err), axis=1)
        if cov is not None:
            unknown |= np.any(~np.isfinite(background_sq), axis=1)
        block[unknown] = np.nan
        term[where] = block
        if repairs is not None:
            for k, cadence in enumerate(cadences):
                here = np.flatnonzero((cadence >= where.start) & (cadence < where.stop))
                variances[k, here] = variance[cadence[here] - where.start, repairs.pixel[here]]

    if repairs is not None:
        struck, before, after = variances
        # Var(a x + b y) = a^2 Var(x) + b^2 Var(y): two cadences have independent noise.
        repaired = np.square(repairs.coef_a) * before + np.square(repairs.coef_b) * after
        usable = np.isfinite(repaired) & np.isfinite(struck)
        change = np.where(usable, (repaired - struck) * weights_sq[repairs.pixel], 0.0)
        np.add.at(term, repairs.cadence, change)
    return term


# ------------------------------------------------------------------------- background fit


def _no_fit(chol: np.ndarray) -> np.ndarray:
    """Cadences without a background covariance."""
    return np.all(np.isnan(chol), axis=(1, 2))


def _compute_bg_irls_weights(
    fe_bg: np.ndarray,
    bkg_bg_sq_clean: np.ndarray,
    se_bg_sq_clean: np.ndarray,
    nan_chol: np.ndarray,
    *,
    flux_bg: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The weights that the background fit gave each pixel, worked out again from the data.

    The fit is an iteratively reweighted least squares (IRLS) with Tukey's biweight, which
    ignores outliers beyond 4.685 sigma. Returns ``(w * rho'', rho'', w * psi, psi)``, where
    ``w`` is the inverse variance, ``psi`` the biweight, and ``rho''`` its response to a small
    change of the flux.
    """
    valid = np.isfinite(fe_bg) & (fe_bg > 0.0) & (~nan_chol[:, None])
    total_sq = np.square(fe_bg)
    rounding = np.where(
        (bkg_bg_sq_clean > 0.0) & np.isfinite(total_sq) & (total_sq > 0.0),
        0.5 * _FLOAT32_EPS * total_sq,
        0.0,
    )
    variance = np.maximum(
        total_sq - bkg_bg_sq_clean,
        np.maximum(se_bg_sq_clean, np.maximum(rounding, 1e-12)),
    )
    weight = np.where(valid, 1.0 / variance, 0.0)
    if flux_bg is None:
        ones = np.ones_like(weight)
        return weight * ones, ones, weight * ones, ones

    usable = valid & np.isfinite(flux_bg)
    # Residuals in units of their error. If they scatter more than 1, the errors were too small and
    # the limit for outliers grows with the scatter.
    z = np.where(usable, flux_bg / np.sqrt(variance), np.nan)
    scatter = np.ones((fe_bg.shape[0], 1), dtype=np.float64)
    has_z = np.any(np.isfinite(z), axis=1)
    if np.any(has_z):
        centre = np.nanmedian(z[has_z], axis=1, keepdims=True)
        mad = GAUSS_MAD * np.nanmedian(np.abs(z[has_z] - centre), axis=1, keepdims=True)
        scatter[has_z] = np.maximum(1.0, mad)
    distance = np.where(usable, np.abs(z) / (4.685 * scatter), 0.0)
    # Tukey's biweight psi = (1 - q)^2, and rho'' = d(r psi)/dr = (1 - q)(1 - 5 q).
    q, inside = np.square(distance), distance < 1.0
    otherwise = np.where(~np.isfinite(flux_bg), 0.0, 1.0)
    psi = np.where(usable, np.where(inside, np.square(1.0 - q), 0.0), otherwise)
    rho2 = np.where(usable, np.where(inside, (1.0 - q) * (1.0 - 5.0 * q), 0.0), otherwise)
    return weight * rho2, rho2, weight * psi, psi


class _FitBlock(NamedTuple):
    """The background fit in a block of cadences. ``m`` runs over the fitted pixels."""

    #: ``(t, p)``: ``G^-1 phi_w``, how the light curve responds to each coefficient's data.
    response: np.ndarray
    #: ``(t, m)`` weights in the fit, and the ``rho''`` factor in them.
    weights: np.ndarray
    robust: np.ndarray
    #: Cadences where the weighted fit could be solved.
    solved: np.ndarray
    #: Cadences without a fit.
    missing: np.ndarray
    #: ``(t, m)`` total error, and the shared variances in it.
    flux_err: np.ndarray
    background_sq: np.ndarray
    smear_sq: np.ndarray


class _BackgroundFit:
    """How noise in the fitted background pixels reaches the light curve.

    The background is ``sum_p c_p phi_p``. Subtracting it takes ``phi_w = sum_i w_i phi_i``
    of each coefficient out of the light curve. The coefficients come from a weighted least
    squares fit with normal matrix ``G``, so a change ``d`` in fitted pixel ``m`` changes the
    light curve by ``-W_m (phi_m . G^-1 phi_w) d``.
    """

    def __init__(self, noise: NoiseData, phi_w: np.ndarray) -> None:
        assert noise.background_cov is not None and noise.background_pixels is not None
        self.noise, self.phi_w = noise, phi_w
        self.chol = noise.background_cov.chol
        self.rows, self.cols = np.where(noise.background_pixels)
        self.basis = noise.background_cov.basis[:, self.rows, self.cols]
        #: The response of a fit without weights, for cadences where the weights are no use.
        self.unweighted: np.ndarray | None = None
        gram = self.basis @ self.basis.T
        values, vectors = np.linalg.eigh(0.5 * (gram + gram.T))
        largest = float(values[-1]) if values.size > 0 else 0.0
        if largest > 0.0 and np.all(values > 1e-12 * largest):
            self.unweighted = vectors @ ((vectors.T @ phi_w) / values)

    def _solve(self, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``G^-1 phi_w`` in every cadence, and whether ``G`` had full rank."""
        gram = np.einsum("pm,tm,qm->tpq", self.basis, weights, self.basis)
        values, vectors = np.linalg.eigh(0.5 * (gram + np.swapaxes(gram, -1, -2)))
        largest = np.max(values, axis=-1, keepdims=True)
        keep = values > np.maximum(1e-12 * largest, 0.0)
        # Pseudo-inverse: leave out the directions that the pixels do not constrain.
        inverse = np.where((largest > 0.0) & keep, 1.0 / np.where(keep, values, 1.0), 0.0)
        full_rank = (largest[:, 0] > 0.0) & np.all(keep, axis=-1)
        response = np.einsum("tpi,ti,tqi,q->tp", vectors, inverse, vectors, self.phi_w)
        return response, full_rank

    def block(self, where: slice) -> _FitBlock:
        """Repeat the last step of the fit in the cadences ``where``."""
        noise, rows, cols = self.noise, self.rows, self.cols
        assert noise.flux_err is not None
        missing = _no_fit(self.chol[where])
        flux_err = noise.flux_err.read(where, rows, cols)
        flux = None if noise.flux is None else noise.flux.read(where, rows, cols)
        if noise.smear_err is None:
            smear_sq = np.zeros_like(flux_err)
        else:
            smear_sq = _finite_or_zero(np.square(noise.smear_err[where][:, cols]))
        background_sq = _finite_or_zero(_background_variance(self.chol[where], self.basis))
        w_rho2, rho2, w_psi, _ = _compute_bg_irls_weights(
            flux_err, background_sq, smear_sq, missing, flux_bg=flux
        )
        # rho'' is the exact response. It can be negative for outliers, and where that spoils
        # the normal matrix the biweight itself is used.
        exact, exact_ok = self._solve(w_rho2)
        secant, secant_ok = self._solve(w_psi)
        return _FitBlock(
            response=np.where(exact_ok[:, None], exact, secant),
            weights=np.where(exact_ok[:, None], w_rho2, w_psi),
            robust=rho2,
            solved=exact_ok | secant_ok,
            missing=missing,
            flux_err=flux_err,
            background_sq=background_sq,
            smear_sq=smear_sq,
        )


# --------------------------------------------------------------------------------- smear


def column_orthogonal_smear_weights(
    col_weights: np.ndarray,
    bkg_order: int | None,
    *,
    valid_cols: np.ndarray | None = None,
) -> np.ndarray:
    """Remove from ``col_weights`` the part that a polynomial background absorbs.

    A smear error that varies smoothly from column to column is taken out by the background
    fit. Returns the residual of ``col_weights`` after a least squares fit of Chebyshev
    polynomials up to order ``bkg_order``. Columns outside ``valid_cols`` are left out of the
    fit and returned unchanged.
    """
    g = np.asarray(col_weights, dtype=np.float64)
    if g.ndim != 1:
        raise ValueError(f"col_weights must be 1D (nx,), got shape {g.shape}.")
    nx, out = g.shape[0], g.copy()
    if bkg_order is None or bkg_order < 0 or nx == 0:
        return out
    use = np.ones(nx, dtype=bool) if valid_cols is None else np.asarray(valid_cols, dtype=bool)
    if use.shape != (nx,):
        raise ValueError(f"valid_cols shape {use.shape} does not match ({nx},).")
    n_use = int(np.count_nonzero(use))
    if n_use == 0:
        return out
    if bkg_order >= n_use - 1:
        out[use] = 0.0
        return out
    x = np.linspace(-1.0, 1.0, nx, dtype=np.float64)[use]
    q, _ = np.linalg.qr(np.polynomial.chebyshev.chebvander(x, int(bkg_order)), mode="reduced")
    out[use] = g[use] - q @ (q.T @ g[use])
    return out


def _columns_with_smear_err(smear_err: np.ndarray) -> np.ndarray:
    """Columns whose smear error is finite whenever any is, else those finite at least once."""
    finite = np.isfinite(smear_err)
    measured = np.any(finite, axis=1)
    if np.any(measured):
        always = np.all(finite[measured], axis=0)
        if np.any(always):
            return always
    return np.any(finite, axis=0)


def _unabsorbed_smear_weights(noise: NoiseData, weight: np.ndarray) -> np.ndarray:
    """The ``weight`` per column, less the smooth part that a polynomial background takes out."""
    assert noise.smear_err is not None
    return column_orthogonal_smear_weights(
        weight, noise.background_order, valid_cols=_columns_with_smear_err(noise.smear_err)
    )


def _smear_without_fit(noise: NoiseData, weightmap: np.ndarray) -> np.ndarray:
    """Variance from the smear correction: one error per column, times the weight in it.

    For when there is no background fit to say how much of a smear error it absorbs. That part
    is then estimated with :func:`column_orthogonal_smear_weights`.
    """
    smear_err = noise.smear_err
    assert smear_err is not None
    unabsorbed = _unabsorbed_smear_weights(noise, np.sum(weightmap, axis=0))
    used = np.abs(unabsorbed) > 0.0
    term = np.square(smear_err[:, used]) @ np.square(unabsorbed[used])
    term[np.any(~np.isfinite(smear_err[:, used]), axis=1)] = np.nan
    return term


class _SmearWithFit:
    """The smear term when the background is fitted, which absorbs part of each smear error."""

    def __init__(self, noise: NoiseData, weightmap: np.ndarray, fit: _BackgroundFit) -> None:
        assert noise.smear_err is not None
        self.smear_err, self.fit = noise.smear_err, fit
        self.weight = np.sum(weightmap, axis=0)  # per column
        # (m, column): 1 where fitted pixel m lies in the column.
        self.in_column = np.zeros((fit.cols.size, self.weight.size))
        self.in_column[np.arange(fit.cols.size), fit.cols] = 1.0
        # What the fit leaves of the weights, estimated without the outlier rejection. It is
        # used where the fit of a cadence cannot be repeated.
        if fit.unweighted is None:
            self.unabsorbed = _unabsorbed_smear_weights(noise, self.weight)
        else:
            self.unabsorbed = self.weight - fit.unweighted @ (fit.basis @ self.in_column)

    def block(self, where: slice, at: _FitBlock | None) -> np.ndarray:
        """Variance in the cadences ``where``; ``at`` is ``None`` without ``FLUX_ERR``."""
        err = self.smear_err[where]
        if at is None:
            sensitivity = np.broadcast_to(self.unabsorbed[None, :], err.shape)
            missing = _no_fit(self.fit.chol[where])
        else:
            missing = at.missing
            # An error in one column reaches the light curve through the weight in that column, less
            # what the background fit absorbs.
            data = np.einsum("pm,tm,mc->tpc", self.fit.basis, at.weights, self.in_column)
            sensitivity = self.weight[None, :] - np.einsum("tp,tpc->tc", at.response, data)
            sensitivity = np.where(at.solved[:, None], sensitivity, self.unabsorbed[None, :])
        used, known = np.abs(sensitivity) > 0.0, np.isfinite(err)
        err_sq = np.where(used & known, np.square(err), 0.0)
        term = np.sum(np.square(sensitivity) * err_sq, axis=1)
        term[np.any(used & ~known, axis=1) | missing] = np.nan
        return term


# ---------------------------------------------------------------------------- background


class _Overlap:
    """Twice the covariance between pixel noise and background, for pixels that are in both.

    A pixel that has weight and was also used in the background fit is partly subtracted
    from itself.
    """

    def __init__(
        self,
        noise: NoiseData,
        fit: _BackgroundFit,
        rows: np.ndarray,
        cols: np.ndarray,
        weights: np.ndarray,
    ) -> None:
        assert noise.background_cov is not None and noise.background_pixels is not None
        number = np.full(noise.background_pixels.shape, -1, dtype=np.intp)
        number[fit.rows, fit.cols] = np.arange(fit.rows.size, dtype=np.intp)
        in_both = number[rows, cols] >= 0
        self.noise = noise
        # m: where these pixels come among the fitted ones.
        self.m, self.weights = number[rows, cols][in_both], weights[in_both]
        self.rows, self.cols = rows[in_both], cols[in_both]
        self.basis = noise.background_cov.basis[:, rows, cols][:, in_both]
        self.unweighted = None if fit.unweighted is None else fit.unweighted @ self.basis

    def block(self, where: slice, at: _FitBlock) -> np.ndarray:
        """The term in the cadences ``where``."""
        # Cov = sum_m w_m sigma_m^2 W_m (phi_m . G^-1 phi_w), over the pixels m that are in both.
        m, weights = self.m, self.weights[None, :]
        variance = _random_variance(
            np.square(at.flux_err[:, m]),
            at.background_sq[:, m],
            at.smear_sq[:, m],
            self.noise.shot_var_at(where, self.rows, self.cols),
        )
        term = np.sum(weights * variance * at.weights[:, m] * (at.response @ self.basis), axis=1)
        fallback = np.zeros(term.size)
        if self.unweighted is not None:
            unweighted = self.unweighted[None, :]
            fallback = np.sum(weights * variance * at.robust[:, m] * unweighted, axis=1)
        term = np.where(at.solved, term, fallback)
        term[at.missing] = 0.0
        return 2.0 * term


def _smear_and_overlap(
    noise: NoiseData,
    weightmap: np.ndarray,
    fit: _BackgroundFit | None,
    rows: np.ndarray,
    cols: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """The smear term and the overlap term (``None``: the error has no such term).

    With a fitted background both need the last step of the fit repeated, which is slow. So one
    loop repeats it once per block of cadences and hands the result to both.
    """
    if fit is None:
        smear_var = None if noise.smear_err is None else _smear_without_fit(noise, weightmap)
        return smear_var, None
    assert noise.background_pixels is not None
    smear = None if noise.smear_err is None else _SmearWithFit(noise, weightmap, fit)
    overlap = None
    if noise.flux_err is not None and np.any(noise.background_pixels[rows, cols]):
        overlap = _Overlap(noise, fit, rows, cols, weights)
    if smear is None and overlap is None:
        return None, None

    smear_var = None if smear is None else np.zeros(noise.n_cadences)
    overlap_var = None if overlap is None else np.zeros(noise.n_cadences)
    for where in blocks(noise.n_cadences):
        # Without FLUX_ERR the weights of the fit are unknown, so there is nothing to repeat.
        at = None if noise.flux_err is None else fit.block(where)
        if smear is not None:
            smear_var[where] = smear.block(where, at)
        if overlap is not None:
            overlap_var[where] = overlap.block(where, at)
    return smear_var, overlap_var


# --------------------------------------------------------------------------------- total


def light_curve_error(
    noise: NoiseData,
    weightmap: np.ndarray,
    *,
    norm: float = 1.0,
    repairs: PixelRepairs | None = None,
) -> np.ndarray:
    """1-sigma error of ``sum(weightmap * flux) / norm`` in every cadence."""
    weightmap = np.ascontiguousarray(weightmap, dtype=np.float64)
    weightmap = np.where(np.isfinite(weightmap) & (weightmap > 0.0), weightmap, 0.0)
    rows, cols = np.where(weightmap > 0.0)
    if rows.size == 0:
        return np.full(noise.n_cadences, np.nan)
    _check_shapes(noise, weightmap.shape)
    scale = abs(float(norm))
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"norm_factor must be finite and non-zero, got {norm!r}.")
    weights = weightmap[rows, cols]
    cov, fitted = noise.background_cov, noise.background_pixels

    fit = None
    if cov is not None:
        phi_w = cov.basis[:, rows, cols] @ weights
        if fitted is not None and np.count_nonzero(fitted) >= cov.basis.shape[0]:
            fit = _BackgroundFit(noise, phi_w)

    # Var(light curve) = pixels + smear + background - 2 cov(pixels, background).
    variance = pixel_noise = np.zeros(noise.n_cadences)
    if noise.flux_err is not None:
        if repairs is not None:
            repairs = repairs.on_pixels(rows, cols, weightmap.shape)
        pixel_noise = _pixel_term(noise, rows, cols, weights, repairs)
        variance = variance + pixel_noise
    smear_var, overlap = _smear_and_overlap(noise, weightmap, fit, rows, cols, weights)
    if smear_var is not None:
        variance = variance + smear_var
    if cov is not None:
        # The error of a coefficient has the same sign in all pixels, so add the pixels (phi_w)
        # before squaring.
        background = np.sum(np.square(np.einsum("tqp,q->tp", cov.chol, phi_w)), axis=1)
        background[_no_fit(cov.chol)] = np.nan
        variance = variance + background
        if overlap is not None:
            # No covariance can exceed the product of the two standard deviations.
            limit = 2.0 * np.sqrt(np.maximum(pixel_noise, 0.0) * np.maximum(background, 0.0))
            bounded = np.clip(overlap, -limit, limit)
            variance = variance - np.where(np.isfinite(limit), bounded, overlap)
    elif noise.background_err is not None:
        for where in blocks(noise.n_cadences):
            err = noise.background_err.read(where, rows, cols)
            err = np.where(np.isfinite(err), np.maximum(err, 0.0), 0.0)
            variance[where] += np.square(err @ weights)  # the same sign in every pixel
    return np.sqrt(np.maximum(variance, 0.0)) / scale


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
    """1-sigma error of the light curve ``sum(weightmap_2d * flux) / norm_factor``.

    For use on plain arrays. The noise model itself is in :func:`light_curve_error`, which
    ``extract_halo_lightcurve`` also uses, and is described at the top of this module.

    Args:
        weightmap_2d: ``(n_rows, n_columns)`` weights.
        flux_err: ``(n_cadences, n_rows, n_columns)`` total error of every pixel.
        flux: The fluxes; tells which background pixels the fit treated as outliers.
        smear_err: ``(n_cadences, n_columns)`` error of the smear correction in each cadence.
            The static smear error that ``mundey`` reports in the header (``SMEARPED``) is
            not included.
        bkg_cov: Covariance of the background coefficients (``BKG_CHOL``, ``BKG_BASIS``).
        flux_bkg_err: Error of the background in every pixel; used without ``bkg_cov``.
        bg_mask: Pixels that the background was fitted to.
        shot_var: Shot-noise variance per pixel, for pixels whose error is nearly all shared.
        bkgsub: Whether the background was subtracted from ``flux``.
        bkg_order: Order of the polynomial background.
        norm_factor: What the light curve was divided by.
        flux_scale, flux_err_scale, flux_bkg_err_scale: Factors that convert the arrays to e-/s.
        repairs: Pixel samples that were replaced by interpolation, with cadences and flat
            pixel numbers of the cube (see :class:`~halophot.cosmic_rays.PixelRepairs`).
    """
    if np.ndim(weightmap_2d) != 2:
        raise ValueError(f"weightmap_2d must be 2D (ny, nx), got shape {np.shape(weightmap_2d)}.")

    def cube(values: np.ndarray | None, scale: float) -> Cube | None:
        return None if values is None else Cube(np.asarray(values), scale)

    noise = noise_data(
        flux_err=cube(flux_err, flux_err_scale),
        flux=cube(flux, flux_scale),
        smear_err=smear_err,
        background_cov=bkg_cov,
        background_err=cube(flux_bkg_err, flux_bkg_err_scale),
        background_pixels=bg_mask,
        background_order=bkg_order,
        shot_var=shot_var,
        background_subtracted=bkgsub,
    )
    return light_curve_error(noise, weightmap_2d, norm=norm_factor, repairs=repairs)
