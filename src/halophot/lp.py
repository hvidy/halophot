"""Exact linear-programme (LP) solver for the unsmoothed lag-1 total-variation objective.

The problem
-----------
For pixel time series ``P`` of shape ``(M, N)`` and simplex weights ``w``
(``w >= 0``, ``sum(w) = 1``), the light curve is ``f = (w @ P) / mean(w @ P)``
and the objective is the mean absolute lag-1 step over the ``S`` gap-safe steps
``idx`` (from :func:`~halophot.objectives.compute_step_mask`)::

    TV(w) = (1/S) * sum_k |f[idx[k] + 1] - f[idx[k]]|

How it becomes an LP (names as in :func:`solve_tv_lp`)
------------------------------------------------------
Let ``pb[i] = mean(P[i])``, ``scale[i] = |pb[i]|`` (``1`` where ``|pb| <= 1e-30``),
``sgn = pb / scale`` (so ``sign(pb)``, or about ``0`` for a zero-mean pixel) and
``Q = P / scale[:, None]``. For weights with ``mean(w @ P) > 0``, the Charnes-Cooper
substitution ``z[i] = scale[i] * w[i] / mean(w @ P)`` (flux shares) gives ``f = z @ Q``,
and because ``mean(w @ P) = pb @ w``, the mean normalisation becomes the linear
constraint ``sgn @ z = 1``, ``z >= 0``.
With ``dt_mat[i, k] = Q[i, idx[k] + 1] - Q[i, idx[k]]`` the problem is the LP::

    minimise  sum_k |(z @ dt_mat)[k]|   subject to  z >= 0,  sgn @ z = 1.

Its dual, solved here because it is smaller (``S + 1`` variables, ``M`` rows), is::

    maximise  lam   subject to  -dt_mat @ u + sgn * lam <= 0,  -1 <= u[k] <= 1.

HiGHS interior point (``scipy.optimize.linprog(..., method="highs-ipm")``, with
crossover) returns the multipliers of the ``M`` inequality rows, which are ``z``;
the weights are ``w = (z / scale) / sum(z / scale)``. The dual optimum ``lam / S``
is a certified lower bound on ``TV``, so ``rel_gap`` says how far the returned
weights can be from optimal; a solution is accepted only if
``rel_gap <= LP_REL_GAP_TOL``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import linprog

from .objectives import compute_step_mask

__all__ = [
    "LP_REL_GAP_TOL",
    "LPSolution",
    "exact_tv_mean",
    "lp_option_error",
    "solve_tv_lp",
]

#: Largest accepted relative primal-dual gap of an LP solution (reported as ``HALOKTOL``).
LP_REL_GAP_TOL: float = 1e-6


def _unit_mean_flux(raw: np.ndarray) -> np.ndarray:
    """Return ``raw / mean(raw)``, dividing by 1 instead when ``|mean(raw)| <= 1e-30``.

    The same zero guard as :func:`halophot.objectives.normalized_flux`.
    """
    mean_f = float(np.mean(raw))
    return raw / (mean_f if abs(mean_f) > 1e-30 else 1.0)


@dataclass(frozen=True)
class LPSolution:
    """Certified solution of the exact lag-1 total-variation linear programme.

    Attributes
    ----------
    weights : np.ndarray
        Physical simplex weights of shape ``(M,)`` (``float64``, ``>= 0``, ``sum == 1``).
    tv_mean : float
        Exact (unsmoothed) mean ``|f[j+1] - f[j]|`` over gap-safe steps at ``weights``.
    tv_mean_cold : float
        Exact (unsmoothed) mean ``|f[j+1] - f[j]|`` at the cold-start weights
        (uniform ``1 / M``, or uniform over positive-mean pixels when ``mean(pb) <= 0``).
    dual_value : float
        Certified dual lower bound ``-res.fun / S`` on ``tv_mean``.
    rel_gap : float
        Measured relative primal-dual gap
        ``max(0, tv_mean - dual_value) / max(dual_value, 1e-6)``.
    n_iter : int
        HiGHS iteration count (``res.nit``, or ``0`` if absent).
    n_steps_used : int
        Number ``S`` of gap-safe lag-1 cadence steps entering the objective.
    status : int
        HiGHS status code (``0`` indicates optimal).
    message : str
        HiGHS termination message.
    """

    weights: np.ndarray
    tv_mean: float
    tv_mean_cold: float
    dual_value: float
    rel_gap: float
    n_iter: int
    n_steps_used: int
    status: int
    message: str


def exact_tv_mean(weights: np.ndarray, pixels: np.ndarray, step_mask: np.ndarray) -> float:
    """Return mean ``|f[j+1] - f[j]|`` over ``step_mask`` for ``f = (w @ P) / mean(w @ P)``.

    The mean normalisation divides by 1 instead when ``|mean(w @ P)| <= 1e-30``,
    the same zero guard as :func:`halophot.objectives.normalized_flux`.

    Parameters
    ----------
    weights : np.ndarray
        Physical simplex weights of shape ``(M,)``.
    pixels : np.ndarray
        Pixel flux matrix of shape ``(M, N)``.
    step_mask : np.ndarray
        Boolean gap-safe step mask of shape ``(N - 1,)``.

    Returns
    -------
    float
        Exact unsmoothed mean absolute lag-1 step over ``step_mask``.
    """
    w_arr = np.asarray(weights, dtype=np.float64)
    p_arr = np.asarray(pixels, dtype=np.float64)
    mask = np.asarray(step_mask, dtype=bool)
    flux = _unit_mean_flux(w_arr @ p_arr)
    diffs = np.abs(flux[1:] - flux[:-1])[mask]
    return float(np.mean(diffs)) if diffs.size > 0 else 0.0


def solve_tv_lp(
    pixels: np.ndarray,
    times: np.ndarray,
    dt_nom: float,
    *,
    gap_tol: float = 0.25,
) -> LPSolution:
    """Exact minimizer of the lag-1 total variation of the unit-mean light curve.

    Solves the dual linear programme set out in the :mod:`halophot.lp` module
    docstring with HiGHS interior point and maps its row multipliers back to
    physical simplex weights over the rows of ``pixels``. With ``M = 1`` no LP is
    solved: the single weight is 1.

    Parameters
    ----------
    pixels : np.ndarray
        Finite pixel flux matrix of shape ``(M, N)``.
    times : np.ndarray
        Strictly increasing timestamps of shape ``(N,)`` in days.
    dt_nom : float
        Nominal cadence in days (median step).
    gap_tol : float, default 0.25
        Fractional cadence-step tolerance forwarded to
        :func:`~halophot.objectives.compute_step_mask` (``inf`` keeps every step).

    Returns
    -------
    LPSolution
        Optimal physical simplex weights, exact primal objective, cold-start
        objective, dual bound, and certified relative duality gap.

    Raises
    ------
    ValueError
        If inputs are malformed, if no gap-safe lag-1 step survives, or if no
        pixel has strictly positive mean flux.
    RuntimeError
        If HiGHS fails to reach optimality or the measured relative primal-dual
        gap exceeds :data:`LP_REL_GAP_TOL`.
    """
    p_arr = np.asarray(pixels, dtype=np.float64)
    if p_arr.ndim != 2 or p_arr.shape[0] < 1 or p_arr.shape[1] < 2:
        raise ValueError(
            f"pixels must be 2D (M, N) with M >= 1 and N >= 2, got shape {p_arr.shape}."
        )
    if not np.all(np.isfinite(p_arr)):
        raise ValueError("pixels contains non-finite values.")
    m_pix, n_cad = p_arr.shape

    t_arr = np.asarray(times, dtype=np.float64)
    if t_arr.shape != (n_cad,):
        raise ValueError(f"times shape {t_arr.shape} does not match ({n_cad},).")
    if not np.all(np.isfinite(t_arr)):
        raise ValueError("times contains non-finite timestamps.")
    if np.any(np.diff(t_arr) <= 0.0):
        raise ValueError("times must be strictly increasing.")

    dt_val = float(dt_nom)
    if not np.isfinite(dt_val) or dt_val <= 0.0:
        raise ValueError(f"dt_nom must be finite and > 0, got {dt_nom!r}.")

    ok = compute_step_mask(t_arr, lag=1, dt_nom=dt_val, gap_tol=gap_tol)
    idx = np.flatnonzero(ok)
    s_steps = int(idx.size)
    if s_steps == 0:
        raise ValueError("solver='lp' needs at least one gap-safe step.")

    pb = np.mean(p_arr, axis=1)
    if not bool(np.any(pb > 1e-30)):
        raise ValueError("solver='lp' needs at least one pixel with positive mean flux.")

    if m_pix == 1:
        w_one = np.ones(1, dtype=np.float64)
        tv_one = exact_tv_mean(w_one, p_arr, ok)
        return LPSolution(
            weights=w_one,
            tv_mean=tv_one,
            tv_mean_cold=tv_one,
            dual_value=tv_one,
            rel_gap=0.0,
            n_iter=0,
            n_steps_used=s_steps,
            status=0,
            message="Optimization terminated successfully.",
        )

    if float(np.mean(pb)) <= 0.0:
        pos = pb > 1e-30
        w_cold = np.where(pos, 1.0 / float(np.sum(pos)), 0.0)
    else:
        w_cold = np.full(m_pix, 1.0 / float(m_pix), dtype=np.float64)
    tv_mean_cold = exact_tv_mean(w_cold, p_arr, ok)

    # Notation as in the module docstring.
    scale = np.where(np.abs(pb) > 1e-30, np.abs(pb), 1.0)
    # pb / scale is exactly +1 or -1 where |pb| > 1e-30, and pb itself (about 0) elsewhere,
    # so a zero-mean pixel adds nothing to the normalisation.
    sgn = pb / scale
    q_mat = p_arr / scale[:, None]
    dt_mat = q_mat[:, idx + 1] - q_mat[:, idx]  # (M, S)

    # Dual variables x = (u[0], ..., u[S-1], lam); linprog minimises c_vec @ x = -lam.
    c_vec = np.zeros(s_steps + 1, dtype=np.float64)
    c_vec[-1] = -1.0
    a_ub = np.hstack([-dt_mat, sgn[:, None]])
    b_ub = np.zeros(m_pix, dtype=np.float64)
    bounds: list[tuple[float | None, float | None]] = [(-1.0, 1.0)] * s_steps + [(None, None)]

    res = linprog(c_vec, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs-ipm")
    if res.status != 0:
        raise RuntimeError(
            f"HiGHS did not reach optimality (status {res.status}): {res.message}"
        )

    marginals = getattr(res.ineqlin, "marginals", None)
    if marginals is None:
        raise RuntimeError("HiGHS did not return inequality marginals.")

    # linprog reports the multipliers of "<=" rows as non-positive numbers; z is minus them.
    z = np.clip(-np.asarray(marginals, dtype=np.float64), 0.0, None)
    w_unnorm = z / scale
    w_sum = float(np.sum(w_unnorm))
    if not np.isfinite(w_sum) or w_sum <= 0.0:
        raise RuntimeError(
            f"HiGHS returned degenerate dual multipliers (weight sum {w_sum!r})."
        )
    weights = w_unnorm / w_sum

    tv_val = exact_tv_mean(weights, p_arr, ok)
    # Add +0.0 so IEEE-754 negative zero (when res.fun == 0.0) normalizes to +0.0.
    dual_val = float(-res.fun / float(s_steps)) + 0.0
    rel_gap = max(0.0, tv_val - dual_val) / max(dual_val, 1e-6)
    if not np.isfinite(rel_gap) or rel_gap > LP_REL_GAP_TOL:
        raise RuntimeError(
            f"LP relative duality gap {rel_gap:.3e} exceeds tolerance {LP_REL_GAP_TOL:.3e} "
            f"(tv_mean={tv_val:.6e}, dual_value={dual_val:.6e})."
        )

    nit_raw = getattr(res, "nit", None)
    n_iter = int(nit_raw) if nit_raw is not None else 0

    return LPSolution(
        weights=weights,
        tv_mean=tv_val,
        tv_mean_cold=tv_mean_cold,
        dual_value=dual_val,
        rel_gap=rel_gap,
        n_iter=n_iter,
        n_steps_used=s_steps,
        status=int(res.status),
        message=str(res.message),
    )


def lp_option_error(options: Any, *, superpixels: str = "none", cli: bool = False) -> str | None:
    """Return why ``solver="lp"`` cannot run with these options, or ``None`` if it can.

    ``options`` is an :class:`~halophot.OptimConfig`. This is the only place that knows what the
    exact solver supports: the extraction, :func:`~halophot.optimise_halo` and the command line
    all ask here. ``cli=True`` names the options by their command-line flags.
    """
    if superpixels != "none":
        if cli:
            return (
                "The exact solver (--solver lp) does not support --superpixels contained yet; "
                "use --solver lbfgs (the default) or --superpixels none."
            )
        return (
            "The exact solver (solver='lp') does not support superpixels='contained' yet; "
            "use solver='lbfgs' (the default) or superpixels='none'."
        )

    lag, uncertainty = options.lag, options.compute_uncertainty
    objective_ok = isinstance(options.objective, str) and options.objective == "tv"
    lag_ok = not isinstance(lag, bool) and lag == 1
    for supported, name, value, keyword, flag in (
        (objective_ok, "objective", options.objective, "objective='tv'", "--objective tv"),
        (lag_ok, "lag", lag, "lag=1", "--lag 1"),
        (not options.sigclip, "sigclip", options.sigclip, "sigclip=False", "--no-sigclip"),
        (
            not uncertainty,
            "uncertainty",
            uncertainty,
            "compute_uncertainty=False",
            "running without --uncertainty",
        ),
    ):
        if not supported:
            if cli:
                return f"--solver lp supports only {flag} (got {name}={value!r}); use --solver lbfgs."
            return f"solver='lp' supports only {keyword} (got {value!r}); use solver='lbfgs'."
    return None
