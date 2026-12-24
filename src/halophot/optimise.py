"""Find the pixel weights that make the light curve as smooth as possible.

:func:`optimise_halo` is the entry point. It checks its input, runs the L-BFGS solver of
:mod:`halophot.lbfgs` once (twice with sigma clipping) or the exact linear programme of
:mod:`halophot.lp`, and, if asked, estimates the uncertainty of the weights by leaving out one
block of time at a time (:func:`orbit_block_jackknife`). :class:`OptimConfig` holds the options.

Words used here and in :mod:`halophot.lbfgs`:

* *logits* ``u``: what the solver really changes. The weights are ``softmax(u)``, so they are
  always positive and add up to one.
* *preconditioning* (``scale``): a step size for each pixel, so that bright and faint pixels are
  adjusted at a similar pace.
* *lift*: raising a weight that has shrunk to almost zero although the light curve would be
  smoother with it. Such a weight changes too slowly to recover by itself.
* *KKT gap*: how far the weights are from meeting the conditions for the best answer. It is zero
  at the best answer.
* ``eps_eff``: brightness steps smaller than this count as squares rather than absolute values,
  which gives the solver a smooth function.
"""

from __future__ import annotations

import difflib
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass, fields, replace
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ._precision import in_float64
from ._warn import warn_user
from .clipping import cadence_scaled_sigclip_mask
from .lbfgs import _run_simplex_lbfgs_loop, _simplex_logit_grad_and_kkt
from .lp import LP_REL_GAP_TOL, _unit_mean_flux, lp_option_error, solve_tv_lp
from .objectives import compute_step_mask, normalized_flux, resolve_objective
from .observation import DEFAULT_SPACING_DAYS
from .simplex import initial_logits, logits_to_weights

__all__ = [
    "EXIT_REASONS",
    "HaloFitResult",
    "OptimConfig",
    "SolverDiagnostics",
    "cadence_scaled_savgol_window",
    "cadence_scaled_sigclip_mask",
    "optimise_halo",
    "orbit_block_jackknife",
]


@dataclass(frozen=True)
class OptimConfig:
    """Configuration for :func:`optimise_halo`.

    Every field can also be passed to :func:`optimise_halo` or
    :func:`~halophot.extract_halo_lightcurve` as a keyword argument of the same name.

    Parameters
    ----------
    objective : str or callable, default ``"tv"``
        Name in :data:`~halophot.OBJECTIVES` or a JAX function of the unit-mean light curve.
    lag : int, default 1
        Lag of the difference the objective penalises.
    tau : float or None
        Decay scale (in lags) of the ``"tv_exp"`` objective's exponential lag
        weighting; defaults to ``lag``.
    epsilon : float, default 1e-2
        Charbonnier smoothing, relative to the median initial absolute step
        (``eps_eff = epsilon * median(|df_init|)``). Used only by the default solver.
    maxiter : int, default 2000
        Maximum L-BFGS steps. Ignored by ``solver="lp"``. Raising it usually does not
        make a long light curve reach the KKT tolerance.
    rtol, atol : float
        Relative and absolute tolerances of the L-BFGS stopping tests: they set the
        KKT tolerance (``kkt_tol``) and the stagnation test. Ignored by ``solver="lp"``.
    precondition : bool, default True
        Diagonal preconditioning of the logits.
    du_max : float, default 1.5
        Caps per-iteration infinity-norm logit steps to ``||Delta u||_inf <= du_max``
        (bounding single-step unnormalised weight changes to ``exp(du_max)`` ~ 4.5x).
    memory_size : int, default 20
        L-BFGS secant history depth.
    max_lifts : int, default 6
        Bound on mid-run coordinate-lifting passes for KKT-violating, deeply
        suppressed pixels.
    sigclip : bool, default False
        Exclude local flux outliers from the weight fit and record them in
        ``inlier_mask``. The fit then runs twice (pass 1, then pass 2 on the
        inlier cadences). Not supported by ``solver="lp"``. The command-line
        tool turns it on by default; this field does not.
    window_days, sigma_lower, sigma_upper : float
        Sigma-clipping window (days) and the lower and upper thresholds in
        robust sigma (defaults 0.02, 10 and 3).
    compute_uncertainty : bool, default False
        Orbit block-jackknife uncertainties on the weights (``weight_std``,
        ``jackknife_weights``). Not supported by ``solver="lp"``.
    jackknife_blocks : int, default 4
        Number of blocks for the jackknife.
    gap_tol : float, default 0.25
        A step whose time difference differs from ``lag`` times the nominal
        cadence spacing by more than ``gap_tol`` of that spacing straddles a
        gap and is left out of the objective.
    solver : {"lbfgs", "lp"}, default ``"lbfgs"``
        ``"lbfgs"`` is the default smoothed-objective solver; ``"lp"`` is the
        opt-in exact solver of the lag-1 total variation. See :func:`optimise_halo`.
    """

    objective: str | Callable[..., Any] = "tv"
    lag: int = 1
    tau: float | None = None
    epsilon: float = 1e-2
    maxiter: int = 2000
    rtol: float = 1e-7
    atol: float = 1e-12
    precondition: bool = True
    du_max: float = 1.5
    memory_size: int = 20
    max_lifts: int = 6
    sigclip: bool = False
    window_days: float = 0.02
    sigma_lower: float = 10.0
    sigma_upper: float = 3.0
    compute_uncertainty: bool = False
    jackknife_blocks: int = 4
    gap_tol: float = 0.25
    solver: Literal["lbfgs", "lp"] = "lbfgs"


#: Why a solver pass stopped. Only ``"kkt"`` and ``"lp_optimal"`` are satisfied optimality tests.
#:
#: ``"kkt"``          the simplex KKT gap fell below the tolerance: converged.
#: ``"stagnation"``   the objective stopped decreasing (six consecutive tiny steps)
#:                    while the logit gradient was small: not converged.
#: ``"line_search"``  the line search found no acceptable step at such a point: not converged.
#: ``"maxiter"``      the iteration limit was reached first: not converged.
#: ``"failed"``       a value was not finite, or the line search failed far from the minimum.
#: ``"lp_optimal"``   HiGHS proved optimality of the exact LP (``solver="lp"``): converged.
EXIT_REASONS: tuple[str, ...] = (
    "kkt",
    "stagnation",
    "line_search",
    "maxiter",
    "failed",
    "lp_optimal",
)

# Exits that raise a ``RuntimeWarning``. ``"stagnation"`` is deliberately not
# here: it is the solver's usual stop on real data (the objective has stopped
# improving), so it is reported by ``converged=False``, ``exit_reason`` and the
# KKT gap on every result instead of by a warning on every run.
_WARN_EXITS: tuple[str, ...] = ("maxiter", "line_search", "failed")


@dataclass(frozen=True)
class SolverDiagnostics:
    """Why one L-BFGS pass stopped and how far it was from optimal.

    ``kkt_gap`` is the largest scaled violation of the simplex KKT conditions
    at the returned weights, and ``kkt_tol`` is the tolerance it had to reach,
    so ``kkt_gap <= kkt_tol`` is the optimality test. ``loss_init`` and
    ``loss_final`` are the objective at the start and end of *this* pass, on
    the cadences this pass was fitted to.
    """

    exit_reason: str
    n_steps: int
    kkt_gap: float
    kkt_tol: float
    loss_init: float
    loss_final: float

    @property
    def converged(self) -> bool:
        """True if KKT tolerance was met ('kkt') or the LP proved optimality ('lp_optimal')."""
        return self.exit_reason in ("kkt", "lp_optimal")


@dataclass(frozen=True)
class HaloFitResult:
    """Result of :func:`optimise_halo` on active halo pixels.

    ``converged`` is ``True`` only when the L-BFGS solver met its KKT tolerance
    (``exit_reason == "kkt"``) or the LP backend proved optimality
    (``exit_reason == "lp_optimal"``). An L-BFGS fit that stopped because the
    objective stagnated, the line search failed, or ``maxiter`` ran out has
    ``converged=False``; ``exit_reason`` (one of :data:`EXIT_REASONS`) says
    which, and ``kkt_gap`` against ``kkt_tol`` says how far from optimal it was.

    With ``solver="lp"``, ``loss_init`` and ``loss_final`` report the exact
    (unsmoothed) mean-``|step|`` total variation rather than the
    Charbonnier-smoothed value reported by ``solver="lbfgs"`` (so loss values
    are not directly comparable across solvers), ``kkt_gap`` is the measured
    relative primal-dual gap and ``kkt_tol`` is
    :data:`~halophot.lp.LP_REL_GAP_TOL` (``1e-6``), ``n_steps`` is the HiGHS
    iteration count, ``fw_gap`` is ``NaN``, every cadence is an inlier, and
    ``pass1`` is ``None``.

    ``converged``, ``n_steps``, ``kkt_gap``, ``kkt_tol``, ``exit_reason``,
    ``loss_init`` and ``loss_final`` describe the pass that produced
    ``weights``. With ``sigclip=True`` the fit can run twice: pass 1 on every
    cadence from a cold start, then pass 2 on the inlier cadences, warm-started
    from pass 1. In that case ``pass1`` keeps the first pass's diagnostics and
    ``loss_init`` is the pass-2 warm-start loss, not a cold-start loss. When
    only one pass ran, ``pass1`` is ``None``.
    """

    weights: np.ndarray
    norm_flux: np.ndarray
    raw_flux: np.ndarray
    inlier_mask: np.ndarray
    loss_init: float
    loss_final: float
    weight_std: np.ndarray | None = None
    jackknife_weights: np.ndarray | None = None
    converged: bool = True
    n_steps: int = 0
    kkt_gap: float = 0.0
    fw_gap: float = 0.0
    exit_reason: str = "kkt"
    kkt_tol: float = 0.0
    pass1: SolverDiagnostics | None = None

    @property
    def physical_weights(self) -> np.ndarray:
        """Alias for :attr:`weights` (v2.0 compatibility)."""
        return self.weights


def cadence_scaled_savgol_window(dt_days: float, window_days: float = 1.0) -> int:
    """Compute an odd Savitzky-Golay window ``max(5, int(round(window_days / dt_days)) | 1)``."""
    if not np.isfinite(dt_days) or dt_days <= 0.0:
        raise ValueError(f"dt_days must be finite and > 0, got {dt_days!r}.")
    if not np.isfinite(window_days) or window_days <= 0.0:
        raise ValueError(f"window_days must be finite and > 0, got {window_days!r}.")
    return max(5, int(round(window_days / dt_days)) | 1)


def _estimate_initial_scale(
    f0: np.ndarray,
    step_mask: np.ndarray,
    *,
    obj_name: str,
    lag: int,
) -> float:
    """The typical size of what the objective adds up, in the starting light curve ``f0``.

    That is the median ``|step|`` or ``|second difference|``, or for ``"owl"`` the standard
    deviation.
    """
    if obj_name == "owl":
        val = float(np.std(f0))
    elif obj_name == "tv_o2" and 2 * lag < f0.shape[0]:
        mask2 = step_mask[:-lag] & step_mask[lag:]
        diffs2 = np.abs(2.0 * f0[lag:-lag] - f0[2 * lag :] - f0[: -2 * lag])
        sel = diffs2[mask2] if np.any(mask2) else diffs2
        val = float(np.median(sel)) if sel.size > 0 else 0.0
    elif lag < f0.shape[0]:
        diffs = np.abs(f0[lag:] - f0[:-lag])
        sel = diffs[step_mask] if np.any(step_mask) else diffs
        val = float(np.median(sel)) if sel.size > 0 else 0.0
    else:
        val = 0.0
    return max(val, 1e-30) if np.isfinite(val) else 1e-30


def _compute_diag_scale(
    w0: np.ndarray | None,
    pixels: np.ndarray,
    step_mask: np.ndarray,
    lag: int,
) -> np.ndarray:
    """How far to move the logit of each pixel for a unit step of the solver (preconditioning).

    A pixel whose own steps differ much from those of the light curve changes the objective
    quickly, and gets a small value; a quiet or faint one gets a large value. The median is 1.
    """
    m_pix = max(pixels.shape[0], 1)
    if w0 is not None:
        w_arr = np.asarray(w0, dtype=np.float64)
        w_sum = float(np.sum(w_arr))
        if (
            w_arr.shape == (m_pix,)
            and np.all(np.isfinite(w_arr))
            and np.all(w_arr >= 0.0)
            and w_sum > 0.0
        ):
            w_ref = w_arr / w_sum
        else:
            w_ref = np.full(m_pix, 1.0 / float(m_pix), dtype=np.float64)
    else:
        w_ref = np.full(m_pix, 1.0 / float(m_pix), dtype=np.float64)

    raw0 = w_ref @ pixels
    mean0 = float(np.mean(raw0))
    safe0 = mean0 if abs(mean0) > 1e-30 else 1.0
    f0 = raw0 / safe0
    p_eff = pixels / safe0

    if lag < pixels.shape[1] and np.any(step_mask):
        df0 = f0[lag:] - f0[:-lag]
        # Change of the steps of the light curve when a little weight moves to this pixel.
        dp = (p_eff[:, lag:] - p_eff[:, :-lag]) - df0[None, :]
        dp_valid = dp[:, step_mask]
    else:
        df0 = f0[1:] - f0[:-1]
        dp_valid = (p_eff[:, 1:] - p_eff[:, :-1]) - df0[None, :]

    mean_dp_sq = np.mean(np.square(dp_valid), axis=1)
    med_curv = max(float(np.median(mean_dp_sq)), 1e-30)
    d_raw = 1.0 / np.sqrt(np.maximum(mean_dp_sq, 1e-6 * med_curv))
    d_med = max(float(np.median(d_raw)), 1e-30)
    return np.clip(d_raw / d_med, 0.1, 10.0)


# ---------------------------------------------------------------------------- the problem


def min_cadences(objective: str, lag: int) -> int:
    """Fewest cadences on which ``objective`` can be evaluated."""
    if objective == "owl":
        return 2
    return 2 * lag + 1 if objective == "tv_o2" else lag + 1


class _Problem(NamedTuple):
    """The light curves to combine, checked, and the function that scores the result."""

    pixels: np.ndarray  # (pixel, cadence)
    times: np.ndarray
    dt_nom: float
    objective_name: str
    objective: Callable[..., jax.Array]

    def only(self, cadences: np.ndarray) -> _Problem:
        """The same problem on a subset of the cadences."""
        return self._replace(pixels=self.pixels[:, cadences], times=self.times[cadences])


def _checked_problem(
    pixels: np.ndarray | jax.Array, times: np.ndarray | jax.Array | None, cfg: OptimConfig
) -> _Problem:
    """Check ``pixels`` and ``times`` and look up the objective."""
    name, function = resolve_objective(cfg.objective)
    lag = cfg.lag
    if isinstance(lag, bool) or int(lag) < 1:
        raise ValueError(f"lag must be an integer >= 1, got {lag!r}.")

    pixels = np.asarray(pixels, dtype=np.float64)
    if pixels.ndim != 2 or pixels.shape[0] < 1 or pixels.shape[1] < 2:
        raise ValueError(
            f"pixels must be 2D (M, N) with M >= 1 and N >= 2, got shape {pixels.shape}."
        )
    if not np.all(np.isfinite(pixels)):
        raise ValueError("pixels contains non-finite values.")
    n_cad = pixels.shape[1]
    needed = min_cadences(name, int(lag))
    if n_cad < needed:
        raise ValueError(
            f"Objective {name!r} with lag={int(lag)} requires at least {needed} cadences, "
            f"got {n_cad}."
        )

    if times is None:
        times = np.arange(n_cad, dtype=np.float64) * DEFAULT_SPACING_DAYS
    else:
        times = np.asarray(times, dtype=np.float64)
        if times.shape != (n_cad,):
            raise ValueError(f"times shape {times.shape} does not match ({n_cad},).")
        if not np.all(np.isfinite(times)):
            raise ValueError("times contains non-finite timestamps.")
    steps = np.diff(times)
    if np.any(steps <= 0.0):
        raise ValueError("times must be strictly increasing.")
    return _Problem(pixels, times, float(np.median(steps)), name, function)


@in_float64
def _compute_charbonnier_eps_eff(
    pix_np: np.ndarray,
    t_np: np.ndarray,
    dt_nom: float,
    *,
    obj_name: str,
    lag: int,
    epsilon: float,
    gap_tol: float,
) -> float:
    """The smoothing of ``|step|``: ``epsilon`` times the typical step of the starting light curve.

    Its unit is that of the unit-mean light curve.

    It is measured once, with the default starting weights on every cadence, so that all the
    passes of one fit minimise the same function.
    """
    step_mask_np = compute_step_mask(t_np, lag=lag, dt_nom=dt_nom, gap_tol=gap_tol)
    p_bar_np = np.mean(pix_np, axis=1)
    u_ref = initial_logits(p_bar_np, w_init=None)
    w_ref_np = np.asarray(logits_to_weights(u_ref), dtype=np.float64)
    raw_ref = w_ref_np @ pix_np
    mean_ref = float(np.mean(raw_ref))
    f_ref_np = raw_ref / (mean_ref if abs(mean_ref) > 1e-30 else 1.0)
    b_hat = _estimate_initial_scale(f_ref_np, step_mask_np, obj_name=obj_name, lag=lag)
    return max(float(epsilon) * b_hat, float(np.finfo(np.float64).tiny))


# ------------------------------------------------------------------------ one solver pass


class _Pass(NamedTuple):
    """What one run of the solver found."""

    weights: np.ndarray
    logits: np.ndarray
    diagnostics: SolverDiagnostics
    fw_gap: float  # Frank-Wolfe gap at ``weights``


#: What the exit codes of :func:`halophot.lbfgs._run_simplex_lbfgs_loop` mean. Only code 1
#: is a satisfied optimality test.
_EXIT_CODES = {1: "kkt", 2: "stagnation", 3: "line_search", 0: "maxiter", -1: "failed"}


def _solve_single_pass(
    problem: _Problem,
    cfg: OptimConfig,
    *,
    fixed_eps_eff: float,
    w_init: np.ndarray | None = None,
    u_init: np.ndarray | None = None,
) -> _Pass:
    """Run the L-BFGS solver once, from weights ``w_init`` or logits ``u_init`` if given."""
    pixels, m_pix = problem.pixels, problem.pixels.shape[0]
    step_mask = compute_step_mask(
        problem.times, lag=cfg.lag, dt_nom=problem.dt_nom, gap_tol=cfg.gap_tol
    )
    mean_flux = np.mean(pixels, axis=1)
    u_cold = initial_logits(mean_flux, w_init=None)
    if u_init is not None:
        if not np.all(np.isfinite(u_init)):
            raise ValueError("The starting logits are not finite.")
        u_start = jnp.asarray(u_init - float(np.mean(u_init)), dtype=jnp.float64)
    elif w_init is not None:
        u_start = initial_logits(mean_flux, w_init=w_init)
    else:
        u_start = u_cold

    pix_j = jnp.asarray(pixels, dtype=jnp.float64)
    p_bar = jnp.asarray(mean_flux, dtype=jnp.float64)
    p_rms = jnp.asarray(np.sqrt(np.mean(np.square(pixels), axis=1)), dtype=jnp.float64)
    times_j = jnp.asarray(problem.times, dtype=jnp.float64)
    mask_j = jnp.asarray(step_mask, dtype=jnp.bool_)
    dt_j = jnp.asarray(problem.dt_nom, dtype=jnp.float64)
    eps_j = jnp.asarray(fixed_eps_eff, dtype=jnp.float64)

    def score(w: jax.Array) -> jax.Array:
        return problem.objective(
            flux=normalized_flux(w, pix_j),
            step_mask=mask_j,
            weights=w,
            pixels=pix_j,
            times=times_j,
            dt_nom=dt_j,
            lag=cfg.lag,
            eps=eps_j,
            tau=cfg.tau,
            gap_tol=cfg.gap_tol,
        )

    if m_pix == 1:  # one pixel has one possible weight, which is trivially optimal
        loss = float(score(jnp.ones(1, dtype=jnp.float64)))
        only = SolverDiagnostics("kkt", 0, 0.0, 0.0, loss, loss)
        return _Pass(np.ones(1), np.zeros(1), only, 0.0)

    if cfg.precondition:
        w_start = np.asarray(logits_to_weights(u_start), dtype=np.float64)
        if not float(np.max(w_start)) < 0.90:  # one pixel dominates: a poor guide to the rest
            w_start = np.asarray(logits_to_weights(u_cold), dtype=np.float64)
        scale = jnp.asarray(
            _compute_diag_scale(w_start, pixels, step_mask, cfg.lag), dtype=jnp.float64
        )
    else:
        scale = jnp.ones(m_pix, dtype=jnp.float64)

    @jax.jit
    def run(u_start: jax.Array, u_cold: jax.Array, scale: jax.Array):
        return _run_simplex_lbfgs_loop(
            score,
            u_start,
            scale,
            cfg.maxiter,
            cfg.rtol,
            cfg.atol,
            du_max=cfg.du_max,
            memory_size=cfg.memory_size,
            max_lifts=cfg.max_lifts,
            p_bar=p_bar,
            p_rms=p_rms,
            u_ref=u_cold,
            return_exit_code=True,
        )

    u_final, w_opt, loss_init, loss_final, _, n_steps, code, kkt_tol = run(u_start, u_cold, scale)
    _, gradient = jax.value_and_grad(score)(w_opt)
    _, kkt_gap = _simplex_logit_grad_and_kkt(w_opt, gradient, scale, p_bar=p_bar, p_rms=p_rms)
    # Frank-Wolfe gap: to first order, the most that moving all the weight to one pixel could gain.
    fw_gap = jnp.maximum(jnp.max(jnp.dot(w_opt, gradient) - gradient), 0.0)
    diagnostics = SolverDiagnostics(
        exit_reason=_EXIT_CODES[int(code)] if np.isfinite(float(loss_final)) else "failed",
        n_steps=int(n_steps),
        kkt_gap=float(kkt_gap),
        kkt_tol=float(kkt_tol),
        loss_init=float(loss_init),
        loss_final=float(loss_final),
    )
    return _Pass(
        np.asarray(w_opt, dtype=np.float64),
        np.asarray(u_final - jnp.mean(u_final), dtype=np.float64),
        diagnostics,
        float(fw_gap),
    )


def warn_if_not_converged(fit: HaloFitResult, part: str = "") -> None:
    """One warning per fit, in plain words, if the solver stopped before it was finished.

    ``part`` says which part of a split observation the fit belongs to.
    """
    passes = (("L-BFGS sigclip pass 1", fit.pass1), ("L-BFGS solver", fit))
    early = [(name, run) for name, run in passes if run and run.exit_reason in _WARN_EXITS]
    if not early or fit.weights.size < 2:
        return
    text = f"{part}: " if part else ""
    for name, run in early:
        why = {
            "maxiter": f"it reached the limit maxiter={run.n_steps}",
            "line_search": "the line search found no further decrease",
            "failed": "a value was not finite, or the line search failed far from the minimum",
        }[run.exit_reason]
        text += f"{name} did not converge after {run.n_steps} steps: {why}. "
        if run is fit.pass1:
            text += "The outlier mask was built from that first light curve. "
    if any(run.exit_reason == "failed" for _, run in early):
        text += "Check the input, and do not trust this light curve as it is. "
    else:
        text += (
            "This is common with real data and does not by itself mean that the light curve is "
            "poor. To see whether it matters, run again with a larger maxiter (for example "
            "maxiter=5000) and compare the two light curves. "
        )
    text += "More help: https://github.com/hvidy/halophot/blob/dev/docs/solvers.md"
    warn_user(text, RuntimeWarning)


# --------------------------------------------------------------- uncertainty of the weights


def _partition_orbit_blocks(
    times_valid: np.ndarray,
    dt_nom: float,
    k_eff: int,
    min_req: int,
) -> list[np.ndarray]:
    """Split the cadences into ``k_eff`` blocks that do not straddle the gaps between orbits."""
    n_valid = times_valid.shape[0]
    # A gap of more than a quarter of a day, and 10 cadences, separates two orbits.
    gap_thresh = max(10.0 * dt_nom, 0.25)
    breaks = np.flatnonzero(np.diff(times_valid) > gap_thresh) + 1
    if breaks.size == 0:
        return [blk for blk in np.array_split(np.arange(n_valid), k_eff) if blk.size > 0]

    segs = [s for s in np.split(np.arange(n_valid), breaks) if s.size > 0]
    if len(segs) <= k_eff:
        counts = np.ones(len(segs), dtype=int)
        rem = k_eff - len(segs)
        if rem > 0:
            lengths = np.array([s.size for s in segs], dtype=np.float64)
            # One block for each orbit; the others are shared out in proportion to the lengths.
            raw_extra = rem * (lengths / np.sum(lengths))
            extra = np.floor(raw_extra).astype(int)
            leftover = rem - int(np.sum(extra))
            if leftover > 0:
                extra[np.argsort(-(raw_extra - extra))[:leftover]] += 1
            counts += extra
        blocks = [
            sub_blk
            for seg, cnt in zip(segs, counts, strict=True)
            for sub_blk in np.array_split(seg, min(int(cnt), seg.size))
            if sub_blk.size > 0
        ]
        if len(blocks) == k_eff and all((n_valid - b.size) >= min_req for b in blocks):
            return blocks

    return [blk for blk in np.array_split(np.arange(n_valid), k_eff) if blk.size > 0]


def _jackknife(
    problem: _Problem, w_full: np.ndarray, cfg: OptimConfig, eps_eff: float, n_blocks: int
) -> tuple[np.ndarray, np.ndarray]:
    """Refit without each block of time in turn; see :func:`orbit_block_jackknife`."""
    if isinstance(n_blocks, bool) or int(n_blocks) < 2:
        raise ValueError(f"n_blocks must be an integer >= 2, got {n_blocks!r}.")
    n_blocks = int(n_blocks)
    m_pix, n_valid = problem.pixels.shape
    needed = min_cadences(problem.objective_name, cfg.lag)
    unknown = np.full(m_pix, np.nan), np.full((n_blocks, m_pix), np.nan)
    if m_pix <= 1:
        return np.zeros(m_pix, dtype=np.float64), np.tile(w_full, (n_blocks, 1))
    if n_valid < max(4, needed + 2):
        return unknown

    def n_steps(times: np.ndarray) -> int:
        mask = compute_step_mask(times, lag=cfg.lag, dt_nom=problem.dt_nom, gap_tol=cfg.gap_tol)
        return int(np.sum(mask))

    all_steps = max(n_steps(problem.times), 1)
    weights: list[np.ndarray] = []
    steps_dropped: list[float] = []
    unconverged: list[str] = []
    for block in _partition_orbit_blocks(
        problem.times, problem.dt_nom, min(n_blocks, n_valid // 2), needed
    ):
        keep = np.ones(n_valid, dtype=bool)
        keep[block] = False
        if int(np.sum(keep)) < needed:
            continue
        kept = problem.only(keep)
        # Start from the full fit and keep its smoothing, so that only the data differ.
        fold = _solve_single_pass(kept, cfg, fixed_eps_eff=eps_eff, w_init=w_full)
        if fold.diagnostics.exit_reason in _WARN_EXITS:
            unconverged.append(fold.diagnostics.exit_reason)
        weights.append(fold.weights)
        steps_dropped.append(float(max(all_steps - n_steps(kept.times), 1)))

    if len(weights) < 2:
        return unknown
    if unconverged:
        warn_user(
            f"orbit_block_jackknife: {len(unconverged)}/{len(weights)} L-BFGS folds did not "
            f"converge (exit reasons: {', '.join(sorted(set(unconverged)))}; "
            f"maxiter={cfg.maxiter}); WEIGHTMAP_ERR may be underestimated.",
            RuntimeWarning,
        )

    # Jackknife variance: the mean over the fits k of (h_k - 1) (w_k - mean)^2, where 1 / h_k is
    # the share of the data that fit k left out. For equal blocks this is the usual
    # delete-one-block formula. For unequal blocks Busing, Meijer & van der Leeden (1999) measure
    # w_k from a bias-corrected estimate; here it is from the weighted mean of the fits.
    w_jk = np.vstack(weights)
    n_used = float(w_jk.shape[0])
    dropped = np.asarray(steps_dropped, dtype=np.float64)
    total = float(np.sum(dropped))
    kept_steps = np.maximum(total - dropped, 0.0)
    if float(np.sum(kept_steps)) > 0.0:
        mean = np.sum(kept_steps[:, None] * w_jk, axis=0, keepdims=True) / float(np.sum(kept_steps))
        inflation = np.maximum(total / dropped, 1.0) - 1.0
        variance = np.sum(inflation[:, None] * np.square(w_jk - mean), axis=0) / n_used
    else:
        mean = np.mean(w_jk, axis=0, keepdims=True)
        variance = ((n_used - 1.0) / n_used) * np.sum(np.square(w_jk - mean), axis=0)
    return np.sqrt(np.maximum(variance, 0.0)), w_jk


@in_float64
def orbit_block_jackknife(
    pixels: np.ndarray | jax.Array,
    times: np.ndarray | jax.Array | None,
    w_hat: np.ndarray | jax.Array,
    *,
    n_blocks: int = 4,
    fixed_eps_eff: float | None = None,
    **options: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Uncertainty of the weights from fits that each leave out one block of time.

    The blocks respect the long gaps between spacecraft orbits, each fit starts from ``w_hat``,
    and the scatter of the fits gives the uncertainty (the delete-``m_k`` jackknife of Busing,
    Meijer & van der Leeden). ``options`` are the fields of :class:`OptimConfig` that describe
    the objective and the L-BFGS solver. Returns the standard deviation of every weight and the
    weights of every fit.
    """
    check_names("orbit_block_jackknife", options, _FIELDS - _NOT_IN_JACKKNIFE)
    cfg = OptimConfig(**options)
    problem = _checked_problem(pixels, times, cfg)
    if fixed_eps_eff is None:
        fixed_eps_eff = _smoothing(problem, cfg)
    w_full = np.asarray(w_hat, dtype=np.float64)
    return _jackknife(problem, w_full, cfg, float(fixed_eps_eff), n_blocks)


# ------------------------------------------------------------------------------- the fit


def _smoothing(problem: _Problem, cfg: OptimConfig) -> float:
    return _compute_charbonnier_eps_eff(
        problem.pixels,
        problem.times,
        problem.dt_nom,
        obj_name=problem.objective_name,
        lag=cfg.lag,
        epsilon=cfg.epsilon,
        gap_tol=cfg.gap_tol,
    )


def _as_field_type(name: str, value: Any) -> Any:
    """Convert a keyword to the type of the :class:`OptimConfig` field it sets."""
    default = getattr(OptimConfig, name)
    return type(default)(value) if isinstance(default, (bool, int, float)) else value


_FIELDS = frozenset(field.name for field in fields(OptimConfig))
_NOT_IN_JACKKNIFE = {
    "sigclip",
    "window_days",
    "sigma_lower",
    "sigma_upper",
    "compute_uncertainty",
    "jackknife_blocks",
    "solver",
}


# Options that belong to another step: what to say instead of a spelling hint.
_ELSEWHERE = {
    "quality_bitmask": (
        ". Choose it when reading the file with lightkurve, e.g. "
        "lk.read(path, quality_bitmask=...), and pass the result here."
    ),
}


def check_names(function: str, options: Iterable[str], allowed: Collection[str]) -> None:
    """Refuse a misspelt option, with Python's own message and the closest name that exists."""
    for name in options:
        if name not in allowed:
            close = difflib.get_close_matches(name, allowed, n=1)
            hint = f". Did you mean {close[0]!r}?" if close else ""
            hint = _ELSEWHERE.get(name, hint)
            raise TypeError(f"{function}() got an unexpected keyword argument {name!r}{hint}")


def _check_options(cfg: OptimConfig) -> None:
    if isinstance(cfg.maxiter, bool) or cfg.maxiter < 1:
        raise ValueError(f"maxiter must be an integer >= 1, got {cfg.maxiter!r}.")
    if cfg.epsilon <= 0.0:
        raise ValueError(f"epsilon must be > 0, got {cfg.epsilon!r}.")
    if not np.isfinite(cfg.du_max) or cfg.du_max <= 0.0:
        raise ValueError(f"du_max must be finite and > 0, got {cfg.du_max!r}.")
    if isinstance(cfg.memory_size, bool) or cfg.memory_size < 1:
        raise ValueError(f"memory_size must be an integer >= 1, got {cfg.memory_size!r}.")
    if isinstance(cfg.max_lifts, bool) or cfg.max_lifts < 0:
        raise ValueError(f"max_lifts must be an integer >= 0, got {cfg.max_lifts!r}.")
    if cfg.solver not in ("lbfgs", "lp"):
        raise ValueError(f"solver must be 'lbfgs' or 'lp', got {cfg.solver!r}.")


def _fit_exactly(problem: _Problem, cfg: OptimConfig) -> HaloFitResult:
    """``solver="lp"``: the exact minimum of the lag-1 total variation."""
    solution = solve_tv_lp(problem.pixels, problem.times, problem.dt_nom, gap_tol=cfg.gap_tol)
    raw_flux = solution.weights @ problem.pixels
    return HaloFitResult(
        weights=solution.weights,
        norm_flux=_unit_mean_flux(raw_flux),
        raw_flux=raw_flux,
        inlier_mask=np.ones(problem.times.size, dtype=bool),
        loss_init=solution.tv_mean_cold,
        loss_final=solution.tv_mean,
        converged=True,
        n_steps=solution.n_iter,
        kkt_gap=solution.rel_gap,
        fw_gap=float("nan"),
        exit_reason="lp_optimal",
        kkt_tol=LP_REL_GAP_TOL,
    )


def _refit_without_outliers(
    problem: _Problem, cfg: OptimConfig, eps_eff: float, first: _Pass
) -> tuple[_Problem, _Pass, np.ndarray] | None:
    """Drop the outliers of the first light curve and fit again, starting from that fit.

    Returns the problem without them, the new fit and the inlier mask, or ``None`` if there is
    nothing to drop or too little would be left.
    """
    inliers = cadence_scaled_sigclip_mask(
        first.weights @ problem.pixels,
        problem.times,
        dt_days=problem.dt_nom,
        window_days=cfg.window_days,
        sigma_lower=cfg.sigma_lower,
        sigma_upper=cfg.sigma_upper,
    )
    if np.all(inliers) or int(np.sum(inliers)) < min_cadences(problem.objective_name, cfg.lag):
        return None
    kept = problem.only(inliers)
    return kept, _solve_single_pass(kept, cfg, fixed_eps_eff=eps_eff, u_init=first.logits), inliers


def optimise_halo(
    pixels: np.ndarray | jax.Array,
    times: np.ndarray | jax.Array | None = None,
    *,
    w_init: np.ndarray | jax.Array | None = None,
    config: OptimConfig | None = None,
    legacy_tv: bool | None = None,
    **options: Any,
) -> HaloFitResult:
    """Find the non-negative pixel weights, summing to one, that give the smoothest light curve.

    Parameters
    ----------
    pixels : array-like, shape ``(M, N)``
        Flux of the ``M`` halo pixels over ``N`` valid cadences.
    times : array-like, shape ``(N,)``, optional
        Strictly increasing timestamps in days. Defaults to a uniform 30-min cadence.
    w_init : array-like, shape ``(M,)``, optional
        Starting weights (default uniform ``1 / M``, or uniform over the pixels of positive
        mean flux if the mean of all pixels is not positive).
    config : OptimConfig, optional
        The options.
    legacy_tv : bool, optional
        Deprecated; has no effect.
    **options
        Any field of :class:`OptimConfig`, by name: ``objective``, ``lag``, ``sigclip``,
        ``maxiter``, ``solver``, ... These override ``config``; ``None`` means "not given".

    Notes
    -----
    With ``sigclip=True`` outliers are left out of the weight fit and of the normalisation, but
    ``raw_flux`` and ``norm_flux`` still cover every cadence; see ``inlier_mask``.

    ``solver="lp"`` finds the exact minimum of the unsmoothed lag-1 total variation with HiGHS
    (the formulation is in :mod:`halophot.lp`). It supports only ``objective="tv"``, ``lag=1``,
    ``sigclip=False`` and ``compute_uncertainty=False``, and raises ``ValueError`` for anything
    else. Of the other options it uses only ``gap_tol``.
    """
    if legacy_tv is not None:
        warn_user(
            "legacy_tv is deprecated and has no effect; halophot now optimizes "
            "physical simplex weights directly.",
            DeprecationWarning,
        )
    check_names("optimise_halo", options, _FIELDS)
    fit = fit_weights(pixels, times, w_init=w_init, config=config, **options)
    warn_if_not_converged(fit)
    return fit


@in_float64
def fit_weights(
    pixels: np.ndarray | jax.Array,
    times: np.ndarray | jax.Array | None = None,
    *,
    w_init: np.ndarray | jax.Array | None = None,
    config: OptimConfig | None = None,
    **options: Any,
) -> HaloFitResult:
    """:func:`optimise_halo`, but the caller must call :func:`warn_if_not_converged` itself."""
    given = {name: value for name, value in options.items() if value is not None}
    as_given = replace(config or OptimConfig(), **given)
    cfg = replace(as_given, **{name: _as_field_type(name, v) for name, v in given.items()})
    _check_options(cfg)

    if cfg.solver == "lp":
        # Test the values as given: int(True) is 1, but lag=True is a mistake.
        problem_with_lp = lp_option_error(as_given)
        if problem_with_lp is not None:
            raise ValueError(problem_with_lp)
        return _fit_exactly(_checked_problem(pixels, times, cfg), cfg)

    problem = _checked_problem(pixels, times, cfg)
    m_pix = problem.pixels.shape[0]
    steps = compute_step_mask(
        problem.times, lag=cfg.lag, dt_nom=problem.dt_nom, gap_tol=cfg.gap_tol
    )
    n_steps = int(np.sum(steps))
    if m_pix > 1 and n_steps > 0 and m_pix >= 0.5 * n_steps:
        warn_user(
            f"There are {m_pix} halo pixels to weight but only {n_steps} usable steps between "
            "cadences, so the weights can fit the noise. Check how many cadences were removed "
            "(halo_quality), or use fewer pixels (a narrower rr, or sub=2)."
        )

    eps_eff = _smoothing(problem, cfg)
    start = None if w_init is None else np.asarray(w_init, dtype=np.float64)
    fit = _solve_single_pass(problem, cfg, fixed_eps_eff=eps_eff, w_init=start)
    fitted, pass1 = problem, None
    inliers = np.ones(problem.times.size, dtype=bool)
    if cfg.sigclip:
        refit = _refit_without_outliers(problem, cfg, eps_eff, fit)
        if refit is not None:
            pass1 = fit.diagnostics
            fitted, fit, inliers = refit

    diagnostics = fit.diagnostics
    raw_flux = fit.weights @ problem.pixels
    # The outliers stay in the light curve, but do not set its mean.
    mean = float(np.mean(raw_flux[inliers]))
    weight_std = jackknife_weights = None
    if cfg.compute_uncertainty:
        weight_std, jackknife_weights = _jackknife(
            fitted, fit.weights, cfg, eps_eff, cfg.jackknife_blocks
        )

    return HaloFitResult(
        weights=fit.weights,
        norm_flux=raw_flux / (mean if abs(mean) > 1e-30 else 1.0),
        raw_flux=raw_flux,
        inlier_mask=inliers,
        loss_init=diagnostics.loss_init,
        loss_final=diagnostics.loss_final,
        weight_std=weight_std,
        jackknife_weights=jackknife_weights,
        converged=diagnostics.converged,
        n_steps=diagnostics.n_steps,
        kkt_gap=diagnostics.kkt_gap,
        fw_gap=fit.fw_gap,
        exit_reason=diagnostics.exit_reason,
        kkt_tol=diagnostics.kkt_tol,
        pass1=pass1,
    )
