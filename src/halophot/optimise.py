"""Halo weight optimization via trust-capped L-BFGS, spike clipping, and orbit block jackknife."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from astropy.stats import mad_std, sigma_clip

from ._precision import in_float64
from .objectives import compute_step_mask, normalized_flux, resolve_objective
from .simplex import initial_logits, logits_to_weights, weights_to_logits

__all__ = [
    "HaloFitResult",
    "OptimConfig",
    "cadence_scaled_savgol_window",
    "cadence_scaled_sigclip_mask",
    "optimise_halo",
    "orbit_block_jackknife",
]


@dataclass(frozen=True)
class OptimConfig:
    """Configuration for :func:`optimise_halo`.

    ``du_max = 1.5`` caps per-iteration infinity-norm logit steps to
    ``||Delta u||_inf <= 1.5`` (bounding single-step unnormalized weight changes
    to ``exp(1.5)`` ~ 4.5x), ``memory_size = 20`` sets the L-BFGS secant history
    depth, and ``max_lifts = 6`` bounds mid-run coordinate-lifting passes for
    KKT-violating deeply suppressed pixels.
    """

    objective: str | Callable[..., Any] = "tv"
    lag: int = 1
    tau: float | None = None
    epsilon: float = 1e-2
    maxiter: int = 500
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


@dataclass(frozen=True)
class HaloFitResult:
    """Result of :func:`optimise_halo` on active halo pixels.

    ``converged=True`` indicates either exact simplex KKT stationarity
    (``exit_reason == "kkt"``) or objective stagnation / line-search exhaustion
    at a feasible point with zero suppressed KKT violators
    (``exit_reason in ("stagnation", "line_search")``).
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


def cadence_scaled_sigclip_mask(
    flux: np.ndarray,
    times: np.ndarray | None = None,
    *,
    dt_days: float | None = None,
    window_days: float = 0.02,
    sigma_lower: float = 10.0,
    sigma_upper: float = 3.0,
    gap_factor: float = 3.0,
) -> np.ndarray:
    """Return a boolean inlier mask using a gap-aware local leave-one-out median detector.

    Scales the local half-width to ``window_days`` via
    ``half_width = clamp(round(0.5 * window_days / dt_days), 3, 15)`` so a
    default ``window_days = 0.02`` (~29 min) yields ``half_width = 15`` at 20 s
    (catching 5-cadence 100 s bursts cleanly) and ``half_width = 7`` at 2 min,
    while preserving multi-hour eclipses and never bridging downlink gaps.
    """
    y = np.asarray(flux, dtype=np.float64)
    n_cad = y.shape[0]
    t_arr = np.asarray(times, dtype=np.float64) if times is not None else None
    fin_mask = np.isfinite(y) if t_arr is None else (np.isfinite(y) & np.isfinite(t_arr))

    if n_cad < 3:
        return fin_mask.copy()

    fin_idx = np.flatnonzero(fin_mask)
    if fin_idx.size == 0:
        return np.zeros(n_cad, dtype=bool)

    if dt_days is None:
        if t_arr is not None:
            diffs = np.diff(t_arr[fin_idx])
            pos = diffs[diffs > 0.0]
            dt_val = float(np.median(pos)) if pos.size > 0 else (1.0 / 48.0)
        else:
            dt_val = 1.0 / 48.0
    else:
        dt_val = float(dt_days)

    if not np.isfinite(dt_val) or dt_val <= 0.0:
        raise ValueError(f"dt_days must be finite and > 0, got {dt_val!r}.")
    if not np.isfinite(window_days) or window_days <= 0.0:
        raise ValueError(f"window_days must be finite and > 0, got {window_days!r}.")

    hw = max(3, min(15, int(round(0.5 * float(window_days) / dt_val))))
    nbr_offsets = np.concatenate([np.arange(-hw, 0, dtype=np.intp), np.arange(1, hw + 1, dtype=np.intp)])

    if t_arr is not None:
        breaks = np.flatnonzero(np.diff(t_arr[fin_idx]) > gap_factor * dt_val) + 1
    else:
        breaks = np.flatnonzero(np.diff(fin_idx) > 1) + 1
    segments = np.split(fin_idx, breaks)

    baseline = np.full(n_cad, np.nan, dtype=np.float64)
    for seg in segments:
        seg_len = seg.size
        if seg_len == 0:
            continue
        ys = y[seg]
        if seg_len < 5:
            baseline[seg] = float(np.median(ys))
            continue

        b_seg = np.empty(seg_len, dtype=np.float64)
        hw_seg = min(hw, (seg_len - 1) // 2)
        offsets_seg = (
            nbr_offsets
            if hw_seg == hw
            else np.concatenate([np.arange(-hw_seg, 0, dtype=np.intp), np.arange(1, hw_seg + 1, dtype=np.intp)])
        )
        centres = np.arange(hw_seg, seg_len - hw_seg, dtype=np.intp)
        if centres.size > 0:
            b_seg[centres] = np.median(ys[centres[:, None] + offsets_seg[None, :]], axis=1)

        # Robust local Theil-Sen linear prediction near segment boundaries.
        ts = t_arr[seg] if t_arr is not None else np.arange(seg_len, dtype=np.float64)
        edge_win = min(seg_len, max(7, 2 * hw_seg + 1))
        edge_indices = list(range(hw_seg)) + list(range(seg_len - hw_seg, seg_len))
        for j in edge_indices:
            lo = max(0, min(j - edge_win // 2, seg_len - edge_win))
            hi = lo + edge_win
            others = np.array([k for k in range(lo, hi) if k != j], dtype=np.intp)
            to = ts[others]
            yo = ys[others]
            dt_mat = to[:, None] - to[None, :]
            dy_mat = yo[:, None] - yo[None, :]
            upper = np.triu(np.abs(dt_mat) > 0.0, k=1)
            slope = float(np.median(dy_mat[upper] / dt_mat[upper])) if np.any(upper) else 0.0
            b_seg[j] = float(np.median(yo + slope * (ts[j] - to)))

        baseline[seg] = b_seg

    inliers = np.zeros(n_cad, dtype=bool)
    fin_all = fin_mask & np.isfinite(baseline)
    if np.any(fin_all):
        clipped = sigma_clip(
            y[fin_all] - baseline[fin_all],
            sigma_lower=sigma_lower,
            sigma_upper=sigma_upper,
            stdfunc=mad_std,
        )
        inliers[fin_all] = ~np.ma.getmaskarray(clipped)
    return inliers


def _estimate_initial_scale(
    f0: np.ndarray,
    step_mask: np.ndarray,
    *,
    obj_name: str,
    lag: int,
) -> float:
    """Compute characteristic scale ``b_hat = max(median(|df_init|), 1e-30)`` with no floor bias."""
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
    """Compute O(M) diagonal pixel-scale preconditioning weights on simplex logits."""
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


def _simplex_kkt_weights(
    w: jax.Array,
    p_bar: jax.Array | None,
    p_rms: jax.Array | None,
    *,
    clamp_min_one: bool,
) -> jax.Array:
    """Return continuous per-coordinate brightness scaling factors for simplex KKT violations."""
    if p_bar is None:
        return jnp.ones_like(w)
    r_bar = jnp.dot(w, p_bar)
    p_denom = jnp.maximum(p_rms if p_rms is not None else p_bar, 1e-30)
    ratio = r_bar / p_denom
    scaled = jnp.maximum(1.0, ratio) if clamp_min_one else ratio
    return jnp.where(r_bar > 0.0, scaled, 1.0)


def _simplex_logit_grad_and_kkt(
    w: jax.Array,
    gw: jax.Array,
    scale: jax.Array,
    *,
    p_bar: jax.Array | None = None,
    p_rms: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Compute preconditioned softmax-logit gradient and brightness-invariant simplex KKT gap.

    For ``u = u_start + scale * xi`` and ``w = logits_to_weights(u)``, subtracting
    ``mean(u)`` inside ``logits_to_weights`` is translation-invariant, so the
    softmax chain rule gives ``g_xi = scale * w * (g_w - <w, g_w>)``. Weighting
    coordinate violations ``<w, g_w> - g_{w,i}`` by ``max(1, R_bar(w) / P_rms_i)``
    (falling back to ``P_bar_i`` when ``p_rms`` is omitted) makes ``gap_KKT(w)``
    continuous across ``P_bar_i = 0`` and brightness-scale invariant on faint
    complementary PSF-wing pixels while preserving the exact KKT zero set on
    ``Delta^{M-1}``.
    """
    w_dot_gw = jnp.dot(w, gw)
    g_xi = scale * w * (gw - w_dot_gw)
    viol = w_dot_gw - gw
    kkt_weight = _simplex_kkt_weights(w, p_bar, p_rms, clamp_min_one=True)
    kkt_gap = jnp.maximum(jnp.max(kkt_weight * viol), 0.0)
    return g_xi, kkt_gap


def _simplex_ref_kkt0(
    w0: jax.Array,
    gw0: jax.Array,
    p_bar: jax.Array | None,
    p_rms: jax.Array | None,
) -> jax.Array:
    """Compute initial brightness-invariant simplex KKT reference scale at ``w0``."""
    viol0 = jnp.dot(w0, gw0) - gw0
    ref_weight0 = _simplex_kkt_weights(w0, p_bar, p_rms, clamp_min_one=True)
    return jnp.maximum(jnp.max(ref_weight0 * viol0), 0.0)


def _lbfgs_two_loop_direction(
    g: jax.Array,
    s_buf: jax.Array,
    y_buf: jax.Array,
    rho_buf: jax.Array,
    head: jax.Array,
    count: jax.Array,
) -> jax.Array:
    """Compute ``-H_k g`` via two-loop L-BFGS with kink-safeguarded Barzilai-Borwein scaling."""
    m = s_buf.shape[0]

    def _first_loop(j: int, carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        q_curr, alphas = carry
        active = j < count
        slot = jnp.mod(head - 1 - j, m)
        a_j = jnp.where(active, rho_buf[slot] * jnp.dot(s_buf[slot], q_curr), 0.0)
        q_next = jnp.where(active, q_curr - a_j * y_buf[slot], q_curr)
        return q_next, alphas.at[j].set(a_j)

    q, alphas = jax.lax.fori_loop(
        0, m, _first_loop, (g, jnp.zeros(m, dtype=g.dtype))
    )

    idx = jnp.arange(m)
    slots = jnp.mod(head - 1 - idx, m)
    act_recent = idx < jnp.minimum(count, 6)
    sy_recent = jnp.sum(s_buf[slots] * y_buf[slots], axis=1)
    yy_recent = jnp.sum(y_buf[slots] * y_buf[slots], axis=1)
    gam_recent = jnp.where(
        act_recent & (sy_recent > 0.0), sy_recent / jnp.maximum(yy_recent, 1e-30), 0.0
    )
    bb_floor = 0.65 if g.shape[0] > 20 * m else 0.25
    gamma = jnp.where(
        (count > 0) & (gam_recent[0] > 0.0),
        jnp.maximum(gam_recent[0], bb_floor * jnp.max(gam_recent)),
        1.0,
    )
    r0 = gamma * q

    def _second_loop(t: int, r_curr: jax.Array) -> jax.Array:
        j = m - 1 - t
        active = j < count
        slot = jnp.mod(head - 1 - j, m)
        beta = jnp.where(active, rho_buf[slot] * jnp.dot(y_buf[slot], r_curr), 0.0)
        return jnp.where(active, r_curr + (alphas[j] - beta) * s_buf[slot], r_curr)

    return -jax.lax.fori_loop(0, m, _second_loop, r0)


class _LBFGSState(NamedTuple):
    """Named carry state for the trust-capped simplex L-BFGS ``jax.lax.while_loop``."""

    xi: jax.Array
    w: jax.Array
    v: jax.Array
    gw: jax.Array
    g: jax.Array
    s_buf: jax.Array
    y_buf: jax.Array
    rho_buf: jax.Array
    head: jax.Array
    count: jax.Array
    prev_du: jax.Array
    n_lifts: jax.Array
    best_xi: jax.Array
    best_v: jax.Array
    consec: jax.Array
    step: jax.Array
    converged: jax.Array
    failed: jax.Array
    exit_code: jax.Array = jnp.int32(0)
    lift_streak: jax.Array = jnp.int32(0)
    v_win: jax.Array = jnp.zeros(0)


class _StepProposal(NamedTuple):
    """Candidate quasi-Newton and steepest-descent directions with trust-capped step sizes."""

    p_init: jax.Array
    slope_init: jax.Array
    alpha0: jax.Array
    p_sd: jax.Array
    slope_sd: jax.Array
    alpha0_sd: jax.Array
    du_qn: jax.Array
    target_du_sd: jax.Array
    use_qn: jax.Array


class _LineSearchOutcome(NamedTuple):
    """Result of Armijo backtracking with steepest-descent fallback."""

    xi: jax.Array
    v: jax.Array
    ok: jax.Array
    halvings: jax.Array
    used_qn: jax.Array
    head: jax.Array
    count: jax.Array


def _suppressed_kkt_violations(
    w: jax.Array,
    gw: jax.Array,
    *,
    p_bar: jax.Array | None,
    p_rms: jax.Array | None,
    kkt_tol: jax.Array,
    supp_thresh: float | jax.Array,
) -> jax.Array:
    """Return boolean mask of suppressed coordinates violating ``kkt_tol``."""
    w_kkt = _simplex_kkt_weights(w, p_bar, p_rms, clamp_min_one=True)
    eff_viol = w_kkt * (jnp.dot(w, gw) - gw)
    return (w < supp_thresh) & (eff_viol > kkt_tol)


def _lift_suppressed_logits(
    eval_weights: Callable[[jax.Array], jax.Array],
    w_curr: jax.Array,
    v_curr: jax.Array,
    gw_curr: jax.Array,
    violating: jax.Array,
    *,
    p_bar: jax.Array | None = None,
    p_rms: jax.Array | None = None,
    beta0: float | jax.Array = 0.2,
    c1: float = 1e-4,
    max_ls: int = 48,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Monotone Armijo-backtracked Frank-Wolfe step weighted by brightness-invariant KKT residuals."""
    w_kkt = _simplex_kkt_weights(w_curr, p_bar, p_rms, clamp_min_one=True)
    eff_dir = jnp.where(violating, jnp.maximum(w_kkt * (jnp.dot(w_curr, gw_curr) - gw_curr), 0.0), 0.0)
    dir_sum = jnp.sum(eff_dir)
    unif = violating.astype(w_curr.dtype) / jnp.maximum(jnp.sum(violating.astype(w_curr.dtype)), 1.0)
    d_fw = jnp.where(dir_sum > 0.0, eff_dir / jnp.maximum(dir_sum, 1e-300), unif)
    slope = jnp.dot(d_fw - w_curr, gw_curr)
    b0 = jnp.asarray(beta0, dtype=w_curr.dtype)
    w_try0 = (1.0 - b0) * w_curr + b0 * d_fw
    v_try0 = eval_weights(w_try0)
    ok0 = (slope < 0.0) & jnp.isfinite(v_try0) & (v_try0 <= v_curr + c1 * b0 * slope)

    def _cond(c: tuple[jax.Array, jax.Array, jax.Array, jax.Array]) -> jax.Array:
        beta, _, ok, k = c
        return (beta > 0.0) & (~ok) & (k < max_ls)

    def _step(
        c: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        beta, _, _, k = c
        b_n = 0.5 * beta
        w_n = (1.0 - b_n) * w_curr + b_n * d_fw
        v_n = eval_weights(w_n)
        ok_n = (slope < 0.0) & jnp.isfinite(v_n) & (v_n <= v_curr + c1 * b_n * slope)
        return b_n, w_n, ok_n, k + 1

    _, w_fin, ok_fin, _ = jax.lax.while_loop(_cond, _step, (b0, w_try0, ok0, jnp.int32(0)))
    return weights_to_logits(w_fin), w_fin, ok_fin


def _armijo_backtrack(
    eval_xi: Callable[[jax.Array], jax.Array],
    xi: jax.Array,
    v_curr: jax.Array,
    p: jax.Array,
    slope: jax.Array,
    alpha0: jax.Array,
    *,
    c1: float = 1e-4,
    max_ls: int = 54,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Halve ``alpha`` from ``alpha0`` until the Armijo sufficient-decrease condition holds."""
    xi_try0 = xi + alpha0 * p
    v_try0 = eval_xi(xi_try0)
    ok0 = (alpha0 > 0.0) & jnp.isfinite(v_try0) & (v_try0 <= v_curr + c1 * alpha0 * slope)

    def _ls_cond(
        ls_carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> jax.Array:
        alpha, _, _, ok, halvings = ls_carry
        return (alpha > 0.0) & (~ok) & (halvings < max_ls)

    def _ls_body(
        ls_carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        alpha, _, _, _, halvings = ls_carry
        alpha_next = 0.5 * alpha
        xi_try = xi + alpha_next * p
        v_try = eval_xi(xi_try)
        ok_next = (alpha_next > 0.0) & jnp.isfinite(v_try) & (v_try <= v_curr + c1 * alpha_next * slope)
        return alpha_next, xi_try, v_try, ok_next, halvings + 1

    return jax.lax.while_loop(_ls_cond, _ls_body, (alpha0, xi_try0, v_try0, ok0, jnp.int32(0)))


def _propose_search_step(
    state: _LBFGSState,
    scale: jax.Array,
    *,
    du_max: float,
    supp_thresh: float,
) -> _StepProposal:
    """Compute trust-capped two-loop L-BFGS and ``||g||_inf``-normalized steepest-descent steps."""
    p_qn = _lbfgs_two_loop_direction(
        state.g, state.s_buf, state.y_buf, state.rho_buf, state.head, state.count
    )
    slope_qn = jnp.dot(state.g, p_qn)
    use_qn = (state.count > 0) & jnp.all(jnp.isfinite(p_qn)) & (slope_qn < 0.0)

    g_inf = jnp.max(jnp.abs(state.g))
    has_grad = g_inf > 0.0
    g_unit = jnp.where(has_grad, state.g / jnp.where(has_grad, g_inf, 1.0), 0.0)
    p_sd = -g_unit
    slope_sd = -g_inf * jnp.dot(g_unit, g_unit)
    du_sd = jnp.max(jnp.abs(scale * p_sd))
    grad_du = jnp.max(jnp.abs(scale * state.g))
    target_du_sd = jnp.where(
        state.step == 0,
        du_max,
        jnp.minimum(du_max, jnp.maximum(jnp.maximum(state.prev_du, grad_du), 1e-12)),
    )
    alpha0_sd = jnp.where(has_grad & (slope_sd < 0.0), target_du_sd / jnp.maximum(du_sd, 1e-30), 0.0)

    du_vec = scale * p_qn
    du_centered = du_vec - jnp.dot(state.w, du_vec)
    du_qn = jnp.max(
        jnp.where((state.w >= supp_thresh) | (du_centered > 0.0), jnp.abs(du_centered), 0.0)
    )
    alpha0_qn = jnp.where(slope_qn < 0.0, jnp.minimum(1.0, du_max / jnp.maximum(du_qn, 1e-30)), 0.0)
    return _StepProposal(
        p_init=jnp.where(use_qn, p_qn, p_sd),
        slope_init=jnp.where(use_qn, slope_qn, slope_sd),
        alpha0=jnp.where(use_qn, alpha0_qn, alpha0_sd),
        p_sd=p_sd,
        slope_sd=slope_sd,
        alpha0_sd=alpha0_sd,
        du_qn=du_qn,
        target_du_sd=target_du_sd,
        use_qn=use_qn,
    )


def _backtrack_with_sd_fallback(
    eval_xi: Callable[[jax.Array], jax.Array],
    state: _LBFGSState,
    proposal: _StepProposal,
) -> _LineSearchOutcome:
    """Run Armijo backtracking along ``p_init`` and reset to steepest descent if QN stalls."""
    _, xi_first, v_first, ok_first, halv_first = _armijo_backtrack(
        eval_xi, state.xi, state.v, proposal.p_init, proposal.slope_init, proposal.alpha0
    )

    def _retry_sd(_: None) -> _LineSearchOutcome:
        _, xi_sd, v_sd, ok_sd, halv_sd = _armijo_backtrack(
            eval_xi, state.xi, state.v, proposal.p_sd, proposal.slope_sd, proposal.alpha0_sd
        )
        return _LineSearchOutcome(
            xi=xi_sd, v=v_sd, ok=ok_sd, halvings=halv_sd, used_qn=jnp.bool_(False),
            head=jnp.int32(0), count=jnp.int32(0),
        )

    def _keep_initial(_: None) -> _LineSearchOutcome:
        return _LineSearchOutcome(
            xi=xi_first,
            v=v_first,
            ok=ok_first,
            halvings=halv_first,
            used_qn=proposal.use_qn,
            head=jnp.where(proposal.use_qn, state.head, jnp.int32(0)),
            count=jnp.where(proposal.use_qn, state.count, jnp.int32(0)),
        )

    return jax.lax.cond((~ok_first) & proposal.use_qn, _retry_sd, _keep_initial, operand=None)


def _maybe_lift_stalled_coords(
    state: _LBFGSState,
    ls_out: _LineSearchOutcome,
    proposal: _StepProposal,
    *,
    eval_weights: Callable[[jax.Array], jax.Array],
    u_base: jax.Array,
    scale: jax.Array,
    viol_curr: jax.Array,
    wide_viol_curr: jax.Array,
    kkt_curr: jax.Array,
    kkt_scale0: jax.Array,
    p_bar: jax.Array | None,
    p_rms: jax.Array | None,
    m_float: float,
    du_max: float,
    lift_ftol: jax.Array,
    atol: float,
    v_scale: jax.Array,
    min_qn_for_lift: int,
    max_lifts: int,
    wide_cut: int | jax.Array,
    polish_cut: int | jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run a monotone Frank-Wolfe macro-lift only when active-subspace progress genuinely stalls."""
    du_p = scale * proposal.p_init - jnp.dot(state.w, scale * proposal.p_init)
    macro_du = jnp.max(jnp.where((state.w >= (1e-2 / m_float)) | (du_p > 0.0), jnp.abs(du_p), 0.0))
    qn_cap = (proposal.alpha0 * macro_du >= 0.999 * du_max) & (ls_out.halvings == 0)
    sd_cap = (proposal.target_du_sd >= 0.999 * du_max) & (ls_out.halvings == 0)
    was_capped_ls = jnp.where(ls_out.used_qn, qn_cap, sd_cap)
    v_ls = jnp.where(ls_out.ok, ls_out.v, state.v)
    step_small_ls = (
        ls_out.ok & (~was_capped_ls) & (v_ls <= state.v + 1e-12 * v_scale)
        & (jnp.abs(state.v - v_ls) <= lift_ftol * v_scale + atol)
    )
    streak = jnp.where(step_small_ls & (ls_out.count >= min_qn_for_lift), state.lift_streak + 1, jnp.int32(0))
    polish_ok = (state.n_lifts == 0) | (state.step < polish_cut)
    use_wide = (state.step < wide_cut) & (state.n_lifts < min(max_lifts, 3)) & (kkt_curr > 0.008 * kkt_scale0)
    cand_mask = jnp.where(use_wide, wide_viol_curr, viol_curr)
    stall_lift = step_small_ls & (streak >= 2) & polish_ok & (state.n_lifts < max_lifts)
    try_lift = (((~ls_out.ok) & (state.n_lifts < max_lifts)) | stall_lift) & jnp.any(cand_mask)

    def _apply_lift(_: None) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        u_new, w_fin, ok_lift = _lift_suppressed_logits(
            eval_weights, state.w, state.v, state.gw, cand_mask, p_bar=p_bar, p_rms=p_rms
        )
        xi_new = (u_new - u_base) / jnp.maximum(scale, 1e-30)
        macro = ok_lift & (jnp.max(jnp.where(cand_mask, w_fin - state.w, 0.0)) > (1e-6 / m_float))
        rst = macro & (m_float <= 20.0 * state.s_buf.shape[0])
        return (
            jnp.where(macro, xi_new, ls_out.xi), jnp.where(macro, jnp.bool_(True), ls_out.ok),
            jnp.where(rst, jnp.int32(0), ls_out.head), jnp.where(rst, jnp.int32(0), ls_out.count),
            jnp.where(macro, state.n_lifts + 1, state.n_lifts), macro,
        )

    def _keep_ls(_: None) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        return ls_out.xi, ls_out.ok, ls_out.head, ls_out.count, state.n_lifts, jnp.bool_(False)

    xi_c, step_ok, head_e, count_e, n_lifts_n, did_l = jax.lax.cond(try_lift, _apply_lift, _keep_ls, None)
    return xi_c, step_ok, head_e, count_e, n_lifts_n, did_l, did_l | was_capped_ls, jnp.where(did_l, jnp.int32(0), streak)


def _accept_candidate_step(
    state: _LBFGSState,
    vg_w: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
    u_base: jax.Array,
    scale: jax.Array,
    xi_cand: jax.Array,
    step_ok: jax.Array,
    p_bar: jax.Array | None,
    p_rms: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Evaluate candidate weights/gradients and guard against non-finite trials."""
    w_cand = logits_to_weights(u_base + scale * xi_cand)
    v_cand, gw_cand = vg_w(w_cand)
    g_cand, _ = _simplex_logit_grad_and_kkt(w_cand, gw_cand, scale, p_bar=p_bar, p_rms=p_rms)
    finite_step = (
        step_ok & jnp.all(jnp.isfinite(xi_cand)) & jnp.isfinite(v_cand)
        & jnp.all(jnp.isfinite(gw_cand)) & jnp.all(jnp.isfinite(g_cand))
    )
    xi_next = jnp.where(finite_step, xi_cand, state.xi)
    w_next = jnp.where(finite_step, w_cand, state.w)
    v_next = jnp.where(finite_step, v_cand, state.v)
    gw_next = jnp.where(finite_step, gw_cand, state.gw)
    g_next = jnp.where(finite_step, g_cand, state.g)
    return finite_step, xi_next, w_next, v_next, gw_next, g_next


def _update_secant_ring_buffer(
    state: _LBFGSState,
    s_k: jax.Array,
    y_k: jax.Array,
    head_eff: jax.Array,
    count_eff: jax.Array,
    *,
    do_mid_lift: jax.Array,
    finite_step: jax.Array,
    memory_size: int,
    tiny_val: float,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Push ``(s_k, y_k)`` onto the L-BFGS ring buffer when positive secant curvature holds."""
    sy = jnp.dot(s_k, y_k)
    keep_lift = (s_k.shape[0] > 20 * memory_size) & (count_eff > 0)
    curv_ok = (
        finite_step
        & ((~do_mid_lift) | keep_lift)
        & (sy > 1e-12 * jnp.linalg.norm(s_k) * jnp.linalg.norm(y_k))
        & (sy > tiny_val)
    )
    rho_k = 1.0 / jnp.where(curv_ok, sy, 1.0)
    s_buf_next = jnp.where(curv_ok, state.s_buf.at[head_eff].set(s_k), state.s_buf)
    y_buf_next = jnp.where(curv_ok, state.y_buf.at[head_eff].set(y_k), state.y_buf)
    rho_buf_next = jnp.where(curv_ok, state.rho_buf.at[head_eff].set(rho_k), state.rho_buf)
    head_next = jnp.where(curv_ok, jnp.mod(head_eff + 1, memory_size), head_eff)
    count_next = jnp.where(curv_ok, jnp.minimum(count_eff + 1, memory_size), count_eff)
    return s_buf_next, y_buf_next, rho_buf_next, head_next, count_next


def _evaluate_simplex_convergence(
    state: _LBFGSState,
    w_next: jax.Array,
    v_next: jax.Array,
    gw_next: jax.Array,
    best_v_n: jax.Array,
    *,
    count_n: jax.Array,
    n_lifts_n: jax.Array,
    do_mid_lift: jax.Array,
    scale: jax.Array,
    p_bar: jax.Array | None,
    p_rms: jax.Array | None,
    viol_curr: jax.Array,
    wide_viol_curr: jax.Array,
    kkt_scale0: jax.Array,
    kkt_tol: jax.Array,
    kkt_stag_tol: jax.Array,
    ftol: jax.Array,
    kink_ftol: jax.Array,
    atol: float,
    v_scale: jax.Array,
    supp_thresh: float,
    wide_thresh: float,
    min_qn_for_lift: int,
    max_lifts: int,
    wide_cut: int | jax.Array,
    deep_cut: int | jax.Array,
    finite_step: jax.Array,
    was_capped: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Evaluate exact simplex KKT optimality and undamped KKT-guarded objective stagnation."""
    _, kkt_curr = _simplex_logit_grad_and_kkt(state.w, state.gw, scale, p_bar=p_bar, p_rms=p_rms)
    _, kkt_next = _simplex_logit_grad_and_kkt(w_next, gw_next, scale, p_bar=p_bar, p_rms=p_rms)
    viol_next = _suppressed_kkt_violations(w_next, gw_next, p_bar=p_bar, p_rms=p_rms, kkt_tol=kkt_tol, supp_thresh=supp_thresh)
    wide_next = _suppressed_kkt_violations(w_next, gw_next, p_bar=p_bar, p_rms=p_rms, kkt_tol=kkt_tol, supp_thresh=wide_thresh)
    at_best = v_next <= best_v_n + 1e-12 * v_scale
    kkt_ok = finite_step & at_best & (kkt_next <= kkt_tol)
    v_win_raw = jnp.concatenate([state.v_win[1:], jnp.expand_dims(best_v_n, 0)])
    v_win_next = jnp.where(do_mid_lift, jnp.full_like(state.v_win, best_v_n), v_win_raw)
    can_wide = (max_lifts > 0) & (n_lifts_n < min(max_lifts, 3)) & (state.step < wide_cut) & (kkt_next > 0.008 * kkt_scale0)
    no_pending = (~can_wide) | ((~jnp.any(wide_viol_curr)) & (~jnp.any(wide_next)))
    deep_ready = (count_n >= min_qn_for_lift) & (state.step >= deep_cut) & no_pending & (kkt_next <= kkt_stag_tol)
    eff_ftol = jnp.where(deep_ready, kink_ftol, ftol)
    dv_abs = jnp.abs(state.v - v_next)
    near_kkt = (kkt_next <= 3500.0 * kkt_tol) & (dv_abs <= 0.1 * kkt_tol)
    win_small = (state.step >= 35) & (jnp.abs(state.v_win[0] - best_v_n) <= 10.0 * (eff_ftol * v_scale + atol + 0.02 * kkt_tol))
    step_small = (
        finite_step & (~was_capped) & (v_next <= state.v + 1e-12 * v_scale)
        & ((dv_abs <= eff_ftol * v_scale + atol) | near_kkt | win_small)
    )
    consec_next = jnp.where(step_small, state.consec + 1, jnp.int32(0))
    no_supp = (~jnp.any(viol_curr)) & (~jnp.any(viol_next)) & no_pending
    stag_ok = finite_step & (~was_capped) & (state.step >= 25) & (consec_next >= 6) & at_best & no_supp & (kkt_next <= kkt_stag_tol)
    ls_min_ok = (~finite_step) & jnp.isfinite(state.v) & (state.v <= state.best_v + 1e-12 * v_scale) & (~jnp.any(viol_curr)) & (kkt_curr <= kkt_stag_tol)
    conv, failed = kkt_ok | stag_ok | ls_min_ok, (~finite_step) & (~ls_min_ok)
    code = jnp.where(kkt_ok, jnp.int32(1), jnp.where(stag_ok, jnp.int32(2), jnp.where(ls_min_ok, jnp.int32(3), jnp.where(failed, jnp.int32(-1), jnp.int32(0)))))
    return consec_next, v_win_next, conv, failed, code


def _anchor_cold_kkt_scale(
    vg_w: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
    w_raw: jax.Array,
    v_raw: jax.Array,
    gw_raw: jax.Array,
    p_bar: jax.Array | None,
    p_rms: jax.Array | None,
    u_ref: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute initial and cold-reference objective/KKT scale factors for stopping tolerances."""
    v_abs = jnp.abs(v_raw)
    scale_raw = jnp.maximum(v_abs, _simplex_ref_kkt0(w_raw, gw_raw, p_bar, p_rms))
    if u_ref is None:
        return scale_raw, scale_raw, v_abs
    w_cold = logits_to_weights(u_ref - jnp.mean(u_ref))
    v_cold, gw_cold = vg_w(w_cold)
    cold_scale = jnp.maximum(jnp.abs(v_cold), _simplex_ref_kkt0(w_cold, gw_cold, p_bar, p_rms))
    return jnp.maximum(scale_raw, cold_scale), cold_scale, jnp.maximum(v_abs, jnp.abs(v_cold))


def _init_simplex_lbfgs_state(
    eval_weights: Callable[[jax.Array], jax.Array],
    vg_w: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
    u_start: jax.Array,
    scale: jax.Array,
    *,
    rtol: float,
    atol: float,
    du_max: float,
    memory_size: int,
    max_lifts: int,
    supp_thresh: float,
    m_float: float,
    p_bar: jax.Array | None,
    p_rms: jax.Array | None,
    u_ref: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, _LBFGSState]:
    """Anchor cold/warm KKT tolerance, unfreeze violating warm-start logits, and build state 0."""
    tiny_val = jnp.finfo(u_start.dtype).tiny
    u_init_c = u_start - jnp.mean(u_start)
    w_raw = logits_to_weights(u_init_c)
    v_raw, gw_raw = vg_w(w_raw)
    scale_raw, cold_scale, v_ref0 = _anchor_cold_kkt_scale(vg_w, w_raw, v_raw, gw_raw, p_bar, p_rms, u_ref)
    tol_raw = jnp.maximum(rtol * scale_raw + atol * jnp.minimum(1.0, scale_raw), tiny_val)
    viol0 = _suppressed_kkt_violations(
        w_raw, gw_raw, p_bar=p_bar, p_rms=p_rms, kkt_tol=tol_raw, supp_thresh=supp_thresh
    )

    def _lift_init(_: None) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        u_l, _, ok_l = _lift_suppressed_logits(
            eval_weights, w_raw, v_raw, gw_raw, viol0, p_bar=p_bar, p_rms=p_rms
        )
        u_eff = jnp.where(ok_l, u_l, u_init_c)
        w_l = logits_to_weights(u_eff)
        return (u_eff, w_l, *vg_w(w_l))

    u_base, w0, v0, gw0 = jax.lax.cond(
        (max_lifts > 0) & jnp.any(viol0), _lift_init, lambda _: (u_init_c, w_raw, v_raw, gw_raw), operand=None
    )
    xi0 = jnp.zeros_like(u_base)
    g0, kkt0 = _simplex_logit_grad_and_kkt(w0, gw0, scale, p_bar=p_bar, p_rms=p_rms)
    kkt_scale0 = jnp.maximum(jnp.maximum(jnp.abs(v0), _simplex_ref_kkt0(w0, gw0, p_bar, p_rms)), cold_scale)
    kkt_tol = jnp.maximum(rtol * kkt_scale0 + atol * jnp.minimum(1.0, kkt_scale0), tiny_val)
    finite0 = jnp.isfinite(v0) & jnp.all(jnp.isfinite(gw0)) & jnp.all(jnp.isfinite(g0))
    conv0 = finite0 & ((kkt0 == 0.0) | (kkt0 <= kkt_tol))
    code0 = jnp.where(~finite0, jnp.int32(-1), jnp.where(conv0, jnp.int32(1), jnp.int32(0)))
    n_dim = u_base.shape[0]
    state0 = _LBFGSState(
        xi=xi0, w=w0, v=v0, gw=gw0, g=g0,
        s_buf=jnp.zeros((memory_size, n_dim), dtype=u_base.dtype),
        y_buf=jnp.zeros((memory_size, n_dim), dtype=u_base.dtype),
        rho_buf=jnp.zeros(memory_size, dtype=u_base.dtype),
        head=jnp.int32(0), count=jnp.int32(0),
        prev_du=jnp.asarray(du_max, dtype=u_base.dtype), n_lifts=jnp.int32(0),
        best_xi=xi0, best_v=v0, consec=jnp.int32(0), step=jnp.int32(0),
        converged=conv0, failed=~finite0, exit_code=code0,
        lift_streak=jnp.int32(0), v_win=jnp.full(10, v0, dtype=u_base.dtype),
    )
    return u_base, kkt_tol, kkt_scale0, jnp.maximum(v_ref0, jnp.abs(v0)), state0


def _run_simplex_lbfgs_loop(
    eval_weights: Callable[[jax.Array], jax.Array],
    u_start: jax.Array,
    scale: jax.Array,
    max_steps: int,
    rtol: float,
    atol: float,
    *,
    du_max: float = 1.5,
    memory_size: int = 20,
    max_lifts: int = 6,
    p_bar: jax.Array | None = None,
    p_rms: jax.Array | None = None,
    u_ref: jax.Array | None = None,
    return_exit_code: bool = False,
) -> Any:
    """Run trust-capped two-loop L-BFGS with Armijo backtracking and simplex KKT stopping."""
    vg_w = jax.value_and_grad(eval_weights)
    m_float = float(max(u_start.shape[0], 1))
    rank_def = m_float > 20.0 * memory_size
    rank_r = max(1.0, m_float / max(20.0 * memory_size, 1.0))
    supp_thresh = 1e-6 / m_float
    wide_thresh = min(0.16, 1e-2 * (rank_r**3)) / m_float
    tiny_val = jnp.finfo(u_start.dtype).tiny
    ftol = jnp.maximum(11.0 * rtol, 1e-14)
    kink_ftol = jnp.maximum((65.0 if rank_def else 265.0) * rtol, 1e-14)
    lift_ftol = jnp.maximum(950.0 * rtol, 9.5e-5)
    min_qn_for_lift = min(15, max(memory_size - 5, 4))
    wide_cut = jnp.maximum(max_steps - 130, max_steps // 2)
    polish_cut = jnp.maximum(max_steps - 90, (2 * max_steps) // 3)
    deep_cut = jnp.maximum(180, max_steps - (14 if rank_def else 38))

    u_base, kkt_tol, kkt_scale0, _, state0 = _init_simplex_lbfgs_state(
        eval_weights, vg_w, u_start, scale, rtol=rtol, atol=atol, du_max=du_max,
        memory_size=memory_size, max_lifts=max_lifts, supp_thresh=1e-4 / m_float,
        m_float=m_float, p_bar=p_bar, p_rms=p_rms, u_ref=u_ref,
    )
    kkt_stag_tol = jnp.maximum(10.0 * kkt_tol, 0.088 * jnp.sqrt(jnp.maximum(rtol, 1e-30) / 1e-7) * kkt_scale0)
    v0 = state0.v

    def _eval_xi(xi: jax.Array) -> jax.Array:
        return eval_weights(logits_to_weights(u_base + scale * xi))

    def _cond(state: _LBFGSState) -> jax.Array:
        return (~state.converged) & (~state.failed) & (state.step < max_steps)

    def _body(state: _LBFGSState) -> _LBFGSState:
        proposal = _propose_search_step(state, scale, du_max=du_max, supp_thresh=supp_thresh)
        ls_out = _backtrack_with_sd_fallback(_eval_xi, state, proposal)
        v_scale = jnp.maximum(jnp.abs(state.v), tiny_val)
        _, kkt_c = _simplex_logit_grad_and_kkt(state.w, state.gw, scale, p_bar=p_bar, p_rms=p_rms)
        viol_curr = _suppressed_kkt_violations(state.w, state.gw, p_bar=p_bar, p_rms=p_rms, kkt_tol=kkt_tol, supp_thresh=supp_thresh)
        wide_curr = _suppressed_kkt_violations(state.w, state.gw, p_bar=p_bar, p_rms=p_rms, kkt_tol=kkt_tol, supp_thresh=wide_thresh)
        xi_cand, step_ok, head_eff, count_eff, n_lifts_next, do_mid_lift, was_capped, streak_n = _maybe_lift_stalled_coords(
            state, ls_out, proposal, eval_weights=eval_weights, u_base=u_base, scale=scale,
            viol_curr=viol_curr, wide_viol_curr=wide_curr, kkt_curr=kkt_c, kkt_scale0=kkt_scale0,
            p_bar=p_bar, p_rms=p_rms, m_float=m_float, du_max=du_max, lift_ftol=lift_ftol,
            atol=atol, v_scale=v_scale, min_qn_for_lift=min_qn_for_lift, max_lifts=max_lifts,
            wide_cut=wide_cut, polish_cut=polish_cut,
        )
        finite_step, xi_next, w_next, v_next, gw_next, g_next = _accept_candidate_step(state, vg_w, u_base, scale, xi_cand, step_ok, p_bar, p_rms)
        s_k = xi_next - state.xi
        du_sk = scale * s_k - jnp.dot(state.w, scale * s_k)
        step_du = jnp.max(jnp.where((state.w >= supp_thresh) | (du_sk > 0.0), jnp.abs(du_sk), 0.0))
        lift_du = jnp.asarray(jnp.minimum(du_max, jnp.maximum(state.prev_du, 0.25)), dtype=u_base.dtype)
        prev_du_next = jnp.where(do_mid_lift, lift_du, jnp.where(finite_step & (step_du > 0.0), step_du, state.prev_du))
        s_buf_n, y_buf_n, rho_buf_n, head_n, count_n = _update_secant_ring_buffer(
            state, s_k, g_next - state.g, head_eff, count_eff,
            do_mid_lift=do_mid_lift, finite_step=finite_step, memory_size=memory_size, tiny_val=tiny_val,
        )
        improved = finite_step & (v_next < state.best_v)
        best_xi_n, best_v_n = jnp.where(improved, xi_next, state.best_xi), jnp.where(improved, v_next, state.best_v)
        consec_next, v_win_n, conv_next, failed_next, code_next = _evaluate_simplex_convergence(
            state, w_next, v_next, gw_next, best_v_n, count_n=count_n, n_lifts_n=n_lifts_next,
            do_mid_lift=do_mid_lift, scale=scale, p_bar=p_bar, p_rms=p_rms, viol_curr=viol_curr,
            wide_viol_curr=wide_curr, kkt_scale0=kkt_scale0, kkt_tol=kkt_tol, kkt_stag_tol=kkt_stag_tol,
            ftol=ftol, kink_ftol=kink_ftol, atol=atol, v_scale=v_scale, supp_thresh=supp_thresh,
            wide_thresh=wide_thresh, min_qn_for_lift=min_qn_for_lift, max_lifts=max_lifts,
            wide_cut=wide_cut, deep_cut=deep_cut, finite_step=finite_step, was_capped=was_capped,
        )
        return _LBFGSState(
            xi=xi_next, w=w_next, v=v_next, gw=gw_next, g=g_next,
            s_buf=s_buf_n, y_buf=y_buf_n, rho_buf=rho_buf_n, head=head_n, count=count_n,
            prev_du=prev_du_next, n_lifts=n_lifts_next, best_xi=best_xi_n, best_v=best_v_n,
            consec=consec_next, step=state.step + 1, converged=conv_next, failed=failed_next,
            exit_code=code_next, lift_streak=streak_n, v_win=v_win_n,
        )

    final_state = jax.lax.while_loop(_cond, _body, state0)
    use_best = jnp.isfinite(final_state.best_v) & (final_state.best_v <= v0)
    final_xi = jnp.where(use_best, final_state.best_xi, state0.xi)
    final_v = jnp.where(use_best, final_state.best_v, v0)
    u_raw = u_base + scale * final_xi
    u_final = u_raw - jnp.mean(u_raw)
    w_final = logits_to_weights(u_final)
    conv_out = final_state.converged & jnp.isfinite(final_v)
    if return_exit_code:
        return u_final, w_final, v0, final_v, conv_out, final_state.step, final_state.exit_code
    return u_final, w_final, v0, final_v, conv_out, final_state.step


def _validate_inputs(
    pixels: np.ndarray | jax.Array,
    times: np.ndarray | jax.Array | None,
    lag: int,
    obj_name: str,
) -> tuple[np.ndarray, np.ndarray, float]:
    if isinstance(lag, bool) or int(lag) < 1:
        raise ValueError(f"lag must be an integer >= 1, got {lag!r}.")
    lag_int = int(lag)

    pix_np = np.asarray(pixels, dtype=np.float64)
    if pix_np.ndim != 2 or pix_np.shape[0] < 1 or pix_np.shape[1] < 2:
        raise ValueError(
            f"pixels must be 2D (M, N) with M >= 1 and N >= 2, got shape {pix_np.shape}."
        )
    if not np.all(np.isfinite(pix_np)):
        raise ValueError("pixels contains non-finite values.")
    n_cad = pix_np.shape[1]

    min_req = 2 * lag_int + 1 if obj_name == "tv_o2" else (2 if obj_name == "owl" else lag_int + 1)
    if n_cad < min_req:
        raise ValueError(
            f"Objective {obj_name!r} with lag={lag_int} requires at least {min_req} cadences, "
            f"got {n_cad}."
        )

    if times is None:
        t_np = np.arange(n_cad, dtype=np.float64) * (1.0 / 48.0)
    else:
        t_np = np.asarray(times, dtype=np.float64)
        if t_np.shape != (n_cad,):
            raise ValueError(f"times shape {t_np.shape} does not match ({n_cad},).")
        if not np.all(np.isfinite(t_np)):
            raise ValueError("times contains non-finite timestamps.")

    diffs = np.diff(t_np)
    if np.any(diffs <= 0.0):
        raise ValueError("times must be strictly increasing.")
    dt_nom = float(np.median(diffs))
    return pix_np, t_np, dt_nom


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
    """Anchor Charbonnier smoothing scale ``eps_eff`` to cold-start reference weights."""
    step_mask_np = compute_step_mask(t_np, lag=lag, dt_nom=dt_nom, gap_tol=gap_tol)
    p_bar_np = np.mean(pix_np, axis=1)
    u_ref = initial_logits(p_bar_np, w_init=None)
    w_ref_np = np.asarray(logits_to_weights(u_ref), dtype=np.float64)
    raw_ref = w_ref_np @ pix_np
    mean_ref = float(np.mean(raw_ref))
    f_ref_np = raw_ref / (mean_ref if abs(mean_ref) > 1e-30 else 1.0)
    b_hat = _estimate_initial_scale(f_ref_np, step_mask_np, obj_name=obj_name, lag=lag)
    return max(float(epsilon) * b_hat, float(np.finfo(np.float64).tiny))


def _solve_single_pass(
    pix_np: np.ndarray,
    t_np: np.ndarray,
    dt_nom: float,
    *,
    w_init: np.ndarray | None,
    u_init: np.ndarray | None = None,
    obj_name: str,
    obj_fn: Callable[..., jax.Array],
    lag: int,
    tau: float | None,
    epsilon: float,
    fixed_eps_eff: float | None = None,
    maxiter: int,
    rtol: float,
    atol: float,
    precondition: bool,
    du_max: float = 1.5,
    memory_size: int = 20,
    max_lifts: int = 6,
    gap_tol: float,
) -> tuple[np.ndarray, np.ndarray, float, float, bool, int, float, float, str]:
    """Run one trust-capped simplex L-BFGS pass in locally scoped float64 precision."""
    m_pix = pix_np.shape[0]
    step_mask_np = compute_step_mask(t_np, lag=lag, dt_nom=dt_nom, gap_tol=gap_tol)
    p_bar_np = np.mean(pix_np, axis=1)
    p_rms_np = np.sqrt(np.mean(np.square(pix_np), axis=1))
    u_ref = initial_logits(p_bar_np, w_init=None)
    w_ref_np = np.asarray(logits_to_weights(u_ref), dtype=np.float64)
    if u_init is not None:
        u_arr = np.asarray(u_init, dtype=np.float64)
        if u_arr.shape != (m_pix,) or not np.all(np.isfinite(u_arr)):
            raise ValueError(f"u_init must be finite with shape ({m_pix},), got {u_arr.shape}.")
        u0 = jnp.asarray(u_arr - float(np.mean(u_arr)), dtype=jnp.float64)
    elif w_init is not None:
        u0 = initial_logits(p_bar_np, w_init=w_init)
    else:
        u0 = u_ref

    if fixed_eps_eff is not None:
        eps_eff = float(fixed_eps_eff)
    else:
        raw_ref = w_ref_np @ pix_np
        mean_ref = float(np.mean(raw_ref))
        f_ref_np = raw_ref / (mean_ref if abs(mean_ref) > 1e-30 else 1.0)
        b_hat = _estimate_initial_scale(f_ref_np, step_mask_np, obj_name=obj_name, lag=lag)
        eps_eff = max(float(epsilon) * b_hat, float(np.finfo(np.float64).tiny))

    pix_j = jnp.asarray(pix_np, dtype=jnp.float64)
    p_bar_j = jnp.asarray(p_bar_np, dtype=jnp.float64)
    p_rms_j = jnp.asarray(p_rms_np, dtype=jnp.float64)
    t_j = jnp.asarray(t_np, dtype=jnp.float64)
    mask_j = jnp.asarray(step_mask_np, dtype=jnp.bool_)
    dt_j = jnp.asarray(dt_nom, dtype=jnp.float64)
    eps_j = jnp.asarray(eps_eff, dtype=jnp.float64)

    def _eval_weights(w: jax.Array) -> jax.Array:
        flux = normalized_flux(w, pix_j)
        return obj_fn(
            flux=flux,
            step_mask=mask_j,
            weights=w,
            pixels=pix_j,
            times=t_j,
            dt_nom=dt_j,
            lag=lag,
            eps=eps_j,
            tau=tau,
            gap_tol=gap_tol,
        )

    if m_pix == 1:
        w_one = jnp.ones(1, dtype=jnp.float64)
        loss_val = float(_eval_weights(w_one))
        return (
            np.ones(1, dtype=np.float64),
            np.zeros(1, dtype=np.float64),
            loss_val,
            loss_val,
            True,
            0,
            0.0,
            0.0,
            "kkt",
        )

    w_start_np = np.asarray(logits_to_weights(u0), dtype=np.float64)
    w_diag_np = w_start_np if float(np.max(w_start_np)) < 0.90 else w_ref_np
    d_scale = (
        jnp.asarray(_compute_diag_scale(w_diag_np, pix_np, step_mask_np, lag), dtype=jnp.float64)
        if precondition
        else jnp.ones(m_pix, dtype=jnp.float64)
    )

    @jax.jit
    def _run_jit(u_start: jax.Array, u_cold: jax.Array, scale: jax.Array):
        return _run_simplex_lbfgs_loop(
            _eval_weights,
            u_start,
            scale,
            maxiter,
            rtol,
            atol,
            du_max=du_max,
            memory_size=memory_size,
            max_lifts=max_lifts,
            p_bar=p_bar_j,
            p_rms=p_rms_j,
            u_ref=u_cold,
            return_exit_code=True,
        )

    u_final, w_opt, v0, v_final, conv, n_steps, exit_code = _run_jit(u0, u_ref, d_scale)
    _, gw_fin = jax.value_and_grad(_eval_weights)(w_opt)
    _, kkt_fin = _simplex_logit_grad_and_kkt(
        w_opt, gw_fin, d_scale, p_bar=p_bar_j, p_rms=p_rms_j
    )
    fw_fin = jnp.maximum(jnp.max(jnp.dot(w_opt, gw_fin) - gw_fin), 0.0)
    u_opt = np.asarray(u_final - jnp.mean(u_final), dtype=np.float64)
    reason_map = {1: "kkt", 2: "stagnation", 3: "line_search", 0: "maxiter", -1: "failed"}
    exit_reason = reason_map.get(int(exit_code), "maxiter") if np.isfinite(float(v_final)) else "failed"
    return (
        np.asarray(w_opt, dtype=np.float64),
        u_opt,
        float(v0),
        float(v_final),
        bool(conv),
        int(n_steps),
        float(kkt_fin),
        float(fw_fin),
        exit_reason,
    )


def _partition_orbit_blocks(
    times_valid: np.ndarray,
    dt_nom: float,
    k_eff: int,
    min_req: int,
) -> list[np.ndarray]:
    """Split active cadence indices into ``k_eff`` blocks respecting major orbit gaps."""
    n_valid = times_valid.shape[0]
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


@in_float64
def orbit_block_jackknife(
    pixels: np.ndarray | jax.Array,
    times: np.ndarray | jax.Array | None,
    w_hat: np.ndarray | jax.Array,
    *,
    n_blocks: int = 4,
    objective: str | Callable[..., Any] = "tv",
    lag: int = 1,
    tau: float | None = None,
    epsilon: float = 1e-2,
    maxiter: int = 500,
    rtol: float = 1e-7,
    atol: float = 1e-12,
    precondition: bool = True,
    du_max: float = 1.5,
    memory_size: int = 20,
    max_lifts: int = 6,
    gap_tol: float = 0.25,
    fixed_eps_eff: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate physical weight uncertainties via delete-``m_k`` orbit block jackknife.

    Uses Busing-Meijer-van der Leeden delete-``m_k`` variance weighting on
    warm-started leave-one-block-out fits respecting major orbit/downlink gaps.
    """
    if isinstance(n_blocks, bool) or int(n_blocks) < 2:
        raise ValueError(f"n_blocks must be an integer >= 2, got {n_blocks!r}.")
    k_req = int(n_blocks)

    obj_name, obj_fn = resolve_objective(objective)
    pix_np, t_np, dt_nom = _validate_inputs(pixels, times, lag, obj_name)
    w_full = np.asarray(w_hat, dtype=np.float64)
    m_pix, n_valid = pix_np.shape
    min_req = 2 * lag + 1 if obj_name == "tv_o2" else (2 if obj_name == "owl" else lag + 1)

    if m_pix <= 1:
        return np.zeros(m_pix, dtype=np.float64), np.tile(w_full, (k_req, 1))
    if n_valid < max(4, min_req + 2):
        return (
            np.full(m_pix, np.nan, dtype=np.float64),
            np.full((k_req, m_pix), np.nan, dtype=np.float64),
        )

    eff_fixed_eps = (
        float(fixed_eps_eff)
        if fixed_eps_eff is not None
        else _compute_charbonnier_eps_eff(
            pix_np,
            t_np,
            dt_nom,
            obj_name=obj_name,
            lag=lag,
            epsilon=epsilon,
            gap_tol=gap_tol,
        )
    )

    k_eff = min(k_req, n_valid // 2)
    blocks = _partition_orbit_blocks(t_np, dt_nom, k_eff, min_req)
    full_steps = max(int(np.sum(compute_step_mask(t_np, lag=lag, dt_nom=dt_nom, gap_tol=gap_tol))), 1)

    jk_weights: list[np.ndarray] = []
    dropped_counts: list[float] = []
    n_unconverged = 0
    for blk in blocks:
        keep = np.ones(n_valid, dtype=bool)
        keep[blk] = False
        if int(np.sum(keep)) < min_req:
            continue
        t_k = t_np[keep]
        w_k, _, _, _, conv_k, _, _, _, _ = _solve_single_pass(
            pix_np[:, keep],
            t_k,
            dt_nom,
            w_init=w_full,
            obj_name=obj_name,
            obj_fn=obj_fn,
            lag=lag,
            tau=tau,
            epsilon=epsilon,
            fixed_eps_eff=eff_fixed_eps,
            maxiter=maxiter,
            rtol=rtol,
            atol=atol,
            precondition=precondition,
            du_max=du_max,
            memory_size=memory_size,
            max_lifts=max_lifts,
            gap_tol=gap_tol,
        )
        if not conv_k:
            n_unconverged += 1
        jk_weights.append(w_k)
        steps_k = int(np.sum(compute_step_mask(t_k, lag=lag, dt_nom=dt_nom, gap_tol=gap_tol)))
        dropped_counts.append(float(max(full_steps - steps_k, 1)))

    if len(jk_weights) < 2:
        return (
            np.full(m_pix, np.nan, dtype=np.float64),
            np.full((k_req, m_pix), np.nan, dtype=np.float64),
        )

    if n_unconverged > 0:
        warnings.warn(
            f"orbit_block_jackknife: {n_unconverged}/{len(jk_weights)} L-BFGS folds did not "
            f"converge within maxiter={maxiter} steps; WEIGHTMAP_ERR may be underestimated.",
            RuntimeWarning,
            stacklevel=3,
        )

    w_jk = np.vstack(jk_weights)
    k_used = w_jk.shape[0]
    m_k = np.asarray(dropped_counts, dtype=np.float64)
    m_tot = float(np.sum(m_k))
    comp_weights = np.maximum(m_tot - m_k, 0.0)
    comp_sum = float(np.sum(comp_weights))
    h_k = np.maximum(m_tot / m_k, 1.0)
    if comp_sum > 0.0:
        w_mean = np.sum(comp_weights[:, None] * w_jk, axis=0, keepdims=True) / comp_sum
        var_jk = np.sum((h_k - 1.0)[:, None] * np.square(w_jk - w_mean), axis=0) / float(k_used)
    else:
        w_mean = np.mean(w_jk, axis=0, keepdims=True)
        var_jk = ((k_used - 1.0) / float(k_used)) * np.sum(np.square(w_jk - w_mean), axis=0)
    return np.sqrt(np.maximum(var_jk, 0.0)), w_jk


@in_float64
def optimise_halo(
    pixels: np.ndarray | jax.Array,
    times: np.ndarray | jax.Array | None = None,
    *,
    w_init: np.ndarray | jax.Array | None = None,
    config: OptimConfig | None = None,
    objective: str | Callable[..., Any] | None = None,
    lag: int | None = None,
    tau: float | None = None,
    epsilon: float | None = None,
    maxiter: int | None = None,
    rtol: float | None = None,
    atol: float | None = None,
    precondition: bool | None = None,
    du_max: float | None = None,
    memory_size: int | None = None,
    max_lifts: int | None = None,
    sigclip: bool | None = None,
    window_days: float | None = None,
    sigma_lower: float | None = None,
    sigma_upper: float | None = None,
    compute_uncertainty: bool | None = None,
    jackknife_blocks: int | None = None,
    gap_tol: float | None = None,
    legacy_tv: bool | None = None,
) -> HaloFitResult:
    """Optimize physical simplex halo weights in locally scoped float64 precision.

    Parameters
    ----------
    pixels : array-like, shape ``(M, N)``
        Active halo pixel fluxes over valid cadences.
    times : array-like, shape ``(N,)``, optional
        Strictly increasing timestamps in days. Defaults to uniform 30-min cadence.
    w_init : array-like, shape ``(M,)``, optional
        Starting physical simplex weights (default uniform ``1 / M``, or uniform
        over positive-mean pixels if ``mean(P_bar) <= 0``).
    config : OptimConfig, optional
        Structured optimization settings; explicit keyword arguments override fields.
    objective : str or callable, default ``'tv'``
        Registered objective name in :data:`~halophot.OBJECTIVES` or any custom
        JAX callable (``def fn(flux): ...``, ``def fn(flux, step_mask): ...``, or
        keyword-aware ``(flux, *, step_mask, weights, pixels, times, dt_nom, lag)``).
    sigclip : bool, default False
        When ``True``, excludes local flux outliers strictly during weight
        optimization and baseline normalization while evaluating ``raw_flux`` and
        ``norm_flux`` on all input cadences and recording ``inlier_mask``.
    legacy_tv : bool, optional
        Deprecated compatibility no-op (physical simplex weights are always used).
    """
    if legacy_tv is not None:
        warnings.warn(
            "legacy_tv is deprecated and has no effect; halophot now optimizes "
            "physical simplex weights directly.",
            DeprecationWarning,
            stacklevel=3,
        )

    cfg = config if config is not None else OptimConfig()
    eff_obj = cfg.objective if objective is None else objective
    eff_lag = cfg.lag if lag is None else int(lag)
    eff_tau = cfg.tau if tau is None else tau
    eff_eps = cfg.epsilon if epsilon is None else float(epsilon)
    eff_maxiter = cfg.maxiter if maxiter is None else int(maxiter)
    eff_rtol = cfg.rtol if rtol is None else float(rtol)
    eff_atol = cfg.atol if atol is None else float(atol)
    eff_precond = cfg.precondition if precondition is None else bool(precondition)
    eff_du_max = cfg.du_max if du_max is None else float(du_max)
    eff_mem = cfg.memory_size if memory_size is None else int(memory_size)
    eff_lifts = cfg.max_lifts if max_lifts is None else int(max_lifts)
    eff_sigclip = cfg.sigclip if sigclip is None else bool(sigclip)
    eff_win = cfg.window_days if window_days is None else float(window_days)
    eff_sig_lo = cfg.sigma_lower if sigma_lower is None else float(sigma_lower)
    eff_sig_hi = cfg.sigma_upper if sigma_upper is None else float(sigma_upper)
    eff_unc = cfg.compute_uncertainty if compute_uncertainty is None else bool(compute_uncertainty)
    eff_jk = cfg.jackknife_blocks if jackknife_blocks is None else int(jackknife_blocks)
    eff_gap = cfg.gap_tol if gap_tol is None else float(gap_tol)

    if isinstance(eff_maxiter, bool) or eff_maxiter < 1:
        raise ValueError(f"maxiter must be an integer >= 1, got {eff_maxiter!r}.")
    if eff_eps <= 0.0:
        raise ValueError(f"epsilon must be > 0, got {eff_eps!r}.")
    if not np.isfinite(eff_du_max) or eff_du_max <= 0.0:
        raise ValueError(f"du_max must be finite and > 0, got {eff_du_max!r}.")
    if isinstance(eff_mem, bool) or eff_mem < 1:
        raise ValueError(f"memory_size must be an integer >= 1, got {eff_mem!r}.")
    if isinstance(eff_lifts, bool) or eff_lifts < 0:
        raise ValueError(f"max_lifts must be an integer >= 0, got {eff_lifts!r}.")

    obj_name, obj_fn = resolve_objective(eff_obj)
    pix_np, t_np, dt_nom = _validate_inputs(pixels, times, eff_lag, obj_name)
    m_pix, n_valid = pix_np.shape
    min_req = 2 * eff_lag + 1 if obj_name == "tv_o2" else (2 if obj_name == "owl" else eff_lag + 1)

    n_valid_steps = int(np.sum(compute_step_mask(t_np, lag=eff_lag, dt_nom=dt_nom, gap_tol=eff_gap)))
    if m_pix > 1 and n_valid_steps > 0 and m_pix >= 0.5 * n_valid_steps:
        warnings.warn(
            f"Active halo pixel count M={m_pix} approaches or exceeds valid cadence "
            f"constraints N_valid={n_valid_steps} (M >= 0.5 * N_valid).",
            UserWarning,
            stacklevel=3,
        )

    w_init_np = None if w_init is None else np.asarray(w_init, dtype=np.float64)
    anchor_eps_eff = _compute_charbonnier_eps_eff(
        pix_np,
        t_np,
        dt_nom,
        obj_name=obj_name,
        lag=eff_lag,
        epsilon=eff_eps,
        gap_tol=eff_gap,
    )
    w_opt, u_opt, loss0, loss_final, converged, n_steps, kkt_gap, fw_gap, exit_reason = _solve_single_pass(
        pix_np,
        t_np,
        dt_nom,
        w_init=w_init_np,
        obj_name=obj_name,
        obj_fn=obj_fn,
        lag=eff_lag,
        tau=eff_tau,
        epsilon=eff_eps,
        fixed_eps_eff=anchor_eps_eff,
        maxiter=eff_maxiter,
        rtol=eff_rtol,
        atol=eff_atol,
        precondition=eff_precond,
        du_max=eff_du_max,
        memory_size=eff_mem,
        max_lifts=eff_lifts,
        gap_tol=eff_gap,
    )

    raw_lc = w_opt @ pix_np
    inliers = np.ones(n_valid, dtype=bool)
    fit_pix = pix_np
    fit_times = t_np

    if eff_sigclip:
        inliers = cadence_scaled_sigclip_mask(
            raw_lc,
            t_np,
            dt_days=dt_nom,
            window_days=eff_win,
            sigma_lower=eff_sig_lo,
            sigma_upper=eff_sig_hi,
        )
        if np.any(~inliers) and int(np.sum(inliers)) >= min_req:
            fit_pix = pix_np[:, inliers]
            fit_times = t_np[inliers]
            w_opt, u_opt, loss0, loss_final, converged, n_steps, kkt_gap, fw_gap, exit_reason = _solve_single_pass(
                fit_pix,
                fit_times,
                dt_nom,
                w_init=None,
                u_init=u_opt,
                obj_name=obj_name,
                obj_fn=obj_fn,
                lag=eff_lag,
                tau=eff_tau,
                epsilon=eff_eps,
                fixed_eps_eff=anchor_eps_eff,
                maxiter=eff_maxiter,
                rtol=eff_rtol,
                atol=eff_atol,
                precondition=eff_precond,
                du_max=eff_du_max,
                memory_size=eff_mem,
                max_lifts=eff_lifts,
                gap_tol=eff_gap,
            )
            raw_lc = w_opt @ pix_np
        elif np.any(~inliers):
            inliers = np.ones(n_valid, dtype=bool)

    if m_pix > 1 and not converged:
        warnings.warn(
            f"L-BFGS solver did not converge within maxiter={eff_maxiter} steps "
            f"(completed {n_steps} steps); consider increasing maxiter.",
            RuntimeWarning,
            stacklevel=3,
        )

    denom = float(np.mean(raw_lc[inliers]))
    safe_denom = denom if abs(denom) > 1e-30 else 1.0
    norm_lc = raw_lc / safe_denom

    weight_std: np.ndarray | None = None
    jk_weights: np.ndarray | None = None
    if eff_unc:
        weight_std, jk_weights = orbit_block_jackknife(
            fit_pix,
            fit_times,
            w_opt,
            n_blocks=eff_jk,
            objective=eff_obj,
            lag=eff_lag,
            tau=eff_tau,
            epsilon=eff_eps,
            maxiter=eff_maxiter,
            rtol=eff_rtol,
            atol=eff_atol,
            precondition=eff_precond,
            du_max=eff_du_max,
            memory_size=eff_mem,
            max_lifts=eff_lifts,
            gap_tol=eff_gap,
            fixed_eps_eff=anchor_eps_eff,
        )

    return HaloFitResult(
        weights=w_opt,
        norm_flux=norm_lc,
        raw_flux=raw_lc,
        inlier_mask=inliers,
        loss_init=loss0,
        loss_final=loss_final,
        weight_std=weight_std,
        jackknife_weights=jk_weights,
        converged=converged,
        n_steps=n_steps,
        kkt_gap=kkt_gap,
        fw_gap=fw_gap,
        exit_reason=exit_reason,
    )
