"""Halo weight optimization via trust-capped L-BFGS, spike clipping, and orbit block jackknife."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from astropy.stats import mad_std, sigma_clip

from ._precision import in_float64
from .objectives import compute_step_mask, normalized_flux, resolve_objective
from .simplex import initial_logits, logits_to_weights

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
    """Configuration for :func:`optimise_halo`."""

    objective: str | Callable[..., Any] = "tv"
    lag: int = 1
    tau: float | None = None
    epsilon: float = 1e-2
    maxiter: int = 500
    rtol: float = 1e-7
    atol: float = 1e-12
    precondition: bool = True
    sigclip: bool = False
    window_days: float = 0.02
    sigma_lower: float = 10.0
    sigma_upper: float = 3.0
    compute_uncertainty: bool = False
    jackknife_blocks: int = 4
    gap_tol: float = 0.25


@dataclass(frozen=True)
class HaloFitResult:
    """Result of :func:`optimise_halo` on active halo pixels."""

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
    w0: np.ndarray,
    pixels: np.ndarray,
    step_mask: np.ndarray,
    lag: int,
) -> np.ndarray:
    """Compute O(M) diagonal pixel-scale preconditioning weights on simplex logits."""
    del w0
    m_pix = max(pixels.shape[0], 1)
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
    """Return per-coordinate brightness scaling factors for simplex KKT violations."""
    if p_bar is None:
        return jnp.ones_like(w)
    r_bar = jnp.dot(w, p_bar)
    p_floor = 1e-2 * p_rms if p_rms is not None else jnp.full_like(p_bar, 1e-30)
    p_denom = jnp.maximum(p_bar, jnp.maximum(p_floor, 1e-30))
    ratio = r_bar / p_denom
    scaled = jnp.maximum(1.0, ratio) if clamp_min_one else ratio
    return jnp.where((r_bar > 0.0) & (p_bar > 0.0), scaled, 1.0)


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
    positive-flux coordinate violations ``<w, g_w> - g_{w,i}`` by
    ``max(1, R_bar(w) / P_bar_i)`` makes ``gap_KKT(w)`` brightness-scale invariant
    on faint complementary PSF-wing pixels while preserving the exact simplex KKT
    zero set on ``Delta^{M-1}``.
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
    """Compute flux-share-invariant initial simplex KKT reference scale at ``w0``."""
    viol0 = jnp.dot(w0, gw0) - gw0
    ref_weight0 = _simplex_kkt_weights(w0, p_bar, p_rms, clamp_min_one=False)
    return jnp.maximum(jnp.max(ref_weight0 * viol0), 0.0)


def _lbfgs_two_loop_direction(
    g: jax.Array,
    s_buf: jax.Array,
    y_buf: jax.Array,
    rho_buf: jax.Array,
    head: jax.Array,
    count: jax.Array,
) -> jax.Array:
    """Compute ``-H_k g`` via Nocedal & Wright two-loop L-BFGS recursion over a ring buffer."""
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

    last_slot = jnp.mod(head - 1, m)
    sy_last = jnp.dot(s_buf[last_slot], y_buf[last_slot])
    yy_last = jnp.dot(y_buf[last_slot], y_buf[last_slot])
    gamma = jnp.where(
        (count > 0) & (sy_last > 0.0),
        sy_last / jnp.maximum(yy_last, 1e-30),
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


def _run_simplex_lbfgs_loop(
    eval_weights: Callable[[jax.Array], jax.Array],
    u_start: jax.Array,
    scale: jax.Array,
    max_steps: int,
    rtol: float,
    atol: float,
    *,
    du_max: float = 1.5,
    p_bar: jax.Array | None = None,
    p_rms: jax.Array | None = None,
    u_ref: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run trust-capped two-loop L-BFGS with Armijo backtracking and simplex KKT stopping.

    Caps each initial trial step to ``||Delta u||_inf <= du_max`` so high-contrast
    PSF-wing gradients never jump onto a single-pixel simplex vertex in one step,
    selectively unfreezes KKT-violating deeply suppressed warm-start coordinates,
    and certifies optimality via the brightness-invariant simplex KKT gap.
    """
    memory_size = 20
    c1 = 1e-4
    max_ls = 54
    vg_w = jax.value_and_grad(eval_weights)
    m_float = float(max(u_start.shape[0], 1))
    tiny_val = jnp.finfo(u_start.dtype).tiny

    u_init_c = u_start - jnp.mean(u_start)
    w_raw = logits_to_weights(u_init_c)
    v_raw, gw_raw = vg_w(w_raw)
    kkt_ref_raw = _simplex_ref_kkt0(w_raw, gw_raw, p_bar, p_rms)
    scale_raw = jnp.maximum(jnp.abs(v_raw), kkt_ref_raw)
    if u_ref is not None:
        w_cold = logits_to_weights(u_ref - jnp.mean(u_ref))
        v_cold, gw_cold = vg_w(w_cold)
        kkt_cold = _simplex_ref_kkt0(w_cold, gw_cold, p_bar, p_rms)
        cold_scale = jnp.maximum(jnp.abs(v_cold), kkt_cold)
        scale_raw = jnp.maximum(scale_raw, cold_scale)
    else:
        cold_scale = scale_raw
    tol_raw = jnp.maximum(rtol * scale_raw + atol * jnp.minimum(1.0, scale_raw), tiny_val)
    w_kkt_raw = _simplex_kkt_weights(w_raw, p_bar, p_rms, clamp_min_one=True)
    eff_viol_raw = w_kkt_raw * (jnp.dot(w_raw, gw_raw) - gw_raw)
    violating = (w_raw < (1e-6 / m_float)) & (eff_viol_raw > tol_raw)

    def _lift_violating(_):
        log_z = jax.scipy.special.logsumexp(u_init_c)
        u_lift_val = log_z + jnp.log(1e-2 / m_float)
        u_lifted = jnp.where(violating, jnp.maximum(u_init_c, u_lift_val), u_init_c)
        u_lifted = u_lifted - jnp.mean(u_lifted)
        w_l = logits_to_weights(u_lifted)
        v_l, gw_l = vg_w(w_l)
        return u_lifted, w_l, v_l, gw_l

    def _keep_raw(_):
        return u_init_c, w_raw, v_raw, gw_raw

    u_base, w0, v0, gw0 = jax.lax.cond(
        jnp.any(violating), _lift_violating, _keep_raw, operand=None
    )

    def _u_from_xi(xi: jax.Array) -> jax.Array:
        return u_base + scale * xi

    def _w_from_xi(xi: jax.Array) -> jax.Array:
        return logits_to_weights(_u_from_xi(xi))

    def _armijo_backtrack(
        xi: jax.Array,
        v_curr: jax.Array,
        p: jax.Array,
        slope: jax.Array,
        alpha0: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        xi_try0 = xi + alpha0 * p
        v_try0 = eval_weights(_w_from_xi(xi_try0))
        ok0 = (alpha0 > 0.0) & jnp.isfinite(v_try0) & (v_try0 <= v_curr + c1 * alpha0 * slope)

        def _ls_cond(ls_carry):
            alpha, _, ok, halvings = ls_carry
            return (alpha > 0.0) & (~ok) & (halvings < max_ls)

        def _ls_body(ls_carry):
            alpha, _, _, halvings = ls_carry
            alpha_next = 0.5 * alpha
            xi_try = xi + alpha_next * p
            v_try = eval_weights(_w_from_xi(xi_try))
            ok_next = (
                (alpha_next > 0.0)
                & jnp.isfinite(v_try)
                & (v_try <= v_curr + c1 * alpha_next * slope)
            )
            return alpha_next, xi_try, ok_next, halvings + 1

        return jax.lax.while_loop(
            _ls_cond, _ls_body, (alpha0, xi_try0, ok0, jnp.int32(0))
        )

    xi0 = jnp.zeros_like(u_base)
    g0, kkt0 = _simplex_logit_grad_and_kkt(w0, gw0, scale, p_bar=p_bar, p_rms=p_rms)
    kkt_ref0 = _simplex_ref_kkt0(w0, gw0, p_bar, p_rms)
    kkt_scale0 = jnp.maximum(jnp.maximum(jnp.abs(v0), kkt_ref0), cold_scale)
    kkt_tol = jnp.maximum(
        rtol * kkt_scale0 + atol * jnp.minimum(1.0, kkt_scale0),
        tiny_val,
    )
    finite0 = jnp.isfinite(v0) & jnp.all(jnp.isfinite(gw0)) & jnp.all(jnp.isfinite(g0))
    conv0 = finite0 & ((kkt0 == 0.0) | (kkt0 <= rtol * kkt_scale0))
    failed0 = ~finite0

    n_dim = u_base.shape[0]
    s_buf0 = jnp.zeros((memory_size, n_dim), dtype=u_base.dtype)
    y_buf0 = jnp.zeros((memory_size, n_dim), dtype=u_base.dtype)
    rho_buf0 = jnp.zeros(memory_size, dtype=u_base.dtype)

    init_carry = (
        xi0,
        w0,
        v0,
        gw0,
        g0,
        s_buf0,
        y_buf0,
        rho_buf0,
        jnp.int32(0),
        jnp.int32(0),
        jnp.asarray(du_max, dtype=u_base.dtype),
        jnp.int32(0),
        xi0,
        v0,
        jnp.int32(0),
        jnp.int32(0),
        conv0,
        failed0,
    )

    def _cond(carry):
        *_, step, conv, failed = carry
        return (~conv) & (~failed) & (step < max_steps)

    def _body(carry):
        (
            xi,
            w_curr,
            v_curr,
            gw_curr,
            g_curr,
            s_buf,
            y_buf,
            rho_buf,
            head,
            count,
            prev_du,
            n_lifts,
            best_xi,
            best_v,
            consec,
            step,
            _,
            _,
        ) = carry

        p_qn = _lbfgs_two_loop_direction(g_curr, s_buf, y_buf, rho_buf, head, count)
        slope_qn = jnp.dot(g_curr, p_qn)
        use_qn = (count > 0) & jnp.all(jnp.isfinite(p_qn)) & (slope_qn < 0.0)

        g_inf = jnp.max(jnp.abs(g_curr))
        has_grad = g_inf > 0.0
        g_unit = jnp.where(has_grad, g_curr / jnp.where(has_grad, g_inf, 1.0), 0.0)
        p_sd = -g_unit
        slope_sd = -g_inf * jnp.dot(g_unit, g_unit)
        du_sd = jnp.max(jnp.abs(scale * p_sd))
        grad_du = jnp.max(jnp.abs(scale * g_curr))
        target_du_sd = jnp.where(
            step == 0,
            du_max,
            jnp.minimum(du_max, jnp.maximum(jnp.maximum(prev_du, grad_du), 1e-12)),
        )
        alpha0_sd = jnp.where(
            has_grad & (slope_sd < 0.0),
            target_du_sd / jnp.maximum(du_sd, 1e-30),
            0.0,
        )

        du_qn = jnp.max(jnp.abs(scale * p_qn))
        alpha0_qn = jnp.where(
            slope_qn < 0.0,
            jnp.minimum(1.0, du_max / jnp.maximum(du_qn, 1e-30)),
            0.0,
        )

        p_init = jnp.where(use_qn, p_qn, p_sd)
        slope_init = jnp.where(use_qn, slope_qn, slope_sd)
        alpha0 = jnp.where(use_qn, alpha0_qn, alpha0_sd)

        _, xi_first, ok_first, halv_first = _armijo_backtrack(
            xi, v_curr, p_init, slope_init, alpha0
        )

        def _retry_steepest_descent(_):
            _, xi_sd, ok_sd, halv_sd = _armijo_backtrack(
                xi, v_curr, p_sd, slope_sd, alpha0_sd
            )
            return xi_sd, ok_sd, halv_sd, jnp.bool_(False), jnp.int32(0), jnp.int32(0)

        def _keep_initial(_):
            eff_head = jnp.where(use_qn, head, jnp.int32(0))
            eff_count = jnp.where(use_qn, count, jnp.int32(0))
            return xi_first, ok_first, halv_first, use_qn, eff_head, eff_count

        xi_ls, ls_ok, halv_fin, used_qn, head_base, count_base = jax.lax.cond(
            (~ok_first) & use_qn,
            _retry_steepest_descent,
            _keep_initial,
            operand=None,
        )

        # If line search stalls on the active subspace while deeply suppressed coordinates
        # now violate KKT stationarity, selectively lift those coordinates (up to 3 times).
        w_kkt_curr = _simplex_kkt_weights(w_curr, p_bar, p_rms, clamp_min_one=True)
        viol_curr = (w_curr < (1e-6 / m_float)) & (
            w_kkt_curr * (jnp.dot(w_curr, gw_curr) - gw_curr) > kkt_tol
        )
        do_mid_lift = (~ls_ok) & (n_lifts < 3) & jnp.any(viol_curr)

        def _apply_mid_lift(_):
            u_curr = _u_from_xi(xi)
            u_curr_c = u_curr - jnp.mean(u_curr)
            log_z_c = jax.scipy.special.logsumexp(u_curr_c)
            u_lift_c = log_z_c + jnp.log(1e-2 / m_float)
            u_new = jnp.where(viol_curr, jnp.maximum(u_curr_c, u_lift_c), u_curr_c)
            u_new = u_new - jnp.mean(u_new)
            xi_new = (u_new - u_base) / jnp.maximum(scale, 1e-30)
            return xi_new, jnp.bool_(True), jnp.bool_(False), jnp.int32(0), jnp.int32(0), n_lifts + 1

        def _no_mid_lift(_):
            return xi_ls, ls_ok, used_qn, head_base, count_base, n_lifts

        xi_cand, step_ok, used_qn_eff, head_eff, count_eff, n_lifts_next = jax.lax.cond(
            do_mid_lift, _apply_mid_lift, _no_mid_lift, operand=None
        )
        was_capped = do_mid_lift | jnp.where(
            used_qn_eff,
            (du_qn > du_max) & (halv_fin == 0),
            (target_du_sd >= du_max) & (halv_fin == 0),
        )

        w_cand = _w_from_xi(xi_cand)
        v_cand, gw_cand = vg_w(w_cand)
        g_cand, _ = _simplex_logit_grad_and_kkt(
            w_cand, gw_cand, scale, p_bar=p_bar, p_rms=p_rms
        )
        finite_step = (
            step_ok
            & jnp.all(jnp.isfinite(xi_cand))
            & jnp.isfinite(v_cand)
            & jnp.all(jnp.isfinite(gw_cand))
            & jnp.all(jnp.isfinite(g_cand))
        )

        xi_next = jnp.where(finite_step, xi_cand, xi)
        w_next = jnp.where(finite_step, w_cand, w_curr)
        v_next = jnp.where(finite_step, v_cand, v_curr)
        gw_next = jnp.where(finite_step, gw_cand, gw_curr)
        g_next = jnp.where(finite_step, g_cand, g_curr)

        s_k = xi_next - xi
        step_du = jnp.max(jnp.abs(scale * s_k))
        prev_du_next = jnp.where(
            do_mid_lift,
            jnp.asarray(du_max, dtype=u_base.dtype),
            jnp.where(finite_step & (step_du > 0.0), step_du, prev_du),
        )

        y_k = g_next - g_curr
        sy = jnp.dot(s_k, y_k)
        s_norm = jnp.linalg.norm(s_k)
        y_norm = jnp.linalg.norm(y_k)
        curv_ok = (
            finite_step
            & (~do_mid_lift)
            & (sy > 1e-12 * s_norm * y_norm)
            & (sy > tiny_val)
        )
        rho_k = 1.0 / jnp.where(curv_ok, sy, 1.0)

        s_buf_next = jnp.where(curv_ok, s_buf.at[head_eff].set(s_k), s_buf)
        y_buf_next = jnp.where(curv_ok, y_buf.at[head_eff].set(y_k), y_buf)
        rho_buf_next = jnp.where(curv_ok, rho_buf.at[head_eff].set(rho_k), rho_buf)
        head_next = jnp.where(curv_ok, jnp.mod(head_eff + 1, memory_size), head_eff)
        count_next = jnp.where(curv_ok, jnp.minimum(count_eff + 1, memory_size), count_eff)

        improved = finite_step & (v_next < best_v)
        next_best_xi = jnp.where(improved, xi_next, best_xi)
        next_best_v = jnp.where(improved, v_next, best_v)

        _, kkt_next = _simplex_logit_grad_and_kkt(
            w_next, gw_next, scale, p_bar=p_bar, p_rms=p_rms
        )
        v_scale = jnp.maximum(jnp.maximum(jnp.abs(v_curr), 1e-3 * jnp.abs(v0)), 1e-30)
        kkt_ok = (
            finite_step
            & (v_next <= next_best_v + 1e-12 * v_scale)
            & (kkt_next <= kkt_tol)
        )

        dv_rel = jnp.abs(v_curr - v_next) / v_scale
        ftol = jnp.maximum(500.0 * rtol, 1e-14)
        step_small = (
            finite_step
            & (~was_capped)
            & (v_next <= v_curr + 1e-12 * v_scale)
            & (dv_rel <= ftol)
        )
        consec_next = jnp.where(step_small, consec + 1, jnp.zeros_like(consec))
        stag_ok = (~was_capped) & (step >= 25) & (consec_next >= 8)
        conv_next = kkt_ok | stag_ok
        failed_next = ~finite_step
        return (
            xi_next,
            w_next,
            v_next,
            gw_next,
            g_next,
            s_buf_next,
            y_buf_next,
            rho_buf_next,
            head_next,
            count_next,
            prev_du_next,
            n_lifts_next,
            next_best_xi,
            next_best_v,
            consec_next,
            step + 1,
            conv_next,
            failed_next,
        )

    final_carry = jax.lax.while_loop(_cond, _body, init_carry)
    *_, best_xi, best_v, _, n_steps, converged, _ = final_carry
    use_best = jnp.isfinite(best_v) & (best_v <= v0)
    final_xi = jnp.where(use_best, best_xi, xi0)
    final_v = jnp.where(use_best, best_v, v0)
    u_raw = _u_from_xi(final_xi)
    u_final = u_raw - jnp.mean(u_raw)
    w_final = logits_to_weights(u_final)
    return u_final, w_final, v0, final_v, converged & jnp.isfinite(final_v), n_steps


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
    maxiter: int,
    rtol: float,
    atol: float,
    precondition: bool,
    gap_tol: float,
) -> tuple[np.ndarray, np.ndarray, float, float, bool, int]:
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

    # Anchor Charbonnier scale b_hat strictly to cold-start reference weights so the
    # objective function stays invariant to w_init / u_init across Pass 2 and jackknife folds.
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
        )

    d_scale = (
        jnp.asarray(_compute_diag_scale(w_ref_np, pix_np, step_mask_np, lag), dtype=jnp.float64)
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
            p_bar=p_bar_j,
            p_rms=p_rms_j,
            u_ref=u_cold,
        )

    u_final, w_opt, v0, v_final, conv, n_steps = _run_jit(u0, u_ref, d_scale)
    u_opt = np.asarray(u_final - jnp.mean(u_final), dtype=np.float64)
    return (
        np.asarray(w_opt, dtype=np.float64),
        u_opt,
        float(v0),
        float(v_final),
        bool(conv),
        int(n_steps),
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
    gap_tol: float = 0.25,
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
        w_k, _, _, _, conv_k, _ = _solve_single_pass(
            pix_np[:, keep],
            t_k,
            dt_nom,
            w_init=w_full,
            obj_name=obj_name,
            obj_fn=obj_fn,
            lag=lag,
            tau=tau,
            epsilon=epsilon,
            maxiter=maxiter,
            rtol=rtol,
            atol=atol,
            precondition=precondition,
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
        Starting physical simplex weights (default uniform ``1 / M``).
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
    w_opt, u_opt, loss0, loss_final, converged, n_steps = _solve_single_pass(
        pix_np,
        t_np,
        dt_nom,
        w_init=w_init_np,
        obj_name=obj_name,
        obj_fn=obj_fn,
        lag=eff_lag,
        tau=eff_tau,
        epsilon=eff_eps,
        maxiter=eff_maxiter,
        rtol=eff_rtol,
        atol=eff_atol,
        precondition=eff_precond,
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
            w_opt, u_opt, loss0, loss_final, converged, n_steps = _solve_single_pass(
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
                maxiter=eff_maxiter,
                rtol=eff_rtol,
                atol=eff_atol,
                precondition=eff_precond,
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
            gap_tol=eff_gap,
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
    )
