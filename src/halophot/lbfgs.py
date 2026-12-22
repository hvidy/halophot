"""The L-BFGS solver behind :func:`halophot.optimise.optimise_halo`.

The unknowns are the softmax logits of the pixel weights, so the weights stay positive and
sum to one at every step. Each iteration of :func:`_run_simplex_lbfgs_loop`:

1. proposes a step from the last ``memory_size`` gradients (:func:`_propose_search_step`),
   never changing a logit by more than ``du_max``;
2. searches along it for a sufficient decrease (:func:`_strong_wolfe_line_search`), falling
   back to steepest descent;
3. now and then lifts pixels whose weight has collapsed to nearly zero although the gradient
   says they should be used (:func:`_maybe_lift_stalled_coords`);
4. stops when the optimality (KKT) conditions hold, or when no further progress is possible
   (:func:`_evaluate_simplex_convergence`).

Nothing here knows about astronomy: the objective arrives as a function of the weights.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from .simplex import logits_to_weights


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
    """Compute ``-H_k g`` via standard two-loop L-BFGS with unmodified ``(s^T y) / ||y||^2``."""
    m = s_buf.shape[0]

    def _first_loop(j: int, carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        q_curr, alphas = carry
        active = j < count
        slot = jnp.mod(head - 1 - j, m)
        a_j = jnp.where(active, rho_buf[slot] * jnp.dot(s_buf[slot], q_curr), 0.0)
        q_next = jnp.where(active, q_curr - a_j * y_buf[slot], q_curr)
        return q_next, alphas.at[j].set(a_j)

    q, alphas = jax.lax.fori_loop(0, m, _first_loop, (g, jnp.zeros(m, dtype=g.dtype)))
    last = jnp.mod(head - 1, m)
    sy = jnp.dot(s_buf[last], y_buf[last])
    yy = jnp.dot(y_buf[last], y_buf[last])
    gamma = jnp.where((count > 0) & (sy > 0.0) & (yy > 0.0), sy / jnp.maximum(yy, 1e-300), 1.0)

    def _second_loop(t: int, r_curr: jax.Array) -> jax.Array:
        j = m - 1 - t
        active = j < count
        slot = jnp.mod(head - 1 - j, m)
        beta = jnp.where(active, rho_buf[slot] * jnp.dot(y_buf[slot], r_curr), 0.0)
        return jnp.where(active, r_curr + (alphas[j] - beta) * s_buf[slot], r_curr)

    return -jax.lax.fori_loop(0, m, _second_loop, gamma * q)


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


class _StepProposal(NamedTuple):
    """Candidate quasi-Newton and steepest-descent directions with trust-capped step bounds."""

    p_init: jax.Array
    slope_init: jax.Array
    alpha0: jax.Array
    alpha_max: jax.Array
    p_sd: jax.Array
    slope_sd: jax.Array
    alpha0_sd: jax.Array
    alpha_max_sd: jax.Array
    use_qn: jax.Array


class _LineSearchOutcome(NamedTuple):
    """Result of Strong-Wolfe zoom line search with steepest-descent fallback."""

    xi: jax.Array
    v: jax.Array
    ok: jax.Array
    was_capped: jax.Array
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
    u_curr: jax.Array,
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
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Monotone Armijo Frank-Wolfe lift directly on ``violating`` logits without gauge jumps."""
    w_kkt = _simplex_kkt_weights(w_curr, p_bar, p_rms, clamp_min_one=True)
    raw_res = w_kkt * (jnp.dot(w_curr, gw_curr) - gw_curr)
    eff_dir = jnp.where(violating, jnp.maximum(raw_res, 0.0), 0.0)
    dir_sum = jnp.sum(eff_dir)
    v_f = violating.astype(w_curr.dtype)
    unif = v_f / jnp.maximum(jnp.sum(v_f), 1.0)
    d_fw = jnp.where(dir_sum > 0.0, eff_dir / jnp.maximum(dir_sum, 1e-300), unif)
    slope = jnp.dot(d_fw - w_curr, gw_curr)
    b0 = jnp.asarray(beta0, dtype=w_curr.dtype)
    w_try0 = (1.0 - b0) * w_curr + b0 * d_fw
    v_try0 = eval_weights(w_try0)
    ok0 = (slope < 0.0) & jnp.isfinite(v_try0) & (v_try0 <= v_curr + c1 * b0 * slope)

    def _cond(c: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]) -> jax.Array:
        beta, _, _, ok, k = c
        return (beta > 0.0) & (~ok) & (k < max_ls)

    def _step(
        c: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        beta, _, _, _, k = c
        b_n = 0.5 * beta
        w_n = (1.0 - b_n) * w_curr + b_n * d_fw
        v_n = eval_weights(w_n)
        ok_n = (slope < 0.0) & jnp.isfinite(v_n) & (v_n <= v_curr + c1 * b_n * slope)
        return b_n, w_n, v_n, ok_n, k + 1

    b_fin, w_fin, v_fin, ok_fin, _ = jax.lax.while_loop(
        _cond, _step, (b0, w_try0, v_try0, ok0, jnp.int32(0))
    )
    log_z = jax.nn.logsumexp(u_curr)
    u_nonviol = u_curr + jnp.log1p(-jnp.clip(b_fin, 0.0, 1.0 - 1e-15))
    u_viol = log_z + jnp.log(jnp.maximum(w_fin, jnp.finfo(u_curr.dtype).tiny))
    u_raw = jnp.where(violating, u_viol, u_nonviol)
    return u_raw - jnp.mean(u_raw), w_fin, v_fin, ok_fin


def _strong_wolfe_zoom(
    vg_dir: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
    v0: jax.Array,
    g0_dir: jax.Array,
    a_lo0: jax.Array,
    a_hi0: jax.Array,
    v_lo0: jax.Array,
    g_lo0: jax.Array,
    v_hi0: jax.Array,
    *,
    c1: float = 1e-4,
    c2: float | jax.Array = 0.9,
    max_zoom: int = 52,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Nocedal & Wright Algorithm 3.6 zoom with safeguarded quadratic/bisection interpolation."""
    z0 = jnp.asarray(0.0, dtype=v0.dtype)
    best_a0 = jnp.where(v_lo0 <= v0, a_lo0, z0)
    best_v0 = jnp.where(v_lo0 <= v0, v_lo0, v0)
    carry0 = (
        a_lo0, a_hi0, v_lo0, g_lo0, v_hi0,
        best_a0, best_v0, a_lo0 > 0.0, jnp.bool_(False), jnp.int32(0),
    )

    def _z_cond(c: tuple[jax.Array, ...]) -> jax.Array:
        alo, ahi, _, _, _, _, _, _, done, k = c
        scale_a = jnp.maximum(jnp.maximum(jnp.abs(alo), jnp.abs(ahi)), 1e-30)
        return (~done) & (k < max_zoom) & (jnp.abs(ahi - alo) > 1e-14 * scale_a)

    def _z_body(c: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        alo, ahi, vlo, glo, vhi, ba, bv, h_ok, _, k = c
        da = ahi - alo
        denom = 2.0 * (vhi - vlo - glo * da)
        a_quad = alo - (glo * da * da) / jnp.where(jnp.abs(denom) > 1e-300, denom, 1.0)
        lo_b = jnp.minimum(alo, ahi) + 0.1 * jnp.abs(da)
        hi_b = jnp.maximum(alo, ahi) - 0.1 * jnp.abs(da)
        in_box = jnp.isfinite(a_quad) & (a_quad >= lo_b) & (a_quad <= hi_b)
        aj = jnp.where((jnp.abs(denom) > 1e-30) & in_box, a_quad, 0.5 * (alo + ahi))
        vj, gj = vg_dir(aj)
        arm = jnp.isfinite(vj) & jnp.isfinite(gj) & (vj <= v0 + c1 * aj * g0_dir)
        higher = (~arm) | (vj >= vlo)
        sw = arm & (jnp.abs(gj) <= -c2 * g0_dir)
        better = arm & ((~h_ok) | (vj <= bv))
        flip = (~higher) & (gj * da >= 0.0)
        ahi_n = jnp.where(higher, aj, jnp.where(flip, alo, ahi))
        vhi_n = jnp.where(higher, vj, jnp.where(flip, vlo, vhi))
        return (
            jnp.where(higher, alo, aj), ahi_n,
            jnp.where(higher, vlo, vj), jnp.where(higher, glo, gj), vhi_n,
            jnp.where(better, aj, ba), jnp.where(better, vj, bv), h_ok | arm, sw, k + 1,
        )

    alo_f, _, vlo_f, _, _, ba_f, bv_f, hok_f, sw_f, _ = jax.lax.while_loop(_z_cond, _z_body, carry0)
    return jnp.where(sw_f, alo_f, ba_f), jnp.where(sw_f, vlo_f, bv_f), hok_f | sw_f


def _strong_wolfe_line_search(
    vg_xi: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
    xi: jax.Array,
    v0: jax.Array,
    p: jax.Array,
    slope: jax.Array,
    alpha0: jax.Array,
    alpha_max: jax.Array,
    *,
    c1: float = 1e-4,
    c2: float | jax.Array = 0.9,
    max_bracket: int = 12,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Nocedal & Wright Algorithm 3.5 Strong-Wolfe line search with trust cap ``alpha_max``."""

    def _vg_dir(a: jax.Array) -> tuple[jax.Array, jax.Array]:
        vt, gt = vg_xi(xi + a * p)
        return vt, jnp.dot(gt, p)

    z = jnp.asarray(0.0, dtype=xi.dtype)
    amax = jnp.maximum(alpha0, alpha_max)
    c0 = (
        z, v0, slope, alpha0, alpha0 <= 0.0, jnp.bool_(False),
        z, alpha0, v0, slope, v0, z, v0, jnp.bool_(False), jnp.int32(0),
    )

    def _b_cond(c: tuple[jax.Array, ...]) -> jax.Array:
        return (~c[4]) & (c[14] < max_bracket)

    def _b_body(c: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        ap, vp, gp, ac, _, _, _, _, _, _, _, _, _, _, k = c
        vc, gc = _vg_dir(ac)
        arm = jnp.isfinite(vc) & jnp.isfinite(gc) & (vc <= v0 + c1 * ac * slope)
        bad = (~arm) | ((k > 0) & (vc >= vp))
        sw = (~bad) & (jnp.abs(gc) <= -c2 * slope)
        pos_g = (~bad) & (~sw) & (gc >= 0.0)
        at_cap = (~bad) & (~sw) & (~pos_g) & (ac >= amax * (1.0 - 1e-12))
        zoom = bad | pos_g
        return (
            ac, vc, gc, jnp.minimum(2.0 * ac, amax), zoom | sw | at_cap, zoom,
            jnp.where(bad, ap, ac), jnp.where(bad, ac, ap),
            jnp.where(bad, vp, vc), jnp.where(bad, gp, gc), jnp.where(bad, vc, vp),
            ac, vc, sw | at_cap, k + 1,
        )

    fin_b = jax.lax.while_loop(_b_cond, _b_body, c0)
    _, _, _, _, _, do_z, zlo, zhi, vzlo, gzlo, vzhi, a_b, v_b, ok_b, _ = fin_b
    a_fin, v_fin, ok_fin = jax.lax.cond(
        do_z,
        lambda _: _strong_wolfe_zoom(_vg_dir, v0, slope, zlo, zhi, vzlo, gzlo, vzhi, c1=c1, c2=c2),
        lambda _: (a_b, v_b, ok_b),
        operand=None,
    )
    xi_fin = jnp.where(ok_fin, xi + a_fin * p, xi)
    was_capped = ok_fin & (a_fin >= 0.999 * amax)
    return xi_fin, v_fin, ok_fin, was_capped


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
    can_sd = has_grad & (slope_sd < 0.0)
    alpha0_sd = jnp.where(can_sd, target_du_sd / jnp.maximum(du_sd, 1e-30), 0.0)
    amax_sd = jnp.where(can_sd, du_max / jnp.maximum(du_sd, 1e-30), 0.0)

    du_vec = scale * p_qn
    du_centered = du_vec - jnp.dot(state.w, du_vec)
    du_qn = jnp.max(
        jnp.where((state.w >= supp_thresh) | (du_centered > 0.0), jnp.abs(du_centered), 0.0)
    )
    amax_qn = jnp.where(slope_qn < 0.0, du_max / jnp.maximum(du_qn, 1e-30), 0.0)
    alpha0_qn = jnp.minimum(1.0, amax_qn)
    return _StepProposal(
        p_init=jnp.where(use_qn, p_qn, p_sd),
        slope_init=jnp.where(use_qn, slope_qn, slope_sd),
        alpha0=jnp.where(use_qn, alpha0_qn, alpha0_sd),
        alpha_max=jnp.where(use_qn, amax_qn, amax_sd),
        p_sd=p_sd,
        slope_sd=slope_sd,
        alpha0_sd=alpha0_sd,
        alpha_max_sd=amax_sd,
        use_qn=use_qn,
    )


def _line_search_with_sd_fallback(
    vg_xi: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
    state: _LBFGSState,
    proposal: _StepProposal,
) -> _LineSearchOutcome:
    """Run Strong-Wolfe zoom line search along ``p_init`` with steepest-descent fallback."""
    c2_init = jnp.where(proposal.use_qn, 0.9, 0.1)
    xi_1, v_1, ok_1, cap_1 = _strong_wolfe_line_search(
        vg_xi, state.xi, state.v, proposal.p_init, proposal.slope_init,
        proposal.alpha0, proposal.alpha_max, c2=c2_init,
    )

    def _retry_sd(_: None) -> _LineSearchOutcome:
        xi_s, v_s, ok_s, cap_s = _strong_wolfe_line_search(
            vg_xi, state.xi, state.v, proposal.p_sd, proposal.slope_sd,
            proposal.alpha0_sd, proposal.alpha_max_sd, c2=0.1,
        )
        return _LineSearchOutcome(
            xi=xi_s, v=v_s, ok=ok_s, was_capped=cap_s, head=jnp.int32(0), count=jnp.int32(0),
        )

    def _keep_initial(_: None) -> _LineSearchOutcome:
        return _LineSearchOutcome(
            xi=xi_1,
            v=v_1,
            ok=ok_1,
            was_capped=cap_1,
            head=jnp.where(proposal.use_qn, state.head, jnp.int32(0)),
            count=jnp.where(proposal.use_qn, state.count, jnp.int32(0)),
        )

    return jax.lax.cond((~ok_1) & proposal.use_qn, _retry_sd, _keep_initial, operand=None)


def _maybe_lift_stalled_coords(
    state: _LBFGSState,
    ls_out: _LineSearchOutcome,
    *,
    eval_weights: Callable[[jax.Array], jax.Array],
    u_base: jax.Array,
    scale: jax.Array,
    strict_viol: jax.Array,
    kkt_tol: jax.Array,
    p_bar: jax.Array | None,
    p_rms: jax.Array | None,
    m_float: float,
    supp_thresh: float,
    memory_size: int,
    max_lifts: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run a monotone Frank-Wolfe lift on suppressed coords without wiping secant history."""
    in_budget = state.n_lifts < max_lifts
    stalled_unfreeze = (
        (max_lifts > 0) & (state.n_lifts < max_lifts + 3) & ls_out.ok
        & (~ls_out.was_capped) & (state.consec >= 2) & jnp.any(strict_viol)
    )
    use_wide = (state.n_lifts < max_lifts // 2) & (~stalled_unfreeze)
    eff_supp = jnp.where(use_wide, 1e-1 / m_float, supp_thresh)
    eff_viol = _suppressed_kkt_violations(
        state.w, state.gw, p_bar=p_bar, p_rms=p_rms, kkt_tol=kkt_tol, supp_thresh=eff_supp
    )
    v_ls = jnp.where(ls_out.ok, ls_out.v, state.v)
    ready = (~ls_out.ok) | ((~ls_out.was_capped) & (state.lift_streak >= 2 * memory_size))
    try_lift = ready & (in_budget | stalled_unfreeze) & jnp.any(eff_viol)

    def _apply_lift(_: None) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        u_curr = u_base + scale * state.xi
        u_new, w_fin, v_fin, ok_lift = _lift_suppressed_logits(
            eval_weights, u_curr, state.w, state.v, state.gw, eff_viol, p_bar=p_bar, p_rms=p_rms
        )
        xi_new = (u_new - u_base) / jnp.maximum(scale, 1e-30)
        moved = jnp.max(jnp.where(eff_viol, w_fin - state.w, 0.0)) > (1e-3 * supp_thresh)
        acc = ok_lift & ((~ls_out.ok) | stalled_unfreeze | (v_fin < v_ls)) & moved
        return (
            jnp.where(acc, xi_new, ls_out.xi),
            jnp.where(acc, jnp.bool_(True), ls_out.ok),
            jnp.where(acc, state.n_lifts + 1, state.n_lifts),
            acc,
        )

    def _keep_ls(_: None) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        return ls_out.xi, ls_out.ok, state.n_lifts, jnp.bool_(False)

    xi_c, step_ok, nl_next, did_lift = jax.lax.cond(try_lift, _apply_lift, _keep_ls, None)
    streak_next = jnp.where(did_lift, jnp.int32(0), state.lift_streak + 1)
    return xi_c, step_ok, nl_next, did_lift, streak_next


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
    finite_step: jax.Array,
    memory_size: int,
    tiny_val: float,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Push ``(s_k, y_k)`` onto the L-BFGS ring buffer whenever positive curvature holds."""
    sy = jnp.dot(s_k, y_k)
    curv_ok = (
        finite_step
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
    g_next: jax.Array,
    best_v_n: jax.Array,
    *,
    scale: jax.Array,
    p_bar: jax.Array | None,
    p_rms: jax.Array | None,
    strict_viol_curr: jax.Array,
    kkt_tol: jax.Array,
    dv_tol: jax.Array,
    v_scale: jax.Array,
    supp_thresh: float,
    finite_step: jax.Array,
    was_capped: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Evaluate ``maxiter``-independent simplex KKT optimality and linear-``rtol`` stagnation."""
    _, kkt_next = _simplex_logit_grad_and_kkt(
        w_next, gw_next, scale, p_bar=p_bar, p_rms=p_rms
    )
    strict_viol_next = _suppressed_kkt_violations(
        w_next, gw_next, p_bar=p_bar, p_rms=p_rms, kkt_tol=kkt_tol, supp_thresh=supp_thresh
    )
    at_best = v_next <= best_v_n + 1e-12 * v_scale
    kkt_ok = finite_step & at_best & (kkt_next <= kkt_tol)

    dv_abs = jnp.abs(state.v - v_next)
    step_small = (
        finite_step & (~was_capped) & (v_next <= state.v + 1e-12 * v_scale) & (dv_abs <= dv_tol)
    )
    consec_next = jnp.where(step_small, state.consec + 1, jnp.int32(0))
    no_supp = (~jnp.any(strict_viol_curr)) & (~jnp.any(strict_viol_next))
    g_stag_tol = 80.0 * kkt_tol
    g_next_inf = jnp.max(jnp.abs(g_next))
    grad_stag = (consec_next >= 6) & (g_next_inf <= g_stag_tol)
    stag_ok = finite_step & (~was_capped) & (state.step >= 25) & at_best & no_supp & grad_stag
    ls_min_ok = (
        (~finite_step) & jnp.isfinite(state.v) & (state.v <= state.best_v + 1e-12 * v_scale)
        & (~jnp.any(strict_viol_curr)) & (jnp.max(jnp.abs(state.g)) <= g_stag_tol)
    )
    conv = kkt_ok | stag_ok | ls_min_ok
    failed = (~finite_step) & (~ls_min_ok)
    code = jnp.where(
        kkt_ok,
        jnp.int32(1),
        jnp.where(
            stag_ok,
            jnp.int32(2),
            jnp.where(ls_min_ok, jnp.int32(3), jnp.where(failed, jnp.int32(-1), jnp.int32(0))),
        ),
    )
    return consec_next, conv, failed, code


def _anchor_cold_kkt_scale(
    vg_w: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
    w_raw: jax.Array,
    v_raw: jax.Array,
    gw_raw: jax.Array,
    p_bar: jax.Array | None,
    p_rms: jax.Array | None,
    u_ref: jax.Array | None,
) -> jax.Array:
    """Anchor ``kkt_scale0`` strictly to ``u_ref`` cold start whenever ``u_ref`` is supplied."""
    if u_ref is not None:
        w_cold = logits_to_weights(u_ref - jnp.mean(u_ref))
        v_cold, gw_cold = vg_w(w_cold)
        return jnp.maximum(jnp.abs(v_cold), _simplex_ref_kkt0(w_cold, gw_cold, p_bar, p_rms))
    return jnp.maximum(jnp.abs(v_raw), _simplex_ref_kkt0(w_raw, gw_raw, p_bar, p_rms))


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
    p_bar: jax.Array | None,
    p_rms: jax.Array | None,
    u_ref: jax.Array | None,
) -> tuple[jax.Array, jax.Array, _LBFGSState]:
    """Anchor ``w_init``-invariant KKT tolerance, lift vertex starts, and build state 0."""
    tiny_val = jnp.finfo(u_start.dtype).tiny
    u_init_c = u_start - jnp.mean(u_start)
    w_raw = logits_to_weights(u_init_c)
    v_raw, gw_raw = vg_w(w_raw)
    kkt_scale0 = _anchor_cold_kkt_scale(vg_w, w_raw, v_raw, gw_raw, p_bar, p_rms, u_ref)
    kkt_tol = jnp.maximum(rtol * kkt_scale0 + atol * jnp.minimum(1.0, kkt_scale0), tiny_val)
    viol0 = _suppressed_kkt_violations(
        w_raw, gw_raw, p_bar=p_bar, p_rms=p_rms, kkt_tol=kkt_tol, supp_thresh=supp_thresh
    )

    def _lift_init(_: None) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        u_l, _, _, ok_l = _lift_suppressed_logits(
            eval_weights, u_init_c, w_raw, v_raw, gw_raw, viol0, p_bar=p_bar, p_rms=p_rms
        )
        u_eff = jnp.where(ok_l, u_l, u_init_c)
        w_l = logits_to_weights(u_eff)
        return (u_eff, w_l, *vg_w(w_l))

    u_base, w0, v0, gw0 = jax.lax.cond(
        (max_lifts > 0) & jnp.any(viol0),
        _lift_init,
        lambda _: (u_init_c, w_raw, v_raw, gw_raw),
        operand=None,
    )
    xi0 = jnp.zeros_like(u_base)
    g0, kkt0 = _simplex_logit_grad_and_kkt(w0, gw0, scale, p_bar=p_bar, p_rms=p_rms)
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
        lift_streak=jnp.int32(0),
    )
    return u_base, kkt_tol, state0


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
    """Run trust-capped two-loop L-BFGS with Strong-Wolfe zoom line search and KKT stopping."""
    vg_w = jax.value_and_grad(eval_weights)
    m_float = float(max(u_start.shape[0], 1))
    supp_thresh = 1e-4 / m_float
    tiny_val = jnp.finfo(u_start.dtype).tiny
    ftol = jnp.maximum(30.0 * rtol, 1e-14)

    u_base, kkt_tol, state0 = _init_simplex_lbfgs_state(
        eval_weights, vg_w, u_start, scale, rtol=rtol, atol=atol, du_max=du_max,
        memory_size=memory_size, max_lifts=max_lifts, supp_thresh=supp_thresh,
        p_bar=p_bar, p_rms=p_rms, u_ref=u_ref,
    )
    v0 = state0.v

    def _eval_xi(xi: jax.Array) -> jax.Array:
        return eval_weights(logits_to_weights(u_base + scale * xi))

    vg_xi = jax.value_and_grad(_eval_xi)

    def _cond(state: _LBFGSState) -> jax.Array:
        return (~state.converged) & (~state.failed) & (state.step < max_steps)

    def _body(state: _LBFGSState) -> _LBFGSState:
        proposal = _propose_search_step(state, scale, du_max=du_max, supp_thresh=supp_thresh)
        ls_out = _line_search_with_sd_fallback(vg_xi, state, proposal)
        v_scale = jnp.maximum(jnp.abs(state.v), tiny_val)
        dv_tol = ftol * v_scale + atol
        strict_v = _suppressed_kkt_violations(
            state.w, state.gw, p_bar=p_bar, p_rms=p_rms, kkt_tol=kkt_tol, supp_thresh=supp_thresh
        )
        xi_cand, step_ok, nl_next, did_lift, streak_n = _maybe_lift_stalled_coords(
            state, ls_out, eval_weights=eval_weights, u_base=u_base, scale=scale,
            strict_viol=strict_v, kkt_tol=kkt_tol, p_bar=p_bar, p_rms=p_rms, m_float=m_float,
            supp_thresh=supp_thresh, memory_size=memory_size, max_lifts=max_lifts,
        )
        fin_step, xi_n, w_n, v_n, gw_n, g_n = _accept_candidate_step(
            state, vg_w, u_base, scale, xi_cand, step_ok, p_bar, p_rms
        )
        s_k = xi_n - state.xi
        du_sk = scale * s_k - jnp.dot(state.w, scale * s_k)
        step_du = jnp.max(jnp.where((state.w >= supp_thresh) | (du_sk > 0.0), jnp.abs(du_sk), 0.0))
        pdu_n = jnp.where(fin_step & (step_du > 0.0), jnp.minimum(du_max, step_du), state.prev_du)
        head_eff = jnp.where(did_lift, state.head, ls_out.head)
        count_eff = jnp.where(did_lift, state.count, ls_out.count)
        sb_n, yb_n, rb_n, h_n, c_n = _update_secant_ring_buffer(
            state, s_k, g_n - state.g, head_eff, count_eff,
            finite_step=fin_step & (~did_lift), memory_size=memory_size, tiny_val=tiny_val,
        )
        improved = fin_step & (v_n <= state.best_v)
        bxi_n = jnp.where(improved, xi_n, state.best_xi)
        bv_n = jnp.where(improved, v_n, state.best_v)
        consec_n, conv_n, fail_n, code_n = _evaluate_simplex_convergence(
            state, w_n, v_n, gw_n, g_n, bv_n, scale=scale,
            p_bar=p_bar, p_rms=p_rms, strict_viol_curr=strict_v,
            kkt_tol=kkt_tol, dv_tol=dv_tol, v_scale=v_scale,
            supp_thresh=supp_thresh, finite_step=fin_step, was_capped=did_lift | ls_out.was_capped,
        )
        return _LBFGSState(
            xi=xi_n, w=w_n, v=v_n, gw=gw_n, g=g_n,
            s_buf=sb_n, y_buf=yb_n, rho_buf=rb_n, head=h_n, count=c_n,
            prev_du=pdu_n, n_lifts=nl_next, best_xi=bxi_n, best_v=bv_n,
            consec=consec_n, step=state.step + 1, converged=conv_n, failed=fail_n,
            exit_code=code_n, lift_streak=streak_n,
        )

    final_state = jax.lax.while_loop(_cond, _body, state0)
    use_best = jnp.isfinite(final_state.best_v) & (final_state.best_v <= v0)
    final_xi = jnp.where(use_best, final_state.best_xi, state0.xi)
    final_v = jnp.where(use_best, final_state.best_v, v0)
    u_raw = u_base + scale * final_xi
    u_final = u_raw - jnp.mean(u_raw)
    w_final = logits_to_weights(u_final)
    # ``final_state.converged`` only means "the loop stopped on one of its exits"
    # (KKT met, stagnated, or line search exhausted). Report convergence only
    # for exit code 1, the satisfied KKT test.
    conv_out = (final_state.exit_code == 1) & jnp.isfinite(final_v)
    if return_exit_code:
        return (
            u_final, w_final, v0, final_v, conv_out, final_state.step, final_state.exit_code,
            kkt_tol,
        )
    return u_final, w_final, v0, final_v, conv_out, final_state.step
