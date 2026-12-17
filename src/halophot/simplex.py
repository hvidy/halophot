"""Direct symmetric softmax parameterization for physical simplex weights.

Physical aperture weights ``w in Delta^{M-1}`` (``w_i >= 0``, ``sum_i w_i = 1``)
are parameterized directly via zero-mean logits::

    u = logits - mean(logits)
    w = jax.nn.softmax(u)

This removes the softmax translation gauge symmetrically, starts uniformly at
``logits = 0``, and works seamlessly even when individual outer-halo pixels
have negative background-subtracted mean flux.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ._precision import in_float64

__all__ = [
    "initial_logits",
    "logits_to_weights",
    "weights_to_logits",
]


def logits_to_weights(logits: jax.Array | np.ndarray) -> jax.Array:
    """Map unconstrained logits ``(..., M)`` to physical simplex weights ``w in Delta^{M-1}``."""
    x = jnp.asarray(logits)
    if x.ndim < 1 or x.shape[-1] < 1:
        raise ValueError(f"logits must have shape (..., M) with M >= 1, got {x.shape}.")
    u = x - jnp.mean(x, axis=-1, keepdims=True)
    return jax.nn.softmax(u, axis=-1)


def weights_to_logits(
    weights: jax.Array | np.ndarray,
    *,
    floor: float = 1e-300,
) -> jax.Array:
    """Map physical simplex weights ``w in Delta^{M-1}`` to zero-mean logits."""
    w = jnp.asarray(weights)
    if w.ndim < 1 or w.shape[-1] < 1:
        raise ValueError(f"weights must have shape (..., M) with M >= 1, got {w.shape}.")
    w_pos = jnp.maximum(w, 0.0)
    w_norm = w_pos / jnp.maximum(
        jnp.sum(w_pos, axis=-1, keepdims=True), jnp.finfo(w_pos.dtype).tiny
    )
    eff_floor = jnp.maximum(
        jnp.asarray(floor, dtype=w_norm.dtype), jnp.finfo(w_norm.dtype).tiny
    )
    log_w = jnp.log(jnp.maximum(w_norm, eff_floor))
    return log_w - jnp.mean(log_w, axis=-1, keepdims=True)


@in_float64
def initial_logits(
    mean_pixel_flux: jax.Array | np.ndarray,
    w_init: jax.Array | np.ndarray | None = None,
) -> jax.Array:
    """Return starting zero-mean logits (uniform ``0`` unless ``w_init`` is supplied).

    When ``w_init`` is omitted and mixed-sign sky pixels pull the uniform mean
    aperture flux ``<= 0``, initializes uniformly across positive-mean pixels so
    the starting light curve has strictly positive mean. On sky-diluted
    high-contrast mega-stamps (``M >= 512`` where thousands of near-zero sky
    pixels dilute ``mean(P_bar)`` while PSF-wing and core-border pixels sit far
    above the sky median), initializes stellar pixels with balanced flux shares
    so a single bright core-edge pixel cannot trigger an initial denominator
    stampede onto a 1-pixel vertex.
    """
    p_bar = np.asarray(mean_pixel_flux, dtype=np.float64)
    if p_bar.ndim != 1 or p_bar.shape[0] < 1:
        raise ValueError(f"mean_pixel_flux must be 1D (M,) with M >= 1, got {p_bar.shape}.")
    m_pix = p_bar.shape[0]

    if w_init is not None:
        w_arr = np.asarray(w_init, dtype=np.float64)
        if w_arr.shape != (m_pix,):
            raise ValueError(f"w_init shape {w_arr.shape} does not match (M,) = ({m_pix},).")
        if not np.all(np.isfinite(w_arr)) or np.any(w_arr < 0.0) or float(np.sum(w_arr)) <= 0.0:
            raise ValueError("w_init simplex weights must be finite, non-negative, and sum > 0.")
        return weights_to_logits(jnp.asarray(w_arr, dtype=jnp.float64))

    mean_p = float(np.mean(p_bar))
    max_p = float(np.max(p_bar))
    if m_pix >= 512 and max_p > 0.0 and max_p > 20.0 * max(mean_p, 1e-30):
        med_p = float(np.median(p_bar))
        has_nonpos_sky = bool(np.any(p_bar <= 0.0))
        is_sky_diluted = (
            (med_p < 0.25 * mean_p and (has_nonpos_sky or med_p <= 0.02 * mean_p))
            if mean_p > 0.0
            else (med_p <= 0.05 * max_p)
        )
        if is_sky_diluted:
            lower = p_bar[p_bar <= med_p]
            mad_low = float(np.median(np.abs(lower - med_p))) if lower.size > 0 else 0.0
            sky_cut = max(med_p + 6.0 * 1.4826 * mad_low, 1e-3 * max_p, 1e-12)
            stellar = p_bar > sky_cut
            n_star = int(np.sum(stellar))
            if n_star >= 2:
                inv_p = np.where(stellar, 1.0 / np.maximum(p_bar, sky_cut), 0.0)
                sky_share = (
                    1e-2
                    if (n_star < m_pix and mean_p > 0.0 and float(np.min(p_bar)) >= -0.1 * max_p)
                    else 1e-9
                )
                eff_sky = sky_share if n_star < m_pix else 0.0
                w_star = (1.0 - eff_sky) * inv_p / float(np.sum(inv_p))
                n_sky = max(m_pix - n_star, 1)
                w0 = np.where(stellar, w_star, eff_sky / float(n_sky))
                if float(w0 @ p_bar) <= 0.0:
                    w0 = np.where(stellar, inv_p / float(np.sum(inv_p)), 1e-12)
                return weights_to_logits(jnp.asarray(w0, dtype=jnp.float64))

    if mean_p <= 0.0 and bool(np.any(p_bar > 0.0)):
        pos = p_bar > 0.0
        w0 = np.where(pos, 1.0 / float(np.sum(pos)), 1e-12)
        return weights_to_logits(jnp.asarray(w0, dtype=jnp.float64))

    return jnp.zeros(m_pix, dtype=jnp.float64)
