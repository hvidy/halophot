"""Pixel weights that are never negative and add up to 1, written as a softmax.

The solver works with free numbers, the *logits*, one for each pixel::

    u = logits - mean(logits)
    w = exp(u) / sum(exp(u))        # jax.nn.softmax(u)

Whatever the logits are, the weights are positive and add up to 1, so the solver needs no
constraints. Logits of zero give every pixel the same weight.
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
    """Turn logits ``(..., M)`` into weights that are positive and add up to 1."""
    x = jnp.asarray(logits)
    if x.ndim < 1 or x.shape[-1] < 1:
        raise ValueError(f"logits must have shape (..., M) with M >= 1, got {x.shape}.")
    # Adding a constant to all logits does not change the weights, so fix their mean at zero.
    u = x - jnp.mean(x, axis=-1, keepdims=True)
    return jax.nn.softmax(u, axis=-1)


def weights_to_logits(
    weights: jax.Array | np.ndarray,
    *,
    floor: float = 1e-300,
) -> jax.Array:
    """The logits, with mean zero, that give these weights (the inverse of softmax)."""
    w = jnp.asarray(weights)
    if w.ndim < 1 or w.shape[-1] < 1:
        raise ValueError(f"weights must have shape (..., M) with M >= 1, got {w.shape}.")
    w_pos = jnp.maximum(w, 0.0)
    w_norm = w_pos / jnp.maximum(
        jnp.sum(w_pos, axis=-1, keepdims=True), jnp.finfo(w_pos.dtype).tiny
    )
    # A weight of exactly zero would need a logit of minus infinity.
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
    """The logits to start from: those of ``w_init``, else the same weight for every pixel.

    If the plain sum of all pixels has no positive mean flux (the sky was subtracted), only
    the pixels with a positive mean share the weight.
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

    if float(np.mean(p_bar)) <= 0.0 and bool(np.any(p_bar > 0.0)):
        pos = p_bar > 0.0
        w0 = np.where(pos, 1.0 / float(np.sum(pos)), 1e-12)
        return weights_to_logits(jnp.asarray(w0, dtype=jnp.float64))

    return jnp.zeros(m_pix, dtype=jnp.float64)
