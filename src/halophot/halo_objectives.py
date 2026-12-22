"""Backwards-compatible v1 objective wrappers delegating to :mod:`halophot.objectives`."""

from __future__ import annotations

import jax.numpy as jnp

from .objectives import l2v as _l2v
from .objectives import l3v as _l3v
from .objectives import normalized_flux
from .objectives import owl as _owl
from .objectives import tv_exp as _tv_exp
from .objectives import tv_o1 as _tv_o1
from .objectives import tv_o2 as _tv_o2
from .simplex import logits_to_weights


def softmax(x):
    """Map logits to physical simplex weights."""
    return logits_to_weights(x)


def make_flux(weights, pixelvector):
    """Evaluate unit-mean weighted flux from unconstrained logits."""
    return normalized_flux(logits_to_weights(weights), pixelvector)


# Version 1 added up the steps; halophot.objectives takes their mean. So multiply by the number of
# steps. With eps = 1e-12 the smoothed |x| is |x| for all practical purposes.
def _tv_w(w, lag, pixelvector):
    flux = normalized_flux(w, pixelvector)
    return float(max(flux.shape[0] - lag, 1)) * _tv_o1(flux, lag=lag, eps=1e-12)


def _tv_exp_w(w, lag, pixelvector):
    flux = normalized_flux(w, pixelvector)
    return float(max(flux.shape[0] - 1, 1)) * _tv_exp(flux, lag=lag, tau=float(lag), eps=1e-12)


def _tv_o2_w(w, lag, pixelvector):
    flux = normalized_flux(w, pixelvector)
    return float(max(flux.shape[0] - 2 * lag, 1)) * _tv_o2(flux, lag=lag, eps=1e-12)


def _l2v_w(w, lag, pixelvector):
    flux = normalized_flux(w, pixelvector)
    return float(max(flux.shape[0] - lag, 1)) * _l2v(flux, lag=lag)


def _l3v_w(w, lag, pixelvector):
    flux = normalized_flux(w, pixelvector)
    return float(max(flux.shape[0] - lag, 1)) * _l3v(flux, lag=lag, eps=1e-12)


def _owl_w(w, pixelvector):
    flux = normalized_flux(w, pixelvector)
    return _owl(flux, eps=jnp.finfo(flux.dtype).tiny)


def tv(weights, lag, pixelvector):
    return _tv_w(logits_to_weights(weights), lag, pixelvector)


def tv_exp(weights, lag, pixelvector):
    return _tv_exp_w(logits_to_weights(weights), lag, pixelvector)


def tv_o2(weights, lag, pixelvector):
    return _tv_o2_w(logits_to_weights(weights), lag, pixelvector)


def l2v(weights, lag, pixelvector):
    return _l2v_w(logits_to_weights(weights), lag, pixelvector)


def l3v(weights, lag, pixelvector):
    return _l3v_w(logits_to_weights(weights), lag, pixelvector)


def owl(weights, pixelvector):
    return _owl_w(logits_to_weights(weights), pixelvector)


available = [tv, tv_o2, l2v, l3v, owl, tv_exp]
mapping = {avail.__name__: avail for avail in available}
weight_mapping = {
    "tv": _tv_w,
    "tv_o2": _tv_o2_w,
    "l2v": _l2v_w,
    "l3v": _l3v_w,
    "owl": _owl_w,
    "tv_exp": _tv_exp_w,
}
