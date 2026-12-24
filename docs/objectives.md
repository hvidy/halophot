# Custom objective functions

Every built-in objective lives in [`src/halophot/objectives.py`](https://github.com/hvidy/halophot/blob/v2.1.1/src/halophot/objectives.py) and is listed in `halophot.OBJECTIVES`: `"tv"`, `"tv_o2"`, `"tv_exp"`, `"l2v"`, `"l3v"` and `"owl"`. You can also pass **any JAX function** as `objective=` to `optimise_halo` or `extract_halo_lightcurve`, with no edits to `halophot`. The function receives the unit-mean light curve and returns a scalar to minimise; its parameter names are inspected once before JIT compilation, so three signatures work:

```python
import jax.numpy as jnp
import numpy as np
import halophot

rng = np.random.default_rng(0)
m, n = 10, 400
t = 2000.0 + np.arange(n) * 2.0 / 1440.0
shared = 1.0 + 0.01 * np.sin(2 * np.pi * t / 0.08)
gain = rng.uniform(0.5, 2.0, m) * 1e3
pixels = gain[:, None] * shared[None] + rng.normal(size=(m, n)) * gain[:, None] * 2e-3

# 1. One argument: the unit-mean 1D light curve on the valid cadences
def huber_tv(flux):
    diffs = jnp.diff(flux)
    return jnp.mean(jnp.sqrt(diffs**2 + 1e-8))

# 2. Two arguments: also receives the boolean step mask of shape (N - lag,), which is
#    False across spacecraft downlink gaps
def gap_safe_l2(flux, step_mask):
    diffs = jnp.diff(flux)
    return jnp.sum(jnp.where(step_mask, diffs**2, 0.0)) / jnp.sum(step_mask)

# 3. Keyword-aware: request any subset of (flux, *, step_mask, weights, pixels, times, dt_nom, lag)
def entropy_regularized_tv(flux, *, step_mask, weights):
    diffs = jnp.diff(flux)
    tv = jnp.sum(jnp.where(step_mask, jnp.sqrt(diffs**2 + 1e-10), 0.0)) / jnp.sum(step_mask)
    entropy_pen = 1e-4 * jnp.sum(weights * jnp.log(jnp.maximum(weights, 1e-12)))
    return tv + entropy_pen

for fn in (huber_tv, gap_safe_l2, entropy_regularized_tv):
    fit = halophot.optimise_halo(pixels, t, objective=fn, maxiter=100)
    print(f"{fn.__name__:24s} {fit.exit_reason:12s} {fit.n_steps:3d} steps")
```

To reuse an objective by name across scripts, register it:

```python
@halophot.register_objective("my_tv")
def my_tv(flux, step_mask):
    diffs = jnp.diff(flux)
    return jnp.sum(jnp.where(step_mask, jnp.sqrt(diffs**2 + 1e-10), 0.0)) / jnp.sum(step_mask)

fit = halophot.optimise_halo(pixels, t, objective="my_tv", maxiter=100)
print("registered:", "my_tv" in halophot.OBJECTIVES, "|", fit.exit_reason)
```

The same names work in `extract_halo_lightcurve(tpf, objective="my_tv")`.

!!! note
    A custom objective runs with the default L-BFGS solver. The exact solver (`solver="lp"`) handles only `objective="tv"`; see [Solvers and diagnostics](solvers.md).
