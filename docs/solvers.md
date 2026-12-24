# Solvers and diagnostics

The solver is the part of `halophot` that finds the pixel weights. You need this page only to check the default solver against the exact one, or to understand a warning about it.

`halophot` has two solvers for the same problem: find the non-negative weights $w$ (summing to one) on the eligible pixels that minimise the total variation of the unit-mean light curve $f = (P^\top w)/\overline{P^\top w}$, where $P$ is the pixel-by-cadence flux array. The examples on this page continue from the [Quickstart](index.md#quickstart) (they use its `cube` and `times`).

| | `solver="lbfgs"` (default) | `solver="lp"` (opt-in) |
|---|---|---|
| What it minimises | A smoothed (Charbonnier) total variation, by default; any registered or custom objective | The exact, unsmoothed lag-1 total variation |
| Method | Trust-capped L-BFGS on softmax logits, in float64 JAX | A linear programme solved by HiGHS (`scipy.optimize.linprog`, `method="highs-ipm"`) |
| Stops when | The KKT gap falls below a tolerance, or the objective stagnates, or the line search fails, or `maxiter` (default 2000) is reached | HiGHS proves optimality |
| `converged` is `True` when | `exit_reason == "kkt"` | `exit_reason == "lp_optimal"` |
| Supports | All objectives, any lag, `sigclip`, `compute_uncertainty`, split segments | `objective="tv"`, `lag=1`, `sigclip=False`, `compute_uncertainty=False` only |
| Contained-column mode | Yes | **No**: `superpixels="contained"` with `solver="lp"` raises `ValueError` |

The default is unchanged; you opt in to the exact solver by name.

## The default solver and its convergence flag

The L-BFGS solver reports why it stopped in `exit_reason` (one of `halophot.optimise.EXIT_REASONS`):

| `exit_reason` | Meaning | `converged` |
|---|---|---|
| `"kkt"` | The simplex KKT gap fell below the tolerance | `True` |
| `"stagnation"` | The objective stopped decreasing (six consecutive tiny steps) while the gradient was small | `False` |
| `"line_search"` | The line search found no acceptable step, close to a minimum | `False` |
| `"maxiter"` | The iteration limit was reached first | `False` |
| `"failed"` | A value was not finite, or the line search found no acceptable step while the gradient was still large | `False` |
| `"lp_optimal"` | HiGHS proved optimality of the exact problem (`solver="lp"` only) | `True` |

A `RuntimeWarning` is raised for `"maxiter"`, `"line_search"` and `"failed"`. `"stagnation"` is a usual stop on real data and is silent. There is one warning for each fit; with `split_times` it names the part, and with `sigclip=True` it also covers the first of the two passes, which decides what is an outlier. After `"failed"`, check the input and do not trust the light curve as it is.

**`converged=False` does not tell you how wrong the light curve is.** It says the solver did not reach its tight KKT tolerance, which on long, noisy light curves it normally does not. The flag is expected on full-length *TESS* sectors and is not a measure of accuracy. 

**What to do after `"maxiter"`.** Run it again with a larger limit, for example `maxiter=5000`, and compare the two light curves and their power spectra in the frequency range you care about. If they agree, the step limit did not matter. If they do not, the difference tells you how uncertain the result is; use the longer run. This matters most in [contained-column mode](superpixels.md), where the exact solver is not available as a check. A larger `maxiter` will often not turn the flag to `True`, because the tolerance is very tight, so compare light curves and not flags.

The default is 2000 steps. `maxiter=500` gives the old, quicker limit.

What matters in the end is the distance from the exact optimum, and that has been measured only for the cases below.

### Measured accuracy

At full-sector length (about 15,000 cadences), the L-BFGS solver in [contained-column mode](superpixels.md) with 500 steps, the default before 2.1.0's release, could stop short of the exact optimum of the same total-variation problem. In comparisons on real full-sector *TESS* data with an exact linear-programming solution, the difference in the light curve was of the same order as the amplitude of solar-like oscillations, so for asteroseismology inspect the power spectrum, and compare against `solver="lp"` where it applies, before drawing conclusions. We have not measured other configurations this way; do not assume the difference is smaller.

You can measure the difference on your own data in the cases where both solvers apply. On the synthetic quickstart cube:

```python
import numpy as np
import halophot

lc_lbfgs = halophot.extract_halo_lightcurve(cube, times=times, sky_level=20.0)
lc_exact = halophot.extract_halo_lightcurve(cube, times=times, sky_level=20.0, solver="lp")

diff_ppm = 1e6 * np.sqrt(np.mean((lc_lbfgs.flux.value - lc_exact.flux.value) ** 2))
print("L-BFGS:", lc_lbfgs.meta["HALOEXIT"], "| converged:", lc_lbfgs.meta["HALOCONV"])
print("exact: ", lc_exact.meta["HALOEXIT"], "| converged:", lc_exact.meta["HALOCONV"])
print(f"rms difference between the two light curves: {diff_ppm:.0f} ppm")
```

The number you get is for this synthetic example only; it is not an expected accuracy for real data.

## The exact solver

`solver="lp"` minimises the exact (unsmoothed) mean absolute step, the lag-1 total variation of the unit-mean light curve, with a gap-safe step mask, by solving its dual linear programme. It reports `converged=True`, `exit_reason="lp_optimal"` and, in `kkt_gap`, the certified relative primal-dual gap against `kkt_tol=1e-6`.

Differences from the default to be aware of:

- `loss_init` and `loss_final` are the exact mean-`|step|` total variation, not the smoothed value the default solver reports, so the loss values are **not comparable across solvers**.
- `n_steps` counts HiGHS iterations; `fw_gap` is `NaN`.
- Options that only the L-BFGS solver uses (`maxiter`, `rtol`, `atol`, `epsilon`, `du_max`, `memory_size`, `max_lifts`, a random start, analytic derivatives) are ignored.
- It handles only `objective="tv"`, `lag=1`, `sigclip=False` and `compute_uncertainty=False`. Anything else is refused before solving, with a message naming the option:

```python
for bad in (dict(sigclip=True), dict(lag=2), dict(compute_uncertainty=True)):
    try:
        halophot.extract_halo_lightcurve(cube, times=times, sky_level=20.0, solver="lp", **bad)
    except ValueError as err:
        print(bad, "->", err)
```

- It does not support contained-column mode:

```python
try:
    halophot.extract_halo_lightcurve(
        cube, times=times, sky_level=20.0, solver="lp", superpixels="contained"
    )
except ValueError as err:
    print(err)
```

- On the command line it needs `--hlsp-fits --no-sigclip --objective tv --lag 1` and no `--uncertainty` (see [Command line](cli.md)).

It is not the default. Use it as a check on, or in place of, the default solver when your problem fits these restrictions.

## The fit result

`halophot.optimise_halo(pixels, times)` is the solver on its own. It takes a 2D `(M, N)` array of pixel fluxes and the `N` times, and returns a `HaloFitResult`:

```python
import numpy as np
import halophot

rng = np.random.default_rng(0)
m, n = 12, 600
t = 2000.0 + np.arange(n) * 2.0 / 1440.0
shared = 1.0 + 0.01 * np.sin(2 * np.pi * t / 0.08)
gain = rng.uniform(0.5, 2.0, m) * 1e3
pixels = gain[:, None] * shared[None] + rng.normal(size=(m, n)) * gain[:, None] * 2e-3

fit = halophot.optimise_halo(pixels, t)                   # default solver
exact = halophot.optimise_halo(pixels, t, solver="lp")    # exact solver

print(fit.exit_reason, fit.converged, fit.n_steps)
print(exact.exit_reason, exact.converged, f"{exact.kkt_gap:.1e}")
print("weights:", np.round(fit.weights, 3), "sum =", fit.weights.sum())
```

| Field | Meaning |
|---|---|
| `weights` | `(M,)` simplex weights |
| `norm_flux` | `(N,)` unit-mean light curve $P^\top w$ divided by its mean |
| `raw_flux` | `(N,)` the unnormalised weighted sum $P^\top w$ |
| `inlier_mask` | `(N,)` cadences kept by `sigclip` (all `True` without it) |
| `loss_init`, `loss_final` | Objective before and after (see the note on comparability above) |
| `weight_std`, `jackknife_weights` | Orbit block-jackknife weight uncertainty, with `compute_uncertainty=True` |
| `converged`, `exit_reason`, `n_steps` | Why and after how many steps the solver stopped |
| `kkt_gap`, `kkt_tol` | The optimality gap reached and the tolerance it was tested against |
| `fw_gap` | The Frank–Wolfe gap (`NaN` for the exact solver) |
| `pass1` | With `sigclip=True` the fit runs twice; the first pass's diagnostics are kept here |

`converged`, `n_steps`, `kkt_gap`, `exit_reason`, `loss_init` and `loss_final` describe the pass that produced `weights`.

Solver settings can be given as keyword arguments or collected in a `halophot.OptimConfig`:

```python
cfg = halophot.OptimConfig(maxiter=200, solver="lbfgs")
fit = halophot.optimise_halo(pixels, t, config=cfg)
print(cfg.maxiter, fit.exit_reason)
```

`OptimConfig` fields and defaults: `objective="tv"`, `lag=1`, `tau=None`, `epsilon=1e-2`, `maxiter=2000`, `rtol=1e-7`, `atol=1e-12`, `precondition=True`, `du_max=1.5` (cap on the per-iteration logit step), `memory_size=20` (L-BFGS history), `max_lifts=6` (Frank–Wolfe coordinate-lifting passes), `sigclip=False`, `window_days=0.02`, `sigma_lower=10`, `sigma_upper=3`, `compute_uncertainty=False`, `jackknife_blocks=4`, `gap_tol=0.25` and `solver="lbfgs"`.

In `extract_halo_lightcurve` the solver outcome of the pass that produced the weights is written to `lc.meta` and to the primary FITS header as `HALOCONV`, `HALOEXIT`, `HALONIT`, `HALOKKT`, `HALOKTOL`, `HALOLINI`, `HALOLFIN` and `HALONPAS`; see [Outputs](outputs.md).
