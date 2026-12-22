# halophot

Total-variation halo photometry for *Kepler*/*K2* and *TESS* observations of very bright, saturated stars, written in JAX.

A saturated star spills charge along the CCD columns, so its core pixels are unusable. Its point-spread-function halo, though, is still measured in the unsaturated pixels around it, and every pixel in the halo sees the same stellar variability but a different mix of pointing jitter and scattered light. `halophot` forms the light curve as a **non-negative weighted sum of the unsaturated halo pixels** ($w_i \ge 0$, $\sum_i w_i = 1$) and chooses the weights that make that light curve smoothest, by minimising its total variation (by default a smoothed first-order version, the Charbonnier total variation). Systematics that the pixels do not share are suppressed; variability that they all share survives. This works for *Kepler* targets brighter than $K_p \sim 6$ and saturated *TESS* targets brighter than $T \sim 4$.

## Contributors

[Tim White](https://github.com/hvidy), [Benjamin Pope](https://github.com/benjaminpope), Jonatan Rudrasingam

## Where to go next

- [Installation](install.md): read this first. `pip install halophot` gives the old v1 package.
- [Tutorial](notebooks/aldebaran.ipynb): a light curve of Aldebaran from public *K2* data, in five steps.
- [A very bright TESS star](bright-tess-star.md): which steps to run in `mundey`, `tessbkgd` and `halophot`.
- [Which options should I use?](choosing-options.md): the default path, and when to consider contained-column mode or the exact solver.
- [Solvers and diagnostics](solvers.md): the two solvers, what the convergence flag means and does not mean, and the measured accuracy.
- [Contained-column superpixel mode](superpixels.md)
- [Pixel eligibility and masking](eligibility.md)
- [Outputs](outputs.md): light-curve columns, quality flags and FITS header cards.
- [Command line](cli.md), [custom objectives](objectives.md), [HPC](hpc.md), [migrating from v1](migrating.md), [API reference](api.md).
- [How halophot works inside](how-it-works.md): where to look to change something.

## Quickstart

The example below makes a small synthetic stamp, so it runs anywhere without data: a bright star whose halo falls off with radius, a 0.2 % sinusoidal variation, and photon noise. The cube is already background-subtracted, as a real target pixel file prepared with `tessbkgd` would be, and we tell `halophot` that the sky it was subtracted from was 20 e⁻/s per pixel (`sky_level=20.0`).

```python
import numpy as np
import halophot

rng = np.random.default_rng(1)
n_cad, ny, nx = 600, 15, 15
times = 2000.0 + np.arange(n_cad) * 2.0 / 1440.0          # days, 2-minute cadence
yy, xx = np.mgrid[:ny, :nx]
halo = 4.0e4 / (np.hypot(yy - 7, xx - 7) + 1.5) ** 2        # e-/s, falls with radius
star = 1.0 + 2e-3 * np.sin(2 * np.pi * times / 0.1)         # the signal we want back
cube = halo[None] * star[:, None, None]
cube = cube + rng.normal(size=cube.shape) * np.sqrt(cube / 120.0 + 1.0)

lc = halophot.extract_halo_lightcurve(cube, times=times, sky_level=20.0)
print(len(lc), lc.colnames)
```

A raw 3D array needs `times=` (days) and either `sky_level=` (the sky in e⁻/s per pixel) or `halo_fraction=None`; without one of them the call raises a `ValueError`, because the halo-bearing pixel floor is defined relative to the sky (see [Pixel eligibility](eligibility.md)). With a `lightkurve` target pixel file the sky is read from its `FLUX_BKG` column and neither is needed.

On this example you will see a `RuntimeWarning` that the L-BFGS solver "did not converge" after 500 steps. That is the default solver reporting that it stopped on its iteration limit; it is not an error and not, by itself, a measure of how inaccurate the light curve is. [Solvers and diagnostics](solvers.md) explains how to interpret it.

```python
print(f"light curve rms: {np.nanstd(lc.flux.value):.5f}  (the injected signal has rms 0.00141)")
print("correlation with the injected signal:", round(float(np.corrcoef(lc.flux.value, star)[0, 1]), 3))
print("weights sum to", float(np.sum(lc.meta["WEIGHTMAP"])))
print("solver:", lc.meta["HALOEXIT"], "| converged:", lc.meta["HALOCONV"])
```

`lc` is a `halophot.HaloLightCurve`, a `lightkurve.LightCurve` subclass. Its `flux` is normalised to unit mean, `lc.meta["WEIGHTMAP"]` is the `(ny, nx)` map of pixel weights, and the solver outcome is in `lc.meta` under the same names as the FITS header cards (see [Outputs](outputs.md)).

Save it as a FITS file and read it back:

```python
from astropy.io import fits

lc.to_fits("synthetic_halo_lc.fits", overwrite=True)

with fits.open("synthetic_halo_lc.fits") as hdul:
    hdul.info()
    print("HALOEXIT =", hdul[0].header["HALOEXIT"])

wmap = halophot.read_weightmap("synthetic_halo_lc.fits")
print(wmap.shape)
```

For a light curve made from a real target pixel file, `lightkurve.read("file.fits")` also reads the file back (a synthetic cube has no time reference in its header, so `lightkurve` cannot read this one; use `astropy.io.fits`, as above).

Finally, the diagnostic figure: the stamp (when you pass the target pixel file), the weight map, the light curve and its Lomb–Scargle power spectrum.

```python
import matplotlib

matplotlib.use("Agg")  # no display needed; remove this line in a notebook
fig = halophot.plot_diagnostics(lc)
fig.savefig("synthetic_diagnostics.png", dpi=100)
```

### With real data

<!-- notest -->
```python
import lightkurve as lk
import halophot

tpf = lk.read("tess...-s_tp.fits")            # your downloaded target pixel file
lc = halophot.extract_halo_lightcurve(tpf, sigclip=True)

fig = halophot.plot_diagnostics(lc, tpf)      # includes the median stamp
lc.to_fits("target_halo_lc.fits", overwrite=True)
```

`extract_halo_lightcurve` takes a `lightkurve.TargetPixelFile`, a path to a target pixel file, or a raw 3D `(N_cad, ny, nx)` array. For array-only workflows with no `lightkurve` or `matplotlib` involvement, call [`halophot.optimise_halo(pixels, times)`](solvers.md#the-fit-result) directly on a 2D `(M, N)` pixel array and get the weights and normalised light curve back.

## Licence and citation

We invite anyone interested to use and modify this code under a GPL v3 licence. We request that anyone using this code for photometry of stars observed under the bright star GO programmes in *K2* include White and Pope as coauthors on any publications. If you use our code, please cite

- White et al. (2017), MNRAS, 471, 2882, [arXiv:1708.07462](https://arxiv.org/abs/1708.07462)
- Pope et al. (2019), ApJS, 245, 8, [arXiv:1908.06981](https://arxiv.org/abs/1908.06981)
- Rudrasingam et al. (2026), MNRAS, 547, stag413, [arXiv:2602.22472](https://arxiv.org/abs/2602.22472)

The BibTeX entries are in the [README](https://github.com/hvidy/halophot#citation).
