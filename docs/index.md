# halophot

Total-variation halo photometry for *Kepler*/*K2* and *TESS* observations of very bright, saturated stars, written in JAX.

A very bright star saturates the detector, so its central pixels cannot be used. `halophot` adds up the unsaturated pixels of the halo around it, with weights chosen to make the light curve as smooth as possible. The star's own changes appear in every pixel and survive; the effects of pointing jitter and scattered light differ from pixel to pixel and are suppressed. It is meant for *Kepler* and *K2* stars brighter than about $K_p = 6$, and *TESS* stars brighter than about $T = 4$.

## Contributors

[Tim White](https://github.com/hvidy), [Benjamin Pope](https://github.com/benjaminpope), Jonatan Rudrasingam

## Where to go next

- [Installation](install.md): read this first. `pip install halophot` gives the old v1 package.
- [Tutorial](notebooks/aldebaran.ipynb): a light curve of Aldebaran from public *K2* data.
- [A very bright TESS star](bright-tess-star.md): from the target pixel file to the power spectrum.
- [Which options should I use?](choosing-options.md), and what to check before you trust a light curve.
- [Command line](cli.md) and [migrating from v1](migrating.md).
- Details are in the API and technical reference, starting from the [API reference](api.md).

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

lc = halophot.extract_halo_lightcurve(cube, times=times, sky_level=20.0, maxiter=2000)
print(len(lc), lc.colnames)
```

A plain array has no times or sky level of its own, so you give `times=` (days) and `sky_level=`. A `lightkurve` target pixel file already has both. `maxiter` is the limit on solver steps; with the default, 500, this example stops at the limit and warns. If a real light curve gives that warning, run again with `maxiter=2000` and compare the two.

```python
print(f"light curve rms: {np.nanstd(lc.flux.value):.5f}  (the injected signal has rms 0.00141)")
print("correlation with the injected signal:", round(float(np.corrcoef(lc.flux.value, star)[0, 1]), 3))
print("weights sum to", float(np.sum(lc.meta["WEIGHTMAP"])))
print("solver:", lc.meta["HALOEXIT"], "| converged:", lc.meta["HALOCONV"])
```

`lc` is a `lightkurve` light curve. Its `flux` is normalised to unit mean, and `lc.meta["WEIGHTMAP"]` is the map of pixel weights (see [Outputs](outputs.md)).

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

Saving this example prints "Value for MISSION is None." (and the same for `TELESCOP`): a made-up array belongs to no telescope, and the messages can be ignored. For the same reason, read this file with `astropy.io.fits`; a light curve from a real target pixel file can be read with `lightkurve.read("file.fits")`.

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

`extract_halo_lightcurve` takes a `lightkurve` target pixel file, the path to one, or a 3D `(cadences, rows, columns)` array.

For a *TESS* star bright enough to saturate several columns, start with `superpixels="contained"` and follow [the bright-star guide](bright-tess-star.md).

## Licence and citation

We invite anyone interested to use and modify this code under a GPL v3 licence. We request that anyone using this code for photometry of stars observed under the bright star GO programmes in *K2* include White and Pope as coauthors on any publications. If you use our code, please cite

- White et al. (2017), MNRAS, 471, 2882, [arXiv:1708.07462](https://arxiv.org/abs/1708.07462)
- Pope et al. (2019), ApJS, 245, 8, [arXiv:1908.06981](https://arxiv.org/abs/1908.06981)
- Rudrasingam et al. (2026), MNRAS, 547, stag413, [arXiv:2602.22472](https://arxiv.org/abs/2602.22472)

The BibTeX entries are in the [README](https://github.com/hvidy/halophot#citation).
