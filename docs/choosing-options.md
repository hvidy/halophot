# Which options should I use?

Start with the defaults. But for a *TESS* star bright enough to saturate several columns, start with `superpixels="contained"` and follow [the bright-star guide](bright-tess-star.md). Here `tpf` is a target pixel file that you have loaded with `lightkurve`, as in the [first example](index.md#your-first-light-curve):

<!-- notest -->
```python
import halophot

lc = halophot.extract_halo_lightcurve(tpf)
```

By default every unsaturated pixel of the stamp where the star's halo is bright enough can be used, and no cadence is left out as an outlier. For very bright *TESS* stars, prepare the file with `mundey` and `tessbkgd` first: see [A very bright TESS star](bright-tess-star.md).

## The options you may need

All are given to `extract_halo_lightcurve` by name.

| Option | What it is for |
|---|---|
| `sigclip=True` | Leave outliers out when the weights are chosen |
| `split_times` | Fit parts of the observation separately, for example on each side of a gap |
| `remove_contaminants=True` | Leave out the pixels of other stars, using a catalogue. Use it when you need amplitudes and another star is on the stamp |
| `superpixels="contained"` | Also use saturated columns: for very bright stars ([below](#contained-column-mode)) |
| `superpixels="all"` | Also use columns that run off the stamp: for the very brightest stars ([below](#contained-column-mode)) |
| `solver="lp"` | The exact solver ([below](#the-exact-solver)) |
| `aperture_mask` | Which pixels may be used at all (default: the whole stamp) |
| `halo_fraction` | How far out pixels are used: to where the halo falls to this fraction of the sky (default 0.1) |
| `sky_level` | The sky in e⁻/s per pixel, for an array or a file that does not record it |

Apart from that, no option is better for every star. Change one at a time and compare the power spectra. All other settings are in the [API reference](api.md).

## Outliers

`sigclip=True` leaves isolated spikes out when the weights are chosen. The spikes stay in the light curve, and `lc["inlier_mask"]` is `False` for them. Drop them before you compute a power spectrum: `lc = lc[lc["inlier_mask"]]`. In two tests, keeping them raised the noise power by about a third. It is off by default in Python and on by default on the [command line](cli.md). It cannot be used with `solver="lp"`.

## Contained-column mode

`superpixels="contained"` adds up each saturated column that fits inside the stamp and uses these totals together with the halo. Use it for a star so bright that several columns are saturated: the halo alone is then considerably noisier. It works only on *TESS* 20-second and 2-minute data. If no column fits inside the stamp, you get the same light curve as without it. See [Saturated columns](superpixels.md).

For the very brightest stars, try `superpixels="all"` if `"contained"` shows no clear oscillations. It also uses the columns that run off the stamp or the detector. Its amplitudes have an extra error of a few per cent (one sigma), which the header gives as `SPGAINER`. Compare with `"contained"`: where both show a signal, the amplitudes should agree. See [Columns that lose charge at the edge](superpixels.md#columns-that-lose-charge-at-the-edge).

## Your own array

You do not need a target pixel file. `extract_halo_lightcurve` also takes a 3D array of fluxes with shape `(images, rows, columns)`. The sky must already be subtracted. An array has no times and no sky level of its own, so you give both: `times=` in days, and `sky_level=` in e⁻/s per pixel.

The made-up star below has a halo that falls off with radius, a 0.2 % sine wave and photon noise. It runs anywhere, and the other reference pages use it for their examples.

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
print("correlation with the injected signal:", round(float(np.corrcoef(lc.flux.value, star)[0, 1]), 3))
```

A correlation close to 1 means that the signal came back. `lc.to_fits("synthetic_halo_lc.fits", overwrite=True)` saves it. Saving prints "Value for MISSION is None." (and the same for `TELESCOP`), because a made-up star belongs to no telescope. You can ignore it. For the same reason, read this one file with `astropy.io.fits`; a light curve from a real target pixel file is read with `lightkurve.read("file.fits")`.

## The exact solver

`solver="lp"` solves a slightly different version of the same problem exactly (the default solver gets close by taking many small steps). Use it to check the default result: if the two light curves differ in the frequency range you care about, do not trust that range yet. It cannot be combined with `sigclip=True` or with `superpixels="contained"` or `"all"`. See [Solvers](solvers.md). Continuing with the made-up star:

```python
import numpy as np
import halophot

lc_default = halophot.extract_halo_lightcurve(cube, times=times, sky_level=20.0)
lc_exact = halophot.extract_halo_lightcurve(cube, times=times, sky_level=20.0, solver="lp")
rms_ppm = 1e6 * np.sqrt(np.mean((lc_default.flux.value - lc_exact.flux.value) ** 2))
print(f"default vs exact: {rms_ppm:.0f} ppm rms on this synthetic example")
```

If you see a warning that the solver stopped after 2000 steps, run again with `maxiter=5000` and compare the two light curves.

## What to check before you trust a light curve

1. **Weight map** (`halophot.plot_diagnostics(lc, tpf)`): the weight should be spread over many pixels of the halo, not piled on a handful.
2. **Dropped cadences:** how many are there, and why? `lc["halo_quality"]` says ([what the numbers mean](outputs.md#halo_quality-bits)). Look for long gaps.
3. **Warnings:** read every one. A warning that the solver "failed" means that the light curve should not be used.
4. **Light curve:** no jumps, ramps or spikes that follow the spacecraft rather than the star.
5. **Power spectrum:** compute it with and without the option you are trying. A peak that appears in both is more believable than a peak that appears in only one.
6. **Amplitudes from saturated columns** (`superpixels="contained"` or `"all"`) are good to about 10 %; frequencies are not affected ([why](superpixels.md#constraints)).

[Outputs](outputs.md#checks-recorded-in-the-file) lists further checks that are recorded in the saved file.
