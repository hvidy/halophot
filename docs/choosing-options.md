# Which options should I use?

This page is for someone who wants a light curve of a bright star and is not a numerical specialist. It says what the options are for, what we know about them, and what to check before you trust a result. It makes no promise that any option improves your light curve; where we have a measurement we give it, and where we do not we say so. The examples continue from the [Quickstart](index.md#quickstart).

## The default path

Start with the defaults:

<!-- notest -->
```python
import halophot

lc = halophot.extract_halo_lightcurve(tpf)
```

These are the options you are most likely to need, all given to `extract_halo_lightcurve` by name:

| Option | What it is for |
|---|---|
| `aperture_mask` | Which pixels may be used at all (default: the whole stamp) |
| `sigclip=True` | Leave outliers out when the weights are chosen |
| `split_times` | Fit parts of the observation separately, for example on each side of a gap |
| `remove_contaminants=True` | Leave out the pixels of other stars, using a catalogue (see [Pixel eligibility](eligibility.md)) |
| `halo_fraction` | How far out pixels are used: to where the halo falls to this fraction of the sky (default 0.1) |
| `sky_level` | The sky in e⁻/s per pixel, for an array or a file without `FLUX_BKG` |
| `superpixels="contained"` | Also use saturated columns ([below](#contained-column-mode)) |
| `solver="lp"` | The exact solver ([below](#the-exact-solver)) |

Everything else is for special cases and is described under `MaskConfig` and `OptimConfig` in the [API reference](api.md).

The default uses only unsaturated halo pixels, picked by physical criteria (see [Pixel eligibility](eligibility.md)), the default L-BFGS solver on the smoothed total-variation objective, and no sigma clipping. For very bright *TESS* stars, prepare the target pixel file with the companion packages `mundey` and `tessbkgd` first (see [Installation](install.md#companion-packages)).

Two settings often worth a look, neither of them a "better" setting in general:

- `sigclip=True` flags local flux outliers, leaves them out of the weight fit, and marks them in `inlier_mask` and in `halo_quality` bit 4. They keep a finite flux. It is meant for isolated spikes. It cannot be used with the exact solver. (On the command line sigma clipping is **on** by default; in Python it is off.)
- `compute_uncertainty=True` computes a block-jackknife uncertainty on the pixel weights (in `WEIGHTMAP_ERR`). It tells you how stable the weights are, not the photometric error; the photometric error is `flux_err`. It cannot be used with the exact solver.

## Contained-column mode

Consider it only if **all** of these apply:

- the data are *TESS* 20-s or 2-min cadence;
- the star is bright enough that its saturated bleed columns carry most of the light, so the unsaturated halo alone is faint;
- the saturated columns stay inside the stamp and away from the CCD edge (the mode tests this itself, and offers nothing if the tests fail).

What it does is described in [Contained-column superpixel mode](superpixels.md). What we know: with it on, light curves are identical to the default when no column qualifies; when some do, the optimiser may give weight to them. We do not claim it gives a better light curve than the default for every star. Its costs are that it needs the default solver (the exact solver does not support it yet), that at full-sector length the default solver is 48 to 103 ppm rms from the exact optimum in this mode (see [Solvers and diagnostics](solvers.md#measured-accuracy)), and that the superpixel signal gain is assumed to be 1.

How to decide for your star: run the default and the contained mode, and compare the power spectra and the weight maps. `lc.meta["SPNCONT"]` or the `SUPERPIXEL_REPORT` tells you how many columns were offered, and `SPWCONT` the share of the light curve that comes from them. If the two light curves disagree in the frequency range you care about, you have a measure of the method uncertainty; do not pick one because it looks cleaner.

## The exact solver

Consider `solver="lp"` when you want a result that does not depend on where the default solver happened to stop, and your problem fits its restrictions: `objective="tv"`, `lag=1`, no `sigclip`, no `compute_uncertainty`, and not contained-column mode. It reports `converged=True`, `exit_reason="lp_optimal"` and a certified gap, and `HALOLFIN` is the exact mean absolute step.

It is not the default, and it changes the problem slightly: it minimises the exact (unsmoothed) total variation, where the default minimises a smoothed one. So the two light curves differ both because of the solver stopping early and because they minimise different functions; on real data we have measured only the combined difference in the contained-column case. Treat the difference between them as a check, not as an error bar.

```python
import numpy as np
import halophot

lc_default = halophot.extract_halo_lightcurve(cube, times=times, sky_level=20.0)
lc_exact = halophot.extract_halo_lightcurve(cube, times=times, sky_level=20.0, solver="lp")
rms_ppm = 1e6 * np.sqrt(np.mean((lc_default.flux.value - lc_exact.flux.value) ** 2))
print(f"default vs exact: {rms_ppm:.0f} ppm rms on this synthetic example")
```

## What to check before you trust a light curve

1. **Read the solver outcome, but do not over-read it.** `lc.meta["HALOEXIT"]` and `HALOCONV`. `converged=False` is common and is not a measure of accuracy; `"failed"` means that something is wrong. [Solvers and diagnostics](solvers.md#the-default-solver-and-its-convergence-flag) says what to do.
2. **Look at the weight map** (`halophot.plot_diagnostics(lc, tpf)`, or `lc.meta["WEIGHTMAP"]`). Weight concentrated on a handful of pixels, on strap columns (`ELWSTRAP`), or on the diffraction spikes (`ELWSPIKE`) deserves a second look.
3. **Check how many pixels were eligible** (`ELNELIG`) and why the others were removed (`ELR…` cards). A very small `ELNELIG` means the light curve rests on few pixels.
4. **Check the sky and the halo model:** `HALOSKY`, `ELSKYN` (how many cadences the sky came from; 0 means your `sky_level` argument), `HALORH` (the eligibility radius) and `HALOFRAC`. A wrong `sky_level` moves the eligibility radius.
5. **If a catalogue was used, check the contamination:** `ELDIL` (the realised dilution of the light curve), `ELCONT`, `ELNFALLB` (stars given the fallback variability because there was no Gaia classification) and `CATFROMW` (1 means the catalogue could not be registered to the image).
6. **Count the dropped cadences** by `halo_quality` bit, and look for gaps.
7. **Check the pointing correlations** `ELPCORR1`, `ELPCORR2`. A large correlation with `POS_CORR` means pointing jitter is still in the light curve.
8. **Compare the power spectrum across choices:** default, `solver="lp"` if it applies, contained mode if it applies, a different `halo_fraction`. Features that survive all of them are more believable than features that appear in one. This is a practical check, not a statistical test.
9. **For oscillations near the noise, remember the measured solver difference** (48 to 103 ppm rms in contained mode at full-sector length) when you decide what is detectable.
