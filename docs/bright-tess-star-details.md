# Bright TESS stars: more detail

Read [A very bright TESS star](bright-tess-star.md) first. This page holds the longer material.

## Memory: one session per step

Allow about six times the size of the file: 18 GB for a 3 GB file. This holds if each step runs on its own.

Python does not give back the memory of an earlier step. So run each of the four steps in a fresh Python session (or restart the notebook kernel). Each step saves its result with `.to_fits(...)`, and the next one reads it back with `lightkurve.read`.

To test that everything runs, you can take a short piece of the file in step 1: `raw = lk.read("tess...-s_tp.fits")[:2000]`. This is only a test. The whole file is still read and the calibration files are still downloaded, and the results differ from those of the full sector, because the flags and the smear repair use all cadences (the separate images).

## Without internet

On a computer without internet, run `mundey prefetch` where there is internet, and then pass `offline=True` to `recalibrate_tpf`, with `cache_dir=` if the files are not in the usual place.

## More about the sky

If the halo fills the whole stamp, `tessbkgd` stops and says that no sky pixels are left. Files from MAST have a fixed size, so then give it a sky level that you know, with `sky_level=` (e⁻/s per pixel).

Some scattered light is always present, and it is subtracted with the sky. Only the cadences where it rises too fast or too high to subtract cleanly are marked, and `halophot` leaves those out. Leave `flag_target` at its default for this: `halophot` does not read the flags that the other choice, `"halo_quality"`, writes.

## Options to try

Start with `superpixels="contained"`. If it shows [no clear oscillations](#are-there-oscillations), [`superpixels="all"`](superpixels.md#columns-that-lose-charge-at-the-edge) also uses the columns that run off the stamp. Its amplitudes have an extra error of a few per cent (one sigma).

Then consider these options one at a time, comparing the power spectrum each time:

| Option | When to try it |
|---|---|
| `superpixels="none"` | Few or no columns are saturated, or you want to compare with the halo alone. See [Saturated columns](superpixels.md). |
| `remove_contaminants=True` | Other stars lie in the halo. It looks them up in the TESS Input Catalog, so it needs internet, or a table in `catalog_table=`. |
| `gaia_table="stars.csv"` | You use the option above and have a *Gaia* DR3 table of the field ([which columns](eligibility.md#contaminating-stars)). Without it every field star is assumed to vary, and more pixels are removed than necessary. |
| `solver="lp"` | You want to check the default result against the exact solver. Leave out `sigclip=True` and `superpixels="contained"` for both runs that you compare, because the exact solver works with neither. See [Solvers](solvers.md). |

## Are there oscillations?

Solar-like oscillations are many short-lived modes close together. Look for a broad hump of power, not for single peaks. Smooth the power and use logarithmic axes, so that the hump stands out from the background, which falls towards higher frequencies. Continue in the same session as [step 4](bright-tess-star.md#4-make-the-power-spectrum):

<!-- notest -->
```python
from scipy.ndimage import gaussian_filter1d

power = pg.amplitude**2
width = 100.0                  # full width at half maximum of the smoothing, in µHz
step = f_uhz[1] - f_uhz[0]
smooth = gaussian_filter1d(power, width / 2.355 / step)    # 2.355: full width to sigma

plt.loglog(f_uhz, power, lw=0.5, color="0.7")
plt.loglog(f_uhz, smooth, color="k")
plt.ylim(bottom=0.1 * smooth.min())                        # do not show the deep dips
plt.xlabel("frequency [µHz]")
plt.ylabel("power [ppm$^2$]")
plt.show()
```

A width of about 100 µHz suits a hump near 1000 µHz. Use a wider one at higher frequencies and a narrower one at lower frequencies.

`sippy.calibrate_null` gives the level that **white** noise exceeds (a level for `pg.z`, not for the power). Granulation (from convection at the star's surface) and leftover trends also exceed it, especially at low frequencies. So a peak above that level is not by itself a detection. And a real but weak hump may have no single peak above it.

To decide:

1. Fit the background of the spectrum with and without a Gaussian hump, and compare the two fits.
2. For the false-alarm probability, simulate spectra from the fit without the hump, and compare the two fits on each of them in the same way.
3. Check that the hump is near the frequency that you expect for this star.
4. Check that it appears in more than one sector, or in another reduction of the data.

Neither `halophot` nor `sippy` does this fit for you.

## If something goes wrong

- **`mundey` asks for `fsspec` and `s3fs`.** Install `mundey[hpc]`; see [Installation](install.md).
- **`mundey` cannot find calibration files.** The computer has no internet, or `offline=True` is set and the files are not in `cache_dir`.
- **"Halo-aware sky selection failed ... using the fixed exclusion_radius=15 px".** The run continues. Check in the sky figure that the sky pixels, outlined in cyan, lie outside the halo.
- **"Fitted background correlates strongly with target aperture flux".** Some starlight may be subtracted as sky. Check the sky figure in the same way, and try a larger `exclusion_radius=`. A short burst of strong scattered light can also cause this warning; the last panel of the sky figure shows whether that is so.
- **`halophot` says that no pixels are left.** The message lists how many pixels each rule removed. [Pixel selection](eligibility.md) explains the rules.
- **Many cadences are missing.** `lc["halo_quality"]` gives the reason for each one; see [Outputs](outputs.md#halo_quality-bits).
