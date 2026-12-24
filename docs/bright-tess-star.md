# A very bright TESS star, start to finish

For the brightest *TESS* stars the standard target pixel files are not good enough. The star's charge spills down whole columns and spoils the smear correction (which removes the light collected while the image is read out), and its halo fills the pixels that are normally used to measure the sky. Four steps take you from the file to the power spectrum:

1. [`mundey`](https://github.com/hvidy/mundey) recalibrates the pixels from the raw counts and repairs the smear.
2. [`tessbkgd`](https://github.com/hvidy/tessbkgd) measures the sky away from the halo and subtracts it.
3. `halophot` makes the light curve.
4. [`sippy`](https://github.com/benjaminpope/sippy) makes the power spectrum.

## Before you start

- **Install** all four packages: see [Installation](install.md).
- **Get a file.** You need a 20-second or 2-minute target pixel file that still has its raw counts, as the files from MAST do. `lightkurve` can download one: `lk.search_targetpixelfile("your star", author="SPOC", exptime=120).download()`.
- **Allow for a large download.** The first time you use a new sector, camera and CCD, `mundey` downloads more than 5 GB of calibration files from MAST, which can take over half an hour. Fetch them beforehand, in a terminal:

    ```bash
    mundey prefetch --tpf tess...-s_tp.fits
    ```

- **Allow for memory.** Allow about six times the size of the target pixel file. For a full sector of a very bright star at 2-minute cadence (a file of about 3 GB), the steps need up to 18 GB, if each runs on its own as below.

## Memory: one session per step

Python does not give back the memory of an earlier step. So run each of the four steps below in a fresh Python session (or restart the notebook kernel). Each step saves its result with `.to_fits(...)`, and the next one reads it back with `lightkurve.read`.

To test that everything runs, you can take a short piece of the file in step 1: `raw = lk.read("tess...-s_tp.fits")[:2000]`. This is only a test. The whole file is still read and the calibration files are still downloaded, and the results differ from those of the full sector, because the flags and the smear repair use all cadences.

## 1. Recalibrate the pixels

<!-- notest -->
```python
import lightkurve as lk
import matplotlib.pyplot as plt
import mundey

raw = lk.read("tess...-s_tp.fits")
calibrated = mundey.recalibrate_tpf(raw)
mundey.plot_diagnostics(calibrated, raw_tpf=raw)
plt.show()
calibrated.to_fits("calibrated_tp.fits", overwrite=True)
```

On a computer without internet, run `mundey prefetch` where there is internet, and then pass `offline=True` to `recalibrate_tpf`, with `cache_dir=` if the files are not in the usual place.

The figure has three panels:

- **Before:** the raw file. Columns under the saturated ones are often darker than the rest, because too much smear was subtracted.
- **After:** the calibrated file. Red lines surround the saturated pixels.
- **Outer-row flux:** the typical flux at the bottom of each column.

In a good result the dark stripes have gone, and the flux in the third panel is well above zero in every column. In a bad one, stripes remain, or the third panel drops to zero or below. Orange dashed lines mark columns whose smear could not be repaired.

`mundey` records the saturated pixels and the unrepaired columns in the file, and the next two steps read this by themselves.

## 2. Subtract the sky

<!-- notest -->
```python
import lightkurve as lk
import matplotlib.pyplot as plt
import tessbkgd

calibrated = lk.read("calibrated_tp.fits")
clean, sky = tessbkgd.subtract_background(calibrated, return_diagnostics=True)
sky.plot(calibrated)
plt.show()
clean.to_fits("clean_tp.fits", overwrite=True)
```

In the first panel, the pixels used to measure the sky are outlined in cyan. In a good result they all lie outside the star's glow and its saturated columns. If the cyan outlines reach into the glow, part of the star is being taken for sky: pass a larger `exclusion_radius=` (in pixels). If the halo fills the whole stamp, `tessbkgd` stops and says that no sky pixels are left. Files from MAST have a fixed size, so then give it a sky level that you know, with `sky_level=` (e⁻/s per pixel).

Some scattered light is always present, and it is subtracted with the sky. Only the cadences where it rises too fast or too high to subtract cleanly are marked, and `halophot` leaves those out. Leave `flag_target` at its default for this: `halophot` does not read the flags that the other choice, `"halo_quality"`, writes.

## 3. Make the light curve

**For a star so bright that several columns are saturated, use `superpixels="contained"`,** as below. It also uses the total light of each saturated column that fits inside the stamp. The default (`superpixels="none"`, halo pixels only) is considerably noisier for such stars, and may show no oscillations at all.

If `"contained"` shows [no clear oscillations](#are-there-oscillations), [`superpixels="all"`](superpixels.md#columns-that-lose-charge-at-the-edge) also uses the columns that run off the stamp. Its amplitudes have an extra error of a few per cent (one sigma).

<!-- notest -->
```python
import lightkurve as lk
import matplotlib.pyplot as plt
import halophot

clean = lk.read("clean_tp.fits")
lc = halophot.extract_halo_lightcurve(clean, superpixels="contained", sigclip=True)
halophot.plot_diagnostics(lc, clean)
plt.show()
lc.to_fits("my_star_halo_lc.fits", overwrite=True)
```

In the figure, the weight should be spread over many pixels of the halo, and the light curve should have no jumps or ramps that follow the spacecraft. If you see a warning that the solver stopped after 2000 steps, run again with `maxiter=5000` and compare.

Start with this. Then consider these options one at a time, comparing the power spectrum each time:

| Option | When to try it |
|---|---|
| `superpixels="none"` | Few or no columns are saturated, or you want to compare with the halo alone. See [Saturated columns](superpixels.md). |
| `remove_contaminants=True` | Other stars lie in the halo. It looks them up in the TESS Input Catalog, so it needs internet, or a table in `catalog_table=`. |
| `gaia_table="stars.csv"` | You use the option above and have a *Gaia* DR3 table of the field ([which columns](eligibility.md#contaminating-stars)). Without it every field star is assumed to vary, and more pixels are removed than necessary. |
| `solver="lp"` | You want to check the default result against the exact solver. Leave out `sigclip=True` and `superpixels="contained"` for both runs that you compare, because the exact solver works with neither. See [Solvers](solvers.md). |

## 4. Make the power spectrum

`sippy` computes the power spectrum while fitting trends that the whole CCD shares, described by the *co-trending vectors* of your star's camera and CCD. `print(lc.sector, lc.camera, lc.ccd)` shows which you need. Get the file from MAST: in the download script for your sector (for example [sector 6](https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_6_cbv.sh); change the number in the address), run the one line whose file name contains your sector, camera and CCD, such as `s0006-2-3`.

<!-- notest -->
```python
import lightkurve as lk
import matplotlib.pyplot as plt
import numpy as np
import sippy
from sippy.spoc import valid_cadences

lc = lk.read("my_star_halo_lc.fits")
t = lc.time.value                                      # days
flux = np.asarray(lc.flux.value, dtype=float)

# Drop points that are not finite or were clipped by sigclip, and convert
# to parts per million (ppm).
cad = np.asarray(lc["cadenceno"])
ok = valid_cadences(t, flux) & np.asarray(lc["inlier_mask"], dtype=bool)
t, cad, flux = t[ok], cad[ok], flux[ok]
y = (flux / np.median(flux) - 1) * 1e6

# The noise on each point, from the scatter between neighbouring points.
sigma = np.full(t.size, 1.4826 * np.median(np.abs(np.diff(y))) / np.sqrt(2))

# The co-trending vectors of your star's camera and CCD, at the same cadences.
cbv = sippy.load_spoc_cbvs("tess...-s_cbv.fits", cadenceno=cad, time_btjd=t)
ok = valid_cadences(cbv)
t, y, sigma, cbv = t[ok], y[ok], sigma[ok], cbv[ok]

# Splines with knots every 6 hours, to follow slow trends.
spline = sippy.spline_basis(t, sigma, knot_hours=6.0)
A, lam = sippy.combine_bases(cbv, None, spline)

f_uhz = np.arange(60.0, 2000.0, 0.1)                   # frequencies in µHz
# t is in days, so sippy wants cycles per day: 1 µHz is 0.0864 cycles per day.
pg = sippy.periodogram(t, y, sigma, f_uhz * 0.0864, basis=A, Lambda=lam)

plt.plot(f_uhz, pg.amplitude**2, lw=0.5)
plt.xlabel("frequency [µHz]")
plt.ylabel("power [ppm$^2$]")
plt.show()
```

**Warning:** these 6-hour splines remove signal below about 60 µHz, and sensitivity below about 25 µHz is lost. For slower stars, see sippy's [Choosing a basis](https://github.com/benjaminpope/sippy/blob/main/docs/choosing-a-basis.md). Do not high-pass filter the light curve first. If `spline_basis` says that a stretch of data is too short, drop those points.

Before you trust a peak, go through [What to check](choosing-options.md#what-to-check-before-you-trust-a-light-curve).

### Are there oscillations?

Solar-like oscillations are many short-lived modes close together. Look for a broad hump of power, not for single peaks. Smooth the power and use logarithmic axes, so that the hump stands out from the background, which falls towards higher frequencies. Continue in the same session:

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
