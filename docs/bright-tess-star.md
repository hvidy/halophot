# A very bright TESS star, start to finish

For the brightest *TESS* stars the standard target pixel files are not good enough. The star's charge spills down whole columns and spoils the smear correction (which removes the light collected while the image is read out), and its halo fills the pixels that are normally used to measure the sky. Four steps take you from the file to the power spectrum:

1. [`mundey`](https://github.com/hvidy/mundey) recalibrates the pixels from the raw counts and repairs the smear.
2. [`tessbkgd`](https://github.com/hvidy/tessbkgd) measures the sky away from the halo and subtracts it.
3. `halophot` makes the light curve.
4. [`sippy`](https://github.com/benjaminpope/sippy) makes the power spectrum.

## Before you start

- **Install** all four packages: see [Installation](install.md).
- **Get a file.** You need a 20-second or 2-minute target pixel file that still has its raw counts, as the files from MAST do. `lightkurve` can download one: `lk.search_targetpixelfile("your star", author="SPOC", exptime=120).download()`.
- **Allow for a large download.** The first time you use a new sector, camera and CCD (the piece of the detector your star is on), `mundey` downloads more than 5 GB of calibration files from MAST, which can take over half an hour. Fetch them beforehand, in a terminal:

    ```bash
    mundey prefetch --tpf tess...-s_tp.fits
    ```

- **Allow for memory.** Allow about six times the size of the file: 18 GB for a 3 GB file. Run each step in a fresh Python session (or restart the notebook kernel), because Python [does not give the memory back](bright-tess-star-details.md#memory-one-session-per-step). Each step saves its result, and the next one reads it back.

In the code below, replace `tess...` by the name of your file.

## 1. Recalibrate the pixels

`mundey` starts again from the raw counts and redoes the smear correction. It also records which pixels are saturated and which columns it could not repair, and the next two steps read this by themselves.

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

**What a good result looks like.** The figure has three panels. *Before* is the raw file: columns under the saturated ones are often darker than the rest, because too much smear was subtracted. *After* is the calibrated file, with red lines around the saturated pixels. *Outer-row flux* is the typical flux at the bottom of each column. In a good result the dark stripes have gone, and the flux in the third panel is well above zero in every column. In a bad one, stripes remain, or the third panel drops to zero or below. Orange dashed lines mark columns whose smear could not be repaired.

The picture below shows one image of a very bright star, before and after. Red pixels are positive and blue pixels are negative. A negative flux is impossible for real light: the blue columns are where too much smear was subtracted.

![Left, as delivered: most columns are blue, meaning negative flux. Right, after mundey: the sky is positive everywhere and the saturated columns stand out in dark red](images/sirius_before_after.png)

*Sirius in TESS Sector 6, as delivered (left) and after `mundey` (right): one image, pixels only.*

## 2. Subtract the sky

`tessbkgd` chooses pixels away from the star, measures the sky in them and takes it off every image.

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

**What a good result looks like.** In the first panel, the pixels used to measure the sky are outlined in cyan. They should all lie outside the star's glow and its saturated columns. If the cyan outlines reach into the glow, part of the star is being taken for sky: pass a larger `exclusion_radius=` (in pixels). If `tessbkgd` stops and says that no sky pixels are left, see [the sky level](bright-tess-star-details.md#more-about-the-sky).

## 3. Make the light curve

`halophot` adds up the light around the star. **For a star so bright that several columns are saturated, use `superpixels="contained"`,** as below. It also uses the total light of each saturated column that fits inside the stamp (the small image cut out around the star). The default (`superpixels="none"`, halo pixels only) is considerably noisier for such stars, and may show no oscillations at all.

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

**What a good result looks like.** In the figure, the weight should be spread over many pixels of the halo, and the light curve should have no jumps or ramps that follow the spacecraft. If you see a warning that the solver stopped after 2000 steps, run again with `maxiter=5000` and compare.

**Amplitudes: allow about 10 %.** This does not affect frequencies. But treat amplitudes from saturated columns as good to about 10 %, for `"contained"` and `"all"` alike. In tests on two eclipsing binaries, these columns changed by 4–10 % less than unsaturated pixels. The cause is not known, and `halophot` does not correct for it. See [Saturated columns](superpixels.md#constraints).

Start with this. Other settings are in [Options to try](bright-tess-star-details.md#options-to-try), including what to do if you see [no clear oscillations](bright-tess-star-details.md#are-there-oscillations).

## 4. Make the power spectrum

`sippy` computes the power spectrum while fitting trends that the whole CCD shares, described by the *co-trending vectors* of your star's camera and CCD. `print(lc.sector, lc.camera, lc.ccd)` shows which you need. Get the file from MAST: in the download script for your sector (for example [sector 6](https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_6_cbv.sh); change the number in the address), run the one line whose file name contains your sector, camera and CCD, such as `s0006-2-3`.

<!-- notest -->
```python
import lightkurve as lk
import matplotlib.pyplot as plt
import numpy as np
import sippy
from astropy.io import fits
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

# The co-trending vectors of your star's camera and CCD, matched by cadence number.
# 20-second data also need the times on the spacecraft's own clock, which the vector
# file uses: undo the correction (TIMECORR) stored in the pixel file.
pix = fits.getdata("clean_tp.fits", 1)
t_spacecraft = t - pix["TIMECORR"][np.searchsorted(pix["CADENCENO"], cad)]
cbv = sippy.load_spoc_cbvs("tess...-s_cbv.fits", cadenceno=cad, time_btjd=t_spacecraft)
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

**What a good result looks like.** No single trend or unexplained spike dominates the plot. Solar-like oscillations would show as a broad hump of many peaks ([how to look](bright-tess-star-details.md#are-there-oscillations)). Before you trust a peak, go through [What to check](choosing-options.md#what-to-check-before-you-trust-a-light-curve).

**Warning:** these 6-hour splines (smooth curves that follow slow trends) remove signal below about 60 µHz, and sensitivity below about 25 µHz is lost. For slower stars, see sippy's [Choosing a basis](https://github.com/benjaminpope/sippy/blob/main/docs/choosing-a-basis.md). Do not high-pass filter the light curve first. If `spline_basis` says that a stretch of data is too short, drop those points.

## Next

- [Are there oscillations?](bright-tess-star-details.md#are-there-oscillations): how to look for a hump of power.
- [If something goes wrong](bright-tess-star-details.md#if-something-goes-wrong).
