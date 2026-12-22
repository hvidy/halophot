# A very bright TESS star, start to finish

For the brightest *TESS* stars the standard target pixel files are not good enough. The star's charge spills down whole columns and spoils the smear correction, and its halo fills the pixels that are normally used to measure the sky. Three packages fix this in turn:

1. [`mundey`](https://github.com/hvidy/mundey) recalibrates the pixels from the raw counts and repairs the smear.
2. [`tessbkgd`](https://github.com/hvidy/tessbkgd) measures the sky away from the halo and subtracts it.
3. `halophot` makes the light curve.

[Installation](install.md#companion-packages) says how to install them. You need a 20-second or 2-minute target pixel file that still has its raw counts, as the files from MAST do.

## 1. Recalibrate the pixels

<!-- notest -->
```python
import lightkurve as lk
import mundey

raw = lk.read("tess...-s_tp.fits")
calibrated = mundey.recalibrate_tpf(raw)
mundey.plot_diagnostics(calibrated, raw_tpf=raw)
```

`mundey` downloads the calibration files it needs from MAST the first time. For a computer without internet, fetch them beforehand with `mundey prefetch --tpf tess...-s_tp.fits`, then pass `offline=True`. In the figure, columns that were negative in the raw file should now look like their neighbours.

`mundey` also marks the pixels that are saturated, and the columns whose smear it could not repair. The marks are stored in the target pixel file. The next two steps read them, so you do not need to pass them on.

## 2. Subtract the sky

<!-- notest -->
```python
import tessbkgd

clean, sky = tessbkgd.subtract_background(calibrated, return_diagnostics=True)
sky.plot(calibrated)
```

Check in the figure that the pixels used as sky lie outside the star's halo. If the halo fills the whole stamp, `tessbkgd` stops and says that no sky pixels are left. Then use a wider cutout, or give it a sky level that you know with `sky_level=` (e⁻/s per pixel).

`tessbkgd` also marks cadences with scattered light, and `halophot` drops them. This works with the default setting, `flag_target="quality"`. Do not use `"halo_quality"` here: `halophot` does not read the column that it writes.

## 3. Make the light curve

<!-- notest -->
```python
import halophot

lc = halophot.extract_halo_lightcurve(clean, sigclip=True)
halophot.plot_diagnostics(lc, clean)
lc.to_fits("my_star_halo_lc.fits", overwrite=True)
```

Start with this. Then consider these options one at a time, comparing the power spectrum each time:

| Option | When to try it |
|---|---|
| `remove_contaminants=True` | Other stars lie in the halo. It looks them up in the TESS Input Catalog, so it needs internet, or a table in `catalog_table=`. |
| `gaia_table="stars.csv"` | You use the option above and have a *Gaia* DR3 table of the field. Without it every field star is assumed to vary, and more pixels are removed than necessary. |
| `superpixels="contained"` | The halo alone is too faint. It adds the summed charge of saturated columns that end inside the stamp. See [Contained-column superpixels](superpixels.md). |
| `solver="lp"` | You want to check the default solver against the exact answer. It needs `sigclip=False` and cannot be combined with `superpixels="contained"`. See [Solvers and diagnostics](solvers.md). |

Before you trust the result, go through [What to check](choosing-options.md#what-to-check-before-you-trust-a-light-curve).

## If something goes wrong

- **`mundey` cannot find calibration files.** The computer has no internet, or `offline=True` is set and the files are not in `cache_dir`.
- **`halophot` says that no pixels are left.** The message lists how many pixels each criterion removed. [Pixel eligibility](eligibility.md) explains the criteria.
- **Many cadences are missing.** `lc["halo_quality"]` gives the reason for each one; see [Outputs](outputs.md).
