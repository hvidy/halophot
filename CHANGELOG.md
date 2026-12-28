# Changelog

The main changes in each version. The commit history has the details.

## [Unreleased]

- **Power spectra of 20-second data.** The power-spectrum code in [the guide](docs/bright-tess-star.md) lined up the co-trending vectors with the wrong times, by up to about 500 s. If you used it on 20-second data, copy the new code and make your power spectrum again. 2-minute data were not affected. If you call `load_tess_spoc_cbvs` yourself, it now warns you when you could be making the same mistake.

## [2.1.1] - 2026-12-24

You can now install it with `pip install halophot`. The code has not changed, so your results will be the same as with 2.1.0.

## [2.1.0] - 2026-12-23

This version is better at finding small signals in very bright *TESS* stars. It also fixes amplitudes that could come out much too small in 2.0. New since 2.0.1:

- **Saturated columns can be used.** Most of the light of a very bright star falls in saturated columns, which `halophot` leaves out by default. With `superpixels="contained"` it adds up each saturated column that fits inside the stamp, and uses these totals together with the halo. More light means less noise, so try this when you look for small oscillations. See [the guide](docs/superpixels.md).
- **For the very brightest stars, `superpixels="all"`** also uses columns that run off one end of the stamp or the detector. Try it if `"contained"` shows no clear oscillations. It adds up only the part from the star to the end that is still on the stamp. This gives amplitudes an extra error of a few per cent, which the file header gives as `SPGAINER`.
- **Amplitudes from saturated columns are good to about 10 %.** In tests on two eclipsing binaries, these columns changed by 4–10 % less than unsaturated pixels of the same star. We do not know why, and `halophot` does not correct for it. More stars are needed to find out. The frequencies of oscillations are not affected.
- **Faint pixels far from the star are left out.** A pixel is now used only where the star's halo is brighter than a tenth of the sky. Version 2.0.1 had no such limit. In the same two binaries it took 67 % and 40 % of its light from another star or from faraway pixels, and the eclipses had only a quarter and two thirds of the depth seen in the saturated columns. Now they are 3–7 % shallower than in those columns. **If you measured amplitudes with 2.0, make those light curves again.** If another star is on the stamp, also use `remove_contaminants=True`.
- **Cadences spoiled by strong scattered light are left out.** There is always some scattered light, and it is subtracted with the sky. But when the Earth or Moon shines into the camera, it can rise too fast and too high to be subtracted cleanly. The column `halo_quality` says why each cadence was dropped.
- **Cosmic rays are removed from 20-second data.** *TESS* removes them on board from 2-minute data, but not from 20-second data.
- **The solver may now take up to 2,000 steps, up from 500.** For very bright stars, 500 was sometimes too few and left extra noise. Such fits can take several times longer.
- **There is a slower, exact fit, `solver="lp"`,** to check the usual one, which can stop a little short of the best answer. It does not work with `superpixels`; there, compare with a larger `maxiter`. See [Solvers](docs/solvers.md).
- **There is a tutorial for these stars:** [A very bright TESS star, start to finish](docs/bright-tess-star.md). It also uses `mundey` and `tessbkgd`, so update those to 2.1.0 too.

Light curves will differ from those of 2.0.1. Code written for 2.0.1 still runs, but a plain array of fluxes, or a file without sky values, now needs the sky level: add `sky_level=`. See [Migrating](docs/migrating.md).

## [2.0.1] - 2026-11-20

- Corrected the error bars in `flux_err`.
- `sigclip=True` no longer removes real dips, such as eclipses.

## [2.0.0] - 2026-11-14

- `halophot` was rewritten. One function, `extract_halo_lightcurve`, takes a `lightkurve` target pixel file and returns a `lightkurve` light curve.
- The version 1 classes still work, with a warning.

## [1.0.2] - 2021-02-01

- Version 1, for *Kepler*, *K2* and *TESS*.
