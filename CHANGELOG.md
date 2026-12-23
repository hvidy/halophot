# Changelog

The main changes in each version. The commit history has the details.

## [2.1.0] - 2026-12-22

This version is better at finding small signals in very bright *TESS* stars. New since 2.0.1:

- **Saturated columns can be used.** Most of the light of a very bright star falls in saturated columns, which `halophot` leaves out by default. With `superpixels="contained"` it adds up each saturated column that fits inside the stamp, and uses these totals together with the halo. More light means less noise, so try this when you look for small oscillations. See [the guide](docs/superpixels.md).
- **For the very brightest stars, `superpixels="all"`** also uses the columns that run off the stamp or the detector. Try it if `"contained"` shows no clear oscillations. Amplitudes then have an extra error of a few per cent, which the file header gives as `SPGAINER`.
- **Halo pixels are chosen by comparing them with the sky.** A pixel is used where the star's halo is brighter than a tenth of the sky. Before, the same fixed limit applied to every star.
- **Cadences spoiled by strong scattered light are left out.** There is always some scattered light, and it is subtracted with the sky. But when the Earth or Moon shines into the camera, it can rise too fast and too high to be subtracted cleanly. Only those cadences are dropped. The column `halo_quality` says why each cadence was dropped.
- **There is a tutorial for these stars:** [A very bright TESS star, start to finish](docs/bright-tess-star.md). It also uses `mundey` and `tessbkgd`, so update those to 2.1.0 too.

Code written for 2.0.1 still runs, unless it passes a plain array of fluxes: then add `sky_level=`. Light curves will differ from those of 2.0.1, because different pixels are used. [Migrating](docs/migrating.md) says how to get the old choice back.

## [2.0.1] - 2026-11-20

- Corrected the error bars in `flux_err`.
- `sigclip=True` no longer removes real dips, such as eclipses.

## [2.0.0] - 2026-11-14

- `halophot` was rewritten. One function, `extract_halo_lightcurve`, takes a `lightkurve` target pixel file and returns a `lightkurve` light curve.
- The version 1 classes still work, with a warning.

## [1.0.2] - 2021-02-01

- Version 1, for *Kepler*, *K2* and *TESS*.
