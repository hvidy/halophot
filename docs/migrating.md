# Migrating from v1

In version 1 you made a `halo_tpf` (*K2*) or `halo_tpf_tess` (*TESS*) object and called its `.halo()` method. Now you call one function on an ordinary `lightkurve` target pixel file.

| v1 | Now |
|---|---|
| `tpf.halo(...)` on a `halo_tpf` or `halo_tpf_tess` | `halophot.extract_halo_lightcurve(tpf, ...)` |
| returns `(weightmap, lc)`, where `weightmap` is a dictionary | returns `lc`; `lc.meta["WEIGHTMAP"]` is the weight map itself, an array with rows and columns in the same order as the image (not a dictionary) |
| uses the pipeline aperture | uses the whole stamp; pass `aperture_mask="pipeline"` for the old aperture (with `halo_fraction=None`, because a small aperture leaves too little halo to model) |
| `deathstar=True` | `remove_contaminants=True` |
| `splits=(first, last)` in older versions of `tpf.halo()`: the cadence numbers of one stretch to fit | cut the file first, `tpf[first:last]`. To fit the parts of the whole observation separately, use `split_times=[t]` (days) |
| `analytic=True` | leave it out: exact gradients are always used |
| `halo ... --do-plot` (command line) | unchanged. In Python, call `halophot.plot_diagnostics(lc, tpf)` |

Before, with a *K2* file from the `data/` folder of this repository (run from the top of a copy of it):

<!-- notest -->
```python
import halophot

tpf = halophot.halo_tpf("ktwo205897543-c03_lpd-targ.fits.gz")
weightmap, lc = tpf.halo()
```

After:

<!-- notest -->
```python
import lightkurve as lk
import halophot

tpf = lk.read("ktwo205897543-c03_lpd-targ.fits.gz")
lc = halophot.extract_halo_lightcurve(tpf, aperture_mask="pipeline", halo_fraction=None)
weights = lc.meta["WEIGHTMAP"]
```

If you keep the old two names, `weightmap, lc = halophot.extract_halo_lightcurve(tpf)` stops with `ValueError: too many values to unpack (expected 2)`. Write `lc = halophot.extract_halo_lightcurve(tpf)` and take the weight map from `lc.meta["WEIGHTMAP"]`.

The two light curves are not identical, because the pixels are also chosen differently now ([below](#changes-in-the-choice-of-pixels)). The old classes still work, with a `DeprecationWarning`.

## Changes in the choice of pixels

This matters if you used version 2.0. Since version 2.1.0, pixels are used where the star's halo is brighter than a tenth of the sky, and pixels of other stars are found in a different way ([Pixel selection](eligibility.md)). So a plain array of fluxes now needs `sky_level=` (the sky in e⁻/s per pixel) or `halo_fraction=None`. To get the version 2.0 choice back, use the settings under [Quality flags](eligibility.md#quality-flags).
