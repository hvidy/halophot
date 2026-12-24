# Pixel eligibility and masking

`halophot` first decides which pixels it may use (not saturated, with enough halo light, not dominated by another star), and only then finds their weights. This page gives the rules and their settings.

Which pixels may carry weight is decided **before** the optimiser runs, by physical criteria, and the optimiser itself is unchanged: pure total variation on the simplex. Everything on this page is controlled by `halophot.MaskConfig`, or by the same names passed as keyword arguments to `extract_halo_lightcurve` (`extract_halo_lightcurve(tpf, halo_fraction=0.05)` and `extract_halo_lightcurve(tpf, mask_config=halophot.MaskConfig(halo_fraction=0.05))` are equivalent). The examples continue from [the made-up star](choosing-options.md#your-own-array).

## The criteria, in the order they are applied

A pixel is removed by the first criterion it fails. The number removed by each is recorded in the output (header cards `ELR…`, below).

| Criterion | Removes | Controlled by |
|---|---|---|
| Outside the aperture | Pixels outside `aperture_mask` or the annulus `rr` | `aperture_mask`, `rr` |
| No data | Pixels that are NaN in every cadence | – |
| Saturated | Pixels at or above the saturation level, plus the bleed around them | `thresh`, `auto_sat_level`, `bleed_dilation` |
| Quality flags | Pixels with a fatal `PIXEL_QUALITY` bit | `exclude_quality` |
| Beyond the halo | Pixels where the target halo is too faint compared with the sky (the halo-bearing floor) | `halo_fraction`, `sky_level` |
| Contaminated | Pixels where catalogue stars other than the target supply too much of the flux | `contaminant_rule` and its limits, `remove_contaminants` |
| Below `minflux` | Pixels dimmer than an optional absolute floor | `minflux` (off by default) |
| Too few cadences | Pixels with too few finite cadences | – |
| Zero-mean sky | Pixels dominated by background-subtracted sky | `exclude_zero_mean_sky` |
| Glitchy | Pixels with isolated glitches | – |
| Low signal-to-noise | Pixels below a signal-to-noise cut | `min_snr` (off by default) |

Cadences are dropped separately for pointing excursions, scattered light that rises too fast or too high to be subtracted cleanly, a pixel glitch and cosmic-ray-dominated frames; they are marked in `halo_quality` (see [Outputs](outputs.md#halo_quality-bits)).

### Saturation

By default (`thresh=-1`) a pixel counts as saturated at the physical full-well rate (7.5×10⁴ e⁻/s for *TESS*, 1.661×10⁵ e⁻/s for *Kepler*/*K2*), and `auto_sat_level` (e⁻/s) overrides that rate. With `0 <= thresh < 1`, a pixel is saturated if its maximum exceeds that fraction of the brightest pixel's maximum, and the saturated region is dilated by `bleed_dilation` (rows, columns; default `(3, 3)`).

### The halo-bearing floor

The median background-subtracted image is fitted with a halo profile $h(r) = A\, r^{-\alpha} + c_0$ over unsaturated, uncontaminated pixels. A pixel is eligible only inside the radius $r_h$ where $A\, r_h^{-\alpha} = f_h \times \text{sky}$, with $f_h =$ `halo_fraction` (default 0.1). `halo_fraction=None` switches the floor off.

The sky is the median, over the quiet cadences, of the per-cadence spatial median of the `FLUX_BKG` column. If there is no `FLUX_BKG`, you must supply `sky_level` (e⁻/s per pixel); with neither, and the floor on, `extract_halo_lightcurve` raises a `ValueError` rather than guessing. This is why a raw array needs `sky_level=` or `halo_fraction=None`. The fitted $r_h$, $A$, $\alpha$, $c_0$, the sky used and how many cadences it came from are written to the header (`HALORH`, `HALOAMP`, `HALOALPH`, `HALOC0`, `HALOSKY`, `ELSKYN`).

The floor depends on the sky level you give. In the synthetic stamp the real sky is small, so the floor removes nothing; to see it act, tell `halophot` a much higher sky (this is an illustration of the mechanism, not a realistic value):

```python
import halophot

for sky in (20.0, 6000.0, 12000.0, 25000.0):
    lc = halophot.extract_halo_lightcurve(cube, times=times, sky_level=sky, solver="lp")
    rep = lc.meta["ELIGIBILITY"]
    print(f"sky_level={sky:7.0f}: r_h = {rep['HALORH']:6.2f} px, "
          f"{int(rep['ELNELIG']):3d} eligible, {int(rep['ELRHALO']):3d} removed as beyond the halo")
```

(Here `solver="lp"` is only used to make the example quick; see [Solvers](solvers.md).)

### Contaminating stars

When a catalogue is available, stars other than the target are masked. The default `contaminant_rule="per_star"` registers the catalogue to the image, predicts each star's flux in each pixel, and keeps a pixel only if both limits hold:

1. **Dilution:** the summed ratio of contaminant flux to target halo flux is at most `dilution_limit` (default 0.02).
2. **Variability:** the quadrature sum of each star's ratio times its assumed fractional variability is at most $\sqrt{0.2}\,\sigma_\mathrm{phot}$, where `sigma_phot` is the photon-limited fractional noise per cadence (estimated from the image unless you give it).

Because a contaminant's effect on the light curve is a convex combination of its per-pixel ratios, these limits bound the dilution and the added variance for any non-negative weights the optimiser chooses.

A star's assumed variability is `variability_class` (default 5×10⁻³) if it is flagged variable in Gaia DR3, lies in the instability strip, or is a giant whose predicted $\nu_\mathrm{max}$ falls in `oscillation_band_uhz` (or is unknown); otherwise `variability_floor` (default 10⁻³). Pass a Gaia table with `gaia_table` (CSV, ECSV, FITS or Parquet with `source_id, ra, dec, pmra, pmdec, parallax, parallax_error, phot_g_mean_mag, bp_rp, phot_variable_flag, teff_gspphot, logg_gspphot`; `parallax_over_error` can replace `parallax_error`) to classify stars. Keep the parallax-uncertainty column: giants and instability-strip stars are recognised only with a parallax of signal-to-noise 5 or better, so a table without `parallax_error` or `parallax_over_error` classes every unflagged star as quiet, with no warning. Without a table at all, **every** star is assumed variable at `variability_class`, so the rule reduces roughly to the dilution limit. `gaia_mag_limit` (default 16) adds Gaia stars brighter than it that the *TESS* catalogue lacks.

Other rules: `contaminant_rule="tolerance"` uses a single limit, `contaminant_tolerance` (default 4×10⁻³), on the contaminant-to-target-halo ratio; `"local_contrast"` is the pre-2.1 rule, kept for comparison. If no pixel survives, the error says which limit removed them and the smallest ratio any pixel reached; it does not loosen the limit.

The catalogue is used only when `remove_contaminants=True` (CLI `--deathstar`) or a `catalog_table` is given; without one no contaminant cut is made. `catalog_table`, `catalog`, `offline`, `cache_dir` and `strict_hpc` control where the catalogue comes from (a pre-cached table with `offline=True` is what compute nodes without internet need).

### Quality flags

`DEFAULT_EXCLUDE_QUALITY` (the default `exclude_quality`) drops `SAT_BLEED`, `SMEAR_UNRESOLVED`, `SOURCE_MASK` and `BKG_USED` pixels. `STRAP_COL` is not fatal: a strap changes a pixel's gain, which a weighted sum of target-proportional pixels tolerates. `halophot.masking.LEGACY_EXCLUDE_QUALITY` restores the pre-2.1 set. To restore the whole pre-2.1 behaviour, use `MaskConfig(exclude_quality=LEGACY_EXCLUDE_QUALITY, halo_fraction=None, contaminant_rule="local_contrast", minflux=-100.0)`.

## `MaskConfig` fields

Here the annulus `rr=(0.0, 9.0)` keeps almost the whole stamp, and the larger `sky_level` (as above, to make the floor act) removes pixels beyond the halo. The floor needs enough radial bins with usable pixels to fit the halo profile; a very tight annulus such as `rr=(1.0, 7.0)` on this stamp makes the fit fail, with a warning, and the floor is then unavailable.

```python
cfg = halophot.MaskConfig(sky_level=6000.0, halo_fraction=0.1, rr=(0.0, 9.0))
lc = halophot.extract_halo_lightcurve(cube, times=times, mask_config=cfg, solver="lp")
print(int(lc.meta["ELIGIBILITY"]["ELNELIG"]), "eligible pixels")
```

| Field (default) | Meaning |
|---|---|
| `aperture_mask` (`"all"`) | Pixels the fit may use: `"all"`, a boolean `(ny, nx)` array, or (with a target pixel file) any lightkurve aperture string |
| `rr` (`None`) | `(rmin, rmax)` in pixels: keep only pixels in this annulus about the stamp centre |
| `sub` (1) | Use every `sub`-th pixel of a staggered grid, to cut the cost on huge stamps |
| `thresh` (−1), `auto_sat_level` (`None`), `bleed_dilation` (`(3, 3)`) | Saturation, see above |
| `minflux` (`None`), `min_snr` (0) | Optional absolute flux floor (e⁻/s) and signal-to-noise cut; both off by default |
| `exclude_quality` | `PixelQuality` bits that remove a pixel |
| `halo_fraction` (0.1), `sky_level` (`None`) | The halo-bearing floor |
| `contaminant_rule` (`"per_star"`), `contaminant_tolerance` (4e-3), `dilution_limit` (0.02), `sigma_phot` (`None`), `variability_floor` (1e-3), `variability_class` (5e-3), `gaia_table`, `gaia_mag_limit` (16), `oscillation_band_uhz` (`None`) | The contaminant rules |
| `register_catalogue` (`True`), `prf_sigma_pix` (`None`) | Register the catalogue to the image (shift, plus a scale along one axis); fix the core width of a catalogue star instead of fitting it |
| `remove_contaminants` (`False`), `catalog_table`, `catalog` (`"TIC"`), `offline` (`False`), `cache_dir`, `strict_hpc` (`False`), `target_mag`, `target_exclusion_arcsec`, `mag_limit`, `star_radius_pix` | Catalogue source and query options |
| `exclude_zero_mean_sky` (`True`) | Drop pixels dominated by background-subtracted sky (set `False` on faint *K2* stamps to retain them) |
| `mask_cosmic_rays` (`True`) | Detect and mask cosmic-ray-dominated cadences |
| `superpixels` (`"none"`), `full_well_rate` (`None`) | [Contained-column mode](superpixels.md) |

## What is reported

After a run, `lc.meta["ELIGIBILITY"]` holds the pixel-eligibility report as a dictionary of the header cards it writes, and the same cards are in the primary header of a saved file:

- `ELNELIG`, `ELNSTRAP`, `ELNCAT`: eligible pixels, eligible pixels in strap columns, catalogue stars used.
- `ELRAPER`, `ELRNODT`, `ELRSAT`, `ELRQUAL`, `ELRHALO`, `ELRCONT`, `ELRMINF`, `ELRCADS`, `ELRSKY`, `ELRGLIT`, `ELRSNR`: pixels removed by each criterion in the table above, in the same order.
- `ELBAND1`…: eligible pixels by radius band.
- With a catalogue: `CATDROW`, `CATDCOL`, `CATSCALE`, `CATNREG` (registration shift, scale, stars registered), `CATFROMW` (1 if registration fell back to the WCS), and for the per-star rule `DILLIM`, `VARLIM`, `SIGPHOT`, `ELCMINDL`, `ELCMINVR` (the limits and the smallest dilution and variability any pixel reached), `ELNFALLB` (stars given the fallback variability), `ELCBYDIL`/`ELCBYVAR`/`ELCBYBTH` (pixels removed by dilution, variability or both) and `ELNCVARF`, `ELNCSTRP`, `ELNCGIANT`, `ELNCQUIET` (stars per class).
- After the fit, where the weight went (reported, never tuned to): `ELW10`, `ELW20`, `ELWHALO` (weight within 10 pixels, 20 pixels and $r_h$), `ELWSTRAP` (on strap columns), `ELWSPIKE` (on the brightest 5 % of eligible pixels, the diffraction spikes), `ELCONT` (contaminant fraction of the weighted flux), `ELDIL` (realised dilution of the light curve) and `ELPCORR1`/`ELPCORR2` (correlation of the light curve with `POS_CORR1`/`POS_CORR2`).

Only the cards that apply to a run are present: a run with no catalogue has no `CAT*` or `ELC*` cards.
