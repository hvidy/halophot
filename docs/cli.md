# Command line

The `halo` command runs halo photometry on one target pixel file. `halo --help` prints every option; this page groups them.

```bash
halo tess...-s_tp.fits --data-dir /path/to/data/ --name MyStar --hlsp-fits --save-dir out/
```

There are two modes.

- **`--hlsp-fits` (recommended).** Runs `extract_halo_lightcurve` and writes a `HALOCVER = 1` FITS file with the `WEIGHTMAP` extension, all the diagnostics described in [Outputs](outputs.md), and the physical pixel eligibility of [Pixel eligibility and masking](eligibility.md). All the newer options below work only in this mode.
- **Legacy mode (without `--hlsp-fits`).** Plain `halo FILE` runs the version 1 method (for *K2*, defaulting to `-c 4`), kept so that old scripts give the same result. It does not support `--solver lp`, `--superpixels`, or the eligibility options.

## Input and output

| Option | Meaning |
|---|---|
| `fname` | Target pixel file name (positional) |
| `--data-dir DIR` | Directory containing it |
| `--name NAME` | Name of the star, which starts the names of the output files (default `test`). Set it for every star: files of the same name are overwritten |
| `-c`, `--campaign C` | *K2* campaign number (legacy mode) |
| `--save-dir DIR` | Existing directory for the output (default: the current one) |
| `--do-plot` | Produce plots |
| `--quiet` | Suppress messages |
| `--hlsp-fits` | Write `HALOCVER = 1` FITS (see above) |

## Solver and objective

| Option | Meaning |
|---|---|
| `--objective OBJ` | `tv` (default), `tv_o2`, `tv_exp`, `l2v`, `l3v` or `owl` |
| `--lag N` | Lag of the objective (default 1) |
| `-maxiter N` | Maximum L-BFGS steps (default 500) |
| `--solver {lbfgs,lp}` | `lbfgs` (default) or the exact solver `lp`. `lp` needs `--hlsp-fits` and `--no-sigclip`, the default `--objective tv` and `--lag 1`, and no `--uncertainty`; it ignores `-maxiter`, `--random-init` and `--analytic`. It cannot be combined with `--superpixels contained` |
| `--sigclip` / `--no-sigclip` | Exclude local flux outliers during weight optimisation and record `inlier_mask`. **On by default on the command line**, whereas `sigclip` defaults to `False` in the Python API; `--solver lp` therefore needs `--no-sigclip` explicitly |
| `--uncertainty` | Orbit block-jackknife weight uncertainties (`--hlsp-fits`) |
| `--random-init` | Start from random weights (legacy mode only: ignored, with a warning, under `--hlsp-fits`) |
| `--analytic` | Has no effect: analytic derivatives are always used |
| `--splits T1,T2,...`, `--split-cadences I1,I2,...`, `--do-split` | Fit separate segments, split at the given times (matching the `TIME` column) or 0-based cadence indices; pass at most one of the two lists. `--do-split` requires split points (or `-c 4`) |

See [Solvers and diagnostics](solvers.md) before using `--solver lp`.

## Pixel selection

| Option | Meaning |
|---|---|
| `--rr RMIN,RMAX` | Annulus in pixels, as one comma-separated value (for example `--rr 3,12`) |
| `-sub N` | Use every N-th pixel on a staggered grid |
| `--thresh T` | Saturation threshold fraction (−1, the default in `--hlsp-fits` mode, uses the physical full-well rate; 0.8 in legacy mode) |
| `--bitmask {default,hard,hardest}` | Quality bitmask |
| `--minflux F` | Minimum flux to include (off by default in `--hlsp-fits` mode) |
| `--halo-fraction F` | Halo-bearing floor: eligible out to where the fitted halo falls to this fraction of the sky (default 0.1; 0 switches the floor off) |
| `--sky-level S` | Sky in e⁻/s per pixel, used when the file has no `FLUX_BKG` |
| `--contaminant-rule {per_star,tolerance,flux_fraction,local_contrast}` | How catalogue stars are masked (default `per_star`; `flux_fraction` is an alias of `tolerance`) |
| `--contaminant-tolerance X` | The single limit of the `tolerance` rule (default 4e-3) |
| `--dilution-limit X` | `per_star` rule: largest summed star-to-halo ratio (default 0.02) |
| `--sigma-phot X` | `per_star` rule: photon-limited fractional noise per cadence (default: estimated from the image) |
| `--gaia-table FILE` | Gaia DR3 table giving each star's class |
| `--gaia-mag-limit G` | Also use Gaia stars brighter than this (default 16; 0 switches it off) |
| `--oscillation-band LOW HIGH` | The target's oscillation band in µHz |
| `--variability-floor X`, `--variability-class X` | Assumed fractional variability of quiet and of flagged stars (defaults 1e-3 and 5e-3) |
| `--deathstar` | Remove background-star pixels using the catalogue |
| `--catalog-table FILE` | Pre-cached catalogue table (for `--deathstar` or `--offline`) |
| `--superpixels {none,contained}` | [Contained-column mode](superpixels.md) (*TESS* 20-s and 2-min only) |
| `--full-well-rate R` | Override the full-well electron rate (e⁻/s) in contained-column mode |

## Network and cache

| Option | Meaning |
|---|---|
| `--offline` | No live catalogue queries (for compute nodes without internet) |
| `--cache-dir DIR` | Cache directory (default `$SCRATCH/.cache/tess_bright`) |
| `--strict-hpc` / `--no-strict-hpc` | Reject cache paths under `/fred/` to protect HPC file-count quotas (on by default) |

`--legacy-tv` is a deprecated no-op.

## Examples

Default settings:

```bash
halo tess...-s_tp.fits --hlsp-fits --save-dir out/
```

The exact solver (`--objective tv` and `--lag 1` are the defaults; `--no-sigclip` is required because sigma clipping is on by default here):

```bash
halo tess...-s_tp.fits --hlsp-fits --no-sigclip --solver lp
```

Contained-column mode on a compute node without internet:

```bash
halo tess...-s_tp.fits --hlsp-fits --superpixels contained --offline --cache-dir "$SCRATCH/.cache/tess_bright"
```
