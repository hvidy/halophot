# Changelog

All notable changes to `halophot` are documented in this file.

## [2.0.2] - 2026-12-17

### Added
- **Trust-Capped Simplex L-BFGS, Convergence Diagnostics & Masking Controls (`optimise.py`, `models.py`, `masking.py`, `lightcurve.py`)**:
  - Exposed `du_max: float = 1.5` (capping per-iteration unnormalized weight changes to $e^{1.5} \approx 4.5\times$), `memory_size: int = 20`, and `max_lifts: int = 6` on `OptimConfig`, `optimise_halo`, and `orbit_block_jackknife`.
  - Added `kkt_gap: float`, `fw_gap: float`, and `exit_reason: str` (`"kkt"`, `"stagnation"`, `"line_search"`, `"maxiter"`, `"failed"`) to `HaloFitResult`, and added optional `flux` and `flux_scale` arguments to `compute_coherent_flux_err` for Tukey M-estimator residual reconstruction on overlapping `PixelQuality.BKG_USED` masks.
  - Added `exclude_zero_mean_sky: bool = True` to `MaskConfig` and `build_halo_masks` (recording excluded sky pixels in `HaloMaskResult.sky_excluded_mask`), and accepted `deathstar` as a deprecated alias for `remove_contaminants` in `extract_halo_lightcurve`.
  - Preserved `SMEARMOD` in `_LC_META` during `write_lightcurve_fits` round-tripping (`_contract.py`).
- **Bleed-stamp star masking, 20-s cosmic rays, glare shoulders and CBV cotrending (`masking.py`, `lightcurve.py`, `cbv.py`)**:
  - Gaia/TIC contaminants are now masked down to the zodiacal sky limit (14.6 mag for *TESS*) rather than `target_mag + 10`, with a 5-mag local contrast against the NaN-ignoring 5×5 median wing (binding inside the unsaturated inner halo, above about 2.1e4 e-/s on *TESS*) and a crowding guard that steps the limit brighter when more than 70% of pixels would be masked.
  - 20-s (`<= 45 s`) and `CRMITEN = F` cubes repair localized cosmic-ray hits pixel by pixel (linear interpolation over single and two-cadence hits, count in `meta["NCRPIX"]`); only stamp-dominating hits (above 1% of the stamp sum, at most 3% of cadences) drop whole cadences. *TESS* `QUALITY` bits 1024, 2048 and 4096 now drop cadences.
  - Glare masking is hysteretic: high seeds are flood-filled into their rising and falling shoulders (with a lower seed threshold next to data gaps), falling back to the seeds alone if the shoulders would remove more than 45% of cadences.
  - New `halophot.cbv` module: `build_ensemble_cbvs` (SVD ensemble basis), `load_tess_spoc_cbvs` (SPOC CBV reader aligned by cadence number, falling back to linear interpolation in time when cadence numbers do not match, e.g. 2-min CBVs on a 20-s target) and `cotrend_lightcurve` (robust ridge fit that honours `inlier_mask` in every clipping round and leaves CBV-gap cadences uncorrected rather than `NaN`).

### Changed
- **Honest solver and masking reports (`optimise.py`, `lightcurve.py`, `masking.py`, `cli.py`)**. None of this changes the objective, the solver's path, its stopping thresholds or which cadences are dropped, so fitted weights are unchanged.
  - `HaloFitResult.converged` is now `True` only when the solver met its KKT tolerance (`exit_reason == "kkt"`). Fits that stopped by stagnation or a failed line search used to report `converged=True`; they now report `False`, and `exit_reason` says which. The same holds for the legacy `halo_tools` `solution["converged"]`. New field `kkt_tol` gives the tolerance that `kkt_gap` had to reach.
  - A `RuntimeWarning` is raised for the exits `"maxiter"`, `"line_search"` and `"failed"`. `"stagnation"` does not warn, because it is the usual stop on real data; read `converged`, `exit_reason` and `kkt_gap` instead.
  - With `sigclip=True` the first pass is no longer overwritten: `HaloFitResult.pass1` (a `SolverDiagnostics`) keeps its exit reason, steps, KKT gap and cold-start losses, and a pass 1 that ran out of iterations or failed warns. `loss_init` is documented as the start of the pass that produced the weights.
  - Light curves carry a per-cadence `halo_quality` column (`HALO_QUALITY` in FITS, bits in `HaloQuality`) saying why a cadence is missing or altered: `1` glare, `2` cosmic-ray cadence, `4` sigma-clip outlier, `8` pixel repaired, `16` excluded on input (non-finite time or *TESS* `QUALITY`), `64` bad halo pixel (non-finite or below `minflux`), `128` pointing outlier, and `32` dropped without a stated cause (a safety net, not expected).
  - `HaloMaskResult` gains `pointing_cadence_mask`, `glare_cadence_mask`, `glitch_cadence_mask` and `cosmic_ray_cadence_mask`: `True` where that step of `build_halo_masks` dropped a cadence. They never overlap and, with the input cadence mask, account for every dropped cadence. `cadence_mask` itself is unchanged.
  - The solver's outcome is written to the primary header (`HALOCONV`, `HALOEXIT`, `HALONIT`, `HALOKKT`, `HALOKTOL`, `HALOLINI`, `HALOLFIN`, `HALONPAS`, the pass-1 cards `HALO1CNV`/`HALO1EXT`/`HALO1NIT`/`HALO1KKT`/`HALO1LIN`/`HALO1LFN`, and `HALONSEG` for split light curves, whose cards describe the least-converged segment), together with `NCRPIX`, which never reached the file before. `HaloLightCurve.to_fits` adds these after the shared `HALOCVER = 1` writer, and the `halo` command now writes through it.

### Fixed
- **Errors and centroids follow the cosmic-ray pixel repair (`lightcurve.py`)**:
  - `flux_err`, the shot-noise floor and the weighted centroids were computed from the unrepaired pixels while the flux used the repaired ones. A repaired sample now takes the variance its interpolation implies (`coef_a**2 * var_a + coef_b**2 * var_b` of its two neighbours) rather than the struck sample's own error, and its centroid uses the repaired value. `compute_coherent_flux_err` accepts the repair record as `repairs=PixelRepairs(...)`.
  - Corrected the `compute_coherent_flux_err` docstring: since `mundey` `SMEARVER = 3`, `SMEAR_ERR` no longer contains the static smear pedestal, which is the header scalar `SMEARPED`.
- **Perigee Earthshine Glare Filtering, Streaming Glitch Rejection & `BKG_USED` Overlap Covariance (`masking.py`, `lightcurve.py`, `halo_tools.py`)**:
  - Detected stamp-wide and spatially graded perigee scattered-light glare cadences directly from sky background (`FLUX_BKG` or unsubtracted `PixelQuality.BKG_USED` down to `max(0.20 * resolved_sat, p05_sky + 0.15 * resolved_sat)`, or dark-baseline unsubtracted sky percentiles) before evaluating 99th-percentile CCD full-well saturation (`p99 >= resolved_sat`), preventing `15k–110k e-/s` orbital glare ramps from wiping out `40k+ e-/s` unsaturated PSF wings while preserving partial-sector bleed protection and high-amplitude stellar variability.
  - Replaced full-cube 3D fancy indexing with bounded $\mathcal{O}(4096 \times n_y \times n_x)$ chunked streaming `minflux` accumulation inside `_chunked_flux_stats` (`> 1%` bad-cadence pixel rejection on background-subtracted cubes, isolated stamp-wide negative-glitch cadence masking before spatial multi-glitch pixel pruning, and `>= 85%` finite-cadence pixel filtering), and enforced true adjacent-cadence lag-1 differencing, 30-hour $\Delta t$-scaled pair subsampling, all-`NaN`-safe finite-cadence evaluation on sparse-fallback pixels, and uniform `sqrt(dt_eff / 120 s)` photon-rate scaling in `_zero_mean_sky_mask`.
  - Added graceful `PixelQuality.BKG_USED` fallback (with an explicit `UserWarning`) on narrow strapped stamps where `BKG_USED` consumes all remaining unsaturated pixels, included the `float32`-ULP round-off variance floor in `_compute_bg_irls_weights`, subtracted the exact M-estimator / Gauss–Markov pixel-background overlap cross-covariance in `compute_coherent_flux_err` whenever `(weightmap_2d > 0) & bg_mask` is non-empty, and read unmasked `tpf.flux` inside `_compute_legacy_tpf_flux_err` so out-of-aperture `PixelQuality.BKG_USED` pixels preserve Tukey IRLS weights.
  - Made `pos_corr1`, `pos_corr2`, `wcs`, and auxiliary TPF property lookups `KeyError`-safe on minimal `HDUList` / `TargetPixelFile` inputs lacking `POS_CORR1` or `ORIGIN`.
- **KKT-Guarded Stagnation, Strong–Wolfe Zoom Line Search & Monotone Coordinate Lifting (`optimise.py`, `halo_tools.py`)**:
  - Replaced Armijo-only halving with a pure-JAX Strong–Wolfe zoom line search ($c_1 = 10^{-4}$, $c_2 = 0.9$ on quasi-Newton steps and $c_2 = 0.1$ on steepest descent, `max_zoom = 52`, and trust-region bracket cap `amax_qn = du_max / du_qn`) and unmodified Barzilai–Borwein secant scaling, while scaling objective and preconditioned logit-gradient stagnation guards linearly with `(rtol, atol)` and requiring zero suppressed-coordinate KKT violations (`no_supp`) to prevent premature `converged=True` exits on single-pixel vertices ($N_{\mathrm{eff}} = 1.0$).
  - Replaced unguarded logit jumps with a direct logit-space monotone Armijo Frank–Wolfe conditional-gradient lift (`_lift_suppressed_logits`) that leaves inactive underflowed logits untouched and preserves L-BFGS secant history without pushing discrete lift jumps onto `(s_buf, y_buf)`, updated `best_xi` on machine-precision objective ties (`v_next <= best_v`), and made `_simplex_kkt_weights` continuous across $\bar{P}_i = 0$.
  - Anchored Charbonnier `eps_eff` once to the full Pass-1 cold-start reference so the objective functional remains strictly invariant across `sigclip` Pass 2 and `orbit_block_jackknife` folds, aligned step-0 `conv0` `atol` parity, enforced non-negativity in `_compute_diag_scale(w0, ...)`, refactored the L-BFGS carry into `_LBFGSState` with `< 45`-line helpers, and routed legacy `halo_tools` through `_compute_diag_scale`.
- **Packaging, Documentation & Swinburne NT HPC Templates (`pyproject.toml`, `README.md`, `hpc/`)**:
  - Removed unused `optax` dependency from `pyproject.toml`, `hpc/virgil_halophot.def`, and `hpc/build_halo_sif.sbatch`, added a v1 migration and custom JAX objective guide to `README.md`, bumped survey job memory to `48G`, and updated default container refs to `v2.0.2`.

## [2.0.1] - 2026-11-20

### Fixed
- **Detector Error Propagation & Coherent `flux_err` (`lightcurve.py`, `halo_tools.py`)**:
  - Replaced unweighted Euclidean column projection with exact per-cadence WLS oblique column-smear sensitivity ($\tilde{g}_{t,c} = g_c - \phi_w^\top s_{t,c}$) reconstructed from `BKG_BASIS`, `BKG_CHOL`, `PIXEL_QUALITY & PixelQuality.BKG_USED`, and unsubtracted pixel inverse variances (with rank-safe pseudoinverse protection and fallback to `column_orthogonal_smear_weights` only when `BKG_BASIS` or `BKG_USED` is absent).
  - Added a `float32`-ULP-aware variance floor in `compute_coherent_flux_err` to prevent FITS rounding cancellation in `FLUX_ERR^2 - SMEAR_ERR^2` from collapsing independent pixel noise to `0.0`.
  - Fixed `pvar_reg` in `extract_halo_lightcurve` to average over finite cadences only (`nanmean` instead of zero-filled `NaN`s) and subtract coherent `SMEAR_ERR^2` alongside background variance.
- **Outlier Clipping, Split Continuity & Centroids (`lightcurve.py`)**:
  - Preserved 100% of finite cadences (including deep eclipses such as Algol) in `extract_halo_lightcurve(..., sigclip=True)` so outlier clipping excludes bad cadences only during weight optimization and baseline normalization.
  - Anchored `normalize=False` multi-segment `split_times` light curves to a common full-sector reference aperture flux so shifting simplex weights between bright and faint halo wings never creates artificial step discontinuities.
  - Replaced unweighted `estimate_centroids` calls with positive-flux, weightmap-weighted centroids (with safe fallback to unweighted weight-centroids when `denom <= 0`) so negative background-subtracted pixels cannot cause centroid blow-ups.
- **`HALOCVER = 1` FITS Contract (`_contract.py`)**:
  - Preserved `POS_CORR1` and `POS_CORR2` columns in HDU 1 of `write_lightcurve_fits` so `lk.read` round-trips pointing corrections cleanly.
  - Sliced axis `0` of 3D `WEIGHTMAP` and `WEIGHTMAP_ERR` to the surviving contiguous segment range (squeezing to 2D when 1 segment survives) when re-saving time-sliced split light curves so `NSPLITS + 1` always matches the `WEIGHTMAP` segment count.
- **Spatial Masking & WCS Contaminant Exclusion (`masking.py`, `lightcurve.py`, `cli.py`)**:
  - Added fallback `target_mag` estimation from TPF headers (`TESSMAG`/`TMAG`/`KEPMAG`) or integrated stamp flux so missing $G < 3$ primaries in Gaia never mistake a faint neighbour for the primary, and prevented blended visual-binary companions ($\alpha$ Cen A/B, Castor A/B) from masking the target core.
  - Exposed `catalog` in `build_halo_masks` and `extract_halo_lightcurve`, inferred Gaia J2016.0 epoch automatically on Gaia+`Tmag`/`Gmag` tables unless TIC columns indicate J2000, suppressed `ErfaWarning` in `apply_space_motion`, and passed `obs_time` in `halo --deathstar`.
  - Enabled sky-dominance filtering ($\bar{U}_i - \bar{B}_i \ge \kappa \bar{B}_i$) when `BKGSUB=False`, and switched `BKGSUB=True` sky filtering to per-pixel background-fit uncertainty $\bar{P}_i \ge \kappa \sigma_{B,i}$ (derived from `BKG_CHOL` + `BKG_BASIS` or `FLUX_BKG_ERR`) plus Poisson-complete `min_snr` so high-SNR wings under subtracted Earthshine are preserved.
  - Upgraded saturation detection to 99th-percentile unsubtracted flux (catching partial-sector bleed), always honoured explicit `auto_sat_level` alongside `SAT_BLEED`, converted integrated `electron`/`count` TPFs (including `SMEAR_ERR` and `BKG_CHOL`) to rate units (`e-/s` or `count/s`), and defaulted `dt_days` for `min_snr` when `flux_err=None`.
- **Math & Optimization Core (`models.py`, `objectives.py`, `optimise.py`, `simplex.py`, `lightcurve.py`, `cli.py`)**:
  - Fixed `lambda_phot` jitter/pulsator `ref_var` calibration, `tv_o2`/`owl` matched `b_hat`, gap-tolerant multi-lag `tv_exp_scan` pair counts, fixed-cadence `gap_tol` for `lag >= 4`, `n_eff`-normalized L-BFGS/jackknife convergence tolerances with raised default `maxiter=500` across `optimise_halo`, `extract_halo_lightcurve`, and `halo` CLI, leave-one-out negative-mean jackknife stability, and `@in_float64` coverage on public helpers.
- **CLI, Legacy Tools, Docs & HPC Templates (`cli.py`, `halo_tools.py`, `mkdocs.yml`, `hpc/`)**:
  - Resolved integer `--split-cadences` and K2 `-c 4` presets on raw unfiltered HDU 1 cadence indices before `quality_bitmask` filtering, warned on mode-mismatched CLI flags, and replaced degree-15 monomial trend fitting with gap-aware Savitzky–Golay detrending.
  - Fixed inclusive `final_cadence = high - 1` and `(0, len(ts))` boundary handling in `do_lc`.
  - Hardened Swinburne NT HPC survey scripts with sector-disambiguated GPU output stems, `-sub` catalogue fallback, configurable `MAX_FAIL_FRAC` non-zero exit codes, atomic `.tar.part` -> `mv` Lustre archiving with `$SCRATCH/stage` cleanup, array-size manifest warnings, and `v2.0.1` default Apptainer build refs.
  - Modernized `mkdocs.yml`, added `[project.optional-dependencies] docs`, and refreshed `docs/notebooks/aldebaran.ipynb` onto the v2.0.1 API.

## [2.0.0] - 2026-11-14

### Added
- **Zodiax v0.5.0 Convex Simplex Core (`simplex.py`, `models.py`)**:
  - Singularity-free $\mathcal{O}(M)$ Helmert isometric log-ratio (`ilr_to_simplex`, `simplex_to_ilr`) transforms and Charnes–Cooper flux-share bijection ($\theta_i = w_i \bar{P}_i / \sum_j w_j \bar{P}_j$).
  - `HaloWeights(zdx.Base)` isolating `z_ilr` as its sole differentiable leaf, paired with `HaloObservation(zdx.Base)` using bucketed `N_pad` time padding for XLA compilation reuse across targets.
- **Gap-Aware Objectives & Regularization (`objectives.py`, `models.py`, `optimise.py`)**:
  - Cancellation-free Charbonnier total variation (`tv`, `tv_o2`) strictly evaluated over intra-orbit lag-$\ell$ cadence pairs without cross-gap fallbacks across spacecraft downlinks or safe modes.
  - $\mathcal{O}(N)$ `jax.lax.scan` multi-lag `tv_exp` (`< 10 MB` memory footprint on 20-second *TESS* sectors), plus `l2v`, `l3v`, `owl`, $M$-invariant aperture photon-noise regularization ($\lambda_{\text{phot}}$ calibrated against the combined aperture variance floor `ap_var_floor` via the linear Marchenko–Pastur tangent-space discrepancy balance `(0.1 + 40 * sqrt(2 / pi) * r) * n_eff / ref_var` for $r = (M - 1) / n_{\text{eff}}$ with objective-aware constraint counts and a `UserWarning` at $M \ge 0.5\,n_{\text{eff}}$), bounded ILR gauge damping ($\lambda_z = 10^{-3}$), and `legacy_tv=True` *K2* / `halo-tess` DR1 compatibility.
- **Solvers, Uncertainties & Outlier Clipping (`optimise.py`)**:
  - Locally scoped `@in_float64` optimization via `optimistix.BestSoFarMinimiser(optimistix.LBFGS(...))` and optional `zodiax.optimisation` (`optax`) with rank-guarded Gauss–Newton Fisher preconditioning (`safe_eigen_projection`).
  - Cadence-scaled Savitzky–Golay outlier clipping (`mad_std`, finite-cadence smoothing) and $K$-block warm-started orbit jackknife pixel weight uncertainties (`orbit_block_jackknife`).
- **Spatial Masking & WCS Contaminant Exclusion (`masking.py`)**:
  - Automatic `PIXEL_QUALITY` exclusion (`STRAP_COL | SAT_BLEED | SMEAR_UNRESOLVED | SOURCE_MASK | BKG_USED` ensuring $\Omega_{\text{halo}} \cap \Omega_{\text{bg}} = \emptyset$), physical CCD full-well saturation rate thresholds (*TESS* and *Kepler*/*K2*) with 2D bleed dilation, and sky-dominance ($\bar{P}_i \ge 2 B_i$) / pixel $\operatorname{SNR}_i \ge 5$ guards.
  - WCS-projected background-star circular masking (`mask_background_stars`, `remove_stars`) calibrated to plate scale and PRF encircled energy, with proper-motion epoch propagation and `--offline` pre-cached catalogue support.
- **Functional `lightkurve` API & Coherent `flux_err` (`lightcurve.py`, `_contract.py`)**:
  - `extract_halo_lightcurve(tpf, ...)` returning standard `KeplerLightCurve` / `TessLightCurve` objects with genuine `estimate_centroids()` centroids, separate `pos_corr1` / `pos_corr2` columns, non-transposed `(ny, nx)` (or `(n_splits, ny, nx)`) `lc.meta['WEIGHTMAP']`, and lossless `HALOCVER = 1` FITS serialization (`write_fits` / `write_lightcurve_fits`, `read_weightmap`, `read_weightmap_err`, `read_split_times`, provenance header cards `BKGSUB`, `BKG_ORD`, `HALO_OBJ`, `HALO_LAG`, `LEGACYTV`, `INSTRUME = 'TESS Photometer'`, and physical `e-/s` `TUNIT` round-tripping when `normalize=False`).
  - Unified analytical `float64` error propagation (`compute_coherent_flux_err`) combining uncorrelated pixel variance, degree-$\le d$ column-orthogonal projected `SMEAR_ERR`, and `BKG_CHOL` / `BKG_BASIS` background covariance without double-counting.
  - Standardized `resolve_cache_dir` supporting `$HALOPHOT_CACHE_DIR` -> `$TESS_BRIGHT_CACHE_DIR` -> `$SCRATCH/.cache/tess_bright` -> `$XDG_CACHE_HOME/tess_bright` -> `~/.cache/tess_bright` with `strict_hpc=True` default `/fred/` inode protection and `create=True` support, wired through `mask_background_stars`, `remove_stars`, `build_halo_masks`, `extract_halo_lightcurve`, and `halo`.
- **CLI, Packaging & Swinburne NT / OzSTAR HPC Templates (`cli.py`, `hpc/`, `pyproject.toml`, `LICENSE`)**:
  - Added `--hlsp-fits` (using v2.0 `minflux=-100.0`, `thresh=-1.0` defaults, mission-gated *K2* BJD cuts, and *TESS* `SXX` / *Kepler* `QXX` plot titles), `--uncertainty`, `--legacy-tv`, `--catalog-table`, `--offline`, `--strict-hpc` / `--no-strict-hpc` (default `True`), and `--cache-dir` CLI options.
  - Added root-mapped `python:3.12.7-bookworm` Apptainer recipe (`hpc/virgil_halophot.def`), `trevor` builder (`hpc/build_halo_sif.sbatch`), and `tooarrana` CPU/A100 survey Slurm templates (`hpc/halophot_survey_cpu.sbatch`, `hpc/halophot_survey_gpu.sbatch`) with `PIPELINE_MODE=full_e2e` support, plus `[project.optional-dependencies] hpc` and GNU GPL v3.0 `LICENSE`.

### Deprecated
- Legacy `halo_tpf` and `halo_tpf_tess` classes and `.halo()` shims now emit `DeprecationWarning` in favour of `halophot.extract_halo_lightcurve`.

## [2.0.0a1] - 2026-11-11

### Changed
- Modernized package layout (`src/halophot/`), `pyproject.toml` metadata, JAX / Equinox / Optimistix transition from Autograd / TensorFlow / PyTorch, locally scoped `@in_float64` precision context, and initial `HALOCVER = 1` FITS contract helpers.

## [1.0.2] - 2021-02-01

### Added
- Legacy *Kepler*/*K2* and *TESS* total-variation halo photometry (`halo_tpf`, `halo_tpf_tess`, `do_lc`) and command-line workflow (`halo`).
