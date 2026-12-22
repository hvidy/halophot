# Installation

## Which version you get

`pip install halophot` installs the **PyPI release, which is the old v1 package** (its last release is 0.7.6.1). It does not have the v2 API described in these docs: no `extract_halo_lightcurve`, no `MaskConfig`/`OptimConfig`, no contained-column mode, no exact solver. Install from GitHub instead.

The `dev` branch has everything documented here: version 2.1.0, described in the [changelog](https://github.com/hvidy/halophot/blob/dev/CHANGELOG.md). The `stable` branch is the v2.0.1 release (tag `v2.0.1`) and does not have them.

```bash
pip install "git+https://github.com/hvidy/halophot.git@dev"
```

For development, clone the repository and install it editable (this also gives you the tests and the `docs` extras):

```bash
git clone https://github.com/hvidy/halophot.git
cd halophot
git checkout dev
pip install -e ".[dev,docs]"
```

## Python version

Use **Python 3.12 or newer**.

- `halophot` declares support for Python 3.11 and newer, and the continuous-integration tests run on 3.11 and 3.12.
- JAX 0.11 and later need Python 3.12. On Python 3.11, pip installs an older JAX (0.10.x). On JAX 0.10.2 we have seen a thread pool of 2 or 3 workers deadlock inside JAX's CPU runtime. If you must stay on 3.11, do not run several `extract_halo_lightcurve` calls in threads of one process: run one extraction per process (for example a shell loop, a job array or `multiprocessing` with the `spawn` start method).

## Companion packages

`halophot` works on target pixel files. For the brightest stars the standard *TESS* products are not good enough, and two companion packages by the same authors prepare the pixels first. The intended order is

1. [`mundey`](https://github.com/hvidy/mundey): recalibrates *TESS* target pixel files for bright stars (smear, bleed columns, glare), writing the pixel-quality flags and `SMEAR_ERR` that `halophot` reads.
2. [`tessbkgd`](https://github.com/hvidy/tessbkgd): fits and subtracts a spatially varying sky background.
3. `halophot`: extracts the halo light curve.

You can use `halophot` on its own with any `lightkurve` target pixel file, a FITS path, or a plain array; the companions improve the input for very bright *TESS* stars. As with `halophot`, the PyPI releases of these packages can lag behind, so install the `dev` branches:

```bash
pip install "git+https://github.com/hvidy/mundey.git@dev"
pip install "git+https://github.com/hvidy/tessbkgd.git@dev"
```

`mundey` has an optional `hpc` extra (`fsspec`, `s3fs`) for streaming calibration files from the anonymous MAST S3 bucket; to add it:

```bash
pip install "mundey[hpc] @ git+https://github.com/hvidy/mundey.git@dev"
```

Both packages require Python 3.11 or newer; see their own READMEs for their options.

[A very bright TESS star](bright-tess-star.md) shows the three used together.

## `sippy`

`sippy` is a separate package that lives in a private repository. It is not part of `halophot`, is not needed for anything described in these docs, and has no install instructions here.

## Check the install

```python
import halophot

print(halophot.__version__)
print(sorted(n for n in halophot.__all__ if not n.startswith("_")))
```

If `extract_halo_lightcurve` is missing from that list you have the v1 package from PyPI.
