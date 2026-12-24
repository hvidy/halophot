# Installation

Use **Python 3.12** or later: `sippy` needs it (the other three packages also run on 3.11). A fresh environment is a separate folder of Python packages, so that these do not clash with your other work. Make a fresh environment and install all four packages in one go:

```bash
python3.12 -m venv halo-env
source halo-env/bin/activate
pip install "git+https://github.com/hvidy/halophot.git@v2.1.0" \
    "mundey[hpc] @ git+https://github.com/hvidy/mundey.git@v2.1.0" \
    "tessbkgd @ git+https://github.com/hvidy/tessbkgd.git@v2.1.0" \
    "sippy-astro @ git+https://github.com/benjaminpope/sippy.git"
```

This is everything that [A very bright TESS star](bright-tess-star.md) needs. To run notebooks, also `pip install jupyterlab`.

- Do **not** run `pip install halophot`: it installs the old version 1 package from PyPI (its last release is 0.7.6.1), which does not have `extract_halo_lightcurve`.
- Do **not** run `pip install sippy`: that is an unrelated package. The one here is called `sippy-astro`, and in Python you write `import sippy`.

## Companion packages

For most stars `halophot` is all you need. For the brightest *TESS* stars the packages are used in this order:

1. [`mundey`](https://github.com/hvidy/mundey) recalibrates the target pixel file. Keep the `[hpc]`, on a laptop too: `mundey` needs it to download its calibration files.
2. [`tessbkgd`](https://github.com/hvidy/tessbkgd) subtracts the sky.
3. `halophot` makes the light curve.
4. [`sippy`](https://github.com/benjaminpope/sippy) makes the power spectrum.

## Check the install

```python
import halophot
import mundey
import sippy
import tessbkgd

print(halophot.__version__)
```

It should print `2.1.0`. Then try the [first example](index.md#your-first-light-curve).

## Development install

To change the code, clone the repository and install the `dev` branch editable. It may be ahead of the release; this also gives you the tests and the tools that build these pages:

```bash
git clone https://github.com/hvidy/halophot.git
cd halophot
git checkout dev
pip install -e ".[dev,docs]"
```
