"""Pollux (TIC 423088367) sector 20: eligible pixels under the contaminant rules. Not a CI test.

Runs the mask-stage physical cuts (halo-bearing floor, catalogue registration, contaminant
cut) on the median image of the real stamp and prints the eligible pixels per radius band
for the per-star rule, each of its two limits alone, and the single 4e-3 tolerance. The
numbers to compare with (Gaia census, depth extension off, ``sigma_phot=2.663e-4``):

    per-star rule, variability floor 1e-3   376 eligible   bands 0-10/10-20/20-40/40-80 = 110/197/67/2
    dilution limit alone                    388            110/203/73/2
    single tolerance 4e-3                   232

Inputs: ``inputs.npz`` from the dump of the mask stage (keys ``med``, ``sat``, ``pq``, ``wcs_header``,
``target_coord``, ``target_mag``), a TIC/Gaia catalogue table (``ra``, ``dec``, ``Tmag``), and
a Gaia DR3 table with the columns documented in :mod:`halophot.variability`.

    python scripts/pollux_contaminant_regression.py INPUTS.npz CATALOGUE.parquet GAIA.csv [--sky 146.7]
"""

from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time
from astropy.wcs import WCS

from halophot import MaskConfig, PixelQuality
from halophot.catalogue import _project, add_gaia
from halophot.contaminants import cut_contaminants
from halophot.halo_profile import measure_halo
from halophot.observation import TESS

BANDS = [(0, 10), (10, 20), (20, 40), (40, 80)]
SIGMA_PHOT = 2.663e-4  # the photon-limited noise per cadence the census used


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs")
    ap.add_argument("catalogue")
    ap.add_argument("gaia")
    ap.add_argument("--sky", type=float, default=146.7)
    ap.add_argument("--sigma-phot", type=float, default=SIGMA_PHOT)
    ap.add_argument("--obs-year", type=float, default=2020.0, help="Julian year of the observation (Gaia epoch 2016.0)")
    args = ap.parse_args()
    warnings.simplefilter("ignore")

    d = np.load(args.inputs, allow_pickle=True)
    med, sat = d["med"], d["sat"].astype(bool)
    wcs = WCS(str(d["wcs_header"]))
    cat = pd.read_parquet(args.catalogue)
    gaia = pd.read_csv(args.gaia)
    from astropy.table import Table

    gaia_table = Table.from_pandas(gaia)
    tmag_target = float(d["target_mag"])
    t_ra, t_dec = (float(x) for x in d["target_coord"])
    target = SkyCoord(ra=t_ra * u.deg, dec=t_dec * u.deg)
    obs = Time(args.obs_year, format="jyear")
    col, row = wcs.all_world2pix(cat["ra"].values, cat["dec"].values, 0)
    on = np.isfinite(col) & np.isfinite(row) & (col > -5) & (col < med.shape[1] + 5) & (row > -5) & (row < med.shape[0] + 5)
    coords = SkyCoord(ra=cat["ra"].values[on] * u.deg, dec=cat["dec"].values[on] * u.deg)
    base = _project(wcs, coords, cat["Tmag"].values[on].astype(float))
    tc = wcs.all_world2pix([t_ra], [t_dec], 0)
    wcs_pos = (float(tc[1][0]), float(tc[0][0]))
    pq = d["pq"]  # as in build_halo_masks: bleed-trail and unresolved-smear pixels carry no usable halo
    usable = np.isfinite(med) & ~sat & (
        (pq & np.uint16(PixelQuality.SAT_BLEED | PixelQuality.SMEAR_UNRESOLVED)) == 0
    )
    halo = measure_halo(med, sat, usable, sky=args.sky, fraction=0.1, wcs_position=wcs_pos)

    def run(label, depth, rule="per_star", **limits):
        config = MaskConfig(
            contaminant_rule=rule, gaia_table=gaia_table, gaia_mag_limit=depth,
            variability_floor=1e-3, variability_class=5e-3, **limits,
        )
        stars = add_gaia(base, wcs, config, target=target, obs_time=obs)
        cut = cut_contaminants(halo, stars, tmag_target, sat, TESS, config, exposure_s=120.0)
        radius, r_halo = halo.radius, cut.profile.r_halo
        ok = usable & (radius <= r_halo) & ~cut.contaminated
        counts = [int((ok & (radius >= lo) & (radius < hi)).sum()) for lo, hi in BANDS]
        print(f"{label:46s} stars {cut.n_stars:5d}  eligible {int(ok.sum()):4d}  bands {counts}  r_halo {r_halo:.1f}")
        return cut

    sp = args.sigma_phot
    for depth in (None, 16.0):
        print(f"--- catalogue depth extension {'off' if depth is None else f'on (G < {depth})'}")
        cut = run("per-star (dilution 0.02, variability)", depth, sigma_phot=sp)
        print(f"    classes {cut.star_classes}  registration stars {cut.registration.n_stars}  "
              f"removed by: dilution-only {int(np.sum(cut.too_diluted & ~cut.too_variable))}, "
              f"variability-only {int(np.sum(cut.too_variable & ~cut.too_diluted))}")
        run("dilution limit alone", depth, sigma_phot=1e9)
        run("variability limit alone", depth, sigma_phot=sp, dilution_limit=1e9)
        run("single tolerance 4e-3", depth, rule="tolerance")


if __name__ == "__main__":
    main()
