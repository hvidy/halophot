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

from halophot import masking as M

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
    base = M._project_stars(
        wcs, coords, cat["Tmag"].values[on].astype(float), primary_sky_obs=target, blend_sep_arcsec=3.0 * 21.0
    )
    tc = wcs.all_world2pix([t_ra], [t_dec], 0)
    wcs_pos = (float(tc[1][0]), float(tc[0][0]))
    from halophot._contract import PixelQuality

    pq = d["pq"]  # as in build_halo_masks: bleed-trail and unresolved-smear pixels carry no usable halo
    usable = np.isfinite(med) & (
        (pq & np.uint16(PixelQuality.SAT_BLEED | PixelQuality.SMEAR_UNRESOLVED)) == 0
    )

    def run(label, depth, **rule):
        stars = M._with_gaia(
            base, wcs, gaia_table=gaia_table, gaia_mag_limit=depth, obs_time=obs, target_coord=target,
            oscillation_band_uhz=None, floor=1e-3, value=5e-3,
        )
        cuts = M._physical_cuts(
            med, sat, sat, usable, sky=args.sky, halo_fraction=0.1, stars=stars, zero_point=20.44,
            sat_rate=7.5e4, target_mag=tmag_target, wcs_position=wcs_pos, tolerance=4e-3, register=True,
            prf_sigma_pix=None, **rule,
        )
        radius = cuts.profile.radius(med.shape)
        ok = usable & ~sat & (radius <= cuts.profile.r_halo) & ~cuts.contaminated
        counts = [int((ok & (radius >= lo) & (radius < hi)).sum()) for lo, hi in BANDS]
        print(f"{label:46s} stars {cuts.n_stars:5d}  eligible {int(ok.sum()):4d}  bands {counts}  r_halo {cuts.profile.r_halo:.1f}")
        return cuts

    sp = args.sigma_phot
    for depth in (None, 16.0):
        print(f"--- catalogue depth extension {'off' if depth is None else f'on (G < {depth})'}")
        cuts = run("per-star (dilution 0.02, variability)", depth, rule="per_star", sigma_phot=sp)
        print(f"    classes {cuts.star_classes}  registration stars {cuts.registration.n_stars}  "
              f"removed by: dilution-only {int(np.sum(cuts.cut_dilution & ~cuts.cut_variability))}, "
              f"variability-only {int(np.sum(cuts.cut_variability & ~cuts.cut_dilution))}")
        run("dilution limit alone", depth, rule="per_star", sigma_phot=1e9)
        run("variability limit alone", depth, rule="per_star", sigma_phot=sp, dilution_limit=1e9)
        run("single tolerance 4e-3", depth, rule="tolerance")


if __name__ == "__main__":
    main()
