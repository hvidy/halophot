"""Flag cadences that stand out from their neighbours in time."""

from __future__ import annotations

import numpy as np
from astropy.stats import mad_std, sigma_clip

from .observation import DEFAULT_SPACING_DAYS, typical_step


def cadence_scaled_sigclip_mask(
    flux: np.ndarray,
    times: np.ndarray | None = None,
    *,
    dt_days: float | None = None,
    window_days: float = 0.02,
    sigma_lower: float = 10.0,
    sigma_upper: float = 3.0,
    gap_factor: float = 3.0,
) -> np.ndarray:
    """``True`` for the cadences that agree with their neighbours.

    Each cadence is compared with the median of the others within ``window_days``, but at
    least 3 and at most 15 on each side: 15 for 20-s data and 7 for 2-min data by default. So
    an eclipse of some hours is not an outlier. The window never reaches across a gap.
    """
    y = np.asarray(flux, dtype=np.float64)
    n_cad = y.shape[0]
    t_arr = np.asarray(times, dtype=np.float64) if times is not None else None
    fin_mask = np.isfinite(y) if t_arr is None else (np.isfinite(y) & np.isfinite(t_arr))

    if n_cad < 3:
        return fin_mask.copy()

    fin_idx = np.flatnonzero(fin_mask)
    if fin_idx.size == 0:
        return np.zeros(n_cad, dtype=bool)

    if dt_days is None:
        if t_arr is not None:
            dt_val = typical_step(t_arr[fin_idx])
        else:
            dt_val = DEFAULT_SPACING_DAYS
    else:
        dt_val = float(dt_days)

    if not np.isfinite(dt_val) or dt_val <= 0.0:
        raise ValueError(f"dt_days must be finite and > 0, got {dt_val!r}.")
    if not np.isfinite(window_days) or window_days <= 0.0:
        raise ValueError(f"window_days must be finite and > 0, got {window_days!r}.")

    hw = max(3, min(15, int(round(0.5 * float(window_days) / dt_val))))
    # The cadence itself is not among its neighbours, so an outlier cannot hide itself.
    nbr_offsets = np.concatenate(
        [np.arange(-hw, 0, dtype=np.intp), np.arange(1, hw + 1, dtype=np.intp)]
    )

    if t_arr is not None:
        breaks = np.flatnonzero(np.diff(t_arr[fin_idx]) > gap_factor * dt_val) + 1
    else:
        breaks = np.flatnonzero(np.diff(fin_idx) > 1) + 1
    segments = np.split(fin_idx, breaks)

    baseline = np.full(n_cad, np.nan, dtype=np.float64)
    for seg in segments:
        seg_len = seg.size
        if seg_len == 0:
            continue
        ys = y[seg]
        if seg_len < 5:
            baseline[seg] = float(np.median(ys))
            continue

        b_seg = np.empty(seg_len, dtype=np.float64)
        hw_seg = min(hw, (seg_len - 1) // 2)
        offsets_seg = (
            nbr_offsets
            if hw_seg == hw
            else np.concatenate(
                [np.arange(-hw_seg, 0, dtype=np.intp), np.arange(1, hw_seg + 1, dtype=np.intp)]
            )
        )
        centres = np.arange(hw_seg, seg_len - hw_seg, dtype=np.intp)
        if centres.size > 0:
            b_seg[centres] = np.median(ys[centres[:, None] + offsets_seg[None, :]], axis=1)

        # At the ends of a segment the neighbours lie on one side, where a median would lag
        # behind a trend. Fit a line instead: its slope is the median over all pairs (Theil-Sen).
        ts = t_arr[seg] if t_arr is not None else np.arange(seg_len, dtype=np.float64)
        edge_win = min(seg_len, max(7, 2 * hw_seg + 1))
        edge_indices = list(range(hw_seg)) + list(range(seg_len - hw_seg, seg_len))
        for j in edge_indices:
            lo = max(0, min(j - edge_win // 2, seg_len - edge_win))
            hi = lo + edge_win
            others = np.array([k for k in range(lo, hi) if k != j], dtype=np.intp)
            to = ts[others]
            yo = ys[others]
            dt_mat = to[:, None] - to[None, :]
            dy_mat = yo[:, None] - yo[None, :]
            upper = np.triu(np.abs(dt_mat) > 0.0, k=1)
            slope = float(np.median(dy_mat[upper] / dt_mat[upper])) if np.any(upper) else 0.0
            b_seg[j] = float(np.median(yo + slope * (ts[j] - to)))

        baseline[seg] = b_seg

    inliers = np.zeros(n_cad, dtype=bool)
    fin_all = fin_mask & np.isfinite(baseline)
    if np.any(fin_all):
        # Clip what is left after subtracting the baseline, with the scatter from the MAD.
        clipped = sigma_clip(
            y[fin_all] - baseline[fin_all],
            sigma_lower=sigma_lower,
            sigma_upper=sigma_upper,
            stdfunc=mad_std,
        )
        inliers[fin_all] = ~np.ma.getmaskarray(clipped)
    return inliers
