"""Used by step 4: Width and Gap of a TGAP footprint mask.

A TGAP site: a horizontal trace (H) entering from the left edge, a vertical trace (V) to its right, and a
gap between H's tip and V, which a neck may bridge. All lengths in nm.

  - Width: V's median width over its straight part (away from its ends and from where H meets it);
  - Gap:   from H's tip to V's facing edge, along H's centre line; 0 where a neck joins H and V.
"""

import numpy as np
import cv2
from scipy import ndimage as ndi

from config import NM_PER_PX


def measure(mask: np.ndarray, nm_per_px: float = NM_PER_PX) -> dict:
    """{"ok", "why", "connected", "width", "gap"} of one TGAP footprint mask (bool, 512x512)."""
    mask = mask.astype(bool)
    h, w = mask.shape
    out = {"ok": False}
    # V: the widest run of columns filled over more than half the longest column
    col_fill = mask.sum(axis=0)
    vcols = np.flatnonzero(col_fill > 0.5 * col_fill.max())
    if len(vcols) == 0:
        return {**out, "why": "no vertical trace"}
    runs = np.split(vcols, np.flatnonzero(np.diff(vcols) > 1) + 1)
    vrun = max(runs, key=len)
    vc = (vrun[0] + vrun[-1]) // 2
    vrows = np.flatnonzero(mask[:, vc])
    left_rows = np.flatnonzero(mask[:, 1])
    if len(vrows) < 0.3 * h or len(left_rows) == 0:
        return {**out, "why": "missing trace"}
    top, bot = int(vrows[0]), int(vrows[-1]) + 1
    hr0, hr1 = int(left_rows[0]), int(left_rows[-1]) + 1

    # --- Width: rows of V's straight part, away from its ends and from the junction with H
    lo, hi = top + int(0.12 * (bot - top)), bot - int(0.12 * (bot - top))
    # junction rows: where something (H's tip, a neck, a bump) sits just left of V near H's rows, plus 15 rows
    probe = mask[:, max(0, int(vrun[0]) - 6):max(1, int(vrun[0]) - 2)].any(axis=1)
    near_h = np.zeros(h, bool)
    near_h[max(0, hr0 - 15):min(h, hr1 + 15)] = True
    junction = ndi.binary_dilation(probe & ndi.binary_dilation(near_h, iterations=80), iterations=15) | near_h
    c0, c1 = max(0, int(vrun[0]) - 80), min(w, int(vrun[-1]) + 80)
    widths, v_left = [], []
    for y in range(lo, hi):
        xs = np.flatnonzero(mask[y, c0:c1])
        if not junction[y] and len(xs):
            widths.append(xs[-1] - xs[0] + 1)
            v_left.append(c0 + xs[0])
    if len(widths) < 30:
        return {**out, "why": "vertical trace too short"}

    # --- Gap: H and V are one piece where a neck joins them
    _, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    h_id = lab[int(left_rows[len(left_rows) // 2]), 1]
    v_id = lab[(top + bot) // 2, vc]
    connected = h_id == v_id
    if connected:
        gap = 0.0
    else:
        hmask = lab == h_id
        x_tip = int(np.flatnonzero(hmask.any(axis=0))[-1]) + 1
        # another piece on H's rows between its tip and V: H is broken, so its tip is not real
        between = np.zeros_like(mask)
        between[max(0, hr0 - 5):min(h, hr1 + 5), x_tip:max(x_tip, int(vrun[0]) - 2)] = True
        others = [i for i in np.unique(lab[between & mask & ~hmask]) if i not in (0, v_id) and (lab == i).sum() >= 50]
        if others:
            return {**out, "why": "broken horizontal trace"}
        # H's centre line: median of its top/bottom midpoints over the first half of its length
        mids = []
        for x in range(5, max(6, x_tip // 2)):
            ys = np.flatnonzero(hmask[:, x])
            if len(ys):
                mids.append((ys[0] + ys[-1] + 1) / 2)
        yc = int(round(np.median(mids))) if mids else (hr0 + hr1) // 2
        xs = np.flatnonzero(hmask[yc])
        tip_x = xs[-1] + 1 if len(xs) else x_tip
        vxs = np.flatnonzero(lab[yc, tip_x:] == v_id)
        v_at = tip_x + vxs[0] if len(vxs) else float(np.median(v_left))
        gap = float(v_at - tip_x) * nm_per_px
    return {"ok": True, "why": "", "connected": bool(connected),
            "width": float(np.median(widths)) * nm_per_px, "gap": gap}
