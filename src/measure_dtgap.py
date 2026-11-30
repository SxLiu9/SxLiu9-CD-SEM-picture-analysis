"""Measure a shared vertical line and separate horizontal tips in a TGAP mask."""

import cv2
import numpy as np


GAP_SIDES = {"DTGAP": ("upper", "lower"), "TTGAP": ("upper", "middle", "lower")}


def runs(indices):
    if not len(indices):
        return []
    return np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)


def local_gap(mask, band, lane, vertical_x):
    """Measure the open gap near one trace centreline, or flag a bridge in its lane."""
    start, stop = lane
    _, components = cv2.connectedComponents(mask[start:stop].astype(np.uint8), connectivity=8)
    left_labels = components[band - start, 1:12]
    counts = np.bincount(left_labels.ravel())
    if len(counts) < 2:
        return None, "missing horizontal trace"
    horizontal = counts[1:].argmax() + 1
    if np.any(components[:, vertical_x] == horizontal):
        return 0.0, "connected"

    center = np.median(band)
    rows = band[np.abs(band - center) <= max(2, len(band) * .2)]
    gaps = []
    for y in rows:
        sy = y - start
        right_label = components[sy, vertical_x]
        if not right_label:
            continue
        left = np.flatnonzero(components[sy, :vertical_x] == horizontal)
        right = np.flatnonzero(components[sy, :vertical_x+1] == right_label)
        if not len(left) or not len(right) or not vertical_x // 2 <= left[-1] < right[0]:
            continue
        between = components[sy, left[-1]+1:right[0]]
        if np.any(between):
            continue
        gaps.append(right[0] - left[-1] - 1)
    if len(gaps) < 3:
        return None, "no clean centreline"
    return float(np.median(gaps)), "open"


def measure_dtgap(mask, nm_per_px):
    """Return vertical linewidth and separate upper/lower tip gaps in nm."""
    return measure_multitip(mask, nm_per_px, GAP_SIDES["DTGAP"])


def measure_multitip(mask, nm_per_px, sides):
    """Measure each horizontal tip in its own lane, in top-to-bottom order."""
    mask = np.asarray(mask, dtype=bool)
    height, width = mask.shape
    result = dict(width_nm=None, width_candidate_nm=None, width_status="missing vertical trace")
    gap_statuses = [f"gap_{side}_status" for side in sides]
    for side, status in zip(sides, gap_statuses, strict=True):
        result.update({f"gap_{side}_nm": None, status: "missing vertical trace"})
    result.update(gap_mean_nm=None, n_horizontal_bands=0, n_supported_bands=0)
    bands = [run for run in runs(np.flatnonzero(mask[:, 1:12].mean(axis=1) >= .5)) if len(run) >= 8]
    result["n_horizontal_bands"] = len(bands)
    vertical_fill = mask[:, width//2:].sum(axis=0)
    strongest = vertical_fill.max()
    if strongest < .35 * height:
        return result
    columns = runs(np.flatnonzero(vertical_fill > .5 * strongest))
    vertical = max(columns, key=lambda cols: vertical_fill[cols].sum()) + width // 2
    vertical_x = int(vertical[len(vertical)//2])
    # Edge fragments can look like an extra arm at x=1. An arm must extend
    # into the field of view toward the vertical line.
    halfway = vertical_x // 2
    bands = [band for band in bands if mask[band, halfway-4:halfway+5].mean() >= .5]
    result["n_supported_bands"] = len(bands)
    vrows = np.flatnonzero(mask[:, vertical_x])
    margin = round(.12 * (vrows[-1] - vrows[0]))
    blocked = np.zeros(height, dtype=bool)
    for band in bands:
        blocked[max(0, band[0]-5):min(height, band[-1]+6)] = True
    widths = []
    for row in vrows:
        if blocked[row] or not (vrows[0] + margin <= row <= vrows[-1] - margin):
            continue
        left = np.flatnonzero(~mask[row, :vertical_x])
        right = np.flatnonzero(~mask[row, vertical_x+1:])
        if len(left) and len(right):
            widths.append(vertical_x + right[0] - left[-1])
    if len(widths) >= 30:
        width_px = float(np.median(widths))
        result["width_candidate_nm"] = width_px * nm_per_px
        if width_px * 2 >= vrows[-1] - vrows[0] + 1:
            result["width_status"] = "vertical foreground too broad"
            result.update(dict.fromkeys(gap_statuses, "vertical trace could not be isolated"))
            return result
        result.update(width_nm=result["width_candidate_nm"], width_status="measured")
    else:
        result["width_status"] = "vertical trace too short outside tip rows"

    if len(bands) != len(sides):
        number = "two" if len(sides) == 2 else "three"
        result.update(dict.fromkeys(gap_statuses, f"expected {number} supported horizontal traces"))
        return result
    bounds = [0, *((top[-1] + bottom[0] + 1) // 2 for top, bottom in zip(bands, bands[1:])), height]
    gaps = []
    lanes = zip(bounds[:-1], bounds[1:], strict=True)
    for name, band, lane in zip(sides, bands, lanes, strict=True):
        gap, status = local_gap(mask, band, lane, vertical_x)
        result[f"gap_{name}_nm"] = gap * nm_per_px if gap is not None else None
        result[f"gap_{name}_status"] = status
        gaps.append(gap)
    if all(gap is not None and gap > 0 for gap in gaps):
        result["gap_mean_nm"] = float(np.mean(gaps)) * nm_per_px
    return result
