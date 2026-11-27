"""Shared measurement path for fresh predictions and replay of archived U-Net masks."""

from measure import measure
from metadata import POSITION_COLUMNS

METRIC_COLUMNS = ["chip", "grid_col", "grid_row", "pre_image", "post_image", "pair_status",
                  *POSITION_COLUMNS, "measurement_source",
                  "pre_ok", "pre_why", "pre_connected", "post_ok", "post_why", "post_connected",
                  "pre_width", "post_width", "d_width", "hitachi_width",
                  "pre_gap", "post_gap", "d_gap", "hitachi_gap"]


def measure_pair(pair, masks, source="live_unet"):
    rec = {key: pair.get(key, "") for key in METRIC_COLUMNS}
    rec["measurement_source"] = source
    for kind in ("pre", "post"):
        if kind not in masks:
            rec.update({f"{kind}_ok": False, f"{kind}_why": "missing image or mask"})
            continue
        scale = float(pair[f"{kind}_nm_per_px"])
        if scale <= 0:
            raise ValueError(f"Invalid pixel calibration for {pair.get(kind + '_image')}")
        rec.update({f"{kind}_{k}": v for k, v in measure(masks[kind], scale).items()})
    if rec["pre_ok"] and rec["post_ok"]:
        rec["d_width"] = rec["post_width"] - rec["pre_width"]
        rec["d_gap"] = rec["post_gap"] - rec["pre_gap"]
    return rec
