"""SEM metadata parsing and traceable pre/post coordinates (all coordinates in um).

Wafer coordinates are acquisition coordinates, not coordinates relative to a known
wafer centre. Reloading can change the acquisition frame; spatial analysis uses pre.
"""

import math
import re
from collections import defaultdict

import config

NUMBER = r"[-+]?\d+(?:\.\d+)?"
SITE_COLUMNS = ["kind", "image", "chip", "cx", "cy", "wafer_x_um", "wafer_y_um",
                "nm_per_px", "grid_col", "grid_row"]
POSITION_COLUMNS = [f"{kind}_{field}" for kind in ("pre", "post")
                    for field in ("chip_x_um", "chip_y_um", "wafer_x_um", "wafer_y_um", "nm_per_px")]


def grid_cell(row):
    return int(row["grid_col"]), int(row["grid_row"])


def site_key(row):
    return row["chip"], *grid_cell(row)


def parse_condition(text, kind, image):
    def required(pattern, label):
        match = re.search(pattern, text, re.MULTILINE)
        if not match:
            raise ValueError(f"{kind}/{image}: missing or invalid {label}")
        return match

    chip = required(r"^Chip_number\s+(\S+)", "Chip_number").group(1)
    xy = required(rf"^Chip_coordinate\s+({NUMBER})\s+um,\s*({NUMBER})\s+um", "Chip_coordinate")
    field = required(rf"^Field_Size\s+({NUMBER})\s+um,\s*({NUMBER})\s+um", "Field_Size")
    pixels = required(r"^Pixel\s+(\d+),\s*(\d+)", "Pixel")
    sx, sy = [float(v) * 1000 / int(n) for v, n in zip(field.groups(), pixels.groups())]
    if min(sx, sy) <= 0 or not math.isclose(sx, sy, rel_tol=1e-5):
        raise ValueError(f"{kind}/{image}: unsupported non-square pixel calibration {sx}, {sy}")
    wafer = re.search(rf"^Wafer_coordinate\s+({NUMBER})\s+um,\s*({NUMBER})\s+um", text, re.MULTILINE)
    return {"kind": kind, "image": image, "chip": chip,
            "cx": float(xy.group(1)), "cy": float(xy.group(2)),
            "wafer_x_um": float(wafer.group(1)) if wafer else "",
            "wafer_y_um": float(wafer.group(2)) if wafer else "", "nm_per_px": sx}


def read_image_conditions(folder, kind):
    images = sorted(folder.glob("*-02MS.tif"))
    sites = []
    for image in images:
        condition = folder / f"{image.name}_cnd" / "cond.txt"
        if condition.exists():
            sites.append(parse_condition(condition.read_text(errors="replace"), kind, image.stem))
    return len(images), sites


def assign_grid(sites):
    """Infer 1-based grid independently per acquisition; reject off-grid metadata."""
    runs = defaultdict(list)
    for site in sites:
        runs[site["kind"]].append(site)
    for kind in ("pre", "post"):
        run = runs[kind]
        if not run:
            raise ValueError(f"No {kind} -02MS image metadata found; check the input directory/archive.")
        x0, y0 = min(s["cx"] for s in run), min(s["cy"] for s in run)
        for site in run:
            for axis, origin, field in (("cx", x0, "grid_col"), ("cy", y0, "grid_row")):
                offset = (site[axis] - origin) / config.CELL_PITCH_UM
                index = round(offset)
                if abs(offset - index) * config.CELL_PITCH_UM > config.GRID_TOLERANCE_UM + 1e-7 or index + 1 not in config.GRID:
                    raise ValueError(f"{kind}/{site['image']}: {axis} is outside the expected 6x6 grid")
                site[field] = index + 1
    return sites


def pair_positions(pre, post=None):
    out = {}
    for kind, site in (("pre", pre), ("post", post)):
        for target, source in (("chip_x_um", "cx"), ("chip_y_um", "cy"),
                               ("wafer_x_um", "wafer_x_um"), ("wafer_y_um", "wafer_y_um"),
                               ("nm_per_px", "nm_per_px")):
            out[f"{kind}_{target}"] = site.get(source, "") if site else ""
    return out
