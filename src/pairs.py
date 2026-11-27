"""Step 1: indexes the images by structure, then pairs each pre-etch structure with its post-etch image and
Hitachi's results.

A structure is (chip, grid_col, grid_row): the chip number and the cell on the chip's 6x6 grid of test
structures, read from each image's cond.txt (chip coordinates in um, 50 um pitch). Columns and rows are
numbered 1-6 from the run's smallest coordinate.

Pairs are matched by structure, not by file name: in these two runs the same file name names different
structures. Hitachi's Width and Gap come from the post-etch .msr file.

Writes OUT/work/sites.csv (every image's site) and OUT/work/pairs.csv.
"""

import re
from collections import defaultdict

import config
from file_io import read_csv, write_csv
from metadata import SITE_COLUMNS, POSITION_COLUMNS, assign_grid, pair_positions, parse_condition, site_key

PAIR_COLUMNS = ["chip", "grid_col", "grid_row", "pre_image", "post_image", "pair_status",
                *POSITION_COLUMNS, "hitachi_width", "hitachi_gap"]


def index_sites() -> list[dict]:
    """Every -02MS.tif of both runs with its chip, chip coordinate (um) and grid cell (grid_col, grid_row)."""
    sites = []
    for kind, folder in config.IMAGES.items():
        for cond in sorted(folder.glob("*-02MS.tif_cnd/cond.txt")):
            name = cond.parent.name[: -len(".tif_cnd")]
            if not config.image(kind, name).exists():
                continue
            text = cond.read_text(errors="replace")
            sites.append(parse_condition(text, kind, name))
    assign_grid(sites)
    write_csv(config.out("work/sites.csv"), sites, fieldnames=SITE_COLUMNS, encoding=None)
    return [{k: str(v) for k, v in s.items()} for s in sites]


def read_sites() -> list[dict]:
    return read_csv(config.OUT / "work/sites.csv", encoding=None)


def read_msr(path) -> dict[str, dict]:
    """Post-etch image name -> Hitachi Width (line width, Mean') and Gap.

    Each site has a width point (on its -01MS image) and a gap point (on its -02MS image) at the same chip
    coordinate. A result header's last field is the value in 0.1 nm (1883.0 -> 188.3 nm in Results.xlsx).
    """
    text = path.read_text(errors="replace")
    width_at, gap_at = {}, {}
    for b in re.split(r"\n\s*\$result ", text)[1:]:
        head = b.split("\n", 1)[0].split()
        key, value = (head[3], head[4]), head[-1]
        kind = re.search(r"Measurement\s*:\s*(\w+)", b)
        kind = kind.group(1) if kind else ""
        if kind == "Width":
            mean = re.search(r":\s*Mean'\s*:\s*([\d.]+) nm", b)
            width_at[key] = float(mean.group(1)) if mean else ""
        elif kind == "Gap":
            tif = next((i for i in re.findall(r"&mp_image_name \d+ (\S+)", b) if i.endswith("-02MS.tif")), None)
            if tif:
                gap_at[key] = (tif[:-4], "" if value == "*" else float(value) / 10)
    return {name: {"hitachi_width": width_at.get(key, ""), "hitachi_gap": gap} for key, (name, gap) in gap_at.items()}


def build_pairs(sites, hitachi):
    post_at = defaultdict(list)
    for s in sites:
        if s["kind"] == "post":
            post_at[site_key(s)].append(s)

    rows = []
    for s in sorted((s for s in sites if s["kind"] == "pre"),
                    key=lambda s: (s["chip"], int(s["grid_row"]), int(s["grid_col"]))):
        match = post_at.get(site_key(s), [])
        post = match[0] if len(match) == 1 else None
        post_name = post["image"] if post else ""
        rows.append({"chip": s["chip"], "grid_col": int(s["grid_col"]), "grid_row": int(s["grid_row"]),
                     "pre_image": s["image"], "post_image": post_name,
                     "pair_status": "matched" if post else ("ambiguous_post" if match else "missing_post"),
                     **pair_positions(s, post),
                     "hitachi_width": hitachi.get(post_name, {}).get("hitachi_width", ""),
                     "hitachi_gap": hitachi.get(post_name, {}).get("hitachi_gap", "")})
    identities = [site_key(r) for r in rows]
    if len(identities) != len(set(identities)):
        raise ValueError("Duplicate pre-etch chip/grid identities; pairing is not unique.")
    return rows


def main() -> None:
    sites = index_sites()
    rows = build_pairs(sites, read_msr(config.POST_MSR))
    write_csv(config.out("work/pairs.csv"), rows, fieldnames=PAIR_COLUMNS, encoding=None)
    print(f"pairs: images pre {sum(s['kind'] == 'pre' for s in sites)}, post {sum(s['kind'] == 'post' for s in sites)}; "
          f"{sum(bool(r['post_image']) for r in rows)}/{len(rows)} paired; Hitachi values for "
          f"{sum(r.get('hitachi_width', '') != '' for r in rows)} structures")


def read_pairs() -> list[dict]:
    return read_csv(config.OUT / "work/pairs.csv", encoding=None)
