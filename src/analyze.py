"""Step 4: segments every pre/post pair with the U-Net and measures Width and Gap on both masks.

Writes to OUT:
  work/masks/{pre,post}/<image>.png  U-Net footprint masks
  metrics.csv                      one row per site: pre and post Width and Gap, their changes, Hitachi's values
  check/chip_<chip>.png            per site: pre + outline (green) | post + outline (magenta)
  check/seg_*.png                  classical (green) vs U-Net (magenta) masks: on the images whose classical
                                   mask failed QC, and on the held-out chip
"""

import cv2
import numpy as np
import tifffile

import config
import unet
from file_io import write_csv
from labels import read_qc, trace_widths
from pairs import read_pairs
from records import METRIC_COLUMNS, measure_pair

GREEN, MAGENTA = (0, 255, 0), (255, 0, 255)


def outlines(img, masks_colors):
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    for m, color in masks_colors:
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, cnts, -1, color, 1)
    return rgb


def labelled(tile, text):
    tile = cv2.copyMakeBorder(tile, 16, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(tile, text, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
    return tile


def grid(tiles, ncols):
    rows = [np.hstack(tiles[i:i + ncols]) for i in range(0, len(tiles), ncols)]
    width = max(r.shape[1] for r in rows)
    return np.vstack([np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0)), constant_values=255) for r in rows])


def save_rgb(path, rgb):
    cv2.imwrite(str(config.out(path)), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def site_record(model, r: dict) -> tuple[dict, dict, dict]:
    """Masks and Width/Gap of one pre/post pair."""
    imgs, masks = {}, {}
    for kind in ("pre", "post"):
        name = r[f"{kind}_image"]
        if not name:
            continue
        img = tifffile.imread(config.image(kind, name))
        mask = unet.predict(model, img)
        cv2.imwrite(str(config.out("work/masks", kind, f"{name}.png")), mask.astype(np.uint8) * 255)
        imgs[kind], masks[kind] = img, mask
    return measure_pair(r, masks), imgs, masks


def qa_sheets(pairs: list[dict]) -> None:
    """Classical vs U-Net masks where the classical mask failed QC, and on the held-out chip."""
    pairs = [r for r in pairs if r["post_image"]]
    in_pairs = {("pre", r["pre_image"]) for r in pairs} | {("post", r["post_image"]) for r in pairs}
    rejected = [(r["kind"], r["image"]) for r in read_qc() if r["ok"] != "True" and (r["kind"], r["image"]) in in_pairs]
    holdout = [(k, r[f"{k}_image"]) for r in pairs if r["chip"] == config.HOLDOUT_CHIP for k in ("pre", "post")][::3]
    for tag, items in (("classical_rejects", rejected), ("holdout_chip", holdout)):
        tiles, passed = [], 0
        for kind, name in items:
            img = tifffile.imread(config.image(kind, name))
            label = cv2.imread(str(config.OUT / "work/labels" / kind / f"{name}.png"), cv2.IMREAD_GRAYSCALE) > 0
            mask = cv2.imread(str(config.OUT / "work/masks" / kind / f"{name}.png"), cv2.IMREAD_GRAYSCALE) > 0
            ok = trace_widths(mask)["ok"]
            passed += ok
            iou = (label & mask).sum() / max((label | mask).sum(), 1)
            tile = cv2.resize(outlines(img, [(label, GREEN), (mask, MAGENTA)]), (220, 220), interpolation=cv2.INTER_AREA)
            tiles.append(labelled(tile, f"{kind} {name[:9]} QC {'pass' if ok else 'FAIL'} IoU {iou:.2f}"))
        if tiles:
            save_rgb(f"check/seg_{tag}.png", grid(tiles, 6))
        print(f"analyze: {tag}: {len(items)} images, U-Net mask passes QC on {passed}")


def main() -> None:
    model, ck = unet.load()
    pairs = read_pairs()
    rows, tiles = [], {}
    for i, r in enumerate(pairs):
        rec, imgs, masks = site_record(model, r)
        rows.append(rec)
        if len(imgs) != 2:
            continue
        two = [outlines(imgs["pre"], [(masks["pre"], GREEN)]), outlines(imgs["post"], [(masks["post"], MAGENTA)])]
        tile = np.hstack([cv2.resize(t, (200, 200), interpolation=cv2.INTER_AREA) for t in two])
        text = f"col {r['grid_col']} row {r['grid_row']} {r['pre_image'][:9]}|{r['post_image'][:9]}"
        tiles.setdefault(r["chip"], []).append(((int(r["grid_row"]), int(r["grid_col"])), labelled(tile, text)))
        if (i + 1) % 60 == 0:
            print(f"analyze: {i + 1}/{len(pairs)} structures", flush=True)

    write_csv(config.out("metrics.csv"), rows, fieldnames=METRIC_COLUMNS, encoding=None)
    for chip, items in tiles.items():
        save_rgb(f"check/chip_{chip.replace(',', '_')}.png", grid([t for _, t in sorted(items, key=lambda x: x[0])], 6))
    print(f"analyze: U-Net from step {ck['step']}; {len(rows)} structures; measurable pre "
          f"{sum(r['pre_ok'] for r in rows)}, post {sum(r['post_ok'] for r in rows)}")
    qa_sheets(pairs)
