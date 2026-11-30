"""Measure double or triple TGAP masks and compare pre/post CD-bias with Hitachi."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import cv2
import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import ANALYZER, DATA_ROOT, WAFERS
from file_io import file_sha256, read_csv, write_csv
from measure_dtgap import GAP_SIDES, measure_multitip
from metadata import assign_grid, parse_condition
from pairs import build_pairs

REFERENCE_FOLDERS = {"DTGAP": "02-DTGAP", "TTGAP": "03-TTGAP"}
REFERENCE_METRICS = ("width", "gap")
KINDS = {("0", "1"): "width", ("4", "22"): "gap"}
CURSOR_KIND = {"1": "width", "0": "gap"}
CURSOR = re.compile(r"^!Cursor_inf[ \t]+(.*)$", re.MULTILINE)


def coordinate(site):
    return site["chip"], site["cx"], site["cy"]


def measurements(structure):
    return ("width", *(f"gap_{side}" for side in GAP_SIDES[structure]), "gap_mean")


def cursor_value(path):
    text = path.read_text(encoding="utf-8", errors="replace")
    found = CURSOR.search(text)
    if not found:
        return None
    fields = next(csv.reader([found[1]]))
    if len(fields) < 15 or fields[10] not in CURSOR_KIND or not fields[14].endswith(" nm"):
        return None
    value = float(fields[14][:-3])
    if value <= 0:
        return None
    return CURSOR_KIND[fields[10]], value, text


def pre_references(run):
    at = defaultdict(set)
    for path in run.glob("*-01MS.jpg_cnd/cond.txt"):
        reading = cursor_value(path)
        if reading is not None:
            metric, value, text = reading
            site = parse_condition(text, "pre", path.parent.name)
            at[coordinate(site), metric].add(value)
    return at


def load_post_references(archive_path, structure="DTGAP"):
    folder = f"/post_etch/original/csv_postEtch_{REFERENCE_FOLDERS[structure]}/"
    by_run = {}
    with ZipFile(archive_path) as archive:
        for name in archive.namelist():
            if folder not in name or not name.endswith(".csv"):
                continue
            run = Path(name).stem
            if run in by_run:
                raise ValueError(f"Duplicate Hitachi export for {run}")
            reader = csv.DictReader(archive.read(name).decode("utf-8-sig").splitlines())
            coordinates, image_locations = defaultdict(dict), {}
            for row in reader:
                metric = KINDS.get((row["KindOfMesure"], row["OutData"]))
                filename = row["NAME"].strip()
                is_tiff = filename.lower().endswith("-02ms.tif")
                is_jpeg = filename.lower().endswith(("-01ms.jpeg", "-01ms.jpg"))
                if metric is None and not (structure == "TTGAP" and is_tiff):
                    continue
                location = tuple(int(row[k]) for k in
                                 ("ChipNumX", "ChipNumY", "OnChipCoordinateX", "OnChipCoordinateY"))
                record = coordinates[location]
                # TIFFs can identify the site even when the instrument could not report a gap.
                if metric and (structure == "DTGAP" or (metric == "width" and is_jpeg)
                               or (metric == "gap" and is_tiff)):
                    if metric in record:
                        raise ValueError(f"Duplicate {metric} at {location} in {run}")
                    number = row["CharValue"].strip()
                    record[metric] = float(number) / 10 if number not in {"*", ""} else None
                if is_tiff and (metric == "gap" or structure == "TTGAP"):
                    if filename in image_locations:
                        raise ValueError(f"Duplicate Hitachi TIFF name in {run}: {filename}")
                    image_locations[filename] = location
            by_run[run] = {image: (location, coordinates[location]) for image, location in image_locations.items()}
    return by_run


def image_sites(raw, out, inventory, post_references, structure="DTGAP"):
    sides = GAP_SIDES[structure]
    sites = []
    counters = defaultdict(Counter)
    pre = {run: pre_references(raw / "pre" / run) for run in {r["acquisition"] for r in inventory if r["stage"]=="pre"}}
    for row in inventory:
        stage, wafer, run = (row[k] for k in ("stage", "wafer", "acquisition"))
        tiff = raw / row["tiff"]
        cond = tiff.with_name(tiff.name + "_cnd") / "cond.txt"
        site = parse_condition(cond.read_text(encoding="utf-8", errors="replace"), stage, tiff.stem)
        mask = cv2.imread(str(out / row["mask"]), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != (512, 512):
            raise ValueError(f"Missing or invalid mask: {row['mask']}")
        values = dict.fromkeys(REFERENCE_METRICS)
        counts = counters[wafer, stage]
        counts["images"] += 1
        if stage == "pre":
            for metric in REFERENCE_METRICS:
                matches = pre[run].get((coordinate(site), metric), set())
                if len(matches) == 1:
                    values[metric] = next(iter(matches))
                elif len(matches) > 1:
                    counts[f"ambiguous_{metric}"] += 1
        else:
            location, reference = post_references[run].get(tiff.name, (None, {}))
            if location is not None:
                cx, cy, chip_x_nm, chip_y_nm = location
                if (site["chip"] != f"{cx},{cy}" or abs(site["cx"] - chip_x_nm/1000) > .501
                        or abs(site["cy"] - chip_y_nm/1000) > .501):
                    raise ValueError(f"Hitachi location mismatch for {run}/{tiff.name}")
                counts["matched_post_csv"] += 1
                values.update(reference)
        counts["width_available"] += values["width"] is not None
        counts["gap_available"] += values["gap"] is not None
        measure = measure_multitip(mask > 0, site["nm_per_px"], sides)
        counts["width_measurable"] += measure["width_nm"] is not None
        counts["expected_horizontal_bands"] += measure["n_horizontal_bands"] == len(sides)
        counts["expected_supported_bands"] += measure["n_supported_bands"] == len(sides)
        counts["all_gaps_open"] += measure["gap_mean_nm"] is not None
        counts["bridge_in_mask"] += any(measure[f"gap_{side}_status"] == "connected" for side in sides)
        sites.append({**row, **site, **measure, **{f"hitachi_{m}_nm": v for m, v in values.items()},
                      "hitachi_source": "January image cursor" if stage == "pre" else "March acquisition CSV"})
    number = "two" if len(sides) == 2 else "three"
    audit = [dict(wafer=w, stage=s, images=c["images"], matched_post_csv=c["matched_post_csv"],
                  width_available=c["width_available"], gap_available=c["gap_available"],
                  width_measurable=c["width_measurable"],
                  **{f"{number}_horizontal_bands": c["expected_horizontal_bands"],
                     f"{number}_supported_bands": c["expected_supported_bands"],
                     f"{number}_open_gaps": c["all_gaps_open"]},
                  bridge_in_mask=c["bridge_in_mask"],
                  ambiguous_width=c["ambiguous_width"], ambiguous_gap=c["ambiguous_gap"])
             for (w,s), c in sorted(counters.items())]
    return sites, audit


def usable_value(site, metric):
    value = site.get(f"{metric}_nm")
    return value if value is not None and value > 0 else None


def difference(after, before):
    return after - before if after is not None and before is not None else None


def pair_table(sites, structure="DTGAP"):
    rows = []
    for wafer in WAFERS:
        subset = [s for s in sites if s["wafer"] == wafer]
        assign_grid(subset)
        lookup = {(s["stage"], s["image"]): s for s in subset}
        for pair in build_pairs(subset, {}):
            row = {"wafer": wafer, **{k:v for k,v in pair.items() if not k.startswith("hitachi_")}}
            before = lookup["pre", pair["pre_image"]]
            after = lookup.get(("post", pair["post_image"]), {})
            for metric in measurements(structure):
                row[f"pre_{metric}_nm"] = before.get(f"{metric}_nm")
                row[f"post_{metric}_nm"] = after.get(f"{metric}_nm")
                row[f"cd_bias_{metric}_nm"] = difference(usable_value(after, metric), usable_value(before, metric))
            for side in GAP_SIDES[structure]:
                for stage, site in (("pre", before), ("post", after)):
                    row[f"{stage}_gap_{side}_status"] = site.get(f"gap_{side}_status", "")
            for metric in REFERENCE_METRICS:
                hitachi_pre = usable_value(before, f"hitachi_{metric}")
                hitachi_post = usable_value(after, f"hitachi_{metric}")
                hitachi_bias = difference(hitachi_post, hitachi_pre)
                row[f"hitachi_pre_{metric}_nm"] = hitachi_pre
                row[f"hitachi_post_{metric}_nm"] = hitachi_post
                row[f"hitachi_cd_bias_{metric}_nm"] = hitachi_bias
                key = "width" if metric == "width" else "gap_mean"
                row[f"cd_bias_error_{metric}_nm"] = difference(row[f"cd_bias_{key}_nm"], hitachi_bias)
            rows.append(row)
    return rows


def agreement_table(sites, pairs, structure="DTGAP"):
    paired_post = {(r["wafer"], r["post_image"]) for r in pairs if r["post_image"]}
    agreement = []
    for site in sites:
        gap_fields = [f"gap_{side}_{field}" for side in GAP_SIDES[structure] for field in ("nm", "status")]
        row = {k: site[k] for k in ("wafer", "stage", "acquisition", "chip", "grid_col", "grid_row",
                                     "image", "width_nm", "width_candidate_nm", "width_status", *gap_fields,
                                     "gap_mean_nm", "hitachi_width_nm", "hitachi_gap_nm", "hitachi_source")}
        row["in_paired_post"] = (site["wafer"], site["image"]) in paired_post if site["stage"] == "post" else ""
        row["width_error_nm"] = difference(usable_value(site, "width"), usable_value(site, "hitachi_width"))
        row["gap_error_nm"] = difference(usable_value(site, "gap_mean"), usable_value(site, "hitachi_gap"))
        agreement.append(row)
    return agreement


def stats(values):
    array = np.asarray([v for v in values if v is not None])
    if not len(array):
        return dict(n=0, mean_nm=None, sd_nm=None, mae_nm=None, rmse_nm=None)
    return dict(n=len(array), mean_nm=float(array.mean()), sd_nm=float(array.std(ddof=1)) if len(array)>1 else None,
                mae_nm=float(np.abs(array).mean()), rmse_nm=float(np.sqrt(np.square(array).mean())))


def summaries(pairs, agreement, structure="DTGAP"):
    bias, errors = [], []
    for wafer in ("all", *WAFERS):
        group = [r for r in pairs if wafer == "all" or wafer == r["wafer"]]
        valid_pairs = sum(r["pair_status"] == "matched" for r in group)
        for metric in measurements(structure):
            bias.append(dict(wafer=wafer, metric=metric, matched_pairs=valid_pairs,
                             **stats(r[f"cd_bias_{metric}_nm"] for r in group)))
        for metric in REFERENCE_METRICS:
            columns = [(stage, [r[f"{metric}_error_nm"] for r in agreement
                                if r["stage"]==stage and (wafer=="all" or r["wafer"]==wafer)])
                       for stage in ("pre", "post")]
            columns.append(("post_paired", [r[f"{metric}_error_nm"] for r in agreement
                                            if r["in_paired_post"] is True
                                            and (wafer == "all" or r["wafer"] == wafer)]))
            columns.append(("cd_bias", [r[f"cd_bias_error_{metric}_nm"] for r in group]))
            for scope, differences in columns:
                errors.append(dict(wafer=wafer, scope=scope, metric=metric, **stats(differences)))
    return bias, errors


def preview(raw, out, sites, structure="DTGAP"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sides = GAP_SIDES[structure]
    rows = []
    for wafer in ("W1", "W5", "W9"):
        for index, stage in enumerate(("pre", "post")):
            group = [s for s in sites if s["wafer"] == wafer and s["stage"] == stage]
            open_gaps = [s for s in group if s["gap_mean_nm"] is not None]
            group = open_gaps or group
            if group:
                rows.append((index, group[len(group)//2]))
        flagged = [s for s in sites if s["wafer"] == wafer and s["stage"] == "pre"
                   and s["n_supported_bands"] != len(sides) and s["hitachi_gap_nm"] is not None]
        if flagged:
            rows.append((2, flagged[len(flagged)//2]))
    if not rows:
        return
    fig, axes = plt.subplots(3, 3, figsize=(10, 10), layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for index, site in rows:
        i = ("W1", "W5", "W9").index(site["wafer"])
        ax = axes[index, i]
        image = tifffile.imread(raw / site["tiff"])
        mask = cv2.imread(str(out/site["mask"]), cv2.IMREAD_GRAYSCALE) > 0
        ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        if mask.any() and not mask.all():
            ax.contour(mask, [.5], colors=["#ffba55"], linewidths=.65)
        if index < 2 and site["gap_mean_nm"] is not None:
            detail = "  ".join(f"{side.title()} {site[f'gap_{side}_nm']:.1f}" for side in sides) + " nm"
        else:
            detail = f"{site['n_supported_bands']} trace bands reach midfield"
        ax.set_title(f"{site['wafer']}  {site['stage']}  {site['image']}\n{detail}", fontsize=9)
    fig.suptitle(f"{structure} test images and global U-Net contours", fontsize=13)
    fig.savefig(out / "segmentation_examples.png", dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structure", choices=GAP_SIDES, default="DTGAP")
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--hitachi-archive", type=Path,
                        default=ANALYZER.parent / "TGAP_Experiment/cleanroomFiltering_erl75-main.zip")
    args = parser.parse_args()
    raw = args.raw or DATA_ROOT / f"{args.structure}_extracted"
    out = args.out or ANALYZER / "output" / f"{args.structure.lower()}_global"
    sides = GAP_SIDES[args.structure]
    cv2.setNumThreads(1)
    inventory = read_csv(out / "images.csv")
    post_ref = load_post_references(args.hitachi_archive, args.structure)
    sites, audit = image_sites(raw, out, inventory, post_ref, args.structure)
    pairs = pair_table(sites, args.structure)
    agreement = agreement_table(sites, pairs, args.structure)
    bias, errors = summaries(pairs, agreement, args.structure)
    for name, rows in (("image_measurements", sites), ("cd_bias_by_site", pairs), ("cd_bias_summary", bias),
                       ("hitachi_comparison", agreement), ("hitachi_summary", errors), ("hitachi_reference_audit", audit)):
        write_csv(out / f"{name}.csv", rows)
    provenance = dict(
        post_reference_archive=str(args.hitachi_archive.resolve()),
        post_reference_sha256=file_sha256(args.hitachi_archive),
        post_reference_units="Hitachi CharValue in tenths of a nanometre",
        pre_reference="Numeric Jan20 Hitachi !Cursor_inf on -01MS JPEG condition files, matched by chip and chip coordinates",
        vertical_width="Median of vertical trace row widths outside tip bands and rounded ends. "
                       "Exclude foreground with length-to-width aspect ratio of 2 or less.",
        tip_gap="Horizontal separation at each trace centreline, in original image y order. "
                f"All {len(sides)} arms must reach halfway from the left image edge to the vertical trace.",
        hitachi_gap_comparison=f"Mean of the {len(sides)} individually open model gaps compared with one Hitachi "
                                "value per site. The Hitachi gap aggregation was unavailable.",
        bias="Post minus pre. Tip-gap differences require the same identified tip to be open at both stages.",
    )
    (out / "measurement_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    preview(raw, out, sites, args.structure)
    print("Pair status:", dict(Counter(p["pair_status"] for p in pairs)), flush=True)
    for row in errors:
        if row["wafer"] == "all":
            print(row, flush=True)


if __name__ == "__main__":
    main()
