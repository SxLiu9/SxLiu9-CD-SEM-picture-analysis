"""Prepare W1-W9 images and automatic masks for the pilot or full training."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config
from file_io import write_csv
from labels import segment, trace_widths
from metadata import assign_grid, parse_condition, read_image_conditions
from pairs import build_pairs, read_msr


def find_pre_runs(data_root, pre_root=None):
    consolidated = data_root / config.PRE_ETCH_FOLDER
    roots = [pre_root or consolidated]
    if pre_root is None and not consolidated.exists():
        roots = [data_root / "TGAP_Part1", data_root / "TGAP_Part2"]
    runs = {}
    for root in roots:
        for path in root.iterdir():
            if path.is_dir() and (match := re.search(r"_(W[1-9])$", path.name)):
                wafer = match.group(1)
                if wafer in runs:
                    raise ValueError(f"Multiple pre-etch runs for {wafer}: {runs[wafer]} and {path}")
                runs[wafer] = path
    missing = set(config.WAFERS) - runs.keys()
    if missing:
        raise ValueError(f"Missing pre-etch runs in {', '.join(map(str, roots))}: {', '.join(sorted(missing))}")
    return runs


def post_sites(archive, run):
    prefix = f"{run}/"
    names = {n for n in archive.namelist() if n.startswith(prefix) and n.endswith("-02MS.tif")}
    entries = {}
    sites = []
    archive_names = set(archive.namelist())
    for path in sorted(names):
        cond = f"{path}_cnd/cond.txt"
        if cond in archive_names:
            name = Path(path).stem
            entries[name] = path
            sites.append(parse_condition(archive.read(cond).decode(errors="replace"), "post", name))
    return len(names), sites, entries


def sample_pairs(pairs, per_chip, rng):
    selected = []
    for chip in sorted({r["chip"] for r in pairs}):
        matches = [r for r in pairs if r["chip"] == chip and r["pair_status"] == "matched"]
        indices = rng.choice(len(matches), min(per_chip, len(matches)), replace=False)
        selected.extend(matches[i] for i in sorted(indices))
    return selected


def label(job):
    path, kind, payload = job
    image = tifffile.imread(BytesIO(payload))
    if image.shape != (512, 512) or image.dtype != np.uint8:
        raise ValueError(f"Unexpected image format for {path}: {image.shape}, {image.dtype}")
    mask = segment(image, kind).astype(np.uint8)
    qc = trace_widths(mask > 0)
    np.savez(path, image=image, mask=mask)
    return qc["ok"], qc["why"]


def image_rows(wafer, split, sites, hitachi):
    for site in sites:
        kind, name = site["kind"], site["image"]
        path = Path("samples") / wafer / kind / f"{name}.npz"
        reference = hitachi.get(name, {}) if kind == "post" else {}
        yield dict(wafer=wafer, split=split, kind=kind, chip=site["chip"],
                   grid_col=site["grid_col"], grid_row=site["grid_row"], image=name,
                   file=path.as_posix(), nm_per_px=site["nm_per_px"],
                   hitachi_width=reference.get("hitachi_width", ""), hitachi_gap=reference.get("hitachi_gap", ""))


def make_labels(rows, out, folder, archive, post_paths, executor):
    for start in range(0, len(rows), 32):
        block = rows[start:start + 32]
        jobs = []
        for row in block:
            kind, name = row["kind"], row["image"]
            path = out / row["file"]
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = ((folder / f"{name}.tif").read_bytes() if kind == "pre"
                       else archive.read(post_paths[name]))
            jobs.append((path, kind, payload))
        for row, (ok, reason) in zip(block, executor.map(label, jobs), strict=True):
            row.update(label_ok=ok, label_reason=reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=config.DATA_ROOT,
                        help="Directory containing TGAP.zip and the consolidated pre-etch folder")
    parser.add_argument("--pre-root", type=Path, help="Override the directory containing W1-W9 pre-etch runs")
    parser.add_argument("--out", type=Path, help="Override the full or pilot directory under data/prepared")
    parser.add_argument("--all-images", action="store_true", help="Prepare every indexed image on all nine wafers for training")
    parser.add_argument("--train-per-chip", type=int, default=12)
    parser.add_argument("--test-per-chip", type=int, default=12)
    args = parser.parse_args()
    data = args.data_root.resolve()
    default_out = config.PREPARED_FULL if args.all_images else config.PREPARED_PILOT
    out = (args.out or default_out).resolve()
    prepared_root = (data / "prepared").resolve()
    if data in (out, *out.parents) and prepared_root not in (out, *out.parents):
        parser.error("Choose an output under data/prepared or outside the raw data directory.")
    if args.pre_root and (pre_root := args.pre_root.resolve()) in (out, *out.parents):
        parser.error(f"Choose an output directory outside the pre-etch data at {pre_root}.")
    cv2.setNumThreads(1)
    pre_runs = find_pre_runs(data, args.pre_root.resolve() if args.pre_root else None)
    out.mkdir(parents=True, exist_ok=True)
    audit, manifest = [], []
    rng = np.random.default_rng(42)
    with (ZipFile(data / "TGAP.zip") as outer, ThreadPoolExecutor(max_workers=6) as executor,
          TemporaryDirectory(prefix=".prepare-", dir=out) as temporary):
        cache = Path(temporary)
        post_runs = {f"W{m.group(1)}": Path(n).stem for n in outer.namelist()
                     if n.startswith("TGAP/") and (m := re.search(r"_W([1-9])(?:P1)?\.zip$", n))}
        for wafer in config.WAFERS:
            folder, run = pre_runs[wafer], post_runs[wafer]
            n_pre, pre = read_image_conditions(folder, "pre")
            archived = f"TGAP/{run}.zip"
            # The input archive is authoritative. Cache one nested archive at a time.
            zipped = cache / f"{run}.zip"
            with outer.open(archived) as source, zipped.open("wb") as target:
                shutil.copyfileobj(source, target, length=4 * 1024 * 1024)
            msr_path = cache / f"{run}.msr"
            msr_path.write_bytes(outer.read(f"TGAP/MSR file/{run}.msr"))
            with ZipFile(zipped) as archive:
                n_post, post, post_paths = post_sites(archive, run)
                assign_grid(pre + post)
                hitachi = read_msr(msr_path)
                pairs = build_pairs(pre + post, hitachi)
                write_csv(out / "pairs" / f"{wafer}.csv", pairs)
                split = "test" if not args.all_images and wafer in config.PILOT_TEST_WAFERS else "train"
                selected = []
                sites = pre + post
                if not args.all_images:
                    count = args.test_per_chip if split == "test" else args.train_per_chip
                    selected = sample_pairs(pairs, count, rng)
                    by_image = {(s["kind"], s["image"]): s for s in sites}
                    sites = [by_image[kind, row[f"{kind}_image"]] for row in selected for kind in ("pre", "post")]
                rows = list(image_rows(wafer, split, sites, hitachi))
                make_labels(rows, out, folder, archive, post_paths, executor)
                manifest.extend(rows)
                values = dict(wafer=wafer, split=split, pre_run=folder.name, post_run=run,
                              pre_tiff=n_pre, post_tiff=n_post, pre_with_metadata=len(pre),
                              post_with_metadata=len(post), pre_chips=len({s['chip'] for s in pre}),
                              paired_sites=sum(r["pair_status"] == "matched" for r in pairs),
                              missing_post=sum(r["pair_status"] == "missing_post" for r in pairs),
                              ambiguous_post=sum(r["pair_status"] == "ambiguous_post" for r in pairs),
                              paired_hitachi_width=sum(r["pair_status"] == "matched" and r["hitachi_width"] != "" for r in pairs),
                              sampled_pairs=len(selected) if not args.all_images else "",
                              prepared_pre=sum(r["kind"] == "pre" for r in rows),
                              prepared_post=sum(r["kind"] == "post" for r in rows),
                              pre_label_qc_pass=sum(r["kind"] == "pre" and r["label_ok"] for r in rows),
                              post_label_qc_pass=sum(r["kind"] == "post" and r["label_ok"] for r in rows))
                audit.append(values)
                print(wafer, f"{len(pre)}/{len(post)} indexed pre/post, {values['paired_sites']} matched, "
                      f"{values['pre_label_qc_pass']}/{values['post_label_qc_pass']} pre/post labels pass QC "
                      f"from {values['prepared_pre']}/{values['prepared_post']} prepared images", flush=True)
                write_csv(out / "data_audit.csv", audit)
                write_csv(out / "samples.csv", manifest)
            zipped.unlink()
            msr_path.unlink()


if __name__ == "__main__":
    main()
