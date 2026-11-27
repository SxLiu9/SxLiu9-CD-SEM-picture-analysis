"""Re-measure existing U-Net masks, recover raw metadata, then make spatial reports.

Reads the project data without changing it. Does not train or run a new U-Net.
Nested post-etch archives are opened using a temporary file inside the output.
"""

import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import cv2

import config
from file_io import file_sha256, write_csv
from metadata import assign_grid, parse_condition, read_image_conditions
from pairs import PAIR_COLUMNS, build_pairs, read_msr
from records import METRIC_COLUMNS, measure_pair

PRE_RUN = config.PRE_RUN_W1
POST_RUN = config.POST_RUN_W1


def metadata_from_zip(archive, kind, run):
    names = set(archive.namelist())
    rows = []
    for name in sorted(names):
        if "__MACOSX" in name or not name.endswith("-02MS.tif_cnd/cond.txt") or not name.startswith(run + "/"):
            continue
        image = Path(name).parent.name.removesuffix(".tif_cnd")
        if str(Path(name).parent).replace("\\", "/").removesuffix("_cnd") not in names:
            raise ValueError(f"Metadata has no matching TIFF: {name}")
        rows.append(parse_condition(archive.read(name).decode("utf-8", errors="replace"), kind, image))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=config.DATA_ROOT)
    parser.add_argument("-o", "--out", type=Path, default=config.ANALYZER / "output" / "w1_position")
    args = parser.parse_args()
    root = args.data_root.resolve()
    config.OUT = args.out.resolve()
    if config.OUT == root or root in config.OUT.parents:
        parser.error("Choose an output outside the project data directory.")
    pre_run = root / config.PRE_ETCH_FOLDER / PRE_RUN
    pre_zip = root / "TGAP_Part1.zip"
    post_zip = root / "TGAP.zip"
    masks_root = root / "reference" / "W1" / "masks"
    if not masks_root.is_dir():
        masks_root = root / "etch_W1" / "etch_W1" / "work" / "masks"
    use_pre_folder = pre_run.is_dir()
    needed = [pre_run if use_pre_folder else pre_zip, post_zip, masks_root]
    if absent := [str(p) for p in needed if not p.exists()]:
        parser.error("Missing reference inputs: " + ", ".join(absent))
    config.OUT.mkdir(parents=True, exist_ok=True)
    input_archives = [post_zip]
    if use_pre_folder:
        _, sites = read_image_conditions(pre_run, "pre")
    else:
        input_archives.insert(0, pre_zip)
        with zipfile.ZipFile(pre_zip) as archive:
            sites = metadata_from_zip(archive, "pre", PRE_RUN)
    with zipfile.ZipFile(post_zip) as outer:
        nested_name = f"TGAP/{POST_RUN}.zip"
        msr_name = f"TGAP/MSR file/{POST_RUN}.msr"
        with tempfile.SpooledTemporaryFile(max_size=32 * 1024**2, dir=config.OUT) as nested:
            with outer.open(nested_name) as stream:
                shutil.copyfileobj(stream, nested)
            nested.seek(0)
            with zipfile.ZipFile(nested) as archive:
                sites.extend(metadata_from_zip(archive, "post", POST_RUN))
        msr_bytes = outer.read(msr_name)
    assign_grid(sites)
    msr_path = config.out("work", POST_RUN + ".msr")
    msr_path.write_bytes(msr_bytes)
    pairs = build_pairs(sites, read_msr(msr_path))
    write_csv(config.out("work/sites.csv"), sites)
    write_csv(config.out("work/pairs.csv"), pairs, fieldnames=PAIR_COLUMNS)
    records = []
    mask_hash = hashlib.sha256()
    for pair in pairs:
        masks = {}
        for kind in ("pre", "post"):
            name = pair[kind + "_image"]
            if not name:
                continue
            path = masks_root / kind / (name + ".png")
            if not path.exists():
                raise FileNotFoundError(f"Archived prediction missing: {path}; rerun inference from raw images.")
            mask_hash.update(f"{kind}/{name}".encode())
            mask_hash.update(path.read_bytes())
            mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if mask is None or mask.shape != (512, 512):
                raise ValueError(f"Invalid archived prediction: {path}")
            masks[kind] = mask > 0
        records.append(measure_pair(pair, masks, "archived_unet_masks_remeasured"))
    write_csv(config.out("metrics.csv"), records, fieldnames=METRIC_COLUMNS)
    provenance = {"created_utc": datetime.now(timezone.utc).isoformat(),
                  "mode": "Re-measured archived U-Net predictions; no retraining or fresh inference",
                  "data_root": str(root), "mask_root": str(masks_root),
                  "mask_content_sha256": mask_hash.hexdigest(), "msr_sha256": hashlib.sha256(msr_bytes).hexdigest(),
                  "pre_metadata_source": str(pre_run if use_pre_folder else pre_zip),
                  "input_archives": {archive.name: {"bytes": archive.stat().st_size,
                                                    "mtime_ns": archive.stat().st_mtime_ns}
                                     for archive in input_archives},
                  "code_sha256": {p.name: file_sha256(p) for p in Path(__file__).parent.glob("*.py")},
                  "pixel_scales_nm": {k: sorted({s["nm_per_px"] for s in sites if s["kind"] == k})
                                      for k in ("pre", "post")},
                  "bootstrap_samples": config.BOOTSTRAP_SAMPLES, "bootstrap_seed": config.BOOTSTRAP_SEED}
    config.out("provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    import summarize
    import spatial
    summarize.main()
    spatial.main()
    print(f"Reference replay complete: {config.OUT}")


if __name__ == "__main__":
    main()
