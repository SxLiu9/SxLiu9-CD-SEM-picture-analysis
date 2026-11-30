"""Extract double or triple TGAP acquisitions and segment TIFFs with the saved U-Net."""

import argparse
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import sys
from tempfile import TemporaryFile
import time
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import ANALYZER, DATA_ROOT
from file_io import file_sha256, read_csv, write_csv
from metadata import assign_grid, read_image_conditions
from pairs import build_pairs

STAGES = ("pre", "post")
ACQUISITION = {
    "DTGAP": re.compile(r"\d{8}_\d{6}_02-DTGAP_[^/]+_(W[1-9])$"),
    "TTGAP": re.compile(r"\d{8}_\d{6}_03-TTGAP_[^/]+_(W[1-9])$"),
}
ARCHIVES = {
    "DTGAP": {"pre": "DTGAP_Preetch.zip", "post": "DTGAP.zip"},
    "TTGAP": {"pre": "TTGAP_PreEtch.zip", "post": "TTGAP_PostEtch.zip"},
}


def extract(data, raw, structure="DTGAP"):
    """Extract the payloads below each acquisition directory and record source hashes."""
    archives = ARCHIVES[structure]
    acquisition = ACQUISITION[structure]
    sources = {stage: file_sha256(data / name) for stage, name in archives.items()}
    marker = raw / "sources.json"
    if marker.is_file():
        if json.loads(marker.read_text(encoding="utf-8")) != sources:
            raise ValueError(f"Source archives changed. Choose a new extraction directory instead of {raw}.")
        return
    raw.mkdir(parents=True, exist_ok=True)
    for stage, name in archives.items():
        with ZipFile(data / name) as outer:
            nested_members = [item for item in outer.infolist()
                              if item.filename.endswith(".zip") and "__MACOSX" not in item.filename]
            for item in sorted(nested_members, key=lambda member: member.filename):
                with TemporaryFile(dir=raw) as nested:
                    with outer.open(item) as stream:
                        shutil.copyfileobj(stream, nested, length=4 * 1024**2)
                    nested.seek(0)
                    with ZipFile(nested) as inner:
                        names = set()
                        for member in inner.infolist():
                            parts = PurePosixPath(member.filename).parts
                            if (member.is_dir() or not parts or "__MACOSX" in parts
                                    or parts[-1] == ".DS_Store" or parts[-1].startswith("._")):
                                continue
                            if (len(parts) < 2 or not acquisition.fullmatch(parts[0])
                                    or any(p in {".", ".."} or ":" in p or "\\" in p for p in parts)
                                    or stat.S_ISLNK(member.external_attr >> 16) or parts in names):
                                raise ValueError(f"Unexpected archive member: {member.filename}")
                            names.add(parts)
                            path = raw.joinpath(stage, *parts)
                            if not path.resolve().is_relative_to(raw.resolve()):
                                raise ValueError(f"Extraction path is outside the data folder: {path}")
                            path.parent.mkdir(parents=True, exist_ok=True)
                            with inner.open(member) as stream, path.open("wb") as output:
                                shutil.copyfileobj(stream, output)
                print(f"Extracted {stage} {item.filename}", flush=True)
    marker.write_text(json.dumps(sources, indent=2), encoding="utf-8")


def inventory(raw, structure="DTGAP"):
    """List the CD-SEM images, retaining their wafer and acquisition paths."""
    rows = []
    for stage in STAGES:
        wafers = set()
        for run in sorted((raw / stage).iterdir()):
            if not run.is_dir() or not (match := ACQUISITION[structure].fullmatch(run.name)):
                continue
            wafer = match[1]
            if wafer in wafers:
                raise ValueError(f"Multiple {stage} acquisitions for {wafer}")
            wafers.add(wafer)
            for path in sorted(run.glob("*-02MS.tif")):
                rows.append(dict(stage=stage, wafer=wafer, acquisition=run.name, image=path.name,
                                 tiff=path.relative_to(raw).as_posix(),
                                 mask=(Path("masks") / stage / wafer / path.with_suffix(".png").name).as_posix()))
        if wafers != {f"W{i}" for i in range(1, 10)}:
            raise ValueError(f"Expected nine {stage} {structure} acquisitions. Found {sorted(wafers)}.")
    return rows


def prioritize_pairs(raw, rows):
    """Run segmentation on sites with pre-etch coverage before the extra post-etch sites."""
    paired_post = set()
    for wafer in sorted({r["wafer"] for r in rows}):
        runs = {(r["stage"], r["acquisition"]) for r in rows if r["wafer"] == wafer}
        sites = [site for stage, run in sorted(runs)
                 for site in read_image_conditions(raw / stage / run, stage)[1]]
        assign_grid(sites)
        paired_post.update((wafer, pair["post_image"] + ".tif") for pair in build_pairs(sites, {})
                           if pair["post_image"])
    return sorted(rows, key=lambda row: row["stage"] == "post" and
                  (row["wafer"], row["image"]) not in paired_post)


def segment(raw, out, rows, checkpoint_path, batch_size, threads, *, four_flips):
    import cv2
    import numpy as np
    import tifffile
    import torch
    from unet import model_from_checkpoint, predict_batch

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    identity = dict(archives=json.loads((raw / "sources.json").read_text(encoding="utf-8")),
                    checkpoint=str(checkpoint_path), checkpoint_sha256=file_sha256(checkpoint_path),
                    step=checkpoint["step"], training_wafers=checkpoint["training_wafers"],
                    inference="four-flip averaging" if four_flips else "single pass on the original orientation",
                    mask_cleanup="original TGAP footprint cleanup",
                    device=str(device), batch_size=batch_size)
    provenance = out / "provenance.json"
    if provenance.exists():
        if json.loads(provenance.read_text(encoding="utf-8")) != identity:
            raise ValueError(f"Use a new output folder for a different checkpoint, source, or inference configuration: {out}")
    else:
        provenance.write_text(json.dumps(identity, indent=2), encoding="utf-8")
    model = model_from_checkpoint(checkpoint, device, memory_format=torch.channels_last).eval()
    pending = [row for row in rows if not (out / row["mask"]).is_file()]
    started = time.monotonic()
    print(f"Segmenting {len(pending)} of {len(rows)} TIFFs on {device} with {threads} threads", flush=True)
    for offset in range(0, len(pending), batch_size):
        batch = pending[offset:offset+batch_size]
        arrays = [tifffile.imread(raw / row["tiff"]) for row in batch]
        for row, image in zip(batch, arrays, strict=True):
            if image.shape != (512, 512) or image.dtype != np.uint8:
                raise ValueError(f"Expected 512×512 uint8 SEM image: {row['tiff']}")
        for row, mask in zip(batch, predict_batch(model, np.stack(arrays), average_flips=four_flips), strict=True):
            path = out / row["mask"]
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".partial.png")
            if not cv2.imwrite(str(temp), mask.astype(np.uint8) * 255):
                raise OSError(f"Could not save mask: {path}")
            temp.replace(path)
        done = offset + len(batch)
        if done >= len(pending) or done // 64 > offset // 64 or offset == 0:
            print(f"Segmented {done}/{len(pending)} in {time.monotonic()-started:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structure", choices=ARCHIVES, default="DTGAP")
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=ANALYZER / "output/w1_w9_full/model/unet.pt")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--four-flips", action="store_true", help="Average four image orientations before thresholding")
    parser.add_argument("--shard", default="1/1", help="One-based index/count for independent parallel workers")
    parser.add_argument("--extract-only", action="store_true")
    args = parser.parse_args()
    if min(args.batch_size, args.threads) < 1:
        parser.error("Batch size and threads must be positive.")
    shard = re.fullmatch(r"([1-9]\d*)/([1-9]\d*)", args.shard)
    if not shard or int(shard[1]) > int(shard[2]):
        parser.error("--shard must have the form index/count with 1 <= index <= count.")
    index, count = int(shard[1])-1, int(shard[2])
    raw = args.data.resolve() / f"{args.structure}_extracted"
    out = (args.out or ANALYZER / "output" / f"{args.structure.lower()}_global").resolve()
    extract(args.data.resolve(), raw, args.structure)
    rows = inventory(raw, args.structure)
    manifest = out / "images.csv"
    if manifest.exists():
        if read_csv(manifest) != rows:
            raise ValueError(f"Image inventory changed. Use a different output directory instead of {out}.")
    else:
        write_csv(manifest, rows)
    print("Indexed " + ", ".join(f"{sum(r['stage']==s for r in rows)} {s}" for s in STAGES), flush=True)
    if not args.extract_only:
        selected = prioritize_pairs(raw, rows)[index::count]
        segment(raw, out, selected, args.checkpoint.resolve(), args.batch_size, args.threads, four_flips=args.four_flips)


if __name__ == "__main__":
    main()
