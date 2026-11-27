"""Measure every W1-W9 pre/post site using the trained global U-Net checkpoint."""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import PREPARED_FULL, WAFERS
from file_io import file_sha256, read_csv, write_csv
from labels import trace_widths
from records import measure_pair
from unet import model_from_checkpoint, predict_batch


STAGES = ("pre", "post")


def predict_wafer(model, pairs, inputs, out, batch_size):
    """Cache masks atomically so a restart continues from the last image saved."""
    names = list(dict.fromkeys((kind, r[f"{kind}_image"]) for r in pairs
                              for kind in STAGES if r[f"{kind}_image"]))
    paths = {key: out / "work" / "masks" / key[0] / f"{key[1]}.png" for key in names}
    for kind in STAGES:
        (out / "work" / "masks" / kind).mkdir(parents=True, exist_ok=True)
    todo = [key for key in names if not paths[key].is_file()]
    started = time.monotonic()
    for offset in range(0, len(todo), batch_size):
        batch = todo[offset:offset + batch_size]
        images = []
        for key in batch:
            with np.load(inputs[key][0], allow_pickle=False) as src:
                image = src["image"]
                if image.shape != (512, 512) or image.dtype != np.uint8:
                    raise ValueError(f"Unexpected image format: {inputs[key][0]}")
                images.append(image)
        for key, mask in zip(batch, predict_batch(model, np.stack(images)), strict=True):
            path = paths[key]
            partial = path.with_suffix(".partial.png")
            if not cv2.imwrite(str(partial), mask.astype(np.uint8) * 255):
                raise OSError(f"Could not save mask: {path}")
            partial.replace(path)
        done = offset + len(batch)
        if done // 64 > offset // 64 or done == len(todo):
            print(f"  predicted {len(names) - len(todo) + done}/{len(names)} images, "
                  f"{time.monotonic() - started:.1f}s this pass", flush=True)
    return paths


def site_records(pairs, inputs, paths):
    for pair in pairs:
        masks, diagnostics = {}, {}
        for kind in STAGES:
            name = pair[f"{kind}_image"]
            if name:
                key = kind, name
                array = cv2.imread(str(paths[key]), cv2.IMREAD_GRAYSCALE)
                if array is None or array.shape != (512, 512):
                    raise ValueError(f"Invalid cached prediction: {paths[key]}")
                masks[kind] = array > 0
                qc = trace_widths(masks[kind])
                diagnostics.update({f"{kind}_mask_qc_pass": qc["ok"], f"{kind}_mask_qc_reason": qc["why"],
                                    f"{kind}_used_for_training": inputs[key][1]})
            else:
                diagnostics.update({f"{kind}_mask_qc_pass": "", f"{kind}_mask_qc_reason": "",
                                    f"{kind}_used_for_training": ""})
        yield {**measure_pair(pair, masks, "global_unet_w1_w9"), **diagnostics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PREPARED_FULL,
                        help="Full preparation output containing samples.csv and pairs/")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if min(args.batch_size, args.threads) < 1:
        parser.error("Batch size and threads must be positive.")
    data, out = args.data.resolve(), args.out.resolve()
    manifest = data / "samples.csv"
    samples = read_csv(manifest)
    if {r["wafer"] for r in samples} != set(WAFERS) or {r["split"] for r in samples} != {"train"}:
        raise ValueError("Expected the all-image W1-W9 training manifest.")
    manifest_hash = file_sha256(manifest)
    if args.checkpoint.with_name("provenance.json").is_file():
        trained_manifest_hash = json.loads(args.checkpoint.with_name("provenance.json").read_text(encoding="utf-8"))["manifest_sha256"]
        if trained_manifest_hash != manifest_hash:
            raise ValueError("Checkpoint was trained on a different manifest.")
    pairs = {w: read_csv(data / "pairs" / f"{w}.csv") for w in WAFERS}
    by_wafer = {w: {} for w in WAFERS}
    for row in samples:
        key = row["kind"], row["image"]
        if key in by_wafer[row["wafer"]]:
            raise ValueError(f"Duplicate prepared image: {row['wafer']} / {key}")
        by_wafer[row["wafer"]][key] = data / row["file"], row["label_ok"] == "True"
    for wafer, rows in pairs.items():
        for row in rows:
            for kind in STAGES:
                name = row[f"{kind}_image"]
                if name and not by_wafer[wafer][kind, name][0].is_file():
                    raise FileNotFoundError(by_wafer[wafer][kind, name][0])

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("training_wafers") != list(WAFERS) or checkpoint["step"] != 2400:
        raise ValueError("Expected the completed 2400-step global W1-W9 checkpoint.")
    info = dict(checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=file_sha256(args.checkpoint),
                manifest=str(manifest), manifest_sha256=manifest_hash, step=checkpoint["step"],
                training_wafers=list(WAFERS), independent_test_wafers=[], device=str(device),
                batch_size=args.batch_size, inference="Four flips averaged, original footprint cleanup",
                pairs_sha256={w: file_sha256(data / "pairs" / f"{w}.csv") for w in WAFERS})
    out.mkdir(parents=True, exist_ok=True)
    provenance = out / "provenance.json"
    if provenance.exists():
        recorded = json.loads(provenance.read_text(encoding="utf-8"))
        # A relocated file can reuse the same masks when its content hash and run settings match.
        for field in ("manifest", "checkpoint"):
            if field in recorded:
                recorded[field] = info[field]
        if recorded != info:
            raise ValueError(f"Existing outputs in {out} have a different run configuration.")
    provenance.write_text(json.dumps(info, indent=2), encoding="utf-8")
    model = model_from_checkpoint(checkpoint, device, memory_format=torch.channels_last).eval()
    print(f"Global U-Net step {checkpoint['step']} on {device}, covering {sum(map(len, pairs.values()))} sites", flush=True)
    for wafer in WAFERS:
        print(wafer, flush=True)
        folder = out / wafer
        paths = predict_wafer(model, pairs[wafer], by_wafer[wafer], folder, args.batch_size)
        rows = list(site_records(pairs[wafer], by_wafer[wafer], paths))
        partial = folder / "metrics.partial.csv"
        write_csv(partial, rows)
        partial.replace(folder / "metrics.csv")
        n = sum(r["pre_ok"] and r["post_ok"] for r in rows)
        print(f"  measurable before and after: {n}/{len(rows)} sites", flush=True)


if __name__ == "__main__":
    main()
