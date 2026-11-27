"""Train the TGAP U-Net on QC-passing pre/post images from all nine wafers."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import PREPARED_FULL, WAFERS
from file_io import file_sha256, read_csv
from train import BASE, BATCH, CROP, augment, train_wafer_batch
from unet import UNet, model_from_checkpoint


def training_files(data):
    manifest = data / "samples.csv"
    rows = read_csv(manifest)
    counts = {(wafer, kind): 0 for wafer in WAFERS for kind in ("pre", "post")}
    files = {"pre": [], "post": []}
    if {r["split"] for r in rows} != {"train"} or {r["wafer"] for r in rows} != set(WAFERS):
        raise ValueError("Expected the full W1-W9 manifest. Run prepare_wafer_experiment.py --all-images first.")
    for row in rows:
        if row["label_ok"] == "True":
            counts[row["wafer"], row["kind"]] += 1
            files[row["kind"]].append(data / row["file"])
    if not all(counts.values()):
        raise ValueError("Every wafer must have at least one QC-passing image in each etch stage.")
    if missing := next((path for group in files.values() for path in group if not path.is_file()), None):
        raise FileNotFoundError(missing)
    return manifest, counts, files


def cycle_files(files, rng):
    """Use each image in a stage once before reshuffling that stage."""
    while True:
        for index in rng.permutation(len(files)):
            yield files[index]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PREPARED_FULL, help="Output directory of preparation --all-images")
    parser.add_argument("--out", type=Path, required=True, help="New model output directory")
    parser.add_argument("--checkpoint", type=Path, help="Optional checkpoint to use as initial weights")
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=37)
    args = parser.parse_args()
    if args.steps < 1 or args.threads < 1:
        parser.error("Steps and threads must be positive.")
    if (args.out / "unet.pt").exists() or (args.out / "train_log.csv").exists():
        parser.error(f"Choose a new model output directory. A run already exists in {args.out}.")
    manifest, counts, files = training_files(args.data.resolve())
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    initial = torch.load(args.checkpoint, map_location="cpu", weights_only=True) if args.checkpoint else None
    if initial is None:
        base, lr = BASE, 1e-3
        model = UNet(base=base).to(device=device, memory_format=torch.channels_last)
    else:
        base, lr = initial["base"], 2e-4
        model = model_from_checkpoint(initial, device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=lr / 10)
    sources = {kind: cycle_files(paths, rng) for kind, paths in files.items()}
    batch_per_stage = BATCH // 2
    info = dict(manifest=str(manifest), manifest_sha256=file_sha256(manifest),
                initial_checkpoint=str(args.checkpoint.resolve()) if args.checkpoint else None,
                initial_checkpoint_sha256=file_sha256(args.checkpoint) if args.checkpoint else None,
                steps=args.steps, batch_size=BATCH, crop_size=CROP, learning_rate=lr, seed=args.seed,
                training_counts={f"{w}_{kind}": n for (w, kind), n in sorted(counts.items())},
                device=str(device), independent_test_wafers=[])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "provenance.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Training on {device}: {len(files['pre'])} pre and {len(files['post'])} post QC-passing images", flush=True)
    for kind, paths in files.items():
        if args.steps * batch_per_stage < len(paths):
            print(f"{kind}: this step budget cannot visit all {len(paths)} images", flush=True)
    started = time.monotonic()
    with (args.out / "train_log.csv").open("w", newline="", encoding="utf-8") as stream:
        log = csv.writer(stream)
        log.writerow(["step", "loss", "learning_rate", "seconds"])
        for step in range(1, args.steps + 1):
            batch = []
            for source in sources.values():
                for _ in range(batch_per_stage):
                    with np.load(next(source)) as item:
                        batch.append(augment(item["image"], item["mask"] > 0, rng))
            loss = train_wafer_batch(model, optimizer, batch, device)
            elapsed = time.monotonic() - started
            log.writerow([step, loss, optimizer.param_groups[0]["lr"], f"{elapsed:.3f}"])
            scheduler.step()
            if step % 100 == 0 or step == args.steps:
                print(f"{step}/{args.steps} steps, loss {loss:.4f}, {elapsed:.1f}s", flush=True)
                stream.flush()
            if step % 300 == 0 or step == args.steps:
                partial = args.out / "unet.partial"
                torch.save(dict(state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                                base=base, step=step, training_wafers=list(WAFERS)), partial)
                partial.replace(args.out / "unet.pt")


if __name__ == "__main__":
    main()
