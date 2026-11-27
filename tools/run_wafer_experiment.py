"""Compare the archived W1 U-Net with two controlled fine-tuning runs on W8/W9."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import PILOT_TEST_WAFERS, REFERENCE_W1, WAFERS, pilot_data_path
from file_io import file_sha256, read_csv, write_csv
from labels import trace_widths
from measure import measure
from train import augment, train_wafer_batch
from unet import model_from_checkpoint, predict


ARMS = {"W1_archived": 0, "W1_W5_finetuned": 5, "W1_W7_finetuned": 7}


def load_samples(out):
    manifest = read_csv(out / "samples.csv")
    if {r["wafer"] for r in manifest} != set(WAFERS):
        raise ValueError("Expected a complete W1-W9 sample manifest. Run preparation first.")
    groups, test = defaultdict(list), []
    for row in manifest:
        is_test = row["wafer"] in PILOT_TEST_WAFERS
        if row["split"] != ("test" if is_test else "train"):
            raise ValueError(f"Unexpected split for {row['wafer']}")
        if not is_test and row["label_ok"] != "True":
            continue
        with np.load(out / row["file"]) as sample:
            item = (sample["image"], sample["mask"] > 0)
        if is_test:
            test.append((row, *item))
        else:
            groups[row["wafer"], row["kind"]].append(item)
    return groups, test


def fine_tune(model, groups, wafers, steps, seed, device):
    rng = np.random.default_rng(seed)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=2e-5)
    batches, log = {kind: [] for kind in ("pre", "post")}, []
    start = time.monotonic()
    for step in range(1, steps + 1):
        examples = []
        for kind, queue in batches.items():
            for _ in range(2):
                if not queue:
                    queue.extend(rng.permutation(wafers))
                pool = groups[queue.pop(), kind]
                examples.append(augment(*pool[rng.integers(len(pool))], rng))
        loss = train_wafer_batch(model, optimizer, examples, device)
        schedule.step()
        log.append(dict(step=step, loss=loss, seconds=round(time.monotonic() - start, 3)))
        if step % 40 == 0 or step == steps:
            print(f"  step {step}/{steps}, loss={loss:.4f}, {log[-1]['seconds']:.1f}s", flush=True)
    return log


def evaluate(model, test, name, out):
    model.to("cpu").eval()
    masks_dir = out / "predictions" / name
    results = []
    start = time.monotonic()
    for i, (row, image, reference) in enumerate(test, start=1):
        mask = predict(model, image)
        path = masks_dir / row["wafer"] / row["kind"] / f"{row['image']}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), mask.astype(np.uint8) * 255):
            raise OSError(f"Could not write prediction mask {path}")
        pixel_size = float(row["nm_per_px"])
        label_measurement = measure(reference, pixel_size)
        prediction = measure(mask, pixel_size)
        qc = trace_widths(mask)
        results.append({**row, "model": name, "mask_file": path.relative_to(out).as_posix(),
                        "iou_with_classical": (mask & reference).sum() / max((mask | reference).sum(), 1),
                        "prediction_qc_ok": qc["ok"], "prediction_qc_reason": qc["why"],
                        **{f"pred_{k}": prediction.get(k, "") for k in ("ok", "why", "width", "gap", "connected")},
                        **{f"label_{k}": label_measurement.get(k, "") for k in ("width", "gap", "connected")}})
        if i % 60 == 0 or i == len(test):
            print(f"  evaluated {i}/{len(test)} images in {time.monotonic() - start:.1f}s", flush=True)
    return results


def metric_errors(rows, metric):
    errors = {}
    for r in rows:
        ref = r[f"hitachi_{metric}"]
        pred = r[f"pred_{metric}"]
        if ref == "" or pred == "":
            continue
        if metric == "gap" and (float(ref) <= 0 or float(pred) <= 0 or r["pred_connected"]):
            continue
        errors[r["wafer"], r["image"]] = float(pred) - float(ref)
    return errors


def error_stats(errors, prefix):
    return {f"{prefix}_n": len(errors),
            f"{prefix}_mae_nm": float(np.mean(np.abs(errors))) if len(errors) else "",
            f"{prefix}_mean_model_minus_reference_nm": float(np.mean(errors)) if len(errors) else ""}


def summarize(all_results, out):
    summary, comparisons, pairs = [], [], []
    for r in all_results:
        if r["kind"] == "pre":
            pairs.append({k: r[k] for k in ("model", "wafer", "chip", "grid_col", "grid_row")})
    by_site = {(r["model"], r["wafer"], r["chip"], r["grid_col"], r["grid_row"], r["kind"]): r for r in all_results}
    for row in pairs:
        site_key = tuple(row[k] for k in ("model", "wafer", "chip", "grid_col", "grid_row"))
        pre, post = (by_site[(*site_key, k)] for k in ("pre", "post"))
        row.update(pre_image=pre["image"], post_image=post["image"],
                   width_bias_nm=post["pred_width"] - pre["pred_width"] if pre["pred_ok"] and post["pred_ok"] else "",
                   gap_bias_nm=post["pred_gap"] - pre["pred_gap"]
                   if pre["pred_ok"] and post["pred_ok"] and not pre["pred_connected"] and not post["pred_connected"] else "")
    for wafer in (*PILOT_TEST_WAFERS, "pooled"):
        for kind in ("pre", "post"):
            grouped = {model: [r for r in all_results if r["model"] == model and r["kind"] == kind
                               and (wafer == "pooled" or r["wafer"] == wafer)] for model in ARMS}
            grouped = {model: rows for model, rows in grouped.items() if rows}
            for model, rows in grouped.items():
                qc_labels = [r for r in rows if r["label_ok"] == "True"]
                s = dict(model=model, wafer=wafer, kind=kind, n_images=len(rows), n_classical_qc_pass=len(qc_labels),
                         mean_iou_classical_qc_subset=float(np.mean([r["iou_with_classical"] for r in qc_labels])) if qc_labels else "",
                         prediction_measurable=sum(bool(r["pred_ok"]) for r in rows),
                         prediction_qc_pass=sum(bool(r["prediction_qc_ok"]) for r in rows))
                for metric in ("width", "gap"):
                    s.update(error_stats(list(metric_errors(rows, metric).values()), "hitachi_" + metric))
                summary.append(s)
            if kind == "post" and len(grouped) == len(ARMS):
                for metric in ("width", "gap"):
                    errors = {m: metric_errors(rows, metric) for m, rows in grouped.items()}
                    shared = sorted(set.intersection(*(set(e) for e in errors.values())))
                    for model, err in errors.items():
                        comparisons.append(dict(model=model, wafer=wafer, metric=metric,
                                                **error_stats([err[k] for k in shared], "shared")))
    write_csv(out / "evaluation_summary.csv", summary)
    write_csv(out / "evaluation_pairs.csv", pairs)
    if comparisons:
        write_csv(out / "hitachi_common_sites.csv", comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, help="Prepared pilot directory")
    parser.add_argument("--checkpoint", type=Path, default=REFERENCE_W1 / "unet.pt")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if args.steps < 1 or args.threads < 1:
        parser.error("Steps and threads must be positive.")
    out = args.out.resolve()
    data = pilot_data_path(out, args.data)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    seed = 37
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    original = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    groups, test = load_samples(data)
    provenance = dict(checkpoint=str(args.checkpoint.resolve()),
                      checkpoint_sha256=file_sha256(args.checkpoint),
                      checkpoint_step=original["step"], fine_tune_steps_each=args.steps, seed=seed,
                      training_device=str(device), evaluation_device="cpu", test_wafers=list(PILOT_TEST_WAFERS),
                      training_pools={f"{w}_{kind}": len(pool) for (w, kind), pool in groups.items()},
                      train_wafers={name: list(WAFERS[:n or 1]) for name, n in ARMS.items()},
                      evaluation="Fixed final step. Same held-out test images for all arms. Classical labels are proxies.")
    out.mkdir(parents=True, exist_ok=True)
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    all_results = []
    for name, last in ARMS.items():
        print(name, flush=True)
        model = model_from_checkpoint(original, device, memory_format=torch.channels_last)
        if last:
            wafers = list(WAFERS[:last])
            log = fine_tune(model, groups, wafers, args.steps, seed, device)
            dest = out / "models" / name
            write_csv(dest / "loss.csv", log)
            cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(dict(state_dict=cpu_state, base=original["base"], step=args.steps,
                            training_wafers=wafers, initializer_sha256=provenance["checkpoint_sha256"]),
                       dest / "unet.pt")
        all_results.extend(evaluate(model, test, name, out))
        write_csv(out / "evaluation_sites.csv", all_results)
        summarize(all_results, out)


if __name__ == "__main__":
    main()
