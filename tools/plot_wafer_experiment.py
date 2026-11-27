"""Plot the held-out comparison and inspect fixed, representative post-etch sites."""
import argparse
from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import PILOT_TEST_WAFERS, pilot_data_path
from file_io import read_csv


def compare_plot(out, labels):
    rows = read_csv(out / "hitachi_common_sites.csv")
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    colors = ("#617187", "#2978a0", "#b36a28")
    xx = np.arange(2)
    for ax, metric in zip(axs, ("width", "gap")):
        for i, (model, label) in enumerate(labels.items()):
            group = [next(r for r in rows if r["model"] == model and r["wafer"] == w and r["metric"] == metric)
                     for w in PILOT_TEST_WAFERS]
            values = [float(r["shared_mae_nm"]) for r in group]
            bars = ax.bar(xx + (i - 1) * .24, values, .24, label=label, color=colors[i])
            ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
        ax.set(xticks=xx, xticklabels=[f"{r['wafer']} (n={r['shared_n']})" for r in group],
               title=f"Post-etch {metric}", ylabel="Mean absolute difference to Hitachi (nm)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(y=.23)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(out / "heldout_hitachi.png", dpi=160)
    plt.close(fig)


def contour(image, mask):
    view = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(view, contours, -1, (255, 185, 70), 2)
    return view


def overlay_plot(out, labels, data=None):
    data = pilot_data_path(out, data)
    prepared_files = {(r["wafer"], r["kind"], r["image"]): data / r["file"]
                      for r in read_csv(data / "samples.csv")}
    rows = [r for r in read_csv(out / "evaluation_sites.csv") if r["kind"] == "post"]
    lookup = {(r["wafer"], r["image"], r["model"]): r for r in rows}
    samples = []
    for wafer in PILOT_TEST_WAFERS:
        candidates = [r for r in rows if r["wafer"] == wafer and r["model"] == "W1_archived"]
        for qc in ("True", "False"):
            group = sorted((r for r in candidates if r["label_ok"] == qc), key=lambda r: (r["chip"], r["image"]))
            if group:
                samples.append(group[len(group) // 2])
    fig, axs = plt.subplots(len(samples), 5, figsize=(11, 2.35 * len(samples)), layout="constrained")
    for i, (axes, row) in enumerate(zip(axs, samples)):
        with np.load(prepared_files[row["wafer"], row["kind"], row["image"]]) as sample:
            image, classical = sample["image"], sample["mask"]
        axes[0].imshow(image, cmap="gray", vmin=0, vmax=255)
        qc_label = "pass" if row["label_ok"] == "True" else "fail"
        axes[0].set_title(f"{row['wafer']} {row['image']}\nChip {row['chip']}, classical QC {qc_label}", fontsize=8)
        axes[1].imshow(contour(image, classical))
        if i == 0:
            axes[1].set_title("Automatic label")
        for ax, (model, label) in zip(axes[2:], labels.items()):
            result = lookup[row["wafer"], row["image"], model]
            mask = cv2.imread(str(out / result["mask_file"]), cv2.IMREAD_GRAYSCALE) > 0
            ax.imshow(contour(image, mask))
            width = result["pred_width"]
            measurement = f"{float(width):.0f} nm" if width else "No width"
            ax.set_title(f"{label}\n{measurement}" if i == 0 else measurement, fontsize=9)
        for ax in axes:
            ax.axis("off")
    fig.savefig(out / "heldout_overlays.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, help="Prepared pilot directory")
    args = parser.parse_args()
    labels = {"W1_archived": "Original W1", "W1_W5_finetuned": "Fine-tuned W1–W5",
              "W1_W7_finetuned": "Fine-tuned W1–W7"}
    compare_plot(args.out, labels)
    overlay_plot(args.out, labels, args.data)


if __name__ == "__main__":
    main()
