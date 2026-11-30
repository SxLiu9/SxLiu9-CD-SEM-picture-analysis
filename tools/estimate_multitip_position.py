"""Compare matched-design CD-bias by position for double and triple TGAP."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import ANALYZER, SAMPLED_CHIPS
from file_io import read_csv, write_csv
from measure_dtgap import GAP_SIDES
from estimate_position_effect import CONTRASTS


def measurement_columns(source, metric):
    if source == "unet":
        return (f"pre_{metric}_nm", f"post_{metric}_nm", f"cd_bias_{metric}_nm")
    return (f"hitachi_pre_{metric}_nm", f"hitachi_post_{metric}_nm", f"hitachi_cd_bias_{metric}_nm")


def index_sites(pairs):
    panels = defaultdict(lambda: defaultdict(dict))
    for row in pairs:
        if row["pair_status"] != "matched":
            continue
        design = (int(row["grid_col"]), int(row["grid_row"]))
        sites = panels[row["wafer"]][row["chip"]]
        if design in sites:
            raise ValueError(f"Multiple pairs for {row['wafer']} {row['chip']} {design}")
        sites[design] = row
    return panels


def positions(pairs, structure):
    panels = index_sites(pairs)
    metrics = [
        ("width", "shared", ("unet", "hitachi")),
        ("width", "available", ("unet",)),
        ("width", "available", ("hitachi",)),
        *((f"gap_{side}", "available", ("unet",)) for side in (*GAP_SIDES[structure], "mean")),
        ("gap", "available", ("hitachi",)),
    ]
    records = []
    for metric, sample, sources in metrics:
        by_source = {source: measurement_columns(source, metric) for source in sources}
        required = [key for keys in by_source.values() for key in keys]
        for contrast, (_, weights) in CONTRASTS.items():
            active = [(chip, weight) for chip, weight in zip(SAMPLED_CHIPS, weights, strict=True) if weight]
            for wafer, chips in sorted(panels.items()):
                eligible = [{design for design, row in chips[chip].items() if all(row[key] for key in required)}
                            for chip, _ in active]
                designs = sorted(set.intersection(*eligible))
                if not designs:
                    continue
                for source, cols in by_source.items():
                    differences = np.array([
                        [sum(weight * float(chips[chip][design][column]) for chip, weight in active)
                         for column in cols]
                        for design in designs
                    ])
                    pre, post, bias = differences.mean(axis=0)
                    if not np.isclose(post - pre, bias):
                        raise ValueError(f"CD-bias does not equal post - pre for {wafer}/{metric}/{source}")
                    records.append(dict(metric=metric, source=source, sample=sample, contrast=contrast, wafer=wafer,
                                        n_designs=len(designs), n_sites=len(designs) * len(active),
                                        pre_contrast_nm=pre, post_contrast_nm=post, cd_bias_contrast_nm=bias,
                                        median_design_contrast_nm=np.median(differences[:, 2])))
    return records


def summarize(records):
    groups = defaultdict(list)
    for row in records:
        groups[tuple(row[k] for k in ("metric", "source", "sample", "contrast"))].append(row)
    for (metric, source, sample, contrast), group in groups.items():
        values = np.array([r["cd_bias_contrast_nm"] for r in group])
        count = len(values)
        mean = float(values.mean())
        half = t.ppf(.975, count - 1) * values.std(ddof=1) / np.sqrt(count) if count > 1 else np.nan
        yield dict(metric=metric, source=source, sample=sample, contrast=contrast, n_wafers=count,
                   n_designs=sum(r["n_designs"] for r in group), n_sites=sum(r["n_sites"] for r in group),
                   pre_contrast_nm=np.mean([r["pre_contrast_nm"] for r in group]),
                   post_contrast_nm=np.mean([r["post_contrast_nm"] for r in group]),
                   cd_bias_contrast_nm=mean,
                   mean_wafer_median_nm=np.mean([r["median_design_contrast_nm"] for r in group]),
                   ci95_low_nm=mean - half, ci95_high_nm=mean + half,
                   n_positive=int((values > 0).sum()), n_negative=int((values < 0).sum()))


def plot_width(records, out, structure):
    widths = {(r["contrast"], r["wafer"], r["source"]): r["cd_bias_contrast_nm"] for r in records
              if r["metric"] == "width" and r["sample"] == "shared"}
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), layout="constrained", sharey=True)
    titles = ("Center − outer mean", "+Y − −Y", "+X − −X")
    for ax, key, title in zip(axes, CONTRASTS, titles, strict=True):
        wafers = sorted({wafer for contrast, wafer, _ in widths if contrast == key})
        x = np.arange(len(wafers))
        for source, color, marker, label in (("unet", "#0072b2", "o", "U-Net"),
                                             ("hitachi", "#b54c12", "s", "Hitachi")):
            y = [widths[key, wafer, source] for wafer in wafers]
            offset = -.12 if source == "unet" else .12
            ax.scatter(x + offset, y, color=color, marker=marker, label=label, zorder=3, s=22)
        ax.axhline(0, color="#49555e", linewidth=.9)
        ax.grid(axis="y", color="#dadee2", linewidth=.7)
        ax.set(xticks=x, xticklabels=wafers, title=title)
        for spine in ("right", "top"):
            ax.spines[spine].set_visible(False)
    axes[0].set_ylabel("Difference in linewidth CD-bias (nm)")
    axes[-1].legend(loc="upper right", frameon=False)
    fig.suptitle(f"{structure} linewidth by position on shared U-Net / Hitachi sites", fontsize=13)
    fig.savefig(out / "linewidth_by_position.png", dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structure", choices=GAP_SIDES, default="TTGAP")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or ANALYZER / "output" / f"{args.structure.lower()}_global"
    records = positions(read_csv(out / "cd_bias_by_site.csv"), args.structure)
    write_csv(out / "position_by_wafer.csv", records)
    write_csv(out / "position_summary.csv", list(summarize(records)))
    plot_width(records, out, args.structure)


if __name__ == "__main__":
    main()
