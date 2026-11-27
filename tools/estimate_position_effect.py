"""Estimate within-wafer position contrasts from matched W1-W9 etch measurements."""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.stats import t

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import PREPARED_FULL, SAMPLED_CHIPS as CHIPS
from file_io import read_csv, write_csv
from measure import measure
from metadata import grid_cell
from spatial import number, plt, truth, valid


CONTRASTS = {
    "center_vs_four_outer": ("(0,0) vs four outer chips", (-.25, -.25, 1, -.25, -.25)),
    "positive_y_vs_negative_y": ("(0,5) vs (0,−5)", (0, -1, 0, 1, 0)),
    "positive_x_vs_negative_x": ("(4,0) vs (−4,0)", (-1, 0, 0, 0, 1)),
}
PRIMARY = "matched_within_wafer"


def classical_pre_measurements(data, rows):
    """Measure QC-passing classical pre-etch masks without model inference."""
    samples = {(r["wafer"], r["image"]): r for r in read_csv(data / "samples.csv")
               if r["kind"] == "pre" and truth(r["label_ok"])}
    result = {}
    for row in rows:
        key = row["wafer"], row["pre_image"]
        if key in samples and key not in result:
            with np.load(data / samples[key]["file"], allow_pickle=False) as item:
                result[key] = measure(item["mask"] > 0, float(row["pre_nm_per_px"]))
    return result


def paired_designs(rows, metric, wafer):
    """Keep only designs represented by valid measurements at all five positions."""
    by_chip = {c: {} for c in CHIPS}
    for r in rows:
        if r["wafer"] != wafer or not valid(r, metric):
            continue
        chip = r["chip"]
        key = grid_cell(r)
        if chip not in by_chip or key in by_chip[chip]:
            raise ValueError(f"Unexpected or duplicate chip/design key for {wafer}: {chip}, {key}")
        by_chip[chip][key] = r
    common = sorted(set.intersection(*(set(d) for d in by_chip.values())))
    return {key: [by_chip[c][key] for c in CHIPS] for key in common}


def calculate(rows, classical):
    records = []
    wafers = sorted({r["wafer"] for r in rows})
    for metric in ("width", "gap"):
        panels = {w: paired_designs(rows, metric, w) for w in wafers}
        shared = set.intersection(*(set(p) for p in panels.values()))
        for wafer, panel in panels.items():
            strict = {k: r for k, r in panel.items() if all(truth(x["pre_mask_qc_pass"]) and
                                                          truth(x["post_mask_qc_pass"]) for x in r)}
            fixed = {k: r for k, r in panel.items() if k in shared}
            ref = {k: r for k, r in panel.items() if all(number(x[f"hitachi_{metric}"]) > 0 for x in r)}

            def classic_value(r):
                rec = classical.get((r["wafer"], r["pre_image"]), {})
                if rec.get("ok") and (metric == "width" or not rec["connected"]):
                    return rec[metric]
                return np.nan

            ref_classic = {k: r for k, r in ref.items() if all(np.isfinite(classic_value(x)) for x in r)}
            pre = lambda r: number(r[f"pre_{metric}"])
            post = lambda r: number(r[f"post_{metric}"])
            hitachi = lambda r: number(r[f"hitachi_{metric}"])
            methods = (
                (PRIMARY, panel, pre, post),
                ("strict_mask_qc", strict, pre, post),
                ("same_designs_all_wafers", fixed, pre, post),
                ("hitachi_overlap_unet_both", ref, pre, post),
                ("hitachi_post_unet_pre", ref, pre, hitachi),
                ("classical_pre_overlap_unet_both", ref_classic, pre, post),
                ("hitachi_post_classical_pre", ref_classic, classic_value, hitachi),
            )
            for method, subset, pre_value, post_value in methods:
                if not subset:
                    continue
                pre_chip = np.array([[pre_value(r) for r in design] for design in subset.values()]).mean(axis=0)
                post_chip = np.array([[post_value(r) for r in design] for design in subset.values()]).mean(axis=0)
                for contrast, (_, weights) in CONTRASTS.items():
                    before = float(pre_chip @ weights)
                    after = float(post_chip @ weights)
                    records.append(dict(metric=metric, wafer=wafer, method=method, contrast=contrast,
                                        n_designs=len(subset), n_paired_sites=len(subset) * len(CHIPS),
                                        pre_contrast_nm=before, post_contrast_nm=after,
                                        etch_change_contrast_nm=after - before))
    return records


def aggregate(records):
    groups = {}
    for r in records:
        key = r["metric"], r["method"], r["contrast"]
        groups.setdefault(key, []).append(r)
    summary = []
    for (metric, method, contrast), rows in groups.items():
        y = np.array([r["etch_change_contrast_nm"] for r in rows])
        n = len(y)
        mean = float(y.mean())
        sd = float(y.std(ddof=1)) if n > 1 else np.nan
        half = float(t.ppf(.975, n - 1) * sd / np.sqrt(n)) if n > 1 else np.nan
        loo = (y.sum() - y) / (n - 1) if n > 1 else np.full(n, np.nan)
        summary.append(dict(metric=metric, method=method, contrast=contrast, n_wafers=n,
                            min_designs_per_wafer=min(r["n_designs"] for r in rows),
                            max_designs_per_wafer=max(r["n_designs"] for r in rows),
                            n_paired_sites=sum(r["n_paired_sites"] for r in rows),
                            mean_pre_contrast_nm=np.mean([r["pre_contrast_nm"] for r in rows]),
                            mean_post_contrast_nm=np.mean([r["post_contrast_nm"] for r in rows]),
                            mean_etch_contrast_nm=mean, ci95_low_nm=mean - half, ci95_high_nm=mean + half,
                            wafer_sd_nm=sd, min_wafer_nm=float(y.min()), max_wafer_nm=float(y.max()),
                            n_positive=int((y > 0).sum()), n_negative=int((y < 0).sum()),
                            no_effect_rmse_nm=float(np.sqrt(np.mean(y**2))),
                            leave_one_wafer_out_rmse_nm=float(np.sqrt(np.mean((y - loo)**2))),
                            leave_one_out_mean_min_nm=float(loo.min()), leave_one_out_mean_max_nm=float(loo.max())))
    return summary


def plot(out, records, summary):
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.4), layout="constrained")
    for col, (metric, name, color) in enumerate((("width", "Linewidth", "#29658e"), ("gap", "Gap", "#996018"))):
        ax = axes[0, col]
        series = [r for r in records if (r["metric"], r["method"], r["contrast"]) ==
                  (metric, "classical_pre_overlap_unet_both", "center_vs_four_outer")]
        refs = {r["wafer"]: r["etch_change_contrast_nm"] for r in records if (r["metric"], r["method"], r["contrast"]) ==
                (metric, "hitachi_post_classical_pre", "center_vs_four_outer")}
        x = np.arange(len(series))
        ax.axhline(0, color="#7b8590", linewidth=.8)
        ax.scatter(x - .09, [r["etch_change_contrast_nm"] for r in series], color=color, s=36, label="Global U-Net")
        ax.scatter(x + .09, [refs.get(r["wafer"], np.nan) for r in series], facecolors="none",
                   edgecolors="#4c5157", s=38, label="Hitachi post minus classical pre")
        ax.set(xticks=x, xticklabels=[r["wafer"] for r in series], title=f"{name} at (0,0) vs four outer chips",
               ylabel="Difference in post − pre (nm)")
        ax.legend(loc="best", fontsize=8, frameon=False)
        ax = axes[1, col]
        effects = {r["contrast"]: r for r in summary if r["metric"] == metric and r["method"] == PRIMARY}
        ax.axvline(0, color="#7b8590", linewidth=.8)
        for i, (key, (label, _)) in enumerate(CONTRASTS.items()):
            r = effects[key]
            mean, low, high = (r[k] for k in ("mean_etch_contrast_nm", "ci95_low_nm", "ci95_high_nm"))
            ax.errorbar(mean, i, xerr=[[mean - low], [high - mean]], fmt="o", color=color, capsize=4)
        ax.set(yticks=range(len(CONTRASTS)), yticklabels=[label for label, _ in CONTRASTS.values()],
               xlabel="Mean difference in post − pre (nm)", title=f"{name} contrasts across wafers")
        ax.invert_yaxis()
        ax.margins(x=.16, y=.25)
    fig.get_layout_engine().set(rect=(0, .085, 1, .91))
    fig.text(.5, .015, "Top panels compare methods on shared sites. Bottom panels use all matched designs and show wafer-level 95% intervals.\n"
             "Each wafer receives equal weight.", fontsize=9, ha="center")
    fig.savefig(out / "position_effect.png", dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=PREPARED_FULL)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    rows = read_csv(args.metrics)
    per_wafer = calculate(rows, classical_pre_measurements(args.data, rows))
    summary = aggregate(per_wafer)
    write_csv(args.out / "position_effect_by_wafer.csv", per_wafer)
    write_csv(args.out / "position_effect_summary.csv", summary)
    plot(args.out, per_wafer, summary)
    for r in summary:
        if r["method"] == PRIMARY:
            print(f"{r['metric']} {r['contrast']}: {r['mean_etch_contrast_nm']:+.2f} nm "
                  f"[{r['ci95_low_nm']:+.2f}, {r['ci95_high_nm']:+.2f}] over {r['n_wafers']} wafers")


if __name__ == "__main__":
    main()
