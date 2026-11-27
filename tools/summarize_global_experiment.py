"""Generate per-wafer and matched-site reports from the global U-Net experiment."""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config
import spatial
import summarize
from analyze import GREEN, MAGENTA, grid, labelled, outlines, save_rgb
from file_io import read_csv, write_csv
from metadata import site_key
from spatial import number, truth, valid


def reference_difference(row, metric):
    post, reference = number(row[f"post_{metric}"]), number(row[f"hitachi_{metric}"])
    if metric == "gap" and (post <= 0 or reference <= 0 or truth(row["post_connected"])):
        return np.nan
    return post - reference if truth(row["post_ok"]) else np.nan


def stats(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    return dict(n=len(a), mean_nm=float(a.mean()) if len(a) else np.nan,
                sd_nm=float(a.std(ddof=1)) if len(a) > 1 else np.nan,
                mae_nm=float(np.abs(a).mean()) if len(a) else np.nan)


def qa_sheet(data, wafer, rows):
    """Inspect one sampled pair per chip plus large width and gap discrepancies."""
    matched = [r for r in rows if r["post_image"]]
    if not matched:
        return
    selected = {}
    for chip in sorted({r["chip"] for r in matched}):
        group = sorted((r for r in matched if r["chip"] == chip), key=site_key)
        r = group[len(group) // 2]
        selected[site_key(r)] = r
    for metric in ("width", "gap"):
        by_disagreement = sorted((r for r in matched if np.isfinite(reference_difference(r, metric))),
                                 key=lambda r: abs(reference_difference(r, metric)), reverse=True)
        for r in by_disagreement[:2]:
            selected[site_key(r)] = r
    tiles = []
    for row in selected.values():
        cols = []
        for kind, color in (("pre", GREEN), ("post", MAGENTA)):
            name = row[f"{kind}_image"]
            with np.load(data / "samples" / wafer / kind / f"{name}.npz", allow_pickle=False) as raw:
                image = raw["image"]
            mask = cv2.imread(str(config.OUT / "work" / "masks" / kind / f"{name}.png"), cv2.IMREAD_GRAYSCALE) > 0
            tile = cv2.resize(outlines(image, [(mask, color)]), (210, 210), interpolation=cv2.INTER_AREA)
            width = number(row[f"{kind}_width"])
            gap = number(row[f"{kind}_gap"])
            cols.append(labelled(tile, f"{kind} {name[:9]} | W {width:.0f}, G {gap:.0f} nm"))
        title = f"{wafer} chip {row['chip']} grid {row['grid_col']},{row['grid_row']}"
        gap_ref = number(row["hitachi_gap"])
        width_ref = number(row["hitachi_width"])
        tiles.append(labelled(np.hstack(cols), f"{title} | Hitachi W {width_ref:.0f}, G {gap_ref:.0f} nm"))
    save_rgb("check/paired_footprints.png", grid(tiles, 3))


def wafer_report(wafer, out, data, rows):
    config.OUT = out / wafer
    summarize.main()
    spatial.main(wafer)
    qa_sheet(data, wafer, rows)
    summary = dict(wafer=wafer, n_pre_sites=len(rows), n_matched=sum(bool(r["post_image"]) for r in rows),
                   n_pre_mask_qc=sum(truth(r["pre_mask_qc_pass"]) for r in rows),
                   n_post_mask_qc=sum(truth(r["post_mask_qc_pass"]) for r in rows),
                   post_etch_necks=sum(truth(r["post_connected"]) for r in rows),
                   new_necks=sum(truth(r["pre_ok"]) and truth(r["post_ok"]) and not truth(r["pre_connected"])
                                 and truth(r["post_connected"]) for r in rows))
    model_rows = {(r["metric"], r["term"]): r for r in read_csv(config.OUT / "spatial_model.csv")}
    for metric in ("width", "gap"):
        bias = stats([number(r[f"d_{metric}"]) for r in rows if valid(r, metric)])
        ref = stats([reference_difference(r, metric) for r in rows])
        summary.update({f"{metric}_bias_{k}": bias[k] for k in ("n", "mean_nm", "sd_nm")})
        summary.update({f"{metric}_hitachi_{k}": ref[k] for k in ("n", "mean_nm", "mae_nm")})
        model = model_rows.get((metric, "intercept_nm"), {})
        for key in ("n_common_cells", "loco_baseline_rmse_nm", "loco_plane_rmse_nm"):
            summary[f"{metric}_{key}"] = model.get(key, "")
    return summary


def common_bias(datasets):
    summary, sites = [], []
    for metric in ("width", "gap"):
        indexed = {w: {site_key(r): r for r in rows if valid(r, metric)} for w, rows in datasets.items()}
        common = sorted(set.intersection(*(set(rs) for rs in indexed.values())))
        w1 = stats([number(indexed["W1"][key][f"d_{metric}"]) for key in common])["mean_nm"]
        for wafer, rows in indexed.items():
            for chip, col, row in common:
                record = rows[chip, col, row]
                sites.append(dict(metric=metric, wafer=wafer, chip=chip, grid_col=col, grid_row=row,
                                  pre_nm=record[f"pre_{metric}"], post_nm=record[f"post_{metric}"],
                                  bias_nm=record[f"d_{metric}"]))
            b = stats([number(rows[key][f"d_{metric}"]) for key in common])
            summary.append(dict(wafer=wafer, metric=metric, common_sites=b["n"],
                                mean_bias_nm=b["mean_nm"], sd_bias_nm=b["sd_nm"],
                                difference_from_W1_nm=b["mean_nm"] - w1))
    return summary, sites


def compare_previous(datasets, old_root):
    comparisons = []
    for wafer in config.WAFERS[:5]:
        path = old_root / ("w1_position" if wafer == "W1" else wafer) / "metrics.csv"
        if not path.is_file():
            continue
        old = {site_key(r): r for r in read_csv(path)}
        for metric in ("width", "gap"):
            diffs = []
            for current in datasets[wafer]:
                previous = old.get(site_key(current))
                if (previous and current["post_image"] == previous["post_image"]
                        and current[f"hitachi_{metric}"] == previous[f"hitachi_{metric}"]):
                    values = reference_difference(previous, metric), reference_difference(current, metric)
                    if np.isfinite(values).all():
                        diffs.append(values)
            a, b = zip(*diffs) if diffs else ([], [])
            before, after = stats(a), stats(b)
            comparisons.append(dict(wafer=wafer, metric=metric, n_shared=before["n"],
                                    old_mae_nm=before["mae_nm"], global_mae_nm=after["mae_nm"],
                                    old_mean_offset_nm=before["mean_nm"], global_mean_offset_nm=after["mean_nm"]))
    return comparisons


def plot_summary(out, common, comparisons):
    plt = spatial.plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), layout="constrained")
    for col, (metric, title) in enumerate((("width", "Linewidth"), ("gap", "Gap"))):
        ax = axes[0, col]
        group = [r for r in common if r["metric"] == metric]
        bars = ax.bar([r["wafer"] for r in group], [r["mean_bias_nm"] for r in group], color="#376c9d")
        ax.bar_label(bars, fmt="%.0f", padding=3, fontsize=9)
        ax.margins(y=.2)
        ax.set(title=f"{title} change across W1–W9 ({group[0]['common_sites']} common sites)",
               ylabel="Mean post − pre (nm)")
        ax = axes[1, col]
        group = [r for r in comparisons if r["metric"] == metric]
        x = np.arange(len(group))
        ax.bar(x - .18, [r["old_mae_nm"] for r in group], .36, color="#8490a1", label="Original outputs")
        ax.bar(x + .18, [r["global_mae_nm"] for r in group], .36, color="#247e74", label="Global U-Net")
        ax.set(xticks=x, xticklabels=[f"{r['wafer']}\n{r['n_shared']} sites" for r in group],
               title=f"{title} agreement with Hitachi on shared post-etch images", ylabel="Mean absolute difference (nm)")
        ax.margins(y=.20)
        ax.legend(frameon=False, fontsize=9)
    fig.get_layout_engine().set(rect=(0, .065, 1, .93))
    fig.text(.5, .015, "Global model training included W1–W9. Hitachi is a reference measurement with its own edge definition.",
             ha="center", fontsize=9)
    fig.savefig(out / "global_comparison.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Global experiment output directory")
    parser.add_argument("--data", type=Path, default=config.PREPARED_FULL, help="Full preparation output directory")
    parser.add_argument("--previous", type=Path, default=config.ANALYZER / "output")
    args = parser.parse_args()
    out, data = args.out.resolve(), args.data.resolve()
    datasets = {wafer: read_csv(out / wafer / "metrics.csv") for wafer in config.WAFERS}
    for wafer, rows in datasets.items():
        expected = read_csv(data / "pairs" / f"{wafer}.csv")
        fields = ("chip", "grid_col", "grid_row", "pre_image", "post_image")
        if [tuple(r[k] for k in fields) for r in rows] != [tuple(r[k] for k in fields) for r in expected]:
            raise ValueError(f"{wafer}: measurement rows do not match the prepared pair inventory.")
    cv2.setNumThreads(1)
    summaries = [wafer_report(w, out, data, rows) for w, rows in datasets.items()]
    write_csv(out / "wafer_summary.csv", summaries)
    write_csv(out / "metrics.csv", [{"wafer": w, **r} for w, rows in datasets.items() for r in rows])
    common, sites = common_bias(datasets)
    write_csv(out / "common_site_summary.csv", common)
    write_csv(out / "common_sites.csv", sites)
    comparisons = compare_previous(datasets, args.previous)
    write_csv(out / "previous_model_hitachi_comparison.csv", comparisons)
    plot_summary(out, common, comparisons)
    print(f"Completed reports for {len(summaries)} wafers in {out}", flush=True)


if __name__ == "__main__":
    main()
