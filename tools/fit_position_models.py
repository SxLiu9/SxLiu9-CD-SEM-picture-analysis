"""Compare position models on design-adjusted TGAP chip offsets."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import SAMPLED_CHIPS as CHIPS, WAFERS
from file_io import read_csv, write_csv
from spatial import plt


METRICS = ("width", "gap")
CENTER = CHIPS.index("0,0")
REFERENCE_RADIUS_MM = 32.5
MODEL_LABELS = {
    "no_position": "No position",
    "xy_plane": "X/Y plane",
    "radial_quadratic": "Radius²",
    "radial_quadratic_plus_y": "Radius² + Y",
    "radial_gaussian_plus_y": "Gaussian + Y",
    "center_indicator_plus_y": "Center + Y",
}
FEATURE_LABELS = {
    "no_position": (),
    "xy_plane": ("relative_x_per_32_5mm", "relative_y_per_32_5mm"),
    "radial_quadratic": ("normalized_radius_squared",),
    "radial_quadratic_plus_y": ("normalized_radius_squared", "relative_y_per_32_5mm"),
    "radial_gaussian_plus_y": ("gaussian_bump_16_25mm", "relative_y_per_32_5mm"),
    "center_indicator_plus_y": ("sampled_center_indicator", "relative_y_per_32_5mm"),
}


def read_chip_data(experiment):
    positions = []
    response = {metric: [] for metric in METRICS}
    for wafer in WAFERS:
        rows = {(r["metric"], r["chip"]): r for r in read_csv(experiment / wafer / "spatial_by_chip.csv")}
        for metric in METRICS:
            response[metric].append([float(rows[metric, c]["adjusted_offset_nm"]) for c in CHIPS])
        xy = np.array([[float(rows["width", c][f"pre_wafer_{a}_mm"]) for a in "xy"] for c in CHIPS])
        positions.append(xy - xy[CENTER])
    response = {metric: np.asarray(values) for metric, values in response.items()}
    if not all(np.isfinite(a).all() and np.allclose(a.mean(axis=1), 0) for a in response.values()):
        raise ValueError("Expected finite, design-centered offsets at all five chips of each wafer")
    return np.asarray(positions), response


def features(xy):
    x, y = np.moveaxis(xy / REFERENCE_RADIUS_MM, -1, 0)
    r2 = x*x + y*y
    center = np.zeros_like(y)
    center[:, CENTER] = 1
    return {
        "no_position": np.empty((*y.shape, 0)),
        "xy_plane": np.stack((x, y), axis=-1),
        "radial_quadratic": r2[..., None],
        "radial_quadratic_plus_y": np.stack((r2, y), axis=-1),
        "radial_gaussian_plus_y": np.stack((np.exp(-2*r2), y), axis=-1),
        "center_indicator_plus_y": np.stack((center, y), axis=-1),
    }


def demean(values):
    return values - values.mean(axis=1, keepdims=True)


def fit(values, design):
    n = design.shape[-1]
    if n == 0:
        return np.empty(0)
    x = demean(design).reshape(-1, n)
    beta, _, rank, _ = np.linalg.lstsq(x, demean(values).ravel(), rcond=None)
    return beta if rank == n else None


def rmse(errors):
    return float(np.sqrt(np.mean(np.square(errors))))


def evaluate(response, design, metric, model):
    predictions = []
    centered_design = demean(design)
    wafer_errors = []
    for i, wafer in enumerate(WAFERS):
        keep = np.arange(len(WAFERS)) != i
        beta = fit(response[keep], design[keep])
        assert beta is not None
        predicted = centered_design[i] @ beta
        for chip, observed, fitted in zip(CHIPS, response[i], predicted, strict=True):
            wafer_errors.append(observed - fitted)
            predictions.append(dict(metric=metric, model=model, validation="leave_one_wafer_out",
                                    wafer=wafer, chip=chip, observed_nm=observed, predicted_nm=fitted))
    position_errors = {}
    for i, chip in enumerate(CHIPS):
        keep = np.arange(len(CHIPS)) != i
        beta = fit(response[:, keep], design[:, keep])
        if beta is None:
            continue
        feature_delta = design[:, i] - design[:, keep].mean(axis=1)
        y = response[:, i] - response[:, keep].mean(axis=1)
        predicted = feature_delta @ beta
        position_errors[chip] = y - predicted
        for wafer, observed, fitted in zip(WAFERS, y, predicted, strict=True):
            predictions.append(dict(metric=metric, model=model, validation="leave_one_position_out_all_wafers",
                                    wafer=wafer, chip=chip, observed_nm=observed, predicted_nm=fitted))
    position_all = (rmse(np.concatenate(list(position_errors.values()))) if len(position_errors) == len(CHIPS) else "")
    center_error = rmse(position_errors[CHIPS[CENTER]]) if CHIPS[CENTER] in position_errors else ""
    beta = fit(response, design)
    fit_at_sampled_positions = centered_design @ beta
    outer = np.arange(len(CHIPS)) != CENTER
    center_vs_outer = (fit_at_sampled_positions[:, CENTER] - fit_at_sampled_positions[:, outer].mean(axis=1)).mean()
    summary = dict(metric=metric, model=model, parameters=len(beta), known_position_new_wafer_rmse_nm=rmse(wafer_errors),
                   unseen_position_rmse_nm=position_all, unseen_center_rmse_nm=center_error,
                   n_positions_predictable=len(position_errors), fitted_center_minus_outer_nm=center_vs_outer)
    return summary, predictions, beta, fit_at_sampled_positions


def plot(out, xy, data, summary, betas):
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 8.7), layout="constrained")
    xy_mean = xy.mean(axis=0)
    mean_width = data["width"].mean(axis=0)
    ax = axs[0, 0]
    ax.axhline(0, c="#c5cdd5", lw=.8, zorder=0)
    ax.axvline(0, c="#c5cdd5", lw=.8, zorder=0)
    ax.scatter(*xy_mean.T, c=np.where(mean_width > 0, "#2575a1", "#577083"), s=100)
    for (x, y), v in zip(xy_mean, mean_width, strict=True):
        ax.annotate(f"{v:+.1f} nm", (x,y), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9)
    ax.set(xlim=(-42,42), ylim=(-40,47), xlabel="X from sampled center (mm)", ylabel="Y from sampled center (mm)",
           title="Linewidth offsets vs. the five-chip mean")
    ax.set_aspect("equal", adjustable="box")

    bars_x = np.arange(len(MODEL_LABELS))
    labels = [label.replace(" + ", "\n+ ") for label in MODEL_LABELS.values()]
    lookup = {(r["metric"], r["model"]): r for r in summary}
    for ax, key, title in zip((axs[0, 1], axs[1, 1]), ("known_position_new_wafer_rmse_nm", "unseen_position_rmse_nm"),
                              ("Hold out a wafer at known positions", "Hold out a position from all wafers"), strict=True):
        for j, (metric, label, color) in enumerate((("width", "Linewidth", "#2575a1"), ("gap", "Gap", "#c08749"))):
            vals = [lookup[metric, model][key] for model in MODEL_LABELS]
            mask = np.array([v != "" for v in vals])
            ax.bar(bars_x[mask] + (j-.5)*.33, np.array([float(v) for v in vals if v != ""]),
                   width=.33, color=color, label=label)
        ax.set(xticks=bars_x, xticklabels=labels, ylabel="Prediction RMSE (nm)", title=title)
        ax.tick_params(axis="x", labelsize=8.3)
        ax.margins(y=.17)
        ax.legend(frameon=False, fontsize=8)
        if key == "unseen_position_rmse_nm":
            ax.text(bars_x[-1], 1.2, "unavailable\nwithout center", ha="center", fontsize=7.2, color="#56636f")

    ax = axs[1, 0]
    radii = np.linspace(0, 32.5, 180)
    r2 = (radii / REFERENCE_RADIUS_MM)**2
    ax.axvspan(.35, 31.85, color="#e5ebf1", alpha=.75)
    ax.plot(radii, betas["width", "radial_quadratic_plus_y"][0]*r2, lw=2, color="#2575a1", label="Radius² + Y")
    ax.plot(radii, betas["width", "radial_gaussian_plus_y"][0]*(np.exp(-2*r2)-1), lw=2, ls="--",
            color="#88552e", label="Gaussian + Y")
    x_axis = np.array([0, 32.0])
    delta = [0, mean_width[[0, 4]].mean()-mean_width[CENTER]]
    ax.scatter(x_axis, delta, color="#172c3e", zorder=8, label="Sampled center and ±X mean")
    ax.set(xlabel="Distance along X from sampled center (mm)", ylabel="Linewidth effect relative to center (nm)",
           title="Different curves between the same samples")
    ax.text(15, -14, "No paired chip positions here", ha="center", color="#536273", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    fig.get_layout_engine().set(rect=(0, .055, 1, .94))
    fig.text(.5, .012, "Models use equal wafer weights and matched designs. The test holds out position-fit data from the existing segmentation measurements.",
             ha="center", fontsize=9)
    fig.savefig(out / "position_model_comparison.png", dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--experiment", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    xy, data = read_chip_data(args.experiment)
    design = features(xy)
    summary, predictions, coeffs, chip_fits = [], [], [], []
    betas = {}
    for metric in METRICS:
        for name in MODEL_LABELS:
            row, fold_rows, beta, values = evaluate(data[metric], design[name], metric, name)
            summary.append(row)
            predictions.extend(fold_rows)
            betas[metric, name] = beta
            coeffs.extend(dict(metric=metric, model=name, feature=key, estimate_nm=value)
                         for key, value in zip(FEATURE_LABELS[name], beta, strict=True))
            for i, chip in enumerate(CHIPS):
                chip_fits.append(dict(metric=metric, model=name, chip=chip,
                                      observed_mean_offset_nm=data[metric][:, i].mean(), fitted_mean_offset_nm=values[:, i].mean()))
    write_csv(args.out / "position_model_summary.csv", summary)
    write_csv(args.out / "position_model_validation.csv", predictions)
    write_csv(args.out / "position_model_coefficients.csv", coeffs)
    write_csv(args.out / "position_model_sampled_fits.csv", chip_fits)
    plot(args.out, xy, data, summary, betas)
    for row in summary:
        print(row["metric"], row["model"], f"wafer RMSE {row['known_position_new_wafer_rmse_nm']:.2f}",
              f"position RMSE {row['unseen_position_rmse_nm']}")


if __name__ == "__main__":
    main()
