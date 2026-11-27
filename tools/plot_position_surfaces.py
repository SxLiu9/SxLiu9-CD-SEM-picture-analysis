"""Plot the four W1–W9 CD-bias surface fits from a shared camera angle."""

import argparse
from pathlib import Path

from matplotlib.cm import ScalarMappable
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np

from fit_position_models import features, fit, plt, read_chip_data


MODELS = (
    ("radial_quadratic_plus_y", "Quadratic radius + Y"),
    ("radial_gaussian_plus_y", "Gaussian bump + Y"),
)
METRIC_LABELS = (("width", "Linewidth"), ("gap", "Gap"))
AZIMUTH = -48
ELEVATION = 29


def plot_surfaces(experiment, output):
    xy, observed = read_chip_data(experiment)
    chip_xy = xy.mean(axis=0)
    chip_designs = features(xy)

    radii = np.linspace(0, np.linalg.norm(chip_xy, axis=1).max(), 41)
    angles = np.linspace(0, 2 * np.pi, 121)
    radius, angle = np.meshgrid(radii, angles, indexing="ij")
    x = radius * np.cos(angle)
    y = radius * np.sin(angle)
    grid_designs = features(np.stack((x, y), axis=-1))

    fig = plt.figure(figsize=(11, 9), facecolor="white")
    fig.subplots_adjust(left=.035, right=.89, bottom=.077, top=.873, wspace=.04, hspace=.08)
    ink = "#202731"
    muted = "#506071"
    cmap = "RdBu_r"
    norm = TwoSlopeNorm(vmin=-8, vcenter=0, vmax=16)

    for row, (metric, metric_label) in enumerate(METRIC_LABELS):
        for col, (model, model_label) in enumerate(MODELS):
            design = chip_designs[model]
            beta = fit(observed[metric], design)
            if beta is None:
                raise ValueError(f"Cannot fit {model_label} for {metric_label}")
            surface = (grid_designs[model] - design.mean(axis=(0, 1))) @ beta

            ax = fig.add_subplot(2, 2, 2 * row + col + 1, projection="3d", computed_zorder=False)
            ax.view_init(elev=ELEVATION, azim=AZIMUTH)
            ax.set_proj_type("ortho")
            ax.set_box_aspect((1, 1, .58))
            ax.set(
                xlim=(-38, 38), ylim=(-38, 38), zlim=(-8, 16),
                xticks=(-30, 0, 30), yticks=(-30, 0, 30), zticks=(-5, 0, 5, 10, 15),
                xlabel="X (mm)", ylabel="Y (mm)",
            )
            ax.tick_params(labelsize=8, pad=0, colors=muted)
            ax.xaxis.label.set_color(muted)
            ax.yaxis.label.set_color(muted)
            ax.set_title(f"{metric_label}  ·  {model_label}", color=ink, fontsize=12, pad=-1)
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.set_pane_color((.95, .97, .98, 1))

            ax.plot_surface(
                x, y, surface, cmap=cmap, norm=norm, rstride=2, cstride=4,
                edgecolor=(.23, .29, .37, .22), linewidth=.28, alpha=.94, zorder=2,
            )
            ax.scatter(
                *chip_xy.T, observed[metric].mean(axis=0), s=34,
                c=ink, edgecolors="white", linewidths=.8, depthshade=False, zorder=3,
            )

    fig.suptitle("W1–W9 CD-bias surfaces", x=.06, y=.974, ha="left", fontsize=21, color=ink)
    fig.text(
        .06, .922, "Design-adjusted post − pre offsets relative to the five-chip mean",
        color=muted, fontsize=11,
    )
    marker = Line2D([], [], marker="o", color=ink, markeredgecolor="white", linestyle="none")
    fig.legend([marker], ["Measured chip mean"], loc="upper right",
               bbox_to_anchor=(.954, .944), frameon=False, fontsize=10, labelcolor=ink)
    color_axis = fig.add_axes((.902, .262, .017, .437))
    colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=color_axis,
                            ticks=(-8, -4, 0, 4, 8, 12, 16))
    colorbar.set_label("Bias offset (nm)", color=muted, labelpad=8)
    colorbar.ax.tick_params(labelsize=8, colors=muted)
    colorbar.outline.set_edgecolor("#c6cfd7")
    fig.text(
        .06, .048,
        f"All panels use azimuth {AZIMUTH}° and elevation {ELEVATION}°. "
        "X and Y are relative to sampled chip (0,0).",
        color=muted, fontsize=9,
    )
    fig.text(
        .06, .027, "Each dot averages nine wafers. The surfaces estimate offsets away from the five sampled positions.",
        color=muted, fontsize=9,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plot_surfaces(args.experiment, args.out)


if __name__ == "__main__":
    main()
