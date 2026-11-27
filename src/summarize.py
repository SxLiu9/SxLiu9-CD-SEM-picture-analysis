"""Step 5: summary table and figures of Width and Gap from OUT/metrics.csv; prints the agreement with Hitachi.

Width is the vertical trace's line width; Gap is the separation between the horizontal trace's tip and the
vertical trace. Gap statistics use only sites where the two traces are separate before and after etch.

Writes to OUT:
  summary_width_by_grid.csv / summary_gap_by_grid.csv: separate rectangular tables
  figures/width.png       Width per grid column, pre- and post-etch
  figures/gap.png         Gap per grid row, pre- and post-etch
  figures/hitachi.png     post-etch Width and Gap vs Hitachi's
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import config  # noqa: E402
from file_io import read_csv, write_csv  # noqa: E402

GRID = config.GRID
# Plot style: white background, closed thin frame, inward major ticks on the bottom and left only, no minor ticks,
# thin lines, open markers, capped error bars, a narrow sans face (Arial). Figures are sized so that 8-9 pt text
# takes about as much of the canvas as in a journal page, which keeps them from looking crowded.
# Pre- and post-etch differ by marker shape as well as colour, so the figures also read in greyscale.
PRE = dict(color="#1a1a1a", marker="o", label="Pre-etch (resist)")
POST = dict(color="#b2182b", marker="s", label="Post-etch (Si)")
SITE = "#2c5d8f"  # structures in the Hitachi comparison
REF = dict(color="#8c8c8c", linewidth=0.8, linestyle=(0, (5, 3)), zorder=1)  # reference line: where the measured value equals Hitachi's
NOTE = "#555555"  # secondary text: statistics notes
STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.linewidth": 0.7, "axes.edgecolor": "#1a1a1a", "axes.facecolor": "#ffffff", "axes.labelpad": 5,
    "figure.facecolor": "#ffffff", "savefig.facecolor": "#ffffff",
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": False, "ytick.right": False,
    "xtick.major.size": 3.5, "ytick.major.size": 3.5, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "xtick.minor.visible": False, "ytick.minor.visible": False, "xtick.major.pad": 4, "ytick.major.pad": 4,
    "legend.frameon": False, "legend.handlelength": 2.2, "legend.borderaxespad": 0.8, "legend.labelspacing": 0.45,
}


def num(x) -> float:
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def col(rows, k):
    return [num(r.get(k)) for r in rows]


def mean_sd(v) -> tuple[float, float]:
    """Mean and sample standard deviation of the finite values."""
    v = np.asarray([x for x in v if np.isfinite(x)])
    return (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else float("nan")) if len(v) else (float("nan"),) * 2


def stats(rows, keys) -> dict:
    out = {}
    for k in keys:
        out[f"{k}_mean"], out[f"{k}_sd"] = mean_sd(col(rows, k))
    return out


def axes(ax, xlabel, ylabel, title=None):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left")


def series(ax, xs, groups, style):
    """Mean of each group at its exact x, with +-1 SD error bars: thin line, open marker, capped bars."""
    m, sd = np.array([mean_sd(g) for g in groups]).T
    ax.errorbar(np.asarray(xs, float), m, yerr=sd, color=style["color"], marker=style["marker"], label=style["label"],
                linewidth=0.8, markersize=5, markerfacecolor="none", markeredgewidth=0.8,
                elinewidth=0.8, capsize=2.5, capthick=0.8)


def grid_plot(groups_pre, groups_post, name, xlabel, n_note, path):
    fig, ax = plt.subplots(figsize=(5.0, 3.9))
    axes(ax, xlabel, f"Measured {name.lower()} (nm)")
    series(ax, GRID, groups_pre, PRE)
    series(ax, GRID, groups_post, POST)
    ax.set_xticks(GRID)
    ax.set_xlim(GRID[0] - 0.5, GRID[-1] + 0.5)
    ax.legend(loc="lower right")
    # what the points and bars are: a note above the frame, apart from the legend
    ax.text(0, 1.02, f"Points: mean; bars: ±1 SD; {n_note}", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=8, color=NOTE)
    save(fig, path)


def save(fig, name):
    if fig.get_layout_engine() is None:
        fig.tight_layout()
    fig.savefig(config.out("figures", name), dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def agreement(ours, theirs) -> dict:
    s = np.isfinite(ours) & np.isfinite(theirs)
    d = ours[s] - theirs[s]
    return {"n": int(s.sum()), "offset": float(d.mean()) if len(d) else np.nan,
            "sd": float(d.std(ddof=1)) if len(d) > 1 else np.nan,
            "mae_nm": float(np.abs(d).mean()) if len(d) else np.nan,
            "rmse_nm": float(np.sqrt((d*d).mean())) if len(d) else np.nan,
            "r": float(np.corrcoef(ours[s], theirs[s])[0, 1])
            if len(d) > 1 and np.std(ours[s]) > 0 and np.std(theirs[s]) > 0 else np.nan}


def main() -> None:
    rows = read_csv(config.OUT / "metrics.csv", encoding=None)
    ok = [r for r in rows if r["pre_ok"] == "True" and r["post_ok"] == "True"]
    sep = [r for r in ok if r["pre_connected"] == "False" and r["post_connected"] == "False"]
    by_c = lambda k: [col([r for r in ok if int(r["grid_col"]) == c], k) for c in GRID]  # noqa: E731
    by_r = lambda k: [col([r for r in sep if int(r["grid_row"]) == g], k) for g in GRID]  # noqa: E731

    # ---------- table
    table_w, table_g = [], []
    for c in GRID:
        rs = [r for r in ok if int(r["grid_col"]) == c]
        table_w.append({"grid_col": c, "n": len(rs),
                        **stats(rs, ("pre_width", "post_width", "d_width", "hitachi_width"))})
    for g in GRID:
        rs = [r for r in ok if int(r["grid_row"]) == g]
        s = [r for r in sep if int(r["grid_row"]) == g]
        table_g.append({"grid_row": g, "n_separated": len(s),
                        **stats(s, ("pre_gap", "post_gap", "d_gap", "hitachi_gap")),
                        "n_neck_pre": sum(r["pre_connected"] == "True" for r in rs),
                        "n_neck_post": sum(r["post_connected"] == "True" for r in rs)})
    write_csv(config.out("summary_width_by_grid.csv"), table_w)
    write_csv(config.out("summary_gap_by_grid.csv"), table_g)

    # ---------- agreement with Hitachi (post-etch)
    post = [r for r in rows if r["post_ok"] == "True"]
    width_ours, width_hit = np.array(col(post, "post_width")), np.array(col(post, "hitachi_width"))
    gap_ours = np.array(col(post, "post_gap"))
    gap_ours = np.where(gap_ours > 0, gap_ours, np.nan)  # a neck has no Gap to compare
    gap_hit = np.array(col(post, "hitachi_gap"))
    hitachi = {"Width": agreement(width_ours, width_hit), "Gap": agreement(gap_ours, gap_hit)}
    write_csv(config.out("hitachi_agreement.csv"), [{"metric": key, **value} for key, value in hitachi.items()])

    # ---------- figures
    plt.rcParams.update(STYLE)
    n_c = f"n = {min(map(len, by_c('post_width')))}–{max(map(len, by_c('post_width')))} structures per column"
    n_r = f"n = {min(map(len, by_r('post_gap')))}–{max(map(len, by_r('post_gap')))} structures per row"
    grid_plot(by_c("pre_width"), by_c("post_width"), "Width", "Grid column", n_c, "width.png")
    grid_plot(by_r("pre_gap"), by_r("post_gap"), "Gap", "Grid row", n_r, "gap.png")

    fig, axs = plt.subplots(1, 2, figsize=(9.0, 4.4), layout="constrained")
    for ax, tag, name, ours, hit in ((axs[0], "a", "Width", width_ours, width_hit), (axs[1], "b", "Gap", gap_ours, gap_hit)):
        a = hitachi[name]
        axes(ax, f"Hitachi SEM {name.lower()} (nm)", f"Measured {name.lower()} (nm)")
        ax.text(-0.16, 1.02, tag, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")
        ax.text(0, 1.02, f"Post-etch {name.lower()}", transform=ax.transAxes, va="bottom")
        s = np.isfinite(ours) & np.isfinite(hit)
        if not s.any():
            ax.text(.5, .5, "No valid Hitachi reference pairs", transform=ax.transAxes, ha="center")
            continue
        lo, hi = min(ours[s].min(), hit[s].min()), max(ours[s].max(), hit[s].max())
        pad = max(0.06 * (hi - lo), 1.0)
        lo, hi = lo - pad, hi + pad
        ax.plot([lo, hi], [lo, hi], label="Same as Hitachi", **REF)
        ax.scatter(hit[s], ours[s], s=12, facecolors="none", edgecolors=SITE, linewidths=0.6, zorder=2,
                   label=f"Structure (n = {a['n']})")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.legend(loc="upper left")
        note = f"r = {a['r']:.3f}\nmean offset = {a['offset']:+.1f} ± {a['sd']:.1f} nm"
        ax.text(0.96, 0.04, note.replace("-", "\u2212"), transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8, color=NOTE, linespacing=1.4)
    save(fig, "hitachi.png")

    print(f"summarize: {len(ok)}/{len(rows)} structures measurable before and after etch, {len(sep)} with a Gap both times")
    for name, a in hitachi.items():
        print(f"summarize: vs Hitachi, {name}: {a['n']} structures, r={a['r']:.3f}, offset {a['offset']:+.1f} nm, SD {a['sd']:.1f} nm")
