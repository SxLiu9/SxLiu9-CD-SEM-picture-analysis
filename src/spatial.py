"""Exploratory within-wafer CD bias, comparing identical grid cells across chips.

The matched-cell panel is balanced: cells missing/invalid in ANY sampled chip are
excluded from that metric. A cell's across-chip mean is removed before comparing
locations. This controls repeated geometry, not every possible process confound.
Bootstrap intervals resample whole cell blocks across all chips, and describe
variation across sampled designs; they are NOT metrology uncertainty or evidence
from independent wafer replicates. No wafer centre or radial model is invented.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

import config
from file_io import read_csv, write_csv
from metadata import grid_cell, site_key

METRICS = (("width", "Linewidth", "d_width"), ("gap", "Gap", "d_gap"))
BLUE, INK = "#2166ac", "#222222"


def number(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return float("nan")


def truth(value):
    return str(value).lower() == "true"


def valid(row, metric):
    return (truth(row.get("pre_ok")) and truth(row.get("post_ok"))
            and np.isfinite(number(row.get("d_" + metric)))
            and (metric != "gap" or (not truth(row.get("pre_connected"))
                                     and not truth(row.get("post_connected")))))


def fit_plane(xy_mm, values):
    origin = xy_mm.mean(axis=0)
    x = np.column_stack((np.ones(len(xy_mm)), xy_mm - origin))
    if len(values) < 4 or np.linalg.matrix_rank(x) < 3:
        return None
    coef = np.linalg.lstsq(x, values, rcond=None)[0]
    fitted = x @ coef
    total = float(np.sum((values - values.mean()) ** 2))
    return {"origin_mm": origin, "coefficients": coef, "fitted": fitted,
            "rmse_nm": float(np.sqrt(np.mean((values - fitted) ** 2))),
            "r2": float(1 - np.sum((values - fitted) ** 2) / total) if total > 1e-12 else None,
            "x": x}


def analyze(rows, bootstrap_samples=config.BOOTSTRAP_SAMPLES):
    if not rows:
        raise ValueError("No measurement rows to analyze.")
    required = {"chip", "grid_col", "grid_row", "d_width", "d_gap", "pre_wafer_x_um", "pre_wafer_y_um"}
    if missing := required - rows[0].keys():
        raise ValueError(f"Spatial analysis needs current coordinate-aware metrics; missing {sorted(missing)}. "
                         "Rerun pairs/analyze or use run_reference.py.")
    identities = [site_key(r) for r in rows]
    if len(identities) != len(set(identities)):
        raise ValueError("Duplicate chip/grid rows would over-weight a location.")
    chips = sorted({r["chip"] for r in rows})
    positions = {}
    for chip in chips:
        xy = np.array([[number(r.get("pre_wafer_x_um")), number(r.get("pre_wafer_y_um"))]
                       for r in rows if r["chip"] == chip])
        xy = xy[np.isfinite(xy).all(axis=1)]
        positions[chip] = xy.mean(axis=0) / 1000 if len(xy) else np.array([np.nan, np.nan])
    if not any(np.isfinite(p).all() for p in positions.values()):
        raise ValueError("No pre-etch Wafer_coordinate metadata; supply raw cond.txt files.")
    designs = sorted({grid_cell(r) for r in rows})
    result = {"chips": chips, "positions": positions, "n_rows": len(rows),
              "n_valid_pairs": sum(truth(r.get("pre_ok")) and truth(r.get("post_ok")) for r in rows),
              "metrics": {}, "sources": sorted({r.get("measurement_source", "unknown") for r in rows})}
    rng = np.random.default_rng(config.BOOTSTRAP_SEED)
    for metric, label, key in METRICS:
        by_chip = {chip: {} for chip in chips}
        for row in rows:
            if valid(row, metric):
                by_chip[row["chip"]][grid_cell(row)] = row
        common = sorted(set.intersection(*(set(v) for v in by_chip.values())))
        matrix = np.array([[number(by_chip[chip][c][key]) for c in common] for chip in chips])
        entries = []
        for chip in chips:
            values = [number(r[key]) for r in by_chip[chip].values()]
            entries.append({"metric": metric, "chip": chip,
                            "pre_wafer_x_mm": positions[chip][0], "pre_wafer_y_mm": positions[chip][1],
                            "n_valid": len(values), "n_common_cells": len(common),
                            "raw_bias_mean_nm": float(np.mean(values)) if values else np.nan,
                            "raw_bias_sd_nm": float(np.std(values, ddof=1)) if len(values) > 1 else np.nan,
                            "matched_bias_mean_nm": np.nan, "adjusted_offset_nm": np.nan,
                            "design_bootstrap_ci_low_nm": np.nan, "design_bootstrap_ci_high_nm": np.nan})
        model = None
        offsets = np.full(len(chips), np.nan)
        baseline = np.array([])
        if common and len(chips) >= 2:
            baseline = matrix.mean(axis=0)
            offsets = (matrix - baseline).mean(axis=1)
            sample_indices = rng.integers(len(common), size=(bootstrap_samples, len(common)))
            boot_offsets = (matrix - baseline)[:, sample_indices].mean(axis=2).T
            ci = np.percentile(boot_offsets, [2.5, 97.5], axis=0)
            for i, entry in enumerate(entries):
                entry.update(matched_bias_mean_nm=float(matrix[i].mean()), adjusted_offset_nm=float(offsets[i]),
                             design_bootstrap_ci_low_nm=float(ci[0, i]), design_bootstrap_ci_high_nm=float(ci[1, i]))
            xy = np.array([positions[c] for c in chips])
            if np.isfinite(xy).all():
                model = fit_plane(xy, offsets)
                if model:
                    boot_coef = np.linalg.lstsq(model["x"], boot_offsets.T, rcond=None)[0].T
                    model["coef_ci"] = np.percentile(boot_coef, [2.5, 97.5], axis=0)
                    observed, predicted = [], []
                    if len(chips) >= 5:
                        for i in range(len(chips)):
                            keep = np.arange(len(chips)) != i
                            # Recompute design baselines INSIDE each fold; held-out values never train the model.
                            train_baseline = matrix[keep].mean(axis=0)
                            train = (matrix[keep] - train_baseline).mean(axis=1)
                            fold = fit_plane(xy[keep], train)
                            if fold is None:
                                continue
                            observed.append(float((matrix[i] - train_baseline).mean()))
                            predicted.append(float(np.r_[1, xy[i] - fold["origin_mm"]] @ fold["coefficients"]))
                    model["loco_n"] = len(observed)
                    model["loco_baseline_rmse_nm"] = float(np.sqrt(np.mean(np.square(observed)))) if observed else None
                    model["loco_plane_rmse_nm"] = float(np.sqrt(np.mean((np.array(observed) - predicted) ** 2))) if observed else None
        design_rows = []
        for c in designs:
            values = [number(v[c][key]) for v in by_chip.values() if c in v]
            design_rows.append({"metric": metric, "grid_col": c[0], "grid_row": c[1], "n_valid_chips": len(values),
                                "common_to_all_chips": c in common,
                                "bias_mean_nm": float(np.mean(values)) if values else np.nan})
        result["metrics"][metric] = {"label": label, "entries": entries, "common": common,
                                      "matrix": matrix, "baseline": baseline, "offsets": offsets,
                                      "design_rows": design_rows, "model": model,
                                      "n_excluded_from_matching": sum(len(v) for v in by_chip.values()) - matrix.size}
    return result


def save_figure(fig, name):
    fig.savefig(config.out("figures", name + ".png"), dpi=240, bbox_inches="tight")
    fig.savefig(config.out("figures", name + ".svg"), bbox_inches="tight")
    plt.close(fig)


def figures(rows, result, wafer="W1"):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.facecolor": "white"})
    chips = result["chips"]
    fig, ax = plt.subplots(figsize=(7.2, 5.8), layout="constrained")
    for chip in chips:
        xy = np.array([[number(r["pre_wafer_x_um"]) / 1000, number(r["pre_wafer_y_um"]) / 1000]
                       for r in rows if r["chip"] == chip])
        ax.scatter(*xy.T, s=10, color="#777777", alpha=0.5)
        p = result["positions"][chip]
        ax.annotate(f"chip {chip}", p, xytext=(7, 7), textcoords="offset points", fontsize=10)
    ax.set(xlabel="Pre-etch wafer X (mm; instrument frame)", ylabel="Pre-etch wafer Y (mm; instrument frame)",
           title=f"{wafer} sampling: {len(rows)} pre-etch sites across {len(chips)} chips")
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.2)
    fig.get_layout_engine().set(rect=(0, .08, 1, 1))
    fig.text(.5, .025, "Points are measured structures. Wafer centre and axis orientation are not calibrated here.",
             ha="center", fontsize=8)
    save_figure(fig, "01_sampling")

    fig, axs = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    for j, (metric, label, _) in enumerate(METRICS):
        data = result["metrics"][metric]
        values = data["offsets"]
        finite = np.isfinite(values)
        if not finite.any():
            for ax in axs[:, j]:
                ax.text(.5, .5, "No cells valid in every sampled chip", ha="center", transform=ax.transAxes)
            continue
        limit = max(float(np.nanmax(np.abs(values))), 1.0)
        xy = np.array([result["positions"][c] for c in chips])
        norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
        p = axs[0, j].scatter(*xy.T, c=values, cmap="RdBu_r", norm=norm, s=500, edgecolors=INK)
        for k, chip in enumerate(chips):
            axs[0, j].annotate(f"{chip}\n{values[k]:+.1f}", xy[k], xytext=(12, 0), textcoords="offset points", va="center")
        axs[0, j].set(xlabel="Pre wafer X (mm)", ylabel="Pre wafer Y (mm)", title=f"{label}: design-adjusted location offset")
        axs[0, j].set_aspect("equal", adjustable="datalim")
        axs[0, j].margins(.35)
        fig.colorbar(p, ax=axs[0, j], label="Offset from matched-design mean (nm)", shrink=.8)
        ax = axs[1, j]
        for k, e in enumerate(data["entries"]):
            ax.plot([e["design_bootstrap_ci_low_nm"], e["design_bootstrap_ci_high_nm"]], [k, k], color=BLUE, lw=2)
            ax.scatter(e["adjusted_offset_nm"], k, color=BLUE, zorder=3)
        ax.axvline(0, color="#777777", lw=1, ls="--")
        ax.set(yticks=range(len(chips)), yticklabels=chips, xlabel="Design-adjusted offset (nm)", ylabel="Chip ID",
               title=f"{len(data['common'])} identical grid cells per chip")
        ax.invert_yaxis()
    fig.get_layout_engine().set(rect=(0, .08, 1, 1))
    fig.text(.5, .025, "Bars: 95% bootstrap intervals across matched design cells; conditional on these chips and masks.\n"
             "These are not physical measurement uncertainty or independent-wafer confidence intervals.", ha="center", fontsize=9)
    save_figure(fig, "02_bias_by_position")

    fig, axs = plt.subplots(1, 2, figsize=(11, 5.2), layout="constrained")
    for ax, (metric, label, _) in zip(axs, METRICS):
        a = np.full((6, 6), np.nan)
        ns = np.zeros((6, 6), int)
        for d in result["metrics"][metric]["design_rows"]:
            i, j = d["grid_row"] - 1, d["grid_col"] - 1
            a[i, j], ns[i, j] = d["bias_mean_nm"], d["n_valid_chips"]
        if np.isfinite(a).any():
            palette = plt.get_cmap("viridis").copy()
            palette.set_bad("#eeeeee")
            im = ax.imshow(a, origin="lower", cmap=palette)
            threshold = (np.nanmin(a) + np.nanmax(a)) / 2
            for i in range(6):
                for j in range(6):
                    if np.isfinite(a[i, j]):
                        ax.text(j, i, f"{a[i,j]:+.0f}\nn={ns[i,j]}", ha="center", va="center", fontsize=8,
                                color="white" if a[i,j] < threshold else "black")
                    else:
                        ax.text(j, i, "n=0", ha="center", va="center", fontsize=8, color="#666666")
            fig.colorbar(im, ax=ax, label="Mean post - pre (nm)", shrink=.8)
        ax.set(xticks=range(6), xticklabels=config.GRID, yticks=range(6), yticklabels=config.GRID,
               xlabel="Grid column (geometry index)", ylabel="Grid row (geometry index)", title=f"{label}: raw etch bias")
    fig.get_layout_engine().set(rect=(0, .08, 1, 1))
    fig.text(.5, .025, "Grid indices also encode different designs; this is not a pure within-chip position effect.\n"
             "Gap excludes connected structures. Grey cells have no valid separated pairs.",
             ha="center", fontsize=9)
    save_figure(fig, "03_design_bias")

    fig, axs = plt.subplots(1, 2, figsize=(11, 5.1), layout="constrained")
    for ax, (metric, label, _) in zip(axs, METRICS):
        data = result["metrics"][metric]
        model = data["model"]
        if model is None:
            ax.text(.5, .5, "Insufficient distinct 2D locations for a plane", ha="center", transform=ax.transAxes)
            continue
        values, fitted = data["offsets"], model["fitted"]
        colors = plt.get_cmap("tab10")
        for k, chip in enumerate(chips):
            ax.scatter(values[k], fitted[k], s=45, color=colors(k % 10), label=f"chip {chip}")
        lo, hi = min(values.min(), fitted.min()), max(values.max(), fitted.max())
        pad = max((hi - lo) * .2, 1)
        ax.plot([lo-pad, hi+pad], [lo-pad, hi+pad], color="#777777", ls="--", lw=1)
        ax.set(xlabel="Observed adjusted offset (nm)", ylabel="Plane fitted offset (nm)", title=f"{label}: exploratory X/Y gradient")
        b = model["coefficients"]
        note = f"X: {b[1]:+.2f} nm/mm; Y: {b[2]:+.2f} nm/mm\nFit RMSE: {model['rmse_nm']:.1f} nm"
        if model["loco_n"]:
            note += (f"\nLeave-one-chip-out RMSE:\ndesign-only {model['loco_baseline_rmse_nm']:.1f}; "
                     f"+ X/Y {model['loco_plane_rmse_nm']:.1f} nm")
        ax.text(.04, .96, note, transform=ax.transAxes, va="top", fontsize=9)
        ax.legend(loc="lower right", fontsize=8, frameon=False)
        ax.margins(.25)
    fig.get_layout_engine().set(rect=(0, .08, 1, 1))
    fig.text(.5, .025, "Only sampled chip locations are fitted. No spatial interpolation, wafer-edge extrapolation or causal claim.",
             ha="center", fontsize=9)
    save_figure(fig, "04_gradient_check")


def report(rows, result, wafer="W1"):
    chips = result["chips"]
    matched = sum(bool(row.get("post_image")) for row in rows)
    lines = [f"# {wafer}: etch CD bias and wafer position", "", "Etch bias = post - pre; all dimensions in nm.",
             "Position uses PRE-etch wafer acquisition coordinates in mm. No calibrated wafer centre is assumed.", "",
             f"- Pre-etch sites: {len(rows)}; matched pairs: {matched}; measurable before and after: {result['n_valid_pairs']}; sampled chips: {len(chips)}.",
             f"- Measurement source: {', '.join(result['sources'])}.",
             "- Width = vertical-trace outer-footprint width. Gap excludes connected structures in either state.",
             "- Pixel scales come from each image's Field_Size / Pixel metadata, separately for pre and post.", "",
             "## Spatial relationship", "",
             "Compare the same grid cell across all sampled chips; subtract that cell's mean bias across chips, then average by chip.",
             "This avoids interpreting different design widths/gaps as a position effect. It assumes a grid cell is the same design across chips.", ""]
    for metric, label, _ in METRICS:
        data = result["metrics"][metric]
        lines += [f"### {label}", "", f"Common valid design cells per chip: {len(data['common'])}. "
                  f"Valid observations excluded to balance the panel: {data['n_excluded_from_matching']}.", "",
                  "| Chip | X (mm) | Y (mm) | Raw mean bias | Matched mean bias | Adjusted offset | Design-bootstrap 95% interval |",
                  "|---|---:|---:|---:|---:|---:|---|" ]
        for e in data["entries"]:
            lines.append(f"| {e['chip']} | {e['pre_wafer_x_mm']:.2f} | {e['pre_wafer_y_mm']:.2f} | "
                         f"{e['raw_bias_mean_nm']:.1f} | {e['matched_bias_mean_nm']:.1f} | {e['adjusted_offset_nm']:+.1f} | "
                         f"[{e['design_bootstrap_ci_low_nm']:+.1f}, {e['design_bootstrap_ci_high_nm']:+.1f}] |")
        model = data["model"]
        if model:
            b, o = model["coefficients"], model["origin_mm"]
            lines += ["", f"Exploratory plane: adjusted offset (nm) = {b[0]:+.3f} "
                      f"{b[1]:+.3f} * (X - {o[0]:.3f}) {b[2]:+.3f} * (Y - {o[1]:.3f}), with X/Y in mm.",
                      f"Training fit RMSE = {model['rmse_nm']:.2f} nm; only {len(chips)} spatial locations."]
            if model["loco_n"]:
                better = model["loco_plane_rmse_nm"] < model["loco_baseline_rmse_nm"]
                lines += [f"Leave-one-chip-out RMSE: design-only = {model['loco_baseline_rmse_nm']:.2f} nm; "
                          f"design + plane = {model['loco_plane_rmse_nm']:.2f} nm. "
                          f"The plane {'improves' if better else 'does not improve'} this held-out check."]
        else:
            lines += ["", "No plane fitted: need a common design panel and at least four non-collinear chip locations with wafer coordinates."]
        lines += [""]
    lines += ["## Meeting figure order", "", "1. `01_sampling`: where the paired measurements were taken and the limited spatial coverage.",
              "2. `02_bias_by_position`: the main result, comparing identical designs across chips; positive means larger bias than the matched-design average.",
              "3. `03_design_bias`: show that geometry matters; grid position and geometry are confounded.",
              "4. `04_gradient_check`: X/Y slope and held-out check; a good training fit alone does not establish predictability.",
              "5. Existing `hitachi.png`: separate measurement-reference agreement from etch bias.", "",
              "## Limits and additional data", "", "- Bootstrap intervals condition on these chips, segmentation and calibration; they are not metrology uncertainty.",
              "- One wafer and a few sampled chip locations do not establish a causal process mechanism or wafer-to-wafer reproducibility.",
              "- A wafer-centre/orientation calibration is needed for reliable centre-to-edge/radial claims.",
              "- Grid-to-design/layout documentation is needed to verify identical designs and distinguish geometry from within-chip position.",
              "- Repeat images, independent edge validation and the Hitachi measurement recipe are needed to quantify physical measurement uncertainty.",
              "- This analysis reports observed differences; it does not modify images, subtract fitted bias from measurements, or define pass/fail limits.", "",
              "Method background: https://www.itl.nist.gov/div898/handbook/pri/section3/pri332.htm", ""]
    config.out("meeting_report.md").write_text("\n".join(lines), encoding="utf-8")
    width, gap = result["metrics"]["width"], result["metrics"]["gap"]
    brief = [f"# 周一组会：{wafer} 刻蚀 CD bias 与位置", "",
             "所有测量值保留为原始测量；空间分析只描述关联，没有用拟合曲线修正数据。", "",
             "## 第 1 页：测了哪里、怎样测", "", "图：`figures/01_sampling.png`。", "",
             f"- {wafer} 有 {len(rows)} 个刻蚀前位置，其中 {matched} 对匹配、{result['n_valid_pairs']} 对可测，覆盖 {len(chips)} 个芯片位置。",
             "- U-Net 提供轮廓掩膜，按当前代码测量，并用各图元数据换算为 nm。",
             "- Etch bias = Post − Pre。正值表示变大，负值表示变小；不代表合格或不合格。",
             "- X/Y 是 pre 图像元数据中的晶圆坐标；图中没有假定晶圆中心或绘制未经校准的晶圆边界。", "",
             "## 第 2 页：相同设计在不同位置的差异", "", "图：`figures/02_bias_by_position.png`。", "",
             f"- 线宽使用各芯片共同有效的 {len(width['common'])} 个网格设计；间隙使用 {len(gap['common'])} 个。",
             "- 先对每个设计减去它在各芯片上的平均 bias，再按芯片汇总。",
             "- 图中 +10 nm 的意思是比相同设计的平均刻蚀变化大 10 nm，不是该位置总共只变化 10 nm。"]
    finite_entries = [e for e in width["entries"] if np.isfinite(e["adjusted_offset_nm"])]
    if finite_entries:
        highest = max(finite_entries, key=lambda e: e["adjusted_offset_nm"])
        brief += [f"- 当前线宽偏移最大的是芯片 ({highest['chip']})：调整后 {highest['adjusted_offset_nm']:+.1f} nm；"
                  f"其共同设计的实际平均刻蚀线宽变化为 {highest['matched_bias_mean_nm']:+.1f} nm。"]
    brief += ["- 误差线只表示在这些芯片和掩膜条件下，跨设计重采样的区间；不是仪器精度或跨晶圆置信度。", "",
              "## 第 3 页：位置关系能否预测", "", "图：`figures/04_gradient_check.png`。", "",
              "分别拟合 X/Y 方向梯度，并每次留出一个芯片，比较加入位置前后的预测误差。误差越小越好。"]
    for name, data in (("线宽", width), ("间隙", gap)):
        model = data["model"]
        if model and model["loco_n"]:
            brief += [f"- {name}：只按设计预测的 RMSE 为 {model['loco_baseline_rmse_nm']:.2f} nm；"
                      f"加入 X/Y 后为 {model['loco_plane_rmse_nm']:.2f} nm。"]
    brief += ["- 五个位置的结果属于探索性观察，不能认定已得到可推广的工艺规律。", "",
              "## 备用图与读表", "", "- `03_design_bias.png`：解释为什么必须控制设计；网格位置同时对应不同几何设计。",
              "- `hitachi.png`：Post 与 Hitachi 参考值的对照，不是刻蚀 CD bias，也不是传统方法与 U-Net 的精度对照。",
              "- `metrics.csv`：每个位置的 Pre、Post、差值、坐标和状态。",
              "- `spatial_by_chip.csv`：原始 bias、共同设计 bias、调整后偏移与区间。",
              "- `spatial_model.csv`：X/Y 斜率（nm/mm）及留出芯片验证误差。", "",
              "## 后续需确认的资料", "",
              "- 晶圆中心和坐标方向的标定：支持真正的中心到边缘、径向分析。",
              "- 网格与版图的对应文档：确认同一网格在不同芯片确实是同一设计。",
              "- 重复拍摄、人工/独立测量验证、Hitachi 完整边缘/ROI 设置：判断差异有多少来自测量方法。",
              "- 同配方独立晶圆重复：验证位置关系是否可复现；不同配方晶圆不能直接当作同条件重复。", ""]
    config.out("meeting_brief_zh.md").write_text("\n".join(brief), encoding="utf-8")


def main(wafer="W1"):
    rows = read_csv(config.OUT / "metrics.csv")
    result = analyze(rows)
    write_csv(config.out("spatial_by_chip.csv"), [e for d in result["metrics"].values() for e in d["entries"]])
    write_csv(config.out("spatial_by_design.csv"), [e for d in result["metrics"].values() for e in d["design_rows"]])
    site_rows, models = [], []
    for metric, _, key in METRICS:
        data = result["metrics"][metric]
        base = dict(zip(data["common"], data["baseline"]))
        for row in rows:
            if valid(row, metric):
                design = grid_cell(row)
                matched = design in base
                bias = number(row[key])
                site_rows.append({"metric": metric, "chip": row["chip"], "grid_col": design[0], "grid_row": design[1],
                                  "pre_wafer_x_um": row["pre_wafer_x_um"], "pre_wafer_y_um": row["pre_wafer_y_um"],
                                  "etch_bias_nm": bias, "used_in_matched_panel": matched,
                                  "design_baseline_nm": base.get(design, ""),
                                  "adjusted_offset_nm": bias - base[design] if matched else ""})
        model = data["model"]
        if model:
            for i, term in enumerate(("intercept_nm", "x_gradient_nm_per_mm", "y_gradient_nm_per_mm")):
                models.append({"metric": metric, "term": term, "estimate": model["coefficients"][i],
                               "design_bootstrap_ci_low": model["coef_ci"][0, i], "design_bootstrap_ci_high": model["coef_ci"][1, i],
                               "n_chip_locations": len(result["chips"]), "n_common_cells": len(data["common"]),
                               "x_origin_mm": model["origin_mm"][0], "y_origin_mm": model["origin_mm"][1],
                               "fit_rmse_nm": model["rmse_nm"], "fit_r2": model["r2"],
                               "loco_n": model["loco_n"], "loco_baseline_rmse_nm": model["loco_baseline_rmse_nm"],
                               "loco_plane_rmse_nm": model["loco_plane_rmse_nm"]})
    write_csv(config.out("spatial_sites.csv"), site_rows)
    write_csv(config.out("spatial_model.csv"), models)
    figures(rows, result, wafer)
    report(rows, result, wafer)
    print(f"spatial: {len(rows)} pairs, {len(result['chips'])} chip locations; report: {config.OUT / 'meeting_report.md'}")


if __name__ == "__main__":
    main()
