"""DriveNarrate++ 论文图表生成工具。

生成论文中的关键图表:
1. Intervention Scatter Plot (Fig 6): ΔTraj vs ΔExp 散点图
2. Subgraph Dropout Curve (Fig 5): ADE/CR vs dropout ratio
3. Ablation Table (Table 4): LaTeX 格式的消融实验表
4. Main Results Table (Table 2): 主实验对比表
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


def _safe_import_matplotlib():
    """安全导入 matplotlib，设置非交互后端。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


# ---------- 1. Intervention Scatter Plot ----------


def plot_intervention_scatter(
    results_json_paths: Dict[str, str],
    output_path: str,
    figsize: tuple = (6, 5),
) -> None:
    """生成干预分析散点图。

    Args:
        results_json_paths: {label: intervention_results.json} 映射
        output_path: 输出图片路径
        figsize: 图片尺寸
    """
    plt = _safe_import_matplotlib()
    fig, ax = plt.subplots(figsize=figsize)

    colors = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0"]
    markers = ["o", "s", "^", "D"]

    for idx, (label, json_path) in enumerate(results_json_paths.items()):
        with open(json_path) as f:
            results = json.load(f)

        delta_traj = [r["delta_trajectory"] for r in results]
        delta_exp = [r["delta_explanation"] for r in results]

        color = colors[idx % len(colors)]
        marker = markers[idx % len(markers)]

        ax.scatter(
            delta_traj, delta_exp,
            alpha=0.4, s=15, c=color, marker=marker, label=label,
        )

        # 拟合回归线
        if len(delta_traj) > 2:
            dt = np.array(delta_traj)
            de = np.array(delta_exp)
            if np.std(dt) > 1e-8:
                coeffs = np.polyfit(dt, de, 1)
                x_line = np.linspace(dt.min(), dt.max(), 100)
                y_line = np.polyval(coeffs, x_line)
                r = np.corrcoef(dt, de)[0, 1]
                ax.plot(x_line, y_line, color=color, linewidth=1.5,
                        linestyle="--", label=f"{label} (r={r:.3f})")

    ax.set_xlabel(r"$\Delta$Trajectory (L2)", fontsize=12)
    ax.set_ylabel(r"$\Delta$Explanation (1 - cos sim)", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  散点图已保存: {output_path}")


# ---------- 2. Subgraph Dropout Curve ----------


def plot_dropout_curve(
    dropout_json_paths: Dict[str, str],
    output_path: str,
    figsize: tuple = (8, 4),
) -> None:
    """生成 Subgraph Dropout 曲线图。

    Args:
        dropout_json_paths: {label: dropout_analysis.json} 映射
        output_path: 输出图片路径
    """
    plt = _safe_import_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    colors = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0"]
    linestyles = ["-", "--", "-.", ":"]

    for idx, (label, json_path) in enumerate(dropout_json_paths.items()):
        with open(json_path) as f:
            data = json.load(f)

        ratios = [d["ratio"] * 100 for d in data]  # 百分比
        ades = [d["ade"] for d in data]
        crs = [d["cr"] for d in data]

        color = colors[idx % len(colors)]
        ls = linestyles[idx % len(linestyles)]

        ax1.plot(ratios, ades, color=color, linestyle=ls,
                 marker="o", markersize=4, linewidth=1.5, label=label)
        ax2.plot(ratios, crs, color=color, linestyle=ls,
                 marker="s", markersize=4, linewidth=1.5, label=label)

    ax1.set_xlabel("Dropout Ratio (%)", fontsize=11)
    ax1.set_ylabel("ADE (m)", fontsize=11)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel("Dropout Ratio (%)", fontsize=11)
    ax2.set_ylabel("CR (%)", fontsize=11)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Dropout 曲线图已保存: {output_path}")


# ---------- 3. LaTeX 表格生成 ----------


def generate_ablation_latex(
    metrics_csv: str,
    output_path: str,
) -> None:
    """从 CSV 生成论文 Table 4 (Core Ablation) 的 LaTeX 代码。

    Args:
        metrics_csv: 包含各变体指标的 CSV 文件
        output_path: 输出 .tex 文件路径
    """
    with open(metrics_csv) as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    # 变体显示名映射
    display_names = {
        "parallel": "Parallel-Dec.",
        "shared_latent": "Shared-Latent",
        "static_slot": "Static-Slot",
        "full_context": "Full-Context",
        "ours_no_ccl": "Ours w/o CCL",
        "ours": r"\textbf{Ours (Full)}",
    }

    # 找最优值（ADE/FDE/CR 越小越好，SSA/ROR/PA 越大越好）
    def _best(key: str, lower_better: bool = True):
        vals = [float(r[key]) for r in rows if r[key]]
        return min(vals) if lower_better else max(vals)

    best = {
        "ADE": _best("ADE"), "FDE": _best("FDE"),
        "CR": _best("CR"), "SSA": _best("SSA", False),
        "ROR": _best("ROR", False), "PA": _best("PA", False),
    }

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Core ablation study on nuScenes val set.}",
        r"\label{tab:ablation}",
        r"\small",
        r"\begin{tabular}{l|cc|ccc|cc}",
        r"\toprule",
        r"Method & ADE$\downarrow$ & FDE$\downarrow$ & CR$\downarrow$ & CR\textsubscript{lon}$\downarrow$ & CR\textsubscript{lat}$\downarrow$ & SSA$\uparrow$ & PA$\uparrow$ \\",
        r"\midrule",
    ]

    # 按指定顺序输出
    order = ["parallel", "shared_latent", "static_slot",
             "full_context", "ours_no_ccl", "ours"]

    for variant_key in order:
        row = next((r for r in rows if r["variant"] == variant_key), None)
        if row is None:
            continue

        name = display_names.get(variant_key, variant_key)

        def _fmt(key: str, lower_better: bool = True) -> str:
            val = float(row[key])
            s = f"{val:.2f}" if key in ("ADE", "FDE") else f"{val:.1f}"
            if abs(val - best.get(key, val)) < 1e-6:
                return r"\textbf{" + s + "}"
            return s

        line = (
            f"  {name} & "
            f"{_fmt('ADE')} & {_fmt('FDE')} & "
            f"{_fmt('CR')} & {_fmt('CR_lon')} & {_fmt('CR_lat')} & "
            f"{_fmt('SSA', False)} & {_fmt('PA', False)} \\\\"
        )
        lines.append(line)

        # 在 full_context 和 ours_no_ccl 之间加分隔线
        if variant_key == "full_context":
            lines.append(r"\midrule")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])

    tex = "\n".join(lines)
    with open(output_path, "w") as f:
        f.write(tex)
    print(f"  LaTeX 表格已保存: {output_path}")


# ---------- CLI ----------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate figures and tables for DriveNarrate++ paper."
    )
    sub = parser.add_subparsers(dest="command")

    # 散点图
    p1 = sub.add_parser("scatter", help="Intervention scatter plot")
    p1.add_argument("--ours", required=True, help="Ours intervention JSON")
    p1.add_argument("--no-ccl", required=True, help="w/o CCL intervention JSON")
    p1.add_argument("--output", default="figures/intervention_scatter.pdf")

    # Dropout 曲线
    p2 = sub.add_parser("dropout", help="Subgraph dropout curve")
    p2.add_argument("--ours", required=True, help="Ours dropout JSON")
    p2.add_argument("--no-ccl", default=None, help="w/o CCL dropout JSON")
    p2.add_argument("--output", default="figures/dropout_curve.pdf")

    # LaTeX 表
    p3 = sub.add_parser("latex", help="Generate LaTeX ablation table")
    p3.add_argument("--csv", required=True, help="metrics.csv")
    p3.add_argument("--output", default="figures/ablation_table.tex")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    # 确保输出目录存在
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    if args.command == "scatter":
        paths = {"Ours": args.ours, "w/o CCL": args.no_ccl}
        plot_intervention_scatter(paths, args.output)

    elif args.command == "dropout":
        paths = {"Ours": args.ours}
        if args.no_ccl:
            paths["w/o CCL"] = args.no_ccl
        plot_dropout_curve(paths, args.output)

    elif args.command == "latex":
        generate_ablation_latex(args.csv, args.output)


if __name__ == "__main__":
    main()
