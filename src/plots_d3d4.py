# -*- coding: utf-8 -*-
"""D3/D4 结果图：ΔQ 特征增益、K 敏感性、模型对比、不确定性、量化、散点。"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
os.makedirs(FIG, exist_ok=True)
NAVY, BLUE, TEAL, AMBER, RED, GREY, PURPLE = "#0F2740", "#2563EB", "#0D9488", "#F59E0B", "#DC2626", "#94A3B8", "#7C3AED"


def style(ax, axis="y"):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis=axis, color="#E2E8F0", lw=0.8); ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig); print("saved", name)


def fold_mean(df, col):
    return df.groupby("fold")[col].mean()


def main():
    early = pd.read_csv(os.path.join(RES, "early_metrics_group_policy_K100.csv"))
    dq = pd.read_csv(os.path.join(RES, "dq_metrics_group_policy_K100_stats_dq.csv"))

    # 1) ΔQ 增益（stats-only → stats+DQ）
    models = ["Ridge", "GradientBoosting", "MLP"]
    labels = ["Ridge", "GradientBoosting", "TinyMLP"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for ax, metric, title in [(axes[0], "rmse", "RMSE（循环，越小越好）"), (axes[1], "mape", "MAPE（%，越小越好）")]:
        before = [fold_mean(early[early.model == m], metric).mean() for m in models]
        before_sd = [fold_mean(early[early.model == m], metric).std(ddof=0) for m in models]
        after = [fold_mean(dq[dq.model == m], metric).mean() for m in models]
        after_sd = [fold_mean(dq[dq.model == m], metric).std(ddof=0) for m in models]
        x = np.arange(len(models)); w = 0.36
        ax.bar(x - w / 2, before, w, yerr=before_sd, capsize=3, color=GREY, label="36 维统计特征", error_kw=dict(lw=1.0, ecolor="#475569"))
        ax.bar(x + w / 2, after, w, yerr=after_sd, capsize=3, color=BLUE, label="36 统计 + 15 个 ΔQ 对数特征", error_kw=dict(lw=1.0, ecolor="#1E3A8A"))
        for xi, a, b in zip(x, before, after):
            ax.text(xi - w / 2, a + (3 if metric == "rmse" else 0.25), f"{a:.1f}" if metric == "rmse" else f"{a:.1f}%", ha="center", va="bottom", fontsize=8.5, color="#475569")
            ax.text(xi + w / 2, b + (3 if metric == "rmse" else 0.25), f"{b:.1f}" if metric == "rmse" else f"{b:.1f}%", ha="center", va="bottom", fontsize=8.5, color=BLUE, fontweight="bold")
        ax.set_xticks(x, labels); ax.set_title(title, fontsize=12, fontweight="bold"); style(ax)
        ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.suptitle("加入 ΔQ(V) 放电曲线对数特征后的精度提升（按策略留出 5 折）", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout(); save(fig, "d3_dq_feature_gain.png")

    # 2) 主模型对比
    order = ["Ridge", "ElasticNet", "MLP", "GradientBoosting", "RandomForest"]
    color_map = {"Ridge": BLUE, "ElasticNet": "#60A5FA", "MLP": TEAL, "GradientBoosting": AMBER, "RandomForest": GREY}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    for ax, metric, title in [(axes[0], "rmse", "RMSE（循环）"), (axes[1], "mape", "MAPE（%）")]:
        vals, errs, cols = [], [], []
        for m in order:
            v = fold_mean(dq[dq.model == m], metric)
            vals.append(v.mean()); errs.append(v.std(ddof=0)); cols.append(color_map[m])
        bars = ax.bar(order, vals, yerr=errs, capsize=4, color=cols, width=0.62, error_kw=dict(ecolor="#334155", lw=1.1))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + max(errs) * 0.05 + 2, f"{v:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_title(title, fontsize=12, fontweight="bold"); style(ax)
        ax.tick_params(axis="x", labelrotation=15)
    fig.suptitle("加入 ΔQ 特征后的模型对比（K=100，按策略留出 5 折；TinyMLP 为 5 种子，1697 参数）", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout(); save(fig, "d3_models_dq.png")

    # 3) K 敏感性
    ks = [20, 50, 100]
    base, dqr, gb_r = [], [], []
    for k in ks:
        a = pd.read_csv(os.path.join(RES, f"dq_metrics_group_policy_K{k}_stats_ksweep_stats.csv"))
        b = pd.read_csv(os.path.join(RES, f"dq_metrics_group_policy_K{k}_stats_dq_ksweep.csv"))
        base.append(fold_mean(a[a.model == "Ridge"], "mape").mean())
        dqr.append(fold_mean(b[b.model == "Ridge"], "mape").mean())
        gb_r.append(fold_mean(b[b.model == "GradientBoosting"], "mape").mean())
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.plot(ks, base, "o-", color=GREY, lw=2, ms=8, label="Ridge：仅 36 统计特征")
    ax.plot(ks, dqr, "o-", color=BLUE, lw=2.4, ms=8, label="Ridge：+ ΔQ 对数特征")
    ax.plot(ks, gb_r, "s--", color=AMBER, lw=1.6, ms=7, label="GradientBoosting：+ ΔQ 对数特征")
    for k, v in zip(ks, dqr):
        ax.annotate(f"{v:.2f}%", (k, v), textcoords="offset points", xytext=(14, 8), ha="left", fontsize=9, color=BLUE, fontweight="bold")
    ax.set_xticks(ks); ax.set_xlim(12, 110); ax.set_ylim(8.5, 23.5)
    ax.set_xlabel("已观察的循环数 K"); ax.set_ylabel("MAPE（%）")
    ax.set_title("等多少个循环才够？K 敏感性（按策略留出，5 折）", fontsize=12.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=9); style(ax)
    fig.tight_layout(); save(fig, "d3_k_sensitivity.png")

    # 4) 不确定性覆盖率
    u = pd.read_csv(os.path.join(RES, "uncertainty_summary.csv"))
    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    names = ["DeepEnsemble-MLP(5)\n成员标准差区间", "SplitConformal-Ridge\n训练集内校准分位数"]
    vals = u.set_index("method").loc[["DeepEnsemble-MLP(5)", "SplitConformal-Ridge"], "coverage"].values * 100
    widths = u.set_index("method").loc[["DeepEnsemble-MLP(5)", "SplitConformal-Ridge"], "median_width"].values
    bars = ax.bar(names, vals, color=[AMBER, BLUE], width=0.55)
    for b, v, wd in zip(bars, vals, widths):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"覆盖率 {v:.1f}%\n区间中位宽度 {wd:.0f} 循环", ha="center", va="bottom", fontsize=9)
    ax.axhline(90, color=RED, ls="--", lw=1.4); ax.text(1.45, 91, "名义 90%", color=RED, ha="right", fontsize=9)
    ax.set_ylim(0, 118); ax.set_ylabel("真实覆盖率（%）"); style(ax)
    ax.set_title("不确定性区间：Deep Ensemble 严重欠覆盖，Conformal 校准后接近名义值", fontsize=11.5, fontweight="bold")
    fig.tight_layout(); save(fig, "d3_uncertainty_coverage.png")

    # 5) 量化前后（每折 RMSE）
    ev = pd.read_csv(os.path.join(RES, "quant_eval.csv"))
    fm = ev.groupby("fold")[["rmse_float", "rmse_int8"]].mean()
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    x = np.arange(len(fm)); w = 0.36
    ax.bar(x - w / 2, fm.rmse_float, w, color=GREY, label="float32 TinyMLP")
    ax.bar(x + w / 2, fm.rmse_int8, w, color=TEAL, label="int8 TinyMLP（量化后）")
    for i, (a, b) in enumerate(zip(fm.rmse_float, fm.rmse_int8)):
        ax.text(i - w / 2, a + 3, f"{a:.0f}", ha="center", va="bottom", fontsize=8.5, color="#475569")
        ax.text(i + w / 2, b + 3, f"{b:.0f}", ha="center", va="bottom", fontsize=8.5, color=TEAL, fontweight="bold")
    ax.set_xticks(x, [f"fold {i}" for i in x]); ax.set_ylabel("RMSE（循环）")
    ax.set_title("TinyMLP 量化前后 RMSE（5 折 × 5 种子）：整体无显著掉点", fontsize=12, fontweight="bold")
    ax.legend(frameon=False, fontsize=9); style(ax)
    fig.tight_layout(); save(fig, "d4_quantization.png")

    # 6) 预测散点
    pr = pd.read_csv(os.path.join(RES, "dq_preds_group_policy_K100_stats_dq.csv"))
    cells = pd.read_csv(os.path.join(ROOT, "data", "processed", "severson_cells.csv"))[["cell_id", "batch"]]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    r = pr[pr.model == "Ridge"].merge(cells, on="cell_id")
    m = pr[pr.model == "MLP"].groupby(["fold", "cell_id"], as_index=False).agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean")).merge(cells, on="cell_id")
    for ax, d, title in [(axes[0], r, "Ridge（+ΔQ 特征），MAPE 9.6%"), (axes[1], m, "TinyMLP 深度集成（5 种子均值），MAPE 9.2%")]:
        for b, col in zip([1, 2, 3], [BLUE, TEAL, PURPLE]):
            s = d[d.batch == b]; ax.scatter(s.y_true, s.y_pred, s=30, alpha=0.8, color=col, label=f"batch {b}")
        ax.plot([100, 2400], [100, 2400], color="#334155", ls="--", lw=1.2)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("真实寿命（循环，log）"); ax.set_ylabel("预测寿命（循环，log）")
        ax.set_title(title, fontsize=11.5, fontweight="bold"); style(ax, axis="both")
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle("早期寿命预测：预测 vs 真实（按快充策略留出 5 折，前 100 循环）", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout(); save(fig, "d3_pred_scatter.png")


if __name__ == "__main__":
    main()
