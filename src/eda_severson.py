# -*- coding: utf-8 -*-
"""Severson 数据集 EDA：寿命分布、容量退化示例、前 100 循环特征趋势。"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
FIG = os.path.join(ROOT, "results", "figures")
os.makedirs(FIG, exist_ok=True)

NAVY, BLUE, TEAL, AMBER, RED, GREY = "#0F2740", "#2563EB", "#0D9488", "#F59E0B", "#DC2626", "#64748B"
BATCH_COLORS = {1: "#2563EB", 2: "#0D9488", 3: "#7C3AED"}


def style(ax):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#E2E8F0", lw=0.8); ax.set_axisbelow(True)


def main():
    cells = pd.read_csv(os.path.join(PROC, "severson_cells.csv"))
    cycles = pd.read_csv(os.path.join(PROC, "severson_cycles_clean.csv"))
    print(cells[["cycle_life"]].describe().round(1).to_string())
    print("batches:", cells["batch"].value_counts().to_dict(), "| policies:", cells["policy"].nunique(),
          "| cells with cycle_life > last cycle:", int((cells["cycle_life"] > cells["last_cycle"]).sum()))

    # ---- 图 1：寿命分布 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    bins = np.linspace(0, 2400, 25)
    for b in (1, 2, 3):
        ax.hist(cells[cells["batch"] == b]["cycle_life"], bins=bins, color=BATCH_COLORS[b], alpha=0.75,
                label=f"batch {b}（{int((cells['batch']==b).sum())} 节）", edgecolor="white")
    ax.axvline(cells["cycle_life"].median(), color=NAVY, ls="--", lw=1.4)
    ax.text(cells["cycle_life"].median() + 30, ax.get_ylim()[1] * 0.92, f"中位数 {cells['cycle_life'].median():.0f}", color=NAVY, fontsize=9.5)
    ax.set_xlabel("循环寿命 cycle_life（循环）"); ax.set_ylabel("电池数")
    ax.set_title("124 节电池的循环寿命分布", fontsize=12.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=9); style(ax)
    ax = axes[1]
    for b in (1, 2, 3):
        sub = cells[cells["batch"] == b]
        ax.scatter(np.log10(sub["cycle_life"]), sub["cycle_life"], s=22, color=BATCH_COLORS[b], alpha=0.75, label=f"batch {b}")
    ax.set_xlabel("log10(cycle_life)"); ax.set_ylabel("cycle_life（循环）")
    ax.set_title("寿命跨度约 150–2300 循环（右偏）", fontsize=12.5, fontweight="bold")
    style(ax); ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "eda_life_distribution.png"), dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    # ---- 图 2：典型电池容量退化 ----
    med = cells["cycle_life"].median()
    picks = cells.sort_values("cycle_life").iloc[[8, 40, 62, 85, 105, 120]]["cell_id"].tolist()
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    cmap = plt.cm.viridis(np.linspace(0.1, 0.9, len(picks)))
    for cid, col in zip(picks, cmap):
        sub = cycles[cycles["cell_id"] == cid].sort_values("cycle")
        row = cells[cells["cell_id"] == cid].iloc[0]
        ax.plot(sub["cycle"], sub["qd"], lw=1.5, color=col, label=f"{cid}：{int(row['cycle_life'])} 循环（{row['policy']}）")
    ax.axhline(0.88, color=RED, ls="--", lw=1.4)
    ax.text(1250, 0.888, "EOL 阈值 0.88 Ah（额定 1.1 Ah × 80%）", color=RED, fontsize=9.5)
    ax.set_xlabel("循环序号"); ax.set_ylabel("放电容量 QDischarge (Ah)")
    ax.set_title("不同快充策略下电池的容量退化轨迹（示例）", fontsize=13, fontweight="bold")
    ax.legend(frameon=True, framealpha=0.92, edgecolor="none", fontsize=8, loc="lower left", ncol=2)
    style(ax); ax.set_ylim(0.84, 1.13)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "eda_capacity_examples.png"), dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    # ---- 图 3：前 100 循环的可观测信号 ----
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6))
    show = ["b1c0", "b1c5", "b1c14", "b1c21"]
    show = [c for c in show if c in set(cells["cell_id"])]
    cols = [BLUE, TEAL, AMBER, "#7C3AED"]
    keys = [("qd", "放电容量 Q_D (Ah)"), ("ir", "内阻 IR (Ω)"), ("tavg", "平均温度 Tavg (°C)"), ("chargetime", "充电时间 (min)")]
    for ax, (k, lab) in zip(axes.ravel(), keys):
        for cid, col in zip(show, cols):
            sub = cycles[(cycles["cell_id"] == cid) & (cycles["cycle"] <= 100)].sort_values("cycle")
            life = int(cells.loc[cells["cell_id"] == cid, "cycle_life"].iloc[0])
            ax.plot(sub["cycle"], sub[k], lw=1.4, color=col, label=f"{cid}（寿命 {life}）")
        ax.set_xlabel("循环序号（前 100 个循环）"); ax.set_ylabel(lab)
        style(ax)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("早期寿命预测可用的前 100 循环信号（示例电池）", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "eda_first100_signals.png"), dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    # ---- 简单相关性：前 100 循环的统计量与 log 寿命 ----
    rows = []
    for cid, g in cycles[cycles["cycle"] <= 100].groupby("cell_id"):
        g = g.sort_values("cycle")
        life = int(cells.loc[cells["cell_id"] == cid, "cycle_life"].iloc[0])
        x = g["cycle"].values.astype(float)
        rows.append(dict(cell_id=cid, log_life=np.log(life),
                         qd_first=g["qd"].iloc[0], qd_last=g["qd"].iloc[-1], qd_slope=np.polyfit(x, g["qd"], 1)[0],
                         ir_mean=g["ir"].mean(), ir_slope=np.polyfit(x, g["ir"], 1)[0],
                         tavg_mean=g["tavg"].mean(), tmax_mean=g["tmax"].mean(),
                         chargetime_mean=g["chargetime"].mean(), ce_mean=g["ce"].mean()))
    feat = pd.DataFrame(rows)
    print("corr with log_life:")
    print(feat.drop(columns=["cell_id", "log_life"]).corrwith(feat["log_life"]).sort_values().round(3).to_string())
    feat.to_csv(os.path.join(PROC, "eda_first100_feature_corr.csv"), index=False)


if __name__ == "__main__":
    main()
