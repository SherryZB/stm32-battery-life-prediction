# -*- coding: utf-8 -*-
"""对 Severson 循环级 summary 做建模前的清洗（只做物理合理性修复，不改标签）。

原始 summary 的已知问题（前 100 循环实测）：
  - batch1 的第 1 个循环全为 0（缺失测量）→ 所有电池统一从 cycle 2 起取窗口；
  - chargetime 有 3 个 419 分钟级异常（正常 ~10 min）；
  - qd/qc 有 2.9 Ah 级尖峰（正常 ~1.0–1.1 Ah，物理上不可能）；
  - ir 有 10 个 0 值（缺测）；
  - qc 有 27 个尖峰（>1.3 Ah）。
处理：越界值置 NaN → 同一电池内沿循环线性插值（双向）→ 必要时前/后向填充；再重算 ce、dq。

输出：data/processed/severson_cycles_clean.csv
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")

# 物理合理范围（仅用于剔除明显异常的测量）
BOUNDS = {
    "qd": (0.5, 1.3),
    "qc": (0.5, 1.3),
    "ir": (0.0001, 0.05),
    "chargetime": (0.0, 60.0),
    "tavg": (10.0, 60.0),
    "tmin": (10.0, 60.0),
    "tmax": (10.0, 60.0),
}


def main():
    df = pd.read_csv(os.path.join(PROC, "severson_cycles.csv"))
    df = df.sort_values(["cell_id", "cycle"]).reset_index(drop=True)
    report = {}
    for col, (lo, hi) in BOUNDS.items():
        bad = (df[col] < lo) | (df[col] > hi)
        report[col] = int(bad.sum())
        df.loc[bad, col] = np.nan
    # 逐电池插值（时间轴为 cycle）
    for cid, idx in df.groupby("cell_id").groups.items():
        sub = df.loc[idx, ["cycle"] + list(BOUNDS.keys())]
        sub = sub.set_index("cycle").interpolate(method="index", limit_direction="both")
        df.loc[idx, list(BOUNDS.keys())] = sub[list(BOUNDS.keys())].values
    # 丢弃每个电池的第 1 个循环（batch1 为全 0 的缺失测量；统一窗口起点）
    df = df[df["cycle"] > 1].copy()
    df["ce"] = df["qd"] / df["qc"]
    df["dq"] = df["qc"] - df["qd"]
    df = df[["cell_id", "cycle", "qd", "qc", "ir", "tavg", "tmin", "tmax", "chargetime", "ce", "dq"]]
    assert df.isna().sum().sum() == 0
    df.to_csv(os.path.join(PROC, "severson_cycles_clean.csv"), index=False)
    print("anomalies set to NaN & interpolated:", report)
    print("rows:", len(df), "cells:", df["cell_id"].nunique(), "cycles/cell:", df.groupby("cell_id").size().describe()[["min", "max"]].to_dict())
    print(df[["qd", "qc", "ir", "chargetime", "ce", "dq"]].describe(percentiles=[.001, .999]).round(4).to_string())


if __name__ == "__main__":
    main()
