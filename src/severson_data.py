# -*- coding: utf-8 -*-
"""Severson 早期寿命预测任务的数据接口：前 K 循环序列、统计特征、划分。"""
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")

# 每循环 6 维可在线获取的 BMS 量（不使用 qc/ce/dq：b1c18 的 qc 存在整段系统性偏高，
# 且充电行为已由 chargetime 表征；少 3 个通道也更利于 MCU 端内存）
FEATURES = ["qd", "ir", "tavg", "tmin", "tmax", "chargetime"]
FEAT_DESC = {
    "qd": "放电容量", "ir": "内阻", "tavg": "平均温度", "tmin": "最低温度",
    "tmax": "最高温度", "chargetime": "充电时间",
}


def load():
    cells = pd.read_csv(os.path.join(PROC, "severson_cells.csv"))
    clean = os.path.join(PROC, "severson_cycles_clean.csv")
    cycles = pd.read_csv(clean if os.path.exists(clean) else os.path.join(PROC, "severson_cycles.csv"))
    return cells, cycles


def make_sequences(cells, cycles, K=100, features=FEATURES):
    """返回 X (N,K,F)、y 寿命（循环）、cell_ids。所有电池取前 K 个循环。"""
    xs, ys, ids = [], [], []
    grouped = {cid: g.sort_values("cycle") for cid, g in cycles.groupby("cell_id", sort=False)}
    for _, row in cells.sort_values(["batch", "cell_id"]).iterrows():
        cid = row["cell_id"]
        g = grouped[cid]
        if len(g) < K:
            raise ValueError(f"{cid}: only {len(g)} cycles < K={K}")
        xs.append(g.iloc[:K][features].values.astype(np.float32))
        ys.append(float(row["cycle_life"]))
        ids.append(cid)
    return np.stack(xs), np.array(ys, dtype=np.float32), np.array(ids)


def stats_features(X):
    """把 (N,K,F) 压成统计特征：(N, 6F) = mean/std/first/last/slope/delta。"""
    n, k, f = X.shape
    t = np.arange(k, dtype=np.float32)
    t = (t - t.mean()) / (t.var() + 1e-8) * k  # 线性斜率（每 100 循环变化量近似）
    mean = X.mean(axis=1)
    std = X.std(axis=1)
    first = X[:, 0]
    last = X[:, -1]
    slope = (X * t[None, :, None]).mean(axis=1)
    delta = last - first
    return np.concatenate([mean, std, first, last, slope, delta], axis=1).astype(np.float32)


def get_splits(cells, split="group_policy", n_splits=5):
    """返回 list of (fold_idx, train_idx, test_idx)，索引对应 cells 排序后的顺序。"""
    order = cells.sort_values(["batch", "cell_id"]).reset_index(drop=True)
    n = len(order)
    if split == "group_policy":
        gkf = GroupKFold(n_splits=n_splits)
        return [(i, tr, te) for i, (tr, te) in enumerate(gkf.split(np.arange(n), groups=order["policy"].values))]
    if split == "leave_batch":
        folds = []
        for b in sorted(order["batch"].unique()):
            te = np.where(order["batch"].values == b)[0]
            tr = np.where(order["batch"].values != b)[0]
            folds.append((int(b), tr, te))
        return folds
    if split == "paper":
        sp = pd.read_csv(os.path.join(PROC, "paper_split.csv"))
        role = order["cell_id"].map(dict(zip(sp["cell_id"], sp["role"]))).values
        tr = np.where(role == "train")[0]
        te = np.where(role == "primary_test")[0]
        return [(0, tr, te)]
    raise ValueError(split)
