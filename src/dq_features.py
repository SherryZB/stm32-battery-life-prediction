# -*- coding: utf-8 -*-
"""从 Severson 放电容量曲线 Qd(V) 构造 ΔQ(V) 特征（论文中最关键的特征族）。

原始缓存：data/processed/severson_qdlin_first100.npz（形状 124×100×1000），
第 c 行（0-based）= 循环 c+1 的 Qd(V)，电压网格 Vdlin：2.0→3.5 V。
ΔQ_{K-10}(V) = Qd_K(V) − Qd_10(V)（逐点相减，1000 个电压点）。

两类特征：
- 完整统计量 build(K)：16 个/曲线（均值、std、min、max、偏度、峰度、5 个分位数、正负面积、极值电压、正比例）；
- 对数变换精简版 build_log(K)：5 个/曲线 = log(std)、log(|min|)、mean、skew、kurt。
  对数变换来自实验：ΔQ 的方差/最小值跨越数量级，log 后线性的 Ridge 才能用好（GroupKFold MAPE 14.9→9.6）。
K=100 时用 3 条曲线：ΔQ_{100-10}、ΔQ_{50-10}、ΔQ_{100-50}；
K=50 时用 ΔQ_{50-10}；K=20 时用 ΔQ_{20-10}。
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")


def _load():
    z = np.load(os.path.join(PROC, "severson_qdlin_first100.npz"))
    ids = z["cell_ids"].astype(str)
    q = z["qdlin"].astype(np.float64)
    V = np.load(os.path.join(PROC, "severson_vdlin.npy")).astype(np.float64)
    return ids, q, V


def _curves(q, K):
    parts = [(f"dq{K}_10", q[:, K - 1] - q[:, 9])]
    if K >= 100:
        parts += [("dq50_10", q[:, 49] - q[:, 9]), ("dq100_50", q[:, 99] - q[:, 49])]
    return parts


def _stats(dq, V, prefix):
    mn = np.nanmin(dq, axis=1)
    mx = np.nanmax(dq, axis=1)
    return pd.DataFrame({
        f"{prefix}_mean": np.nanmean(dq, axis=1),
        f"{prefix}_std": np.nanstd(dq, axis=1),
        f"{prefix}_min": mn,
        f"{prefix}_max": mx,
        f"{prefix}_skew": stats.skew(dq, axis=1, nan_policy="omit"),
        f"{prefix}_kurt": stats.kurtosis(dq, axis=1, nan_policy="omit"),
        f"{prefix}_q05": np.nanquantile(dq, 0.05, axis=1),
        f"{prefix}_q25": np.nanquantile(dq, 0.25, axis=1),
        f"{prefix}_q50": np.nanquantile(dq, 0.50, axis=1),
        f"{prefix}_q75": np.nanquantile(dq, 0.75, axis=1),
        f"{prefix}_q95": np.nanquantile(dq, 0.95, axis=1),
        f"{prefix}_neg_area": np.trapezoid(np.minimum(dq, 0.0), V, axis=1),
        f"{prefix}_pos_area": np.trapezoid(np.maximum(dq, 0.0), V, axis=1),
        f"{prefix}_v_min": V[np.nanargmin(dq, axis=1)],
        f"{prefix}_v_max": V[np.nanargmax(dq, axis=1)],
        f"{prefix}_frac_pos": np.mean(dq > 0, axis=1),
    })


def build(K=100):
    ids, q, V = _load()
    parts = [_stats(dq, V, prefix) for prefix, dq in _curves(q, K)]
    df = pd.concat(parts, axis=1)
    df.insert(0, "cell_id", ids)
    return df


def build_log(K=100):
    """精简对数特征（端侧推荐）：每曲线 5 个 → K=100 共 15 个。

    若 data/processed 下已有预先计算好的 severson_dqlog_features_K{K}.csv，则直接读取，
    这样在未附带原始 .mat / 40 MB Qdlin 缓存的轻量仓库中也能复现训练与量化。
    """
    cache = os.path.join(PROC, f"severson_dqlog_features_K{K}.csv")
    if os.path.exists(cache):
        return pd.read_csv(cache)
    ids, q, V = _load()
    cols = {}
    for prefix, dq in _curves(q, K):
        cols[f"{prefix}_log_std"] = np.log(np.nanstd(dq, axis=1) + 1e-9)
        cols[f"{prefix}_log_absmin"] = np.log(np.abs(np.nanmin(dq, axis=1)) + 1e-9)
        cols[f"{prefix}_mean"] = np.nanmean(dq, axis=1)
        cols[f"{prefix}_skew"] = stats.skew(dq, axis=1, nan_policy="omit")
        cols[f"{prefix}_kurt"] = stats.kurtosis(dq, axis=1, nan_policy="omit")
    df = pd.DataFrame(cols)
    df.insert(0, "cell_id", ids)
    return df


def main():
    for K in (20, 50, 100):
        build(K).to_csv(os.path.join(PROC, f"severson_dq_features_K{K}.csv"), index=False)
        d = build_log(K)
        d.to_csv(os.path.join(PROC, f"severson_dqlog_features_K{K}.csv"), index=False)
        print(f"K={K}: full {build(K).shape[1]-1} features, log-lite {d.shape[1]-1} features")
        if K == 100:
            cells = pd.read_csv(os.path.join(PROC, "severson_cells.csv")).set_index("cell_id").loc[d["cell_id"]]
            logy = pd.Series(np.log(cells["cycle_life"].values), index=d.index)
            corr = d.drop(columns=["cell_id"]).corrwith(logy).sort_values()
            print("corr with log life (log-lite features):")
            print(corr.reindex(corr.abs().sort_values(ascending=False).index).round(3).to_string())


if __name__ == "__main__":
    main()
