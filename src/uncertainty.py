# -*- coding: utf-8 -*-
"""D3：不确定性量化对比。

1) Deep Ensemble（TinyMLP 5 个种子）：用成员间标准差构造区间；评估名义 90% 区间的真实覆盖率。
2) Split Conformal（Ridge）：在外层训练集内再切 75% 拟合 / 25% 校准，用校准集 log 残差的分位数
   给测试电池构造 90% 预测区间；重复 10 次随机切分，报告覆盖率与区间宽度。

输出：results/uncertainty_summary.csv、results/uncertainty_cells.csv
"""
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from scipy import stats as st

from dq_features import build_log
from severson_data import get_splits, load, make_sequences, stats_features

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
ALPHA = 0.10


def main():
    cells, cycles = load()
    cells = cells.sort_values(["batch", "cell_id"]).reset_index(drop=True)
    X, y, ids = make_sequences(cells, cycles, K=100)
    F = np.hstack([stats_features(X), build_log(100).set_index("cell_id").loc[ids].values.astype(np.float32)])
    folds = get_splits(cells, "group_policy")
    rows = []

    # ---------- 1) Deep Ensemble (MLP) 区间 ----------
    p = pd.read_csv(os.path.join(RES, "dq_preds_group_policy_K100_stats_dq.csv"))
    m = p[p.model == "MLP"].copy()
    g = m.groupby(["fold", "cell_id"]).agg(y_true=("y_true", "first"), mean=("y_pred", "mean"),
                                           std=("y_pred", "std"), n=("y_pred", "size")).reset_index()
    tq = st.t.ppf(1 - ALPHA / 2, df=4)           # 5 个成员 → t 分布 4 自由度
    g["lo"] = g["mean"] - tq * g["std"]
    g["hi"] = g["mean"] + tq * g["std"]
    g["cover"] = (g.y_true >= g.lo) & (g.y_true <= g.hi)
    g["width"] = g["hi"] - g["lo"]
    e = g["mean"] - g["y_true"]
    rows.append(dict(method="DeepEnsemble-MLP(5)", nominal=0.90, coverage=g.cover.mean(), mean_width=g.width.mean(),
                     median_width=g.width.median(), rmse=np.sqrt((e ** 2).mean()), mape=(e.abs() / g.y_true).mean() * 100))
    ensemble_cells = g[["fold", "cell_id", "y_true", "mean", "std", "lo", "hi", "cover", "width"]].assign(method="DeepEnsemble-MLP(5)")
    print("MLP ensemble: RMSE %.1f MAPE %.2f%% coverage %.1f%% mean_width %.1f" % (
        rows[-1]["rmse"], rows[-1]["mape"], g.cover.mean() * 100, g.width.mean()))

    # ---------- 2) Split Conformal (Ridge) ----------
    all_cells = []
    for fold, tr, te in folds:
        for rep in range(10):
            rng = np.random.RandomState(rep)
            perm = rng.permutation(len(tr))
            n_cal = max(int(round(0.25 * len(tr))), 8)
            cal_idx = tr[perm[:n_cal]]; fit_idx = tr[perm[n_cal:]]
            sc = StandardScaler().fit(F[fit_idx])
            mdl = Ridge(alpha=1.0).fit(sc.transform(F[fit_idx]), np.log(y[fit_idx]))
            resid = np.abs(np.log(y[cal_idx]) - mdl.predict(sc.transform(F[cal_idx])))
            k = int(np.ceil((len(cal_idx) + 1) * (1 - ALPHA)))
            q = np.sort(resid)[min(k, len(resid)) - 1]
            logp = mdl.predict(sc.transform(F[te]))
            lo = np.exp(logp - q); hi = np.exp(logp + q)
            for cid, yt, pmid, l, h in zip(ids[te], y[te], np.exp(logp), lo, hi):
                all_cells.append(dict(method="SplitConformal-Ridge", rep=rep, fold=fold, cell_id=cid, y_true=yt, mean=pmid,
                                      lo=l, hi=h, cover=(yt >= l) and (yt <= h), width=h - l))
    cc = pd.DataFrame(all_cells)
    rows.append(dict(method="SplitConformal-Ridge", nominal=0.90, coverage=cc.cover.mean(), mean_width=cc.width.mean(),
                     median_width=cc.width.median(), rmse=np.nan, mape=np.nan))
    print("Ridge conformal: coverage %.1f%% mean_width %.1f median_width %.1f" % (cc.cover.mean() * 100, cc.width.mean(), cc.width.median()))

    # per-fold coverage for both
    print("Conformal coverage by fold:", cc.groupby("fold").cover.mean().round(3).to_dict())
    print("Ensemble coverage by fold:", g.groupby("fold").cover.mean().round(3).to_dict())
    pd.DataFrame(rows).to_csv(os.path.join(RES, "uncertainty_summary.csv"), index=False)
    pd.concat([ensemble_cells.assign(rep=0), cc[["method", "fold", "cell_id", "y_true", "mean", "lo", "hi", "cover", "width"]]],
              ignore_index=True).to_csv(os.path.join(RES, "uncertainty_cells.csv"), index=False)


if __name__ == "__main__":
    main()
