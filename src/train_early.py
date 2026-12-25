# -*- coding: utf-8 -*-
"""D2：早期寿命预测 —— 前 K 个循环 → 预测总循环寿命。

对比：Ridge / GradientBoosting / RandomForest（统计特征）+ TinyMLP / TinyCNN1D / TinyGRU（端侧小模型）
      + 两个参考下限：训练集均值、容量线性外推。
用法:
  python src/train_early.py --split group_policy --K 100 --seeds 5
  python src/train_early.py --split paper --K 100 --seeds 5
"""
import argparse
import os
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from torch import nn

from models_edge import TinyCNN1D, TinyGRU, TinyMLP, count_params
from severson_data import FEATURES, get_splits, load, make_sequences, stats_features

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
EOL_QD = 0.88  # 额定 1.1 Ah 的 80%


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def metrics(y, p):
    e = np.asarray(p) - np.asarray(y)
    return dict(rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(np.abs(e))),
                mape=float(np.mean(np.abs(e) / y) * 100.0))


def capacity_linear_baseline(cycles, cells_order, K):
    """物理下限参考：对前 K 循环 qd 做线性拟合，外推到 0.88 Ah 的循环序号作为寿命预测。"""
    out = []
    for cid in cells_order:
        g = cycles[cycles["cell_id"] == cid].sort_values("cycle").iloc[:K]
        x = g["cycle"].values.astype(float)
        y = g["qd"].values.astype(float)
        k, b = np.polyfit(x, y, 1)
        life = (EOL_QD - b) / k if k < -1e-6 else 3000.0
        out.append(float(np.clip(life, 30.0, 3000.0)))
    return np.array(out, dtype=np.float32)


def train_torch(kind, Xtr_seq, Xtr_stats, ytr_log, seed, epochs, lr, wd, batch_size, dropout, hidden, channels):
    set_seed(seed)
    mu, sd = float(ytr_log.mean()), float(ytr_log.std() + 1e-8)
    if kind == "MLP":
        model = TinyMLP(Xtr_stats.shape[1], hidden=max(hidden, 32), dropout=dropout)
        X = torch.from_numpy(Xtr_stats)
    else:
        model = TinyCNN1D(Xtr_seq.shape[2], channels=channels, dropout=dropout) if kind == "CNN1D" else TinyGRU(Xtr_seq.shape[2], hidden=hidden, dropout=dropout)
        X = torch.from_numpy(Xtr_seq)
    y = torch.from_numpy(((ytr_log - mu) / sd).astype(np.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    loss_fn = nn.MSELoss()
    n = len(X)
    g = torch.Generator().manual_seed(seed)
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(X[idx]), y[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    return model, mu, sd


def predict_torch(kind, model, mu, sd, X_seq, X_stats):
    model.eval()
    with torch.no_grad():
        X = torch.from_numpy(X_stats if kind == "MLP" else X_seq)
        out = model(X).numpy()
    return np.exp(out * sd + mu)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="group_policy", choices=["group_policy", "paper", "leave_batch"])
    ap.add_argument("--K", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--channels", type=int, default=16)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    t0 = time.time()
    cells, cycles = load()
    cells = cells.sort_values(["batch", "cell_id"]).reset_index(drop=True)
    X, y, cell_ids = make_sequences(cells, cycles, K=args.K)
    S = stats_features(X)
    folds = get_splits(cells, args.split)
    n_features = X.shape[2]
    base_models = ["Ridge", "GradientBoosting", "RandomForest"]
    nn_models = ["MLP", "CNN1D", "GRU"]
    all_models = ["Mean"] + base_models + ["CapacityLinear"] + nn_models

    if args.seeds == 1 and not os.environ.get("FORCE_SEEDS"):
        pass
    rows, pred_rows = [], []

    def add_row(model, fold, seed, yt, yp, cids):
        m = metrics(yt, yp)
        rows.append(dict(model=model, fold=fold, seed=seed, n_test=len(yt), **m))
        for cid, a, b in zip(cids, yt, yp):
            pred_rows.append(dict(model=model, fold=fold, seed=seed, cell_id=cid, y_true=float(a), y_pred=float(b)))

    # 参考基线
    for fold, tr, te in folds:
        add_row("Mean", fold, 0, y[te], np.full(len(te), y[tr].mean()), cell_ids[te])
        add_row("CapacityLinear", fold, 0, y[te], capacity_linear_baseline(cycles, cell_ids[te], args.K), cell_ids[te])

    for fold, tr, te in folds:
        # ---- 统计特征基线 ----
        sc = StandardScaler().fit(S[tr])
        Str, Ste = sc.transform(S[tr]), sc.transform(S[te])
        ylog = np.log(y)
        sk_models = {
            "Ridge": Ridge(alpha=1.0),
            "GradientBoosting": GradientBoostingRegressor(n_estimators=300, max_depth=2, learning_rate=0.03,
                                                          subsample=0.9, random_state=42),
            "RandomForest": RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
        }
        for name, mdl in sk_models.items():
            mdl.fit(Str, ylog[tr])
            add_row(name, fold, 0, y[te], np.exp(mdl.predict(Ste)), cell_ids[te])

        # ---- 序列标准化（仅训练集统计） ----
        mu = X[tr].mean(axis=(0, 1), keepdims=True)
        sd = X[tr].std(axis=(0, 1), keepdims=True) + 1e-8
        Xtr_s = (X[tr] - mu) / sd
        Xte_s = (X[te] - mu) / sd
        for seed in range(1, args.seeds + 1):
            for kind in nn_models:
                model, m, s = train_torch(kind, Xtr_s, Str, ylog[tr], seed + 100 * fold, args.epochs, args.lr, args.wd,
                                          args.batch_size, args.dropout, args.hidden, args.channels)
                pred = predict_torch(kind, model, m, s, Xte_s, Ste)
                add_row(kind, fold, seed, y[te], pred, cell_ids[te])

    os.makedirs(RES, exist_ok=True)
    suffix = f"{args.split}_K{args.K}" + (f"_{args.tag}" if args.tag else "")
    mdf = pd.DataFrame(rows)
    pdf = pd.DataFrame(pred_rows)
    mdf.to_csv(os.path.join(RES, f"early_metrics_{suffix}.csv"), index=False)
    pdf.to_csv(os.path.join(RES, f"early_preds_{suffix}.csv"), index=False)

    # 汇总：折内对种子平均 → 折间均值±标准差
    fm = mdf.groupby(["model", "fold"])[["rmse", "mae", "mape"]].mean()
    summ = fm.groupby("model").agg(["mean", "std"]).round(2)
    print(f"[{suffix}] done in {time.time()-t0:.1f}s | folds={len(folds)} seeds={args.seeds}")
    print(summ.to_string())
    # 参数量
    if args.seeds:
        for kind, mdl in [("MLP", TinyMLP(S.shape[1], hidden=max(args.hidden, 32))), ("CNN1D", TinyCNN1D(n_features, args.channels)),
                          ("GRU", TinyGRU(n_features, args.hidden))]:
            print(f"  {kind} params = {count_params(mdl)}")
    print("PER-FOLD RMSE:")
    print(fm['rmse'].unstack().round(1).to_string())


if __name__ == "__main__":
    main()
