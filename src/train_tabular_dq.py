# -*- coding: utf-8 -*-
"""D3：在 36 维统计特征基础上加入 ΔQ(V) 对数特征后的表格模型对比。

用法:
  python src/train_tabular_dq.py --split group_policy --K 100 --features stats_dq --models Ridge GradientBoosting RandomForest MLP --seeds 5
  python src/train_tabular_dq.py --split paper --K 100 --features stats_dq --models Ridge GradientBoosting RandomForest MLP --seeds 5
  python src/train_tabular_dq.py --split leave_batch --K 100 --features stats_dq --models Ridge GradientBoosting --seeds 1
"""
import argparse
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.preprocessing import StandardScaler
from torch import nn

from dq_features import build_log
from models_edge import TinyMLP, count_params
from severson_data import get_splits, load, make_sequences, stats_features

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def metrics(y, p):
    e = np.asarray(p) - np.asarray(y)
    return dict(rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(np.abs(e))),
                mape=float(np.mean(np.abs(e) / y) * 100.0))


def fit_mlp(Xtr, ytr_log, seed, epochs, hidden, dropout, lr, wd, batch_size):
    set_seed(seed)
    mu, sd = float(ytr_log.mean()), float(ytr_log.std() + 1e-8)
    model = TinyMLP(Xtr.shape[1], hidden=hidden, dropout=dropout)
    X = torch.from_numpy(Xtr.astype(np.float32)); y = torch.from_numpy(((ytr_log - mu) / sd).astype(np.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    loss_fn = nn.MSELoss(); g = torch.Generator().manual_seed(seed); n = len(X)
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad(); loss = loss_fn(model(X[idx]), y[idx]); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sched.step()
    model.eval()
    return model, mu, sd


def predict_mlp(model, mu, sd, X):
    with torch.no_grad():
        return np.exp(model(torch.from_numpy(X.astype(np.float32))).numpy() * sd + mu)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="group_policy", choices=["group_policy", "paper", "leave_batch"])
    ap.add_argument("--K", type=int, default=100)
    ap.add_argument("--features", default="stats_dq", choices=["stats", "stats_dq", "dqlog"])
    ap.add_argument("--models", nargs="+", default=["Ridge", "ElasticNet", "GradientBoosting", "RandomForest", "MLP"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    torch.set_num_threads(1)
    t0 = time.time()

    cells, cycles = load()
    cells = cells.sort_values(["batch", "cell_id"]).reset_index(drop=True)
    X, y, ids = make_sequences(cells, cycles, K=args.K)
    S = stats_features(X)
    D = build_log(args.K).set_index("cell_id").loc[ids].values.astype(np.float32)
    if args.features == "stats":
        F = S
    elif args.features == "stats_dq":
        F = np.hstack([S, D])
    else:
        F = D
    folds = get_splits(cells, args.split)

    rows, pred_rows = [], []

    def add(model, fold, seed, te, pred):
        m = metrics(y[te], pred)
        rows.append(dict(model=model, fold=fold, seed=seed, n_test=len(te), **m))
        for cid, a, b in zip(ids[te], y[te], pred):
            pred_rows.append(dict(model=model, fold=fold, seed=seed, cell_id=cid, y_true=float(a), y_pred=float(b)))

    for fold, tr, te in folds:
        sc = StandardScaler().fit(F[tr]); Ztr, Zte = sc.transform(F[tr]), sc.transform(F[te]); ylog = np.log(y)
        if "Ridge" in args.models:
            add("Ridge", fold, 0, te, np.exp(Ridge(alpha=1.0).fit(Ztr, ylog[tr]).predict(Zte)))
        if "ElasticNet" in args.models:
            add("ElasticNet", fold, 0, te, np.exp(ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=30000).fit(Ztr, ylog[tr]).predict(Zte)))
        if "GradientBoosting" in args.models:
            add("GradientBoosting", fold, 0, te, np.exp(GradientBoostingRegressor(n_estimators=300, max_depth=2, learning_rate=0.03,
                                                                                 subsample=0.9, random_state=42).fit(Ztr, ylog[tr]).predict(Zte)))
        if "RandomForest" in args.models:
            add("RandomForest", fold, 0, te, np.exp(RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1).fit(Ztr, ylog[tr]).predict(Zte)))
        if "MLP" in args.models:
            for seed in range(1, args.seeds + 1):
                model, mu, sd = fit_mlp(Ztr, ylog[tr], seed + 100 * fold, args.epochs, args.hidden, args.dropout, args.lr, args.wd, args.batch_size)
                add("MLP", fold, seed, te, predict_mlp(model, mu, sd, Zte))

    mdf = pd.DataFrame(rows); pdf = pd.DataFrame(pred_rows)
    suffix = f"{args.split}_K{args.K}_{args.features}" + (f"_{args.tag}" if args.tag else "")
    mdf.to_csv(os.path.join(RES, f"dq_metrics_{suffix}.csv"), index=False)
    pdf.to_csv(os.path.join(RES, f"dq_preds_{suffix}.csv"), index=False)
    fm = mdf.groupby(["model", "fold"])[["rmse", "mae", "mape"]].mean()
    print(f"[{suffix}] {args.features} dims={F.shape[1]} done in {time.time()-t0:.1f}s folds={len(folds)} seeds={args.seeds}")
    print(fm.groupby("model").agg(["mean", "std"]).round(2).to_string())
    print("PER-FOLD RMSE:")
    print(fm["rmse"].unstack().round(1).to_string())
    if "MLP" in args.models:
        print("MLP params:", count_params(TinyMLP(F.shape[1], hidden=args.hidden)))


if __name__ == "__main__":
    main()
