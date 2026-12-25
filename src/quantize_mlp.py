# -*- coding: utf-8 -*-
"""D4：TinyMLP 的 int8 后训练量化（权重量化 + 激活量化 + int32 累加）与导出。

流程：
  - 交叉验证量化评估：GroupKFold(5) × 5 种子，每个模型用训练集做校准：
      * 输入标准化 z=(x−μx)/σx，再对称量化到 int8（scale sx = max|z_train|/127）
      * 第一层 W1,b1 对称量化；int32 累加 → 反量化 → ReLU → 量化到 int8（scale sh = max(h_train)/127）
      * 第二层 W2,b2 对称量化；int32 累加 → 反量化得 ŷ_norm → log 寿命 → exp 得循环寿命
  - 最终模型：在全部 124 节电池上训练（种子的选择不影响方法），导出 int8 权重/偏置/scale 到 C 头文件；
  - 同时导出 5 个测试向量（fold0 的测试电池）用于 C 推理结果与 Python 对拍。

产物：
  results/quant_eval.csv                 每折每种子的 float / int8 指标
  results/quant_summary.json             汇总 + 量化参数
  firmware/model_int8.h / model_int8.c   端侧 C 实现（无动态内存）
  firmware/test_vectors.h                测试向量
"""
import json
import os

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from dq_features import build_log
from severson_data import FEATURES, get_splits, load, make_sequences, stats_features
from train_tabular_dq import fit_mlp, metrics, predict_mlp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FW = os.path.join(ROOT, "firmware")
os.makedirs(FW, exist_ok=True)

FEAT_NAMES = [f"{s}_{f}" for s in ["mean", "std", "first", "last", "slope", "delta"] for f in FEATURES] + \
             list(build_log(100).columns.drop("cell_id"))


def quant_params(model, Ztr, ytr_log, mu_y, sd_y):
    W1 = model.net[0].weight.detach().numpy().astype(np.float64)
    b1 = model.net[0].bias.detach().numpy().astype(np.float64)
    W2 = model.net[3].weight.detach().numpy().astype(np.float64)
    b2 = model.net[3].bias.detach().numpy().astype(np.float64)
    sx = float(np.abs(Ztr).max() / 127.0)
    Xq = np.clip(np.round(Ztr / sx), -127, 127)
    sw1 = float(np.abs(W1).max() / 127.0)
    W1q = np.round(W1 / sw1).astype(np.int64)
    b1q = np.round(b1 / (sx * sw1)).astype(np.int64)
    A1 = Xq @ W1q.T + b1q
    hmax = float(np.maximum(A1 * (sx * sw1), 0).max())
    sh = hmax / 127.0 if hmax > 0 else 1e-9
    sw2 = float(np.abs(W2).max() / 127.0)
    W2q = np.round(W2 / sw2).astype(np.int64)
    b2q = np.round(b2 / (sh * sw2)).astype(np.int64)
    return dict(W1q=W1q.astype(np.int8), b1q=b1q.astype(np.int32), sw1=sw1, b1= b1, sx=sx, sh=sh,
                W2q=W2q.astype(np.int8), b2q=b2q.astype(np.int32), sw2=sw2, mu_y=float(mu_y), sd_y=float(sd_y))


def int8_predict_raw(xraw, qp, mu_x, sigma_x):
    """按 C 实现同款整数流程预测（输入为未标准化的 51 维原始特征）。"""
    Z = (xraw - mu_x) / sigma_x
    Xq = np.clip(np.round(Z / qp["sx"]), -127, 127).astype(np.int64)
    A1 = Xq @ qp["W1q"].astype(np.int64).T + qp["b1q"]
    h = np.maximum(A1 * (qp["sx"] * qp["sw1"]), 0.0)
    hq = np.clip(np.round(h / qp["sh"]), 0, 127).astype(np.int64)
    A2 = hq @ qp["W2q"].astype(np.int64).T + qp["b2q"]
    yn = A2[:, 0] * (qp["sh"] * qp["sw2"])
    return np.exp(yn * qp["sd_y"] + qp["mu_y"])


def c_array(name, arr, ctype, per_line=24):
    flat = np.asarray(arr).ravel()
    lines = []
    for i in range(0, len(flat), per_line):
        chunk = flat[i:i + per_line]
        if ctype == "float":
            lines.append("  " + ", ".join(repr(float(v)) for v in chunk))
        else:
            lines.append("  " + ", ".join(str(int(v)) for v in chunk))
    body = ",\n".join(lines)
    return f"static const {ctype} {name}[{len(flat)}] = {{\n{body}\n}};\n"


def main():
    cells, cycles = load()
    cells = cells.sort_values(["batch", "cell_id"]).reset_index(drop=True)
    X, y, ids = make_sequences(cells, cycles, K=100)
    F = np.hstack([stats_features(X), build_log(100).set_index("cell_id").loc[ids].values.astype(np.float32)]).astype(np.float32)
    assert F.shape[1] == 51
    folds = get_splits(cells, "group_policy")

    # ---------- 交叉验证量化评估 ----------
    rows = []
    for fold, tr, te in folds:
        sc = StandardScaler().fit(F[tr]); Ztr, Zte = sc.transform(F[tr]), sc.transform(F[te]); ylog = np.log(y)
        for seed in range(1, 6):
            model, mu, sd = fit_mlp(Ztr, ylog[tr], seed + 100 * fold, 150, 32, 0.1, 1e-3, 1e-4, 16)
            pf = predict_mlp(model, mu, sd, Zte)
            qp = quant_params(model, Ztr, ylog[tr], mu, sd)
            pi = int8_predict_raw(F[te], qp, sc.mean_, sc.scale_)
            mf, mi = metrics(y[te], pf), metrics(y[te], pi)
            rows.append(dict(fold=fold, seed=seed, rmse_float=mf["rmse"], mae_float=mf["mae"], mape_float=mf["mape"],
                             rmse_int8=mi["rmse"], mae_int8=mi["mae"], mape_int8=mi["mape"],
                             max_abs_diff=float(np.max(np.abs(pf - pi)))))
    ev = pd.DataFrame(rows)
    ev.to_csv(os.path.join(RES, "quant_eval.csv"), index=False)
    print("===== TinyMLP float vs int8 (GroupKFold 5 folds × 5 seeds, per-fold averages) =====")
    fm = ev.groupby("fold")[["rmse_float", "mape_float", "rmse_int8", "mape_int8"]].mean()
    print(fm.round(2).to_string())
    print("MEAN over folds: float RMSE %.2f MAPE %.2f%% | int8 RMSE %.2f MAPE %.2f%% | max|diff| %.2f cycles" % (
        fm.rmse_float.mean(), fm.mape_float.mean(), fm.rmse_int8.mean(), fm.mape_int8.mean(), ev.max_abs_diff.max()))

    # ---------- 最终模型（全量 124 节训练，用于固件 demo） ----------
    sc = StandardScaler().fit(F); Z = sc.transform(F); ylog = np.log(y)
    model, mu, sd = fit_mlp(Z, ylog, 1, 150, 32, 0.1, 1e-3, 1e-4, 16)
    qp = quant_params(model, Z, ylog, mu, sd)
    pf_all = predict_mlp(model, mu, sd, Z)
    pi_all = int8_predict_raw(F, qp, sc.mean_, sc.scale_)
    print("final model on 124 cells: float RMSE %.1f MAPE %.2f%% | int8 RMSE %.1f MAPE %.2f%%" % (
        np.sqrt(np.mean((pf_all - y) ** 2)), np.mean(np.abs(pf_all - y) / y) * 100,
        np.sqrt(np.mean((pi_all - y) ** 2)), np.mean(np.abs(pi_all - y) / y) * 100))
    n_params = int(sum(p.numel() for p in model.parameters()))
    print("params:", n_params, "| int8 weights bytes: W1 %d + bias1 %d + W2 %d + bias2 %d = %d" % (
        qp["W1q"].size, qp["b1q"].nbytes, qp["W2q"].size, qp["b2q"].nbytes,
        qp["W1q"].size + qp["b1q"].nbytes + qp["W2q"].size + qp["b2q"].nbytes))

    # ---------- 导出 C 头文件 ----------
    mu_x = sc.mean_.astype(np.float64); sigma_x = sc.scale_.astype(np.float64)
    inv_x = 1.0 / (sigma_x * qp["sx"])
    h = []
    h.append("/* Auto-generated by src/quantize_mlp.py. Do not edit by hand. */\n")
    h.append("#ifndef MODEL_INT8_H\n#define MODEL_INT8_H\n#include <stdint.h>\n\n")
    h.append("#define MODEL_N_FEATURES 51\n#define MODEL_HIDDEN 32\n\n")
    h.append(c_array("MODEL_W1_Q", qp["W1q"], "int8_t"))  # row-major (32, 51)
    h.append(c_array("MODEL_B1_Q", qp["b1q"], "int32_t"))
    h.append(c_array("MODEL_W2_Q", qp["W2q"], "int8_t"))  # (1, 32)
    h.append(c_array("MODEL_B2_Q", qp["b2q"], "int32_t"))
    h.append(c_array("MODEL_X_MEAN", mu_x, "float"))
    h.append(c_array("MODEL_X_INV_SCALE", inv_x, "float"))
    h.append("#define MODEL_SX %r\n" % qp["sx"])
    h.append("#define MODEL_SW1 %r\n" % qp["sw1"])
    h.append("#define MODEL_SH %r\n" % qp["sh"])
    h.append("#define MODEL_SW2 %r\n" % qp["sw2"])
    h.append("#define MODEL_MU_Y %r\n" % qp["mu_y"])
    h.append("#define MODEL_SD_Y %r\n" % qp["sd_y"])
    h.append("\nfloat model_predict_log_life(const float *raw_x);\n")
    h.append("float model_predict_cycle_life(const float *raw_x);\n")
    h.append("#endif /* MODEL_INT8_H */\n")
    open(os.path.join(FW, "model_int8.h"), "w", encoding="utf-8", newline="\n").write("".join(h))

    c = []
    c.append("/* Auto-generated host/ARM inference. TinyMLP 51 -> 32 ReLU -> 1, int8 weights & activations, int32 accumulation. */\n")
    c.append('#include "model_int8.h"\n#include <math.h>\n\n')
    c.append("static int8_t clamp_s8(int32_t v) { if (v > 127) return 127; if (v < -127) return -127; return (int8_t)v; }\n\n")
    c.append("float model_predict_log_life(const float *raw_x)\n{\n")
    c.append("    int8_t xq[MODEL_N_FEATURES];\n    int8_t hq[MODEL_HIDDEN];\n    int32_t acc;\n    float hf;\n    float h_scale;\n")
    c.append("    h_scale = (float)(MODEL_SX * MODEL_SW1) / (float)MODEL_SH;\n")
    c.append("    for (int i = 0; i < MODEL_N_FEATURES; ++i) {\n")
    c.append("        float z = (raw_x[i] - MODEL_X_MEAN[i]) * MODEL_X_INV_SCALE[i];  /* z / sx */\n")
    c.append("        int32_t q = (int32_t)(z >= 0 ? z + 0.5f : z - 0.5f);\n")
    c.append("        xq[i] = clamp_s8(q);\n    }\n")
    c.append("    for (int j = 0; j < MODEL_HIDDEN; ++j) {\n")
    c.append("        acc = MODEL_B1_Q[j];\n")
    c.append("        for (int i = 0; i < MODEL_N_FEATURES; ++i) acc += (int32_t)MODEL_W1_Q[j * MODEL_N_FEATURES + i] * (int32_t)xq[i];\n")
    c.append("        hf = (float)acc * h_scale;\n")
    c.append("        if (hf <= 0.0f) { hq[j] = 0; }\n")
    c.append("        else { int32_t qh = (int32_t)(hf + 0.5f); if (qh > 127) qh = 127; hq[j] = (int8_t)qh; }\n    }\n")
    c.append("    acc = MODEL_B2_Q[0];\n")
    c.append("    for (int j = 0; j < MODEL_HIDDEN; ++j) acc += (int32_t)MODEL_W2_Q[j] * (int32_t)hq[j];\n")
    c.append("    float yn = (float)acc * (float)(MODEL_SH * MODEL_SW2);\n")
    c.append("    return yn * (float)MODEL_SD_Y + (float)MODEL_MU_Y;\n}\n\n")
    c.append("float model_predict_cycle_life(const float *raw_x)\n{\n    return expf(model_predict_log_life(raw_x));\n}\n")
    open(os.path.join(FW, "model_int8.c"), "w", encoding="utf-8", newline="\n").write("".join(c))

    # ---------- 测试向量（fold0 的测试电池，用最终模型推理，仅供 C/Python 数值对拍） ----------
    fold0_te = folds[0][2]
    pick = [int(i) for i in fold0_te[:5]]
    tv = []
    for i in pick:
        tv.append(dict(cell_id=str(ids[i]), y_true=float(y[i]), raw_x=F[i].tolist(),
                       pred_log=float(model_predict_log_life_float(model, sc.transform(F[i:i + 1]), mu, sd)),
                       pred_int8=float(pi_all[i])))
    th = ["/* Auto-generated test vectors for C/Python verification */\n", "#ifndef TEST_VECTORS_H\n#define TEST_VECTORS_H\n\n"]
    for k, t in enumerate(tv):
        th.append(c_array(f"TEST_X_{k}", np.array(t["raw_x"]), "float"))
        th.append(f'static const float TEST_REF_LOG_{k} = {t["pred_log"]!r}f;\n')
        th.append(f'static const float TEST_REF_CYCLE_{k} = {t["pred_int8"]!r}f;\n')
        th.append(f'/* cell {t["cell_id"]} true cycle life {t["y_true"]} */\n\n')
    th.append(f"#define TEST_N {len(tv)}\n")
    th.append("static const float *const TEST_XS[] = {" + ", ".join(f"TEST_X_{k}" for k in range(len(tv))) + "};\n")
    th.append("static const float TEST_REF_LOGS[] = {" + ", ".join(f"TEST_REF_LOG_{k}" for k in range(len(tv))) + "};\n")
    th.append("static const float TEST_REF_CYCLES[] = {" + ", ".join(f"TEST_REF_CYCLE_{k}" for k in range(len(tv))) + "};\n")
    th.append("#endif\n")
    open(os.path.join(FW, "test_vectors.h"), "w", encoding="utf-8", newline="\n").write("".join(th))

    summary = dict(model="TinyMLP 51-32-1", n_params=n_params,
                   float_cv_rmse=float(fm.rmse_float.mean()), float_cv_mape=float(fm.mape_float.mean()),
                   int8_cv_rmse=float(fm.rmse_int8.mean()), int8_cv_mape=float(fm.mape_int8.mean()),
                   max_abs_diff_cycles=float(ev.max_abs_diff.max()),
                   scales=dict(sx=qp["sx"], sw1=qp["sw1"], sh=qp["sh"], sw2=qp["sw2"], mu_y=qp["mu_y"], sd_y=qp["sd_y"]),
                   weight_bytes=int(qp["W1q"].size + qp["b1q"].nbytes + qp["W2q"].size + qp["b2q"].nbytes),
                   feature_names=FEAT_NAMES, test_cells=tv)
    with open(os.path.join(RES, "quant_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("saved firmware/model_int8.h/.c, test_vectors.h; summary:", os.path.join(RES, "quant_summary.json"))


def model_predict_log_life_float(model, Z, mu, sd):
    model.eval()
    with torch.no_grad():
        yn = model(torch.from_numpy(Z.astype(np.float32))).numpy()[0]
    return float(yn * sd + mu)


if __name__ == "__main__":
    main()
