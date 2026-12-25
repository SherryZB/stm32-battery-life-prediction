# -*- coding: utf-8 -*-
"""解析 Severson et al. 2019 原始 .mat（HDF5 v7.3）为建模用的表格数据。

数据清洗规则复现官方 Load Data.ipynb（与 valentinmann/cyclelife loader.py 一致）：
  - 三批文件：2017-05-12 / 2017-06-30 / 2018-04-12，对应 b1/b2/b3；
  - batch1 删除 5 节未到 80% 容量的电池：b1c8, b1c10, b1c12, b1c13, b1c22；
  - batch2 的 b2c7/c8/c9/c15/c16 是 batch1 中 b1c0/c1/c2/c3/c4 的续测：
    把其循环（序号偏移后）和寿命接回 batch1 电池，并删除 batch2 条目；
  - batch3 删除 6 个噪声通道：b3c2, b3c23, b3c32, b3c37, b3c42, b3c43；
  - 最终 41 + 43 + 40 = 124 节电池。

输出：
  data/processed/severson_cells.csv      每节电池：batch、policy、cycle_life、循环数等
  data/processed/severson_cycles.csv     每循环：qd, qc, ir, tavg, tmin, tmax, chargetime 等
  data/processed/severson_qdlin_first100.npz   前 100 个循环的 Qd(V) 曲线（供后续特征）
  data/processed/severson_vdlin.npy      Vdlin 电压网格
"""
import os
import time

import h5py
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw", "severson")
OUT = os.path.join(ROOT, "data", "processed")
os.makedirs(OUT, exist_ok=True)

FILES = {
    1: "2017-05-12_batchdata_updated_struct_errorcorrect.mat",
    2: "2017-06-30_batchdata_updated_struct_errorcorrect.mat",
    3: "2018-04-12_batchdata_updated_struct_errorcorrect.mat",
}
DROPPED = {"b1c8", "b1c10", "b1c12", "b1c13", "b1c22",
           "b3c2", "b3c23", "b3c32", "b3c37", "b3c42", "b3c43"}
CONTINUATIONS = {"b1c0": "b2c7", "b1c1": "b2c8", "b1c2": "b2c9", "b1c3": "b2c15", "b1c4": "b2c16"}
SUMMARY_FIELDS = ["cycle", "QDischarge", "QCharge", "IR", "Tavg", "Tmin", "Tmax", "chargetime"]
QV_MAX_CYCLE = 100


def text(ds):
    return "".join(map(chr, np.asarray(ds[()]).ravel()))


def read_batch(batch, path):
    cells = []
    with h5py.File(path, "r") as f:
        for row in range(f["batch"]["summary"].shape[0]):
            b = f["batch"]
            cell_id = f"b{batch}c{row}"
            sg = f[b["summary"][row, 0]]
            cols = {}
            for field in SUMMARY_FIELDS:
                key = field if field in sg else None
                if key is None:
                    print(f"  [warn] {cell_id}: missing summary field {field}")
                    continue
                cols[field] = np.asarray(sg[field][()]).ravel()
            # 记录原始 summary 的字段，便于后续检查
            summary = pd.DataFrame(cols)
            summary["cycle"] = summary["cycle"].astype(int)
            policy = text(f[b["policy_readable"][row, 0]]) if "policy_readable" in b else ""
            cl = float(np.asarray(f[b["cycle_life"][row, 0]][()]).item())
            # 前 100 个循环的 Qd(V) 曲线
            qdlin = np.full((QV_MAX_CYCLE, 1000), np.nan, dtype=np.float32)
            voltage = None
            if "Vdlin" in b:
                voltage = np.asarray(f[b["Vdlin"][row, 0]][()]).ravel().astype(np.float32)
            if "Qdlin" in f[b["cycles"][row, 0]]:
                refs = f[b["cycles"][row, 0]]["Qdlin"]
                for j, c in enumerate(summary["cycle"].values):
                    if 1 <= c <= QV_MAX_CYCLE and j < refs.shape[0]:
                        curve = np.asarray(f[refs[j, 0]][()]).ravel()
                        if curve.size == qdlin.shape[1]:
                            qdlin[c - 1] = curve.astype(np.float32)
            cells.append(dict(cell_id=cell_id, batch=batch, policy=policy, cycle_life=cl,
                              summary=summary, qdlin=qdlin, voltage=voltage))
    return cells


def append_continuation(first, then):
    offset = int(first["summary"]["cycle"].iloc[-1])
    more = then["summary"].assign(cycle=then["summary"]["cycle"] + offset)
    first["summary"] = pd.concat([first["summary"], more], ignore_index=True)
    first["cycle_life"] = first["cycle_life"] + len(then["summary"])
    return first


def main():
    t0 = time.time()
    by_id = {}
    voltage = None
    for batch in (1, 2, 3):
        path = os.path.join(RAW, FILES[batch])
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        print(f"reading batch {batch}: {os.path.basename(path)}")
        for c in read_batch(batch, path):
            by_id[c["cell_id"]] = c
            if c["voltage"] is not None:
                voltage = c["voltage"]
    print(f"  raw cells in 3 batches: {len(by_id)}")
    for first, then in CONTINUATIONS.items():
        by_id[first] = append_continuation(by_id[first], by_id.pop(then))
    for cid in DROPPED:
        by_id.pop(cid, None)
    print(f"  cells after cleaning: {len(by_id)}")
    assert len(by_id) == 124, len(by_id)

    cells_rows, cyc_rows = [], []
    qdlin_all = np.full((len(by_id), QV_MAX_CYCLE, 1000), np.nan, dtype=np.float32)
    for i, (cid, c) in enumerate(sorted(by_id.items(), key=lambda kv: (kv[1]["batch"], int(kv[0].split("c")[1])))):
        s = c["summary"].copy()
        cl = int(round(c["cycle_life"]))
        cells_rows.append(dict(cell_id=cid, batch=c["batch"], policy=c["policy"], cycle_life=cl,
                               n_cycles=len(s), first_cycle=int(s["cycle"].iloc[0]), last_cycle=int(s["cycle"].iloc[-1]),
                               cl_in_summary=bool(cl <= s["cycle"].max())))
        s["cell_id"] = cid
        cyc_rows.append(s)
        qdlin_all[i] = c["qdlin"]
        if cid in ("b1c0", "b1c1", "b1c2", "b1c5"):
            print(f"  {cid}: policy={c['policy']!r} cycle_life={cl} n_cycles={len(s)} last_cycle={int(s['cycle'].max())}")
    cells = pd.DataFrame(cells_rows)
    cycles = pd.concat(cyc_rows, ignore_index=True)
    cycles = cycles.rename(columns={"QDischarge": "qd", "QCharge": "qc", "IR": "ir", "Tavg": "tavg",
                                    "Tmin": "tmin", "Tmax": "tmax"})
    cycles = cycles[["cell_id", "cycle", "qd", "qc", "ir", "tavg", "tmin", "tmax", "chargetime"]]
    cycles["ce"] = cycles["qd"] / cycles["qc"]            # 库仑效率
    cycles["dq"] = cycles["qc"] - cycles["qd"]            # 充放电容量差
    cells.to_csv(os.path.join(OUT, "severson_cells.csv"), index=False)
    cycles.to_csv(os.path.join(OUT, "severson_cycles.csv"), index=False)
    np.savez_compressed(os.path.join(OUT, "severson_qdlin_first100.npz"),
                        cell_ids=cells["cell_id"].values.astype("U8"), qdlin=qdlin_all)
    if voltage is not None:
        np.save(os.path.join(OUT, "severson_vdlin.npy"), voltage)
    print(cells["cycle_life"].describe().round(1).to_string())
    print("policy unique:", cells["policy"].nunique(), "| batch counts:", cells["batch"].value_counts().to_dict())
    print("cells with cycle_life > last cycle:", (~cells["cl_in_summary"]).sum())
    print(cells[~cells["cl_in_summary"]].to_string())
    print(f"done in {time.time()-t0:.1f}s -> {OUT}")


if __name__ == "__main__":
    main()
