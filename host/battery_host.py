# -*- coding: utf-8 -*-
"""Battery Edge AI 上位机演示（Tkinter + matplotlib + pyserial）。

功能：
  - 通过 CP2104 串口与 STM32F103C8T6 通信（115200 8N1）
  - 选择留出测试电池 → 发送 RUN <k> → 板端 TinyMLP int8 推理 → 显示预测寿命、真实寿命、误差、DWT 实测 cycles/ms
  - 一键运行全部 5 节（RUNALL）并更新对比柱状图
  - 无硬件时勾选“离线回放（板上实测记录）”即可演示

用法：python host/battery_host.py [--port COM3] [--demo]
"""
import argparse
import json
import os
import queue
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk

import matplotlib
matplotlib.use("TkAgg")
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import serial
import serial.tools.list_ports

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------- 配色 ----------------
BG = "#EEF2F7"
NAVY = "#0F2740"
NAVY2 = "#1B3A5C"
BLUE = "#2563EB"
BLUE_D = "#1D4ED8"
TEAL = "#0D9488"
AMBER = "#F59E0B"
GREY = "#64748B"
GREY2 = "#94A3B8"
LIGHT = "#F8FAFC"
BORDER = "#E2E8F0"
DARK = "#0F172A"
RED = "#DC2626"
GREEN = "#10B981"
PALE_BLUE = "#EAF1FB"
PALE_TEAL = "#ECFDF5"

# 板上实测记录（优化版 v2，用于离线回放）
REC_LOG_CYC = [45081, 45248, 45288, 45634, 45476]
REC_FULL_CYC = [46190, 46347, 46372, 46696, 46568]
REC_PRED = [1825, 2157, 794, 700, 735]


def F(size=10, bold=False, family="Microsoft YaHei"):
    return (family, int(round(size)), "bold" if bold else "normal")


def load_cases():
    summary = json.load(open(os.path.join(ROOT, "results", "quant_summary.json"), encoding="utf-8"))
    import csv
    policies = {}
    with open(os.path.join(ROOT, "data", "processed", "severson_cells.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            policies[row["cell_id"]] = row["policy"]
    cases = []
    for i, t in enumerate(summary["test_cells"]):
        cases.append(dict(idx=i, cell=t["cell_id"], true=float(t["y_true"]), ref=float(t["pred_int8"]),
                          pred=REC_PRED[i], policy=policies.get(t["cell_id"], "")))
    return cases


def detect_cp210():
    for p in serial.tools.list_ports.comports():
        if (p.vid, p.pid) == (0x10C4, 0xEA60) or "CP210" in (p.description or ""):
            return p.device
    return None


class App:
    def __init__(self, root, port=None, demo=False):
        self.root = root
        self.root.title("Battery Edge AI · 端侧电池寿命预测演示")
        self.root.geometry("1260x930")
        self.root.minsize(1140, 880)
        self.root.configure(bg=BG)
        self.cases = load_cases()
        self.selected = 0
        self.predictions = {c["idx"]: c["pred"] for c in self.cases}
        self.timing = {}                 # idx -> dict(cycles, ns, log_cycles, log_ns)
        self.last_timing = None
        self.last_result = None
        self.adaptive = True             # 预测来源：True=板上实时 / False=离线回放或参考
        self.source_label = "Python 参考值（等待板子返回）"

        self.ser = None
        self.reader = None
        self.q = queue.Queue()
        self.connected = False
        self.pong = False
        self.ping_job = None
        self.ping_tries = 0
        self.busy = False
        self.rx_buf = ""
        self.offline = tk.BooleanVar(value=True if demo else False)
        os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs"), exist_ok=True)
        self.log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs",
                                     time.strftime("gui_%Y%m%d_%H%M%S.log"))
        self.log_fp = open(self.log_path, "w", encoding="utf-8")

        self._build_styles()
        self._build_header(port)
        self._build_body()
        self._build_footer()

        self._select_case(0, send=False, silent=True)
        self.root.after(50, self._poll_queue)
        # 默认先离线回放展示（连接板子后自动切换为实时）
        if demo:
            self._simulate_all(silent=False)
            self._log("[离线回放] 已加载 5 节测试电池的板上实测记录（v2 优化版）", "warn")
            self._set_status("离线回放模式：板上实测记录（v2 优化版）", "amber")
        else:
            self._set_status("未连接。请确认 Type-C 已插电脑、选择 CP210x COM 口后点“连接”；没有板子可勾选“离线回放”。", "grey")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------ 样式
    def _build_styles(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TCombobox", fieldbackground="#FFFFFF", background="#FFFFFF", foreground=DARK,
                        arrowcolor=DARK, bordercolor="#CBD5E1", padding=3)
        style.map("TCombobox", fieldbackground=[("readonly", "#FFFFFF")])
        self.mono = tkfont.Font(family="Consolas", size=9)
        self.mono_small = tkfont.Font(family="Consolas", size=8)

    # ------------------------------------------------------------ 顶栏
    def _build_header(self, port):
        h = tk.Frame(self.root, bg=NAVY, height=76)
        h.pack(fill=tk.X)
        h.pack_propagate(False)
        left = tk.Frame(h, bg=NAVY); left.pack(side=tk.LEFT, padx=(24, 0), pady=10)
        tk.Label(left, text="Battery Edge AI", font=F(19, True), fg="#FFFFFF", bg=NAVY).pack(anchor="w")
        tk.Label(left, text="端侧电池寿命预测 · 实时交互演示　|　STM32F103C8T6 · TinyMLP int8",
                 font=F(9), fg="#9FB3C8", bg=NAVY).pack(anchor="w", pady=(2, 0))

        right = tk.Frame(h, bg=NAVY); right.pack(side=tk.RIGHT, padx=(0, 20), pady=14)
        self.dot = tk.Canvas(right, width=12, height=12, bg=NAVY, highlightthickness=0)
        self.dot.pack(side=tk.LEFT, padx=(0, 6))
        self.port_var = tk.StringVar()
        ports = [p.device for p in serial.tools.list_ports.comports()]
        cp = detect_cp210()
        default_port = port if port else (cp or (ports[0] if ports else "COM3"))
        self.port_var.set(default_port)
        self.port_box = ttk.Combobox(right, textvariable=self.port_var, values=ports, width=8, state="readonly", font=F(9))
        self.port_box.pack(side=tk.LEFT, padx=(0, 8))
        self.btn_conn = tk.Button(right, text="连接", command=self._toggle_connect, font=F(9, True),
                                  bg=BLUE, fg="white", activebackground=BLUE_D, activeforeground="white",
                                  relief="flat", bd=0, padx=14, pady=6, cursor="hand2")
        self.btn_conn.pack(side=tk.LEFT, padx=(0, 10))
        self.conn_label = tk.Label(right, text="未连接", font=F(9), fg="#CBD5E1", bg=NAVY, width=16, anchor="w")
        self.conn_label.pack(side=tk.LEFT)

    # ------------------------------------------------------------ 主体
    def _card(self, parent, **kw):
        return tk.Frame(parent, bg="#FFFFFF", highlightbackground=BORDER, highlightthickness=1, **kw)

    def _build_body(self):
        body = tk.Frame(self.root, bg=BG)
        body.pack(fill=tk.BOTH, expand=True, padx=16, pady=(12, 6))
        body.grid_columnconfigure(0, minsize=352, weight=0)
        body.grid_columnconfigure(1, weight=1, minsize=660)
        body.grid_rowconfigure(0, weight=1)

        # ---------------- 左列 ----------------
        left = tk.Frame(body, bg=BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))

        # 模型卡
        c1 = self._card(left); c1.pack(fill=tk.X, pady=(0, 10))
        tk.Frame(c1, bg=NAVY, height=4).pack(fill=tk.X)
        inner = tk.Frame(c1, bg="#FFFFFF"); inner.pack(fill=tk.X, padx=14, pady=10)
        tk.Label(inner, text="模型与端侧占用", font=F(11.5, True), fg=NAVY, bg="#FFFFFF").pack(anchor="w")
        rows = [("模型", "TinyMLP  51 → 32 (ReLU) → 1"),
                ("量化", "int8 权重/激活 · int32 累加"),
                ("规模", "1,697 参数 · 权重 1,796 B"),
                ("F103 占用", "Flash 9.1 KB · 静态 RAM 1.9 KB"),
                ("预测精度", "MAPE 9.53%（按快充策略留出 5 折）")]
        for k, v in rows:
            r = tk.Frame(inner, bg="#FFFFFF"); r.pack(fill=tk.X, pady=2)
            tk.Label(r, text=k, font=F(9), fg=GREY, bg="#FFFFFF", width=8, anchor="w").pack(side=tk.LEFT)
            tk.Label(r, text=v, font=F(9, True), fg=DARK, bg="#FFFFFF", anchor="w").pack(side=tk.LEFT)
        tk.Label(inner, text="延迟以板上 DWT 实测为准（看右侧）；精度为交叉验证结果。",
                 font=F(8), fg=GREY2, bg="#FFFFFF", wraplength=318, justify="left").pack(anchor="w", pady=(5, 0))

        # 测试电池选择卡
        c2 = self._card(left); c2.pack(fill=tk.X, pady=(0, 10))
        inner2 = tk.Frame(c2, bg="#FFFFFF"); inner2.pack(fill=tk.X, padx=14, pady=10)
        tk.Label(inner2, text="选择演示电池（前 100 个循环 → 预测总寿命）",
                 font=F(11.5, True), fg=NAVY, bg="#FFFFFF", wraplength=320, justify="left").pack(anchor="w")
        tk.Label(inner2, text="CV fold 0 的测试电池（该折未参与训练）；固件模型用全部 124 节重训，板上数字仅作演示，精度看 5 折 CV MAPE 9.53%。",
                 font=F(8.5), fg=GREY, bg="#FFFFFF", wraplength=320, justify="left").pack(anchor="w", pady=(2, 6))
        self.case_rows = []
        for c in self.cases:
            row = tk.Frame(inner2, bg="#FFFFFF", cursor="hand2", highlightbackground=BORDER, highlightthickness=1)
            row.pack(fill=tk.X, pady=3)
            bar = tk.Frame(row, bg=BORDER, width=4); bar.pack(side=tk.LEFT, fill=tk.Y)
            txt = tk.Frame(row, bg="#FFFFFF"); txt.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=8, pady=5)
            l1 = tk.Label(txt, text=f"{c['idx']}  {c['cell']}　真实寿命 {c['true']:.0f} 循环", font=F(9.5, True), fg=DARK, bg="#FFFFFF", anchor="w")
            l1.pack(fill=tk.X)
            l2 = tk.Label(txt, text=f"     {c['policy']}", font=F(8), fg=GREY, bg="#FFFFFF", anchor="w")
            l2.pack(fill=tk.X)
            for w in (row, bar, txt, l1, l2):
                w.bind("<Button-1>", lambda e, i=c["idx"]: self._select_case(i))
            self.case_rows.append(dict(row=row, bar=bar, txt=txt, l1=l1, l2=l2))

        # 按钮
        btns = tk.Frame(left, bg=BG); btns.pack(fill=tk.X, pady=(0, 6))
        self.btn_run = tk.Button(btns, text="▶ 运行当前样本", command=self._run_current, font=F(10, True),
                                 bg=BLUE, fg="white", activebackground=BLUE_D, activeforeground="white",
                                 relief="flat", bd=0, pady=9, cursor="hand2")
        self.btn_run.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self.btn_all = tk.Button(btns, text="运行全部 5 节", command=self._run_all, font=F(10, True),
                                 bg=TEAL, fg="white", activebackground="#0B7C72", activeforeground="white",
                                 relief="flat", bd=0, pady=9, padx=14, cursor="hand2")
        self.btn_all.pack(side=tk.LEFT, padx=(4, 0))
        self.chk_offline = tk.Checkbutton(left, text="离线回放（板上实测记录，无需板子）", variable=self.offline,
                                          command=self._toggle_offline, font=F(8.5), bg=BG, fg=GREY,
                                          activebackground=BG, activeforeground=DARK, selectcolor="#FFFFFF",
                                          highlightthickness=0, bd=0, cursor="hand2")
        self.chk_offline.pack(anchor="w", pady=(0, 2))

        # ---------------- 右列 ----------------
        right = tk.Frame(body, bg=BG)
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=1)

        # 结果卡
        res = self._card(right); res.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        ri = tk.Frame(res, bg="#FFFFFF"); ri.pack(fill=tk.X, padx=18, pady=12)
        top = tk.Frame(ri, bg="#FFFFFF"); top.pack(fill=tk.X)
        self.src_label = tk.Label(top, text="等待板卡返回…", font=F(9), fg=GREY, bg="#FFFFFF")
        self.src_label.pack(side=tk.LEFT)
        self.chip_err = tk.Label(top, text="", font=F(9.5, True), fg=GREY, bg=BG, padx=10, pady=2)
        self.chip_err.pack(side=tk.RIGHT)
        mid = tk.Frame(ri, bg="#FFFFFF"); mid.pack(fill=tk.X, pady=(4, 2))
        self.big_pred = tk.Label(mid, text="—", font=F(38, True), fg=BLUE, bg="#FFFFFF")
        self.big_pred.pack(side=tk.LEFT)
        tk.Label(mid, text=" 循环（预测寿命）", font=F(11), fg=GREY, bg="#FFFFFF").pack(side=tk.LEFT, anchor="s", pady=(0, 10))
        self.true_label = tk.Label(mid, text="真实寿命 — 循环", font=F(12, True), fg=DARK, bg="#FFFFFF")
        self.true_label.pack(side=tk.RIGHT, anchor="s", pady=(0, 10))
        div = tk.Frame(ri, bg=BORDER, height=1); div.pack(fill=tk.X, pady=(6, 8))
        metrics = tk.Frame(ri, bg="#FFFFFF"); metrics.pack(fill=tk.X)
        self.m_cycles = self._metric(metrics, "完整推理 cycles/次（DWT）")
        self.m_ms = self._metric(metrics, "完整推理耗时")
        self.m_logc = self._metric(metrics, "log 路径 cycles/次")
        self.m_err = self._metric(metrics, "绝对误差")
        for w in metrics.winfo_children():
            w.pack(side=tk.LEFT, expand=True, fill=tk.X)

        # 图表卡
        ch = self._card(right); ch.grid(row=1, column=0, sticky="nsew", pady=(0, 10))
        chi = tk.Frame(ch, bg="#FFFFFF"); chi.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)
        self.fig = Figure(figsize=(7.4, 3.1), dpi=100, facecolor="#FFFFFF")
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=chi)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.canvas.get_tk_widget().configure(bg="#FFFFFF", highlightthickness=0)

        # 控制台卡
        con = self._card(right); con.grid(row=2, column=0, sticky="ew")
        ci = tk.Frame(con, bg="#FFFFFF"); ci.pack(fill=tk.X, padx=10, pady=8)
        hd = tk.Frame(ci, bg="#FFFFFF"); hd.pack(fill=tk.X, pady=(0, 4))
        tk.Label(hd, text="串口 / 协议日志", font=F(10, True), fg=NAVY, bg="#FFFFFF").pack(side=tk.LEFT)
        tk.Label(hd, text="115200 8N1 · PING / INFO / RUN k / RUNALL", font=F(8), fg=GREY2, bg="#FFFFFF").pack(side=tk.RIGHT)
        self.console = tk.Text(ci, height=6, bg="#0B1220", fg="#CBD5E1", insertbackground="#FFFFFF",
                               font=self.mono, relief="flat", bd=0, wrap="word", state="disabled", padx=8, pady=6)
        self.console.pack(fill=tk.X)
        self.console.tag_configure("tx", foreground="#7DD3FC")
        self.console.tag_configure("ok", foreground="#34D399")
        self.console.tag_configure("warn", foreground="#FBBF24")
        self.console.tag_configure("err", foreground="#F87171")

    def _metric(self, parent, label):
        f = tk.Frame(parent, bg="#FFFFFF")
        v = tk.Label(f, text="—", font=F(14, True), fg=DARK, bg="#FFFFFF", anchor="w")
        v.pack(anchor="w")
        tk.Label(f, text=label, font=F(8), fg=GREY, bg="#FFFFFF", anchor="w").pack(anchor="w")
        f.value_label = v
        return f

    def _build_footer(self):
        f = tk.Frame(self.root, bg=BG); f.pack(fill=tk.X, padx=18, pady=(0, 8))
        self.status = tk.Label(f, text="就绪", font=F(9), fg=GREY, bg=BG, anchor="w")
        self.status.pack(side=tk.LEFT)
        tk.Label(f, text="Battery Edge AI · 端侧电池寿命预测演示", font=F(8), fg=GREY2, bg=BG).pack(side=tk.RIGHT)

    # ------------------------------------------------------------ 状态/展示
    def _set_status(self, text, color="grey"):
        colors = dict(green="#059669", amber="#B45309", red="#DC2626", grey=GREY, blue=BLUE)
        self.status.configure(text=text, fg=colors.get(color, GREY))

    def _set_dot(self, color):
        self.dot.delete("all")
        self.dot.create_oval(2, 2, 10, 10, fill=color, outline="")

    def _log(self, text, tag=None):
        try:
            self.log_fp.write(time.strftime("%H:%M:%S ") + text + "\n"); self.log_fp.flush()
        except Exception:
            pass
        self.console.configure(state="normal")
        self.console.insert(tk.END, time.strftime("%H:%M:%S ") + text + "\n", tag or "")
        self.console.see(tk.END)
        self.console.configure(state="disabled")

    def _select_case(self, idx, send=True, silent=False):
        self.selected = idx
        for i, r in enumerate(self.case_rows):
            on = (i == idx)
            bg = PALE_BLUE if on else "#FFFFFF"
            for w in (r["row"], r["txt"], r["l1"], r["l2"]):
                w.configure(bg=bg)
            r["bar"].configure(bg=BLUE if on else BORDER)
            r["l1"].configure(fg=BLUE_D if on else DARK)
        # 先显示参考结果/上次结果
        self._show_result(idx, self.predictions.get(idx), self.timing.get(idx), source_override=None)
        self._draw_chart()
        if not send:
            return
        if self.offline.get():
            self._simulate_case(idx)
        elif self.connected and self.pong:
            self._send_run(idx)
        else:
            self._set_status("板卡未连接：请先点右上角“连接”，或勾选左下角“离线回放”。", "amber")
            if not silent:
                self._log("[提示] 未连接串口，无法实时推理。", "warn")

    def _show_result(self, idx, pred, timing, source_override=None):
        c = self.cases[idx]
        pred = int(round(pred)) if pred is not None else self.predictions.get(idx)
        self.big_pred.configure(text=f"{pred:,}" if pred is not None else "—")
        self.true_label.configure(text=f"真实寿命 {c['true']:.0f} 循环")
        err = (pred - c['true']) / c['true'] * 100 if pred is not None else 0
        self.chip_err.configure(text=f"误差 {err:+.2f}%", fg=NAVY if abs(err) < 3 else AMBER,
                                bg=PALE_TEAL if abs(err) < 3 else "#FEF3C7")
        if source_override:
            self.src_label.configure(text=source_override)
        elif timing is not None and timing.get("live"):
            self.src_label.configure(text=f"板上实时推理 · 样本 {idx} {c['cell']} · {c['policy']}")
        elif timing is not None:
            self.src_label.configure(text=f"离线回放（板上实测记录）· 样本 {idx} {c['cell']} · {c['policy']}")
        else:
            self.src_label.configure(text=f"Python 参考值 · 样本 {idx} {c['cell']} · {c['policy']}（等待板卡返回）")
        if timing:
            self.m_cycles.value_label.configure(text=f"{timing['full_cyc']:,}")
            self.m_ms.value_label.configure(text=f"{timing['full_ns']/1e6:.3f} ms")
            self.m_logc.value_label.configure(text=f"{timing['log_cyc']:,}")
            self.m_err.value_label.configure(text=f"{abs(pred - c['true']):.0f} 循环")
        else:
            for m in (self.m_cycles, self.m_ms, self.m_logc, self.m_err):
                m.value_label.configure(text="—")

    def _draw_chart(self):
        ax = self.ax
        ax.clear()
        cells = [c["cell"] for c in self.cases]
        true_vals = [c["true"] for c in self.cases]
        pred_vals = [self.predictions.get(c["idx"], c["ref"]) for c in self.cases]
        x = range(len(cells))
        w = 0.36
        b1 = ax.bar([i - w / 2 for i in x], true_vals, w, color="#94A3B8", label="真实寿命")
        b2 = ax.bar([i + w / 2 for i in x], pred_vals, w, color=BLUE, label="TinyMLP 预测（板上 int8）")
        for i, b in enumerate(b2):
            if i == self.selected:
                b.set_color(TEAL)
        for i, (t, p) in enumerate(zip(true_vals, pred_vals)):
            ax.text(i - w / 2, t + 25, f"{t:.0f}", ha="center", va="bottom", fontsize=7.5, color="#475569")
            ax.text(i + w / 2, p + 25, f"{p:.0f}", ha="center", va="bottom", fontsize=7.5, color=BLUE_D, fontweight="bold")
            err = (p - t) / t * 100
            ax.text(i + w / 2, p / 2, f"{err:+.1f}%", ha="center", va="center", fontsize=7.2, color="white", fontweight="bold")
        ax.set_xticks(list(x))
        ax.set_xticklabels([f"{c['cell']}" for c in self.cases], fontsize=8.5,
                           color="#0F172A")
        ax.tick_params(axis="y", labelsize=7.5, colors="#64748B")
        ax.set_ylim(0, 2500)
        ax.set_ylabel("循环寿命", fontsize=8.5, color="#64748B")
        ax.grid(axis="y", color="#E2E8F0", lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_color("#CBD5E1"); ax.spines["bottom"].set_color("#CBD5E1")
        ax.set_title("5 节演示电池（CV fold 0 测试）：真实寿命 vs 预测（前 100 循环）", fontsize=10.5, fontweight="bold", color=NAVY, pad=6)
        ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
        self.fig.tight_layout(pad=0.5)
        self.canvas.draw_idle()

    # ------------------------------------------------------------ 串口
    def _toggle_connect(self):
        if self.ser is not None:
            self._disconnect(); return
        port = self.port_var.get().strip()
        try:
            self.ser = serial.Serial(port, 115200, timeout=0.2)
        except Exception as e:
            self._set_status(f"打开 {port} 失败：{e}", "red")
            self._log(f"[错误] 打开 {port} 失败：{e}", "err")
            self.ser = None; return
        self.offline.set(False)
        self.connected = True; self.pong = False; self.ping_tries = 0
        self._set_dot(AMBER); self.conn_label.configure(text=f"{port} 已打开")
        self.btn_conn.configure(text="断开", bg="#334155")
        self._log(f"[连接] {port} @115200 8N1", "ok")
        self._set_status("串口已打开，等待板卡启动完成（发送 PING 握手）…", "amber")
        self.reader = threading.Thread(target=self._reader_loop, daemon=True)
        self.reader.start()
        self._schedule_ping(900)

    def _disconnect(self):
        if self.ping_job:
            self.root.after_cancel(self.ping_job); self.ping_job = None
        if self.ser is not None:
            try: self.ser.close()
            except Exception: pass
        self.ser = None; self.connected = False; self.pong = False
        self._set_dot(GREY); self.conn_label.configure(text="未连接")
        self.btn_conn.configure(text="连接", bg=BLUE)
        self._set_status("已断开串口。", "grey")
        self._log("[断开] 串口已关闭", "warn")

    def _schedule_ping(self, delay):
        if self.ping_job:
            self.root.after_cancel(self.ping_job)
        self.ping_job = self.root.after(delay, self._send_ping)

    def _send_ping(self):
        self.ping_job = None
        if self.ser is None or self.pong:
            return
        self.ping_tries += 1
        self._write("PING\n")
        if self.ping_tries <= 8:
            self._schedule_ping(500)
        else:
            self._set_status("已打开串口但板卡无响应：确认已烧录最新固件（支持 PING），或按一下 RESET。", "red")

    def _write(self, text):
        if self.ser is None:
            return
        try:
            self.ser.write(text.encode("ascii", "ignore"))
        except Exception as e:
            self._log(f"[错误] 写串口失败：{e}", "err")

    def _reader_loop(self):
        while self.ser is not None:
            try:
                raw = self.ser.read(512)
            except Exception:
                break
            if raw:
                for line in raw.decode("utf-8", "replace").splitlines():
                    line = line.strip()
                    if line:
                        self.q.put(line)

    def _poll_queue(self):
        try:
            while True:
                line = self.q.get_nowait()
                self._handle_line(line)
        except queue.Empty:
            pass
        self.root.after(50, self._poll_queue)

    def _handle_line(self, line):
        if line.startswith("RES,"):
            self._log("← " + line, "ok")
            d = {}
            parts = line.split(",")
            idx = None
            for p in parts[1:]:
                if "=" in p:
                    k, v = p.split("=", 1)
                    try:
                        d[k] = int(v)
                    except ValueError:
                        pass
            idx = d.get("idx", None)
            if idx is None and len(parts) > 1:
                try:
                    idx = int(parts[1])          # 固件格式：RES,<k>,pred_cycle=...
                except ValueError:
                    idx = None
            if idx is not None and 0 <= idx < len(self.cases):
                self.predictions[idx] = d.get("pred_cycle", self.predictions.get(idx))
                self.timing[idx] = dict(live=True, full_cyc=d.get("full_cyc_per_inf", 0), full_ns=d.get("full_ns_per_inf", 0),
                                        log_cyc=d.get("log_cyc_per_inf", 0), log_ns=d.get("log_ns_per_inf", 0))
                self._show_result(idx, self.predictions[idx], self.timing[idx])
                self._draw_chart()
        elif line.startswith("DONE,RUN"):
            self._log("← " + line, "ok")
            self.busy = False
            self._set_status(f"推理完成：样本 {self.selected} {self.cases[self.selected]['cell']} → {self.predictions[self.selected]:,} 循环", "green")
        elif line.startswith("PONG"):
            self._log("← " + line, "ok")
            self.pong = True
            if self.ping_job:
                self.root.after_cancel(self.ping_job); self.ping_job = None
            self._set_dot(GREEN)
            self.conn_label.configure(text=f"{self.port_var.get()} 已连接")
            self._set_status("已连接 STM32F103C8T6。选择左侧电池或点“运行”即可实时推理。", "green")
            self.adaptive = True
            self.source_label = "板上实时结果"
        elif line.startswith("BOOT") or line.startswith("INFO"):
            self._log("← " + line)
        elif line.startswith("CASE"):
            pass  # 开机自检输出只进日志（在 _log 前被忽略会缺少，开机时无妨）
        elif line.startswith("ERR"):
            self._log("← " + line, "err"); self.busy = False
            self._set_status("板卡返回错误：" + line, "red")
        else:
            self._log("← " + line)

    # ------------------------------------------------------------ 操作
    def _toggle_offline(self):
        on = self.offline.get()
        if on:
            if self.ser is not None:
                self._disconnect()
            self.adaptive = False
            self._set_dot(GREY); self.conn_label.configure(text="离线回放")
            self._set_status("离线回放模式：使用板上实测记录（v2 优化版）演示。", "amber")
            self._log("[模式] 离线回放（板上实测记录）", "warn")
            self._simulate_all(silent=False)
        else:
            self._set_status("已取消离线回放：连接板卡后可实时推理。", "grey")
            self._log("[模式] 离线回放关闭", "warn")
            self._show_result(self.selected, self.predictions.get(self.selected), None)

    def _simulate_case(self, idx):
        pred = REC_PRED[idx]
        self.predictions[idx] = pred
        self.timing[idx] = dict(live=False, full_cyc=REC_FULL_CYC[idx], full_ns=round(REC_FULL_CYC[idx] * 1000 / 72),
                                log_cyc=REC_LOG_CYC[idx], log_ns=round(REC_LOG_CYC[idx] * 1000 / 72))
        self._show_result(idx, pred, self.timing[idx])
        self._draw_chart()
        self._log(f"[离线回放] 样本 {idx} {self.cases[idx]['cell']} → {pred} 循环 · {self.timing[idx]['full_cyc']:,} cycles", "ok")
        self._set_status(f"离线回放：样本 {idx} {self.cases[idx]['cell']} → {pred:,} 循环", "amber")

    def _simulate_all(self, silent=True):
        for i in range(len(self.cases)):
            self.predictions[i] = REC_PRED[i]
            self.timing[i] = dict(live=False, full_cyc=REC_FULL_CYC[i], full_ns=round(REC_FULL_CYC[i] * 1000 / 72),
                                  log_cyc=REC_LOG_CYC[i], log_ns=round(REC_LOG_CYC[i] * 1000 / 72))
        self._show_result(self.selected, self.predictions[self.selected], self.timing[self.selected])
        self._draw_chart()
        if not silent:
            self._set_status("离线回放：5 节测试电池的板上实测记录已加载。", "amber")

    def _send_run(self, idx):
        self.busy = True
        self._set_status(f"STM32 正在推理样本 {idx} {self.cases[idx]['cell']} …", "amber")
        self._log(f"→ RUN {idx}", "tx")
        self._write(f"RUN {idx}\n")

    def _run_current(self):
        if self.offline.get():
            self._simulate_case(self.selected); return
        if self.ser is None or not self.pong:
            self._set_status("板卡未连接。请先点右上角“连接”，或勾选“离线回放”。", "amber")
            self._log("[提示] 尚未连接板卡或握手未完成", "warn"); return
        self._send_run(self.selected)

    def _run_all(self):
        if self.offline.get():
            self._simulate_all(silent=False); return
        if self.ser is None or not self.pong:
            self._set_status("板卡未连接。请先点右上角“连接”，或勾选“离线回放”。", "amber"); return
        self.busy = True
        self._set_status("STM32 正在依次推理 5 节测试电池 …", "amber")
        self._log("→ RUNALL", "tx")
        self._write("RUNALL\n")

    def _on_close(self):
        try:
            if self.ser is not None:
                self.ser.close()
        except Exception:
            pass
        try:
            self.log_fp.close()
        except Exception:
            pass
        self.root.destroy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None)
    ap.add_argument("--demo", action="store_true", help="启动即进入离线回放演示")
    args = ap.parse_args()
    root = tk.Tk()
    app = App(root, port=args.port, demo=args.demo)
    root.update_idletasks()
    w, h = 1260, 930
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    root.geometry(f"{w}x{h}+{max(0, (sw - w) // 2)}+{max(0, (sh - h) // 2)}")
    root.mainloop()


if __name__ == "__main__":
    main()
