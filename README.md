# 基于 int8 量化的端侧电池早期寿命预测系统

利用前 100 个充放电循环预测锂离子电池的总循环寿命，并将 1,697 个参数的 TinyMLP 量化为 int8，部署在 STM32F103C8T6 上实时推理；PC 上位机通过串口驱动板端推理并可视化结果。

**核心数字**：交叉验证 MAPE **9.53%**（TinyMLP int8）· 权重与偏置 **1,796 B** · 固件 Flash **9.1 KB** · 静态 RAM **1.9 KB** · 完整推理约 **0.64 ms** @ 72 MHz Cortex-M3。

![系统总体结构](results/figures/report_architecture.png)

## 项目亮点

- **数据**：Severson 等公开的 124 节磷酸铁锂/石墨快充电池数据集，按官方规则清洗并核对全部循环寿命标签；前 100 个循环 → 总寿命。
- **特征**：6 类逐循环量的 36 维统计特征 + 3 条放电容量差值曲线 ΔQ(V) 的 15 维对数特征，共 51 维。加入 ΔQ 特征后 Ridge 的 MAPE 从 14.91% 降至 9.57%。
- **评估**：按快充策略分组五折交叉验证，整组未见策略留出，深度模型每折 5 个随机种子。同时报告输入循环数 K 敏感性、留一批次泛化、预测区间校准与误差分析。
- **模型**：对比 Ridge、ElasticNet、梯度提升树、随机森林与 TinyMLP；TinyMLP 由 PyTorch 训练，经训练集校准的对称 int8 量化后 MAPE 9.53%，与浮点模型的 9.56% 基本一致。
- **端侧**：手写 C 整数推理（int8 权重/激活 + int32 累加），最小化 Keil 工程并开启 Optimization Level 3；使用 DWT 周期计数器实测，完整推理约 0.64 ms。
- **交互**：Tkinter 上位机支持选择电池、单样本/全部推理、预测误差、周期/毫秒耗时与协议日志实时显示；无硬件时可使用离线回放。

## 主结果

按快充策略分组五折交叉验证，K=100，报告折间均值 ± 标准差：

| 模型 | RMSE/循环 | MAE/循环 | MAPE/% |
|---|---|---|---|
| Ridge | 121.95 ± 41.48 | 76.82 | 9.57 ± 2.85 |
| ElasticNet | 125.42 ± 44.69 | 81.77 | 10.78 ± 3.34 |
| 梯度提升树 | 143.83 ± 74.69 | 95.41 | 11.43 ± 2.40 |
| 随机森林 | 149.31 ± 62.60 | 97.07 | 11.53 ± 2.59 |
| TinyMLP 浮点 | 139.47 ± 61.22 | 82.99 | 9.56 ± 2.14 |
| **TinyMLP int8** | **136.31 ± 54.39** | **81.53** | **9.53 ± 2.28** |

其他结果：

- 输入循环数 K=20 / 50 / 100 时，Ridge 的 MAPE 分别为 19.15% / 14.15% / 9.57%。
- 留一批次泛化时 Ridge 的 MAPE 为 16.10%，较跨策略验证更难。
- 不确定性：5 种子深度集成的 90% 区间经验覆盖率仅 37.9%；训练集内校准的分割共形 Ridge 达到 89.6% 覆盖率，中位区间宽度 348 循环。

完整表格与图见 [`results/`](results) 与 [`docs/technical_report.pdf`](docs/technical_report.pdf)。

## 系统组成

```
离线训练与量化（PC）                          固件与部署                             端侧与交互
┌──────────────────────┐   ┌──────────────────────┐   ┌──────────────────────┐
│ Severson 数据与 51 维 │ → │ TinyMLP 51-32-1       │ → │ STM32F103C8T6 固件    │
│ 特征、5 折交叉验证    │   │ 训练 → 对称 int8 量化  │   │ int8 推理 + DWT 计时   │
└──────────────────────┘   │ 导出 C 数组 1,796 B   │   │ UART1 命令协议         │
                           └──────────────────────┘   └──────────┬───────────┘
                                                               USART1 115200
                                                        ┌──────────┴───────────┐
                                                        │ PC 上位机（显示/交互） │
                                                        └──────────────────────┘
```

### 端侧实现要点

- 目标板：STM32F103C8T6，Cortex-M3，72 MHz，64 KB Flash，20 KB SRAM，无 FPU/DSP。
- 固件仅保留启动文件、RCC/GPIO/USART 外设驱动与模型相关代码；编译器 Optimization Level 3；C 端合并隐藏层重缩放系数以消除逐神经元浮点除法。
- 最终交互版构建：`Code=5,456 B`，`RO-data=3,848 B`，`RW-data=44 B`，`ZI-data=1,908 B`，整固件 Flash ≈ 9.1 KB、静态 RAM ≈ 1.9 KB。
- 板端 DWT 实测：完整推理 45,850–46,435 个周期（0.637–0.645 ms），其中 `expf` 约占 0.015 ms；仅在无中断的测量循环内统计 CPU 周期，不含串口传输与特征计算时间。
- 固件内置 5 个已经离线算好的 51 维特征向量；板端完成输入标准化、量化、两层 int8 推理、反量化与 `expf`，**特征提取目前在 PC 侧完成**，尚未迁移到 MCU。

## 上位机界面

![上位机界面](results/figures/gui_window_clean.png)

- 自动识别 CP2104 串口，发送 `PING` 握手；点选电池时发送 `RUN k`，板端返回 `RES` 后更新预测寿命、真实寿命、误差、完整推理的 cycles 与 ms。
- “运行全部 5 节”发送 `RUNALL`，柱状图对比 5 节电池的真实与预测寿命。
- 离线回放模式使用已记录的板端实测数据，不需要连接硬件。

## 目录结构

```
├── data/processed/          清洗后的循环表、电池表、ΔQ 对数特征缓存
├── docs/technical_report.pdf  技术报告
├── firmware/
│   ├── battery_f103.hex     可烧录的最新交互版固件
│   ├── model_int8.c/.h      自动生成的 int8 推理实现与权重数组
│   ├── host_test.c          主机端 C/Python 数值对拍程序
│   ├── serial_monitor.py    简单串口监听脚本
│   └── stm32_battery/       最小化 Keil 工程源码
├── host/battery_host.py     上位机（Tkinter + matplotlib + pyserial）
├── results/                 指标、预测、量化、板端日志与图
└── src/                     数据处理、特征、训练、不确定性、量化与画图脚本
```

## 快速开始

### 1. 不接硬件，直接看上位机

```bash
pip install -r requirements.txt
python host/battery_host.py --demo
```

### 2. 连接真实板卡

1. 硬件：STM32F103C8T6 蓝丸安装于 HLK-LD60G80G-Kit V2.0 底板。Type-C 经 CP2104 转串口，CP2104 的 TX/RX 接 USART1 的 PA10/PA9（J14 下排左组接 PA10、右组接 PA9，两颗 UART 跳线帽拔除）；主板 3.3 V 由底板 J16 提供，程序经 SWD 的 SWDIO/SWCLK/GND 烧录。
2. 烧录 `firmware/battery_f103.hex`（ST-Link + STM32CubeProgrammer/Keil），或使用 Keil 打开 `firmware/stm32_battery/CPD_STM32_LD6003.uvprojx` 重新编译下载。
3. 插 Type-C，按一下复位，运行：

```bash
python host/battery_host.py
```

选择 `CP210x` 端口后点击“连接”，再点选电池或“运行全部 5 节”。

> 供电注意：单电源方案由底板 Type-C 供电时，ST-Link 只接 SWDIO/SWCLK/GND，3.3 V 不接；若用 ST-Link 的 3.3 V 供电烧录，则先断开底板 J16 的 3.3 V，烧完再恢复。详细说明见 `docs/technical_report.pdf` 第 6 章。

### 3. 固件串口协议

USART1，115200 8N1，按行发送：

| 命令 | 响应 |
|---|---|
| `PING` | `PONG,BatteryEdgeAI,ready` |
| `INFO` | `INFO,features=51,weight_bytes=1796,n_params=1697,sysclk_hz=72000000,n_cases=5,baud=115200` |
| `RUN k` | `RES,{k},pred_cycle=...,ref_cycle=...,log_cyc_per_inf=...,log_ns_per_inf=...,full_cyc_per_inf=...,full_ns_per_inf=...` 与 `DONE,RUN` |
| `RUNALL` | 5 条 `RES` 与 `DONE,RUNALL` |

### 4. 重新训练 / 复现

仓库包含 `data/processed/severson_cycles_clean.csv` 与 ΔQ 对数特征缓存，可直接运行训练、不确定性与量化；重新生成原始特征需要下载 Severson 原始 `.mat` 文件到 `data/raw/severson/`（见“数据与许可”）。

```bash
# 可选：从原始 .mat 重新生成清洗表与特征，需要原始数据
python src/prepare_severson.py
python src/clean_severson.py
python src/dq_features.py

# 复现主结果、不确定性与量化
python src/train_tabular_dq.py --split group_policy --K 100 --features stats_dq --seeds 5
python src/uncertainty.py
python src/quantize_mlp.py
python src/plots_d3d4.py
```

`quantize_mlp.py` 会重新生成 `firmware/model_int8.c/.h` 与 `test_vectors.h`。主机对拍：

```bash
cd firmware
gcc -O2 -o host_test host_test.c model_int8.c -lm
./host_test
```

## 精度口径说明

- **泛化精度**以按快充策略分组的 5 折 × 5 种子交叉验证结果为准：TinyMLP int8 的 MAPE 为 **9.53%**；各折难度差异明显。
- 上位机与固件中的 5 节电池（b1c0、b1c1、b1c11、b1c18、b1c19）取自交叉验证第 0 折的测试集合；为导出部署固件，最终模型在全部 124 节电池上训练，因此这 5 个样本对板载模型属于训练内样本。它们用于验证板端推理与参考实现一致、展示交互流程，**其误差不能作为泛化精度引用**。
- 量化在交叉验证下对平均指标影响很小：浮点 MAPE 9.56% → int8 9.53%；个别样本最大绝对偏差为 273.8 循环。

## 数据与许可

- 数据来自 K. A. Severson et al., *Data-driven prediction of battery cycle life before capacity degradation*, **Nature Energy 4, 383–391 (2019)**, DOI: [10.1038/s41560-019-0356-8](https://doi.org/10.1038/s41560-019-0356-8)。原始数据采用 CC-BY-4.0 许可；本仓库从 Hugging Face 镜像 `bsebench-org/severson-2019-raw` 获取原始 `.mat` 并按论文规则清洗。
- 本仓库**不包含**原始 `.mat`（约 8.3 GB）及 40 MB Qdlin 缓存；包含衍生的清洗后循环表与特征缓存，继承 CC-BY-4.0 署名要求。
- 代码采用 MIT License，见 [`LICENSE`](LICENSE)；数据归属与引用见 [`DATA_NOTICE.md`](DATA_NOTICE.md)。

## 局限性

- 数据仅涵盖 124 节磷酸铁锂电池，室温、快充策略有限；留一批次测试的 MAPE 上升到 16.10%。
- 51 维特征依赖完整放电曲线，特征提取在离线 PC 端完成；端到端板载特征计算是后续工作。
- 采用训练后静态量化，尚未尝试量化感知训练、逐通道量化或通道剪枝；板端只输出点预测，共形区间尚未部署。
- 固件为演示原型，不是量产 BMS 方案。
