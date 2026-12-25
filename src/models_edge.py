# -*- coding: utf-8 -*-
"""端侧友好的极小模型（面向 Cortex-M3 的参数量预算设计）。"""
import torch
import torch.nn as nn


class TinyCNN1D(nn.Module):
    """两层 1D 卷积 + 全局平均池化：参数量约 1–2 千，MACs 很低。"""

    def __init__(self, n_features, channels=16, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_features, channels, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(channels, 1),
        )

    def forward(self, x):  # x: B,K,F
        return self.net(x.transpose(1, 2)).squeeze(-1)


class TinyGRU(nn.Module):
    """单层 GRU + 最后隐状态线性回归：参数量约 1–2 千。"""

    def __init__(self, n_features, hidden=16, dropout=0.1):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(self.drop(out[:, -1])).squeeze(-1)


class TinyMLP(nn.Module):
    """对统计特征 (6F 维) 的两层 MLP。"""

    def __init__(self, n_in, hidden=32, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
