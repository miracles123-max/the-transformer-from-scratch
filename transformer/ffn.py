"""前馈网络（Position-wise Feed-Forward Network）。"""

import torch
import torch.nn as nn

from .config import TransformerConfig


class FeedForward(nn.Module):
    """逐位置前馈网络（2018 GPT-1 原版使用 GELU 激活函数）。

    结构: Linear(D -> d_ff) -> GELU -> Linear(d_ff -> D) -> Dropout
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(config.d_model, config.d_ff)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(config.d_ff, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, D]

        Returns:
            out: [B, T, D]
        """
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return self.dropout(x)
