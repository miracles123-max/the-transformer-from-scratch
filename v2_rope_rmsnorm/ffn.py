"""前馈网络（V2 暂保持与 V1 一致的 GELU 结构，便于单控变量对比，V3 再升级 SwiGLU）。"""

import torch
import torch.nn as nn

from .config import TransformerV2Config


class FeedForward(nn.Module):
    """逐位置前馈网络：Linear(D -> d_ff) -> GELU -> Linear(d_ff -> D) -> Dropout。"""

    def __init__(self, config: TransformerV2Config) -> None:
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
