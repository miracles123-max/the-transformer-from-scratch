"""Transformer Block（2018 GPT-1 原版 Post-LN 结构）。"""

import torch
import torch.nn as nn

from .attention import CausalSelfAttention
from .config import TransformerConfig
from .ffn import FeedForward


class TransformerBlock(nn.Module):
    """单层 Transformer Decoder Block（Post-LN 原版结构）。

    数据流（2018 GPT-1 / 2017 原论文采用 Post-LN）：
        x = LayerNorm(x + CausalSelfAttention(x))
        x = LayerNorm(x + FeedForward(x))

    注：从 2019 GPT-2 开始演进为 Pre-LN（先 LayerNorm 再进子层），
    这里忠实保留 2018 原版 Post-LN 便于对照原始架构。
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.attn = CausalSelfAttention(config)
        self.ln1 = nn.LayerNorm(config.d_model)
        self.ffn = FeedForward(config)
        self.ln2 = nn.LayerNorm(config.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, D]

        Returns:
            x: [B, T, D]
        """
        # 子层 1：因果多头自注意力 + 残差连接 + LayerNorm
        x = self.ln1(x + self.attn(x))
        # 子层 2：前馈网络 + 残差连接 + LayerNorm
        x = self.ln2(x + self.ffn(x))
        return x
