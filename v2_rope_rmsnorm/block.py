"""V2 Transformer Block（升级为 Pre-RMSNorm 结构）。"""

import torch
import torch.nn as nn

from .attention import CausalSelfAttention
from .config import TransformerV2Config
from .ffn import FeedForward
from .rmsnorm import RMSNorm


class TransformerBlock(nn.Module):
    """单层 Transformer Decoder Block（Pre-RMSNorm 结构）。

    与 v1 (Post-LN) 对比：
        v1 (Post-LN):
            x = LayerNorm(x + Attn(x))
            x = LayerNorm(x + FFN(x))

        v2 (Pre-RMSNorm):
            x = x + Attn(RMSNorm(x))
            x = x + FFN(RMSNorm(x))

    为什么 Pre-Norm 更好训？
        残差主干 x = x + ... 是一条畅通无阻的“梯度高速公路”，
        反向传播时梯度可以直接回传到浅层，不再被每层的 Norm 反复阻挡，
        因此深层网络更稳定、也更容易收敛。
    """

    def __init__(self, config: TransformerV2Config) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.attn = CausalSelfAttention(config)
        self.norm2 = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.ffn = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, D]

        Returns:
            x: [B, T, D]
        """
        # 子层 1：先 RMSNorm，再进带 RoPE 的自注意力，最后残差相加
        x = x + self.attn(self.norm1(x))
        # 子层 2：先 RMSNorm，再进 FFN，最后残差相加
        x = x + self.ffn(self.norm2(x))
        return x
