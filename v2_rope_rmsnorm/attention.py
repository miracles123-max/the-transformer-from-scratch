"""V2 多头因果自注意力（在 Q、K 上注入 RoPE 旋转位置编码）。"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import TransformerV2Config
from .rope import RotaryPositionEmbedding


class CausalSelfAttention(nn.Module):
    """带 RoPE 的缩放点积多头因果自注意力。

    与 v1 的核心差异：
        在拆分为多头 [B, H, T, d_k] 之后、计算 Q @ K^T 之前，
        用 RoPE 对 Q 和 K 施加位置旋转（V 保持不动）。
    """

    def __init__(self, config: TransformerV2Config) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.d_model = config.d_model
        self.head_dim = config.d_model // config.n_heads

        # Q, K, V 投影与输出投影 W_O
        self.q_proj = nn.Linear(config.d_model, config.d_model)
        self.k_proj = nn.Linear(config.d_model, config.d_model)
        self.v_proj = nn.Linear(config.d_model, config.d_model)
        self.out_proj = nn.Linear(config.d_model, config.d_model)

        # 【V2 新增】RoPE 旋转位置编码模块
        self.rope = RotaryPositionEmbedding(
            head_dim=self.head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # 下三角因果掩码: [1, 1, T_max, T_max]
        causal_mask = torch.tril(torch.ones(config.max_seq_len, config.max_seq_len))
        self.register_buffer(
            "causal_mask",
            causal_mask.view(1, 1, config.max_seq_len, config.max_seq_len),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, D]

        Returns:
            out: [B, T, D]
        """
        batch_size, seq_len, d_model = x.shape

        # 1. 线性投影并拆分为多头: [B, T, D] -> [B, H, T, d_k]
        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        # 2. 【V2 新增】对 Q 和 K 注入 RoPE 旋转位置编码（不动 V）
        q, k = self.rope(q, k)

        # 3. 计算缩放点积注意力分数: [B, H, T, T]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # 4. 施加因果掩码：屏蔽未来位置
        mask = self.causal_mask[:, :, :seq_len, :seq_len]
        scores = scores.masked_fill(mask == 0, float("-inf"))

        # 5. Softmax 归一化 + Dropout
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        # 6. 加权求和: [B, H, T, d_k]
        context = torch.matmul(attn_weights, v)

        # 7. 合并多头: [B, T, D]
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)

        # 8. 输出投影 + 残差 Dropout
        return self.resid_dropout(self.out_proj(context))
