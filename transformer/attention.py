"""多头因果自注意力（Masked Multi-Head Self-Attention）。"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import TransformerConfig


class CausalSelfAttention(nn.Module):
    """标准缩放点积多头自注意力（带下三角因果掩码）。

    计算公式：
        Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k) + M) V
    其中 M 为上三角 -inf 掩码，确保位置 t 只能看到 <= t 的 token。
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.d_model = config.d_model
        self.head_dim = config.d_model // config.n_heads

        # 分别投影得到 Q, K, V（拆开写最直观，便于逐行理解）
        self.q_proj = nn.Linear(config.d_model, config.d_model)
        self.k_proj = nn.Linear(config.d_model, config.d_model)
        self.v_proj = nn.Linear(config.d_model, config.d_model)

        # 多头拼接后的输出投影 W_O
        self.out_proj = nn.Linear(config.d_model, config.d_model)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # 预先注册下三角因果掩码（不作为可训练参数，但随模型自动迁移设备）
        # 形状 [1, 1, T_max, T_max]，下三角为 1，上三角为 0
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

        # 1. 线性投影并拆分为多头: [B, T, D] -> [B, T, H, d_k] -> [B, H, T, d_k]
        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        # 2. 计算缩放点积注意力分数: [B, H, T, d_k] @ [B, H, d_k, T] -> [B, H, T, T]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # 3. 施加因果掩码：屏蔽未来位置（上三角置为 -inf，softmax 后权重为 0）
        mask = self.causal_mask[:, :, :seq_len, :seq_len]
        scores = scores.masked_fill(mask == 0, float("-inf"))

        # 4. Softmax 归一化 + Dropout
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        # 5. 加权求和: [B, H, T, T] @ [B, H, T, d_k] -> [B, H, T, d_k]
        context = torch.matmul(attn_weights, v)

        # 6. 合并多头: [B, H, T, d_k] -> [B, T, H, d_k] -> [B, T, D]
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)

        # 7. 输出投影 + 残差 Dropout
        return self.resid_dropout(self.out_proj(context))
