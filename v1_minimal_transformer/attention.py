"""多头因果自注意力（Masked Multi-Head Self-Attention）。"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import TransformerConfig

KVCache = tuple[torch.Tensor, torch.Tensor]


class CausalSelfAttention(nn.Module):
    """标准缩放点积多头自注意力（带因果掩码与可选 KV Cache）。

    计算公式：
        Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k) + M) V
    其中 M 为上三角 -inf 掩码，确保位置 t 只能看到 <= t 的 token。
    使用 PyTorch 内置的 F.scaled_dot_product_attention 融合实现，避免显式物化 [B, H, T, T] 矩阵。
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

        self.dropout_p = config.dropout
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: KVCache | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, KVCache]:
        """
        Args:
            x:         [B, T, D]
            past_kv:   可选的历史缓存 (past_k, past_v)，各自形状为 [B, H, T_past, d_k]
            use_cache: 若为 True，额外返回拼接后的 (k, v) 供后续增量解码复用

        Returns:
            out: [B, T, D]（当 use_cache=True 时返回 (out, (k, v))）
        """
        batch_size, seq_len, d_model = x.shape

        # 1. 线性投影并拆分为多头: [B, T, D] -> [B, T, H, d_k] -> [B, H, T, d_k]
        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        # 2. 若提供了历史 KV Cache，沿序列维度拼接得到完整上下文 K, V
        past_len = 0
        if past_kv is not None:
            past_k, past_v = past_kv
            past_len = past_k.size(2)
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        # 3. 融合缩放点积注意力（SDPA）: [B, H, T, d_k]
        # 注意：F.scaled_dot_product_attention 不读取 module.training，需手动控制 eval 时的 dropout_p
        dropout_p = self.dropout_p if self.training else 0.0
        if past_kv is None:
            # 无缓存（训练 / Prefill）：直接使用内置因果掩码
            context = F.scaled_dot_product_attention(
                q, k, v, dropout_p=dropout_p, is_causal=True
            )
        elif seq_len == 1:
            # 单 token 增量解码：当前查询位于序列末尾，可关注全部历史键与自身
            context = F.scaled_dot_product_attention(
                q, k, v, dropout_p=dropout_p, is_causal=False
            )
        else:
            # 带缓存的多 token 续写：构造 [T, T_past + T] 下三角布尔因果掩码
            total_len = k.size(2)
            attn_mask = torch.tril(
                torch.ones(seq_len, total_len, dtype=torch.bool, device=q.device),
                diagonal=past_len,
            )
            context = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=False
            )

        # 4. 合并多头: [B, H, T, d_k] -> [B, T, H, d_k] -> [B, T, D]
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)

        # 5. 输出投影 + 残差 Dropout
        out = self.resid_dropout(self.out_proj(context))

        if use_cache:
            return out, (k, v)
        return out
