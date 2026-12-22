"""Embedding 块：Token Embedding + 可学习的位置编码（2018 GPT-1 风格）。"""

import torch
import torch.nn as nn

from .config import TransformerConfig


class TransformerEmbedding(nn.Module):
    """将离散 token ID 序列映射为带位置信息的稠密向量表示。

    2018 GPT-1 原版采用可学习的绝对位置编码 (Learned Positional Embedding)，
    而非 2017 原论文中的正弦/余弦固定位置编码：
        h_0 = Dropout(TokenEmb(x) + PosEmb(pos))
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.max_seq_len = config.max_seq_len
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, input_ids: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        """
        Args:
            input_ids: [B, T] 的整型 token ID 张量
            start_pos: 当前序列在整段上下文中的起始位置索引（用于 KV Cache 增量解码）

        Returns:
            x: [B, T, D] 的嵌入向量张量
        """
        _, seq_len = input_ids.shape
        if start_pos < 0 or start_pos + seq_len > self.max_seq_len:
            raise ValueError(
                f"位置范围 [{start_pos}, {start_pos + seq_len}) 超出了 max_seq_len ({self.max_seq_len})"
            )

        # 生成位置索引 [start_pos, ..., start_pos + T - 1]，形状 [T]
        positions = torch.arange(
            start_pos, start_pos + seq_len, device=input_ids.device
        )

        # [B, T, D] + [T, D] (自动按 batch 维度广播)
        x = self.token_emb(input_ids) + self.pos_emb(positions)
        return self.dropout(x)
