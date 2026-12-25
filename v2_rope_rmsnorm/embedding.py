"""V2 Embedding 块：仅保留 Token Embedding（位置编码已迁移至 Attention 层的 RoPE）。"""

import torch
import torch.nn as nn

from .config import TransformerV2Config


class TransformerEmbedding(nn.Module):
    """将离散 token ID 映射为词向量（不再包含位置编码）。

    与 v1 的区别：
        v1: x = Dropout(token_emb(input_ids) + pos_emb(positions))
        v2: x = Dropout(token_emb(input_ids))
            （位置信息改由每层 Attention 内部的 RoPE 注入到 Q 和 K 上）
    """

    def __init__(self, config: TransformerV2Config) -> None:
        super().__init__()
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_ids: [B, T] 的整型 token ID 张量

        Returns:
            x: [B, T, D] 的词嵌入张量
        """
        return self.dropout(self.token_emb(input_ids))
