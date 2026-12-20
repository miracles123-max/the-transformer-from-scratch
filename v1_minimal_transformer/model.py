"""最小 Transformer 完整模型：Embedding -> Transformer Block 堆叠 -> Fn 输出层。"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .block import TransformerBlock
from .config import TransformerConfig
from .embedding import TransformerEmbedding


class MinimalTransformer(nn.Module):
    """2018 GPT-1 风格的最小 Decoder-only Transformer。

    整体三段式框架：
        1. Embedding 块   : Token Embedding + Positional Embedding
        2. Transformer 块 : N 层 TransformerBlock（Causal Self-Attention + FFN + Residual + Post-LN）
        3. Fn 输出层      : Linear(d_model -> vocab_size)，将隐状态映射为词表 logits
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config

        # 1. Embedding 块
        self.embedding = TransformerEmbedding(config)

        # 2. Transformer 块（可堆叠 1 层或多层）
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )

        # 3. Fn 输出层（LM Head：隐空间 D -> 词表大小 V）
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # 参数初始化（对照 GPT-1 原论文：正态分布 N(0, 0.02)）
        self.apply(self._init_weights)

        # 权重共享（Weight Tying）：让输出层与 Token Embedding 共享同一矩阵
        if config.tie_weights:
            self.lm_head.weight = self.embedding.token_emb.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Args:
            input_ids: [B, T] 输入 token ID 序列
            targets:   [B, T] 可选的目标 token ID 序列（下一个 token）

        Returns:
            logits: [B, T, V] 每个位置预测下一个 token 的未归一化分数
            loss:   若传入 targets 则返回交叉熵损失标量，否则为 None
        """
        # 1. Embedding: [B, T] -> [B, T, D]
        x = self.embedding(input_ids)

        # 2. 逐层通过 Transformer Block: [B, T, D] -> [B, T, D]
        for block in self.blocks:
            x = block(x)

        # 3. Fn 输出层（LM Head）: [B, T, D] -> [B, T, V]
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            # 展平为 [B*T, V] 与 [B*T] 计算自回归交叉熵损失
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        greedy: bool = False,
    ) -> torch.Tensor:
        """自回归生成新 token。"""
        self.eval()
        for _ in range(max_new_tokens):
            # 超出最大上下文长度时仅保留最近的 max_seq_len 个 token
            idx_cond = input_ids[:, -self.config.max_seq_len :]
            logits, _ = self(idx_cond)
            # 取最后一个时间步的 logits: [B, V]
            next_logits = logits[:, -1, :]

            if greedy:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                probs = F.softmax(next_logits / temperature, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            input_ids = torch.cat([input_ids, next_token], dim=1)
        return input_ids
