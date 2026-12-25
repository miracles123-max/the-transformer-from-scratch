"""V2 完整模型：Token Embedding -> N × (Pre-RMSNorm + RoPE Block) -> Final RMSNorm -> LM Head。"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .block import TransformerBlock
from .config import TransformerV2Config
from .embedding import TransformerEmbedding
from .rmsnorm import RMSNorm


class MinimalTransformerV2(nn.Module):
    """升级版 Decoder-only Transformer（RoPE + RMSNorm + Pre-Norm）。

    与 v1 的整体数据流对比：
        v1: Embedding(+PosEmb) -> N × Post-LN Block           -> lm_head
        v2: Embedding(无PosEmb) -> N × Pre-RMSNorm(RoPE) Block -> final_norm -> lm_head

    注意：Pre-Norm 结构最后一个 Block 的输出是未归一化的残差和 x + ffn(...)，
    因此在送进 lm_head 之前必须补一层 final_norm (RMSNorm)。
    """

    def __init__(self, config: TransformerV2Config) -> None:
        super().__init__()
        self.config = config

        # 1. Embedding 块（仅词嵌入，不含位置编码）
        self.embedding = TransformerEmbedding(config)

        # 2. Transformer 块（Pre-RMSNorm + RoPE）
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )

        # 3. 【V2 新增】Pre-Norm 标配的末尾归一化层
        self.final_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)

        # 4. Fn 输出层（LM Head）
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # 统一初始化权重
        self.apply(self._init_weights)

        # 权重共享（Weight Tying）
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
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Args:
            input_ids: [B, T] 输入 token ID 序列
            targets:   [B, T] 可选的目标 token ID 序列

        Returns:
            logits: [B, T, V]
            loss:   交叉熵损失标量或 None
        """
        # 1. Token Embedding: [B, T] -> [B, T, D]
        x = self.embedding(input_ids)

        # 2. 逐层通过 Pre-RMSNorm + RoPE Block: [B, T, D] -> [B, T, D]
        for block in self.blocks:
            x = block(x)

        # 3. 【V2 新增】末尾 RMSNorm: [B, T, D] -> [B, T, D]
        x = self.final_norm(x)

        # 4. LM Head: [B, T, D] -> [B, T, V]
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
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
            idx_cond = input_ids[:, -self.config.max_seq_len :]
            logits, _ = self(idx_cond)
            next_logits = logits[:, -1, :]

            if greedy:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                probs = F.softmax(next_logits / temperature, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            input_ids = torch.cat([input_ids, next_token], dim=1)
        return input_ids
