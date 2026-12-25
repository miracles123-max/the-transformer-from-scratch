"""最小 Transformer 完整模型：Embedding -> Transformer Block 堆叠 -> Fn 输出层。"""

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import KVCache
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
        past_kv: Sequence[KVCache] | None = None,
        use_cache: bool = False,
        last_token_only: bool = False,
    ) -> (
        tuple[torch.Tensor, torch.Tensor | None]
        | tuple[torch.Tensor, torch.Tensor | None, list[KVCache]]
    ):
        """
        Args:
            input_ids:       [B, T] 输入 token ID 序列
            targets:         [B, T] 可选的目标 token ID 序列（下一个 token）
            past_kv:         可选的逐层历史 KV 缓存，长度与 n_layers 一致
            use_cache:       若为 True，额外返回本步更新后的逐层 KV 缓存列表
            last_token_only: 若为 True，仅对最后一个位置做词表投影，输出 [B, 1, V]

        Returns:
            logits:      [B, T, V]（当 last_token_only=True 时为 [B, 1, V]）
            loss:        若传入 targets 则返回交叉熵损失标量，否则为 None
            present_kvs: 仅在 use_cache=True 时作为第三个元素返回
        """
        if targets is not None and last_token_only:
            raise ValueError("last_token_only=True 不能与 targets 同时使用")
        if past_kv is not None and len(past_kv) != len(self.blocks):
            raise ValueError(
                f"past_kv 长度 ({len(past_kv)}) 必须与模型层数 ({len(self.blocks)}) 一致"
            )

        # 1. Embedding: [B, T] -> [B, T, D]
        start_pos = past_kv[0][0].size(2) if past_kv is not None and len(past_kv) > 0 else 0
        x = self.embedding(input_ids, start_pos=start_pos)

        # 2. 逐层通过 Transformer Block: [B, T, D] -> [B, T, D]
        present_kvs: list[KVCache] | None = [] if use_cache else None
        for i, block in enumerate(self.blocks):
            layer_past = past_kv[i] if past_kv is not None else None
            if use_cache:
                x, present_kv = block(x, past_kv=layer_past, use_cache=True)
                present_kvs.append(present_kv)
            else:
                x = block(x, past_kv=layer_past, use_cache=False)

        # 3. Fn 输出层（LM Head）: [B, T, D] -> [B, T, V]（或仅末位 [B, 1, V]）
        if last_token_only:
            logits = self.lm_head(x[:, -1:, :])
        else:
            logits = self.lm_head(x)

        loss = None
        if targets is not None:
            # 展平为 [B*T, V] 与 [B*T] 计算自回归交叉熵损失
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        if use_cache:
            return logits, loss, present_kvs
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        greedy: bool = False,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """自回归生成新 token。"""
        self.eval()
        past_kv: list[KVCache] | None = None
        next_token: torch.Tensor | None = None

        for step in range(max_new_tokens):
            if use_cache:
                if step == 0:
                    # 首次前向（Prefill）：截取最近 max_seq_len 个 token 并初始化 KV 缓存
                    idx_cond = input_ids[:, -self.config.max_seq_len :]
                    logits, _, past_kv = self(
                        idx_cond, use_cache=True, last_token_only=True
                    )
                elif (
                    past_kv is not None
                    and len(past_kv) > 0
                    and past_kv[0][0].size(2) < self.config.max_seq_len
                ):
                    # 缓存未满：仅前向最新生成的 1 个 token，复用历史 KV 缓存
                    logits, _, past_kv = self(
                        next_token,
                        past_kv=past_kv,
                        use_cache=True,
                        last_token_only=True,
                    )
                else:
                    # 达到 max_seq_len：绝对位置编码需整体左移，回退到滑动窗口无缓存重算
                    past_kv = None
                    idx_cond = input_ids[:, -self.config.max_seq_len :]
                    logits, _ = self(idx_cond, last_token_only=True)
            else:
                # 超出最大上下文长度时仅保留最近的 max_seq_len 个 token
                idx_cond = input_ids[:, -self.config.max_seq_len :]
                logits, _ = self(idx_cond, last_token_only=True)

            # 取最后一个时间步的 logits: [B, V]
            next_logits = logits[:, -1, :]

            if greedy:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                probs = F.softmax(next_logits / temperature, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            input_ids = torch.cat([input_ids, next_token], dim=1)
        return input_ids
