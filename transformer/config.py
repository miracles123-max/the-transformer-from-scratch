"""最小 Transformer 超参数配置（对照 2018 GPT-1 原版架构）。"""

from dataclasses import dataclass


@dataclass
class TransformerConfig:
    """2018 GPT-1 风格 Decoder-only Transformer 配置。

    注：2018 GPT-1 原论文默认配置为:
        d_model=768, n_heads=12, n_layers=12, d_ff=3072, max_seq_len=512
    这里提供轻量默认值，方便本地快速理解和训练验证。
    """

    vocab_size: int = 128        # 词表大小 V
    max_seq_len: int = 64        # 最大上下文长度 T_max
    d_model: int = 64            # 隐状态维度 D (embedding / hidden size)
    n_heads: int = 4             # 多头注意力头数 H（需整除 d_model）
    n_layers: int = 2            # 堆叠的 Transformer Block 层数 N
    d_ff: int = 256              # FFN 中间层维度（原版通常为 4 * d_model）
    dropout: float = 0.1         # Dropout 比例
    tie_weights: bool = True     # 是否共享 Token Embedding 与输出线性层权重（GPT-1 原版做法）

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) 必须能被 n_heads ({self.n_heads}) 整除"
            )
