"""V2 Transformer 超参数配置（升级：Pre-Norm + RMSNorm + RoPE）。"""

from dataclasses import dataclass


@dataclass
class TransformerV2Config:
    """在 v1 (2018 GPT-1) 基础上升级 3 处现代架构特性：
    1. 位置编码：Learned Pos Emb -> RoPE（旋转位置编码，放入 Attention）
    2. 归一化层：LayerNorm -> RMSNorm（无均值中心化、无 bias）
    3. 归一化位置：Post-LN -> Pre-Norm（子层前 Norm + lm_head 前 final_norm）
    """

    vocab_size: int = 128          # 词表大小 V
    max_seq_len: int = 64          # 最大上下文长度 T_max
    d_model: int = 64              # 隐状态维度 D
    n_heads: int = 4               # 多头注意力头数 H（需整除 d_model）
    n_layers: int = 2              # 堆叠的 Transformer Block 层数 N
    d_ff: int = 256                # FFN 中间层维度（4 * d_model）
    dropout: float = 0.1           # Dropout 比例
    tie_weights: bool = True       # 是否共享 Token Embedding 与 lm_head 权重
    rms_norm_eps: float = 1e-6     # 【V2 新增】RMSNorm 防止除零的极小值 eps
    rope_theta: float = 10000.0    # 【V2 新增】RoPE 旋转频率基数 theta（默认 10000）

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) 必须能被 n_heads ({self.n_heads}) 整除"
            )
        head_dim = self.d_model // self.n_heads
        if head_dim % 2 != 0:
            raise ValueError(
                f"RoPE 要求每个注意力头维度 head_dim ({head_dim}) 必须为偶数（两两配对旋转）"
            )
