"""手写 RoPE（Rotary Position Embedding，旋转位置编码）。"""

import torch
import torch.nn as nn


class RotaryPositionEmbedding(nn.Module):
    """旋转位置编码（注入在每层 Attention 的 Q 和 K 上）。

    核心思想：
        把每个注意力头长度为 d_k 的向量，按相邻元素两两配对成 d_k/2 个二维向量 (x_even, x_odd)。
        对第 m 个 token 的第 i 对分量，绕原点旋转角度 m * theta_i：
            x'_even = x_even * cos(m * theta_i) - x_odd * sin(m * theta_i)
            x'_odd  = x_even * sin(m * theta_i) + x_odd * cos(m * theta_i)

        其中频率 theta_i = base^(-2i / d_k)。
        这样做点积 Q_m · K_n 时，绝对角度自动相减为 (m - n) * theta_i，
        天然只依赖两个 token 的相对距离 (m - n)。
    """

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) 必须为偶数")

        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta

        # 1. 计算每一对维度的基础角频率: theta_i = base^(-2i / d_k)，形状 [d_k / 2]
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )

        # 2. 预计算位置 0 ~ max_seq_len-1 的所有旋转角度: m * theta_i，形状 [T_max, d_k / 2]
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        angles = torch.outer(positions, inv_freq)

        # 3. 缓存 cos 和 sin，形状 [1, 1, T_max, d_k / 2]，方便与 [B, H, T, d_k / 2] 广播
        #    用 register_buffer 托管：不参与训练，但随 model.to(device) 自动迁移
        self.register_buffer("cos_cached", angles.cos().view(1, 1, max_seq_len, -1), persistent=False)
        self.register_buffer("sin_cached", angles.sin().view(1, 1, max_seq_len, -1), persistent=False)

    def rotate(self, x: torch.Tensor, positions: torch.Tensor | None = None) -> torch.Tensor:
        """对单个张量 x（Q 或 K）施加旋转位置编码。

        Args:
            x:         [B, H, T, d_k]
            positions: 可选自定义位置索引 [T]（默认为 0, 1, ..., T-1）

        Returns:
            x_rotated: [B, H, T, d_k]
        """
        seq_len = x.size(2)

        if positions is None:
            if seq_len > self.max_seq_len:
                raise ValueError(
                    f"输入序列长度 {seq_len} 超过了 RoPE 缓存上限 max_seq_len ({self.max_seq_len})"
                )
            cos = self.cos_cached[:, :, :seq_len, :]
            sin = self.sin_cached[:, :, :seq_len, :]
        else:
            if int(positions.max().item()) >= self.max_seq_len:
                raise ValueError(
                    f"位置索引最大值 {int(positions.max().item())} 超出了 max_seq_len ({self.max_seq_len})"
                )
            cos = self.cos_cached[:, :, positions, :]
            sin = self.sin_cached[:, :, positions, :]

        # 把相邻元素两两拆成偶数位和奇数位: 各自形状 [B, H, T, d_k / 2]
        x_fp32 = x.float()
        x_even = x_fp32[..., 0::2]
        x_odd = x_fp32[..., 1::2]

        # 二维旋转矩阵乘法
        out_even = x_even * cos - x_odd * sin
        out_odd = x_even * sin + x_odd * cos

        # 交错拼回原形状: [B, H, T, d_k / 2, 2] -> [B, H, T, d_k]
        out = torch.stack((out_even, out_odd), dim=-1).flatten(-2)
        return out.type_as(x)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """同时旋转 Q 和 K（注意：V 不需要旋转）。"""
        return self.rotate(q, positions=positions), self.rotate(k, positions=positions)
