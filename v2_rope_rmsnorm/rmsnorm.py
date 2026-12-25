"""手写 RMSNorm（Root Mean Square Layer Normalization）。"""

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """均方根归一化（Llama / Qwen / DeepSeek 标配）。

    与 v1 的 nn.LayerNorm 对比：
        LayerNorm(x) = (x - mean(x)) / sqrt(var(x) + eps) * gamma + beta
        RMSNorm(x)   =  x            / sqrt(mean(x^2) + eps) * gamma

    改动点：
        1. 去掉“减均值”步骤（不再中心化）
        2. 去掉可学习偏置 beta（只保留缩放向量 weight）
        3. 计算更简单，深层网络下效果与 LayerNorm 相当且更快
    """

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        # 唯一的可训练参数：长度 D 的缩放向量 gamma，初始全为 1
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [..., D] 任意前缀维度的张量（通常为 [B, T, D]）

        Returns:
            out: 与 x 同形状 [..., D]
        """
        # 转成 float32 计算均方根，避免低精度（如 fp16/bf16）下平方溢出
        x_fp32 = x.float()
        # 1. 计算均方根倒数: 1 / sqrt(mean(x^2) + eps)
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        # 2. 归一化后还原原数据类型，再逐元素乘可学习缩放因子 weight
        return (x_fp32 * inv_rms).type_as(x) * self.weight
