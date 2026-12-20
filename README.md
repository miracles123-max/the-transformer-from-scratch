# The Transformer From Scratch

从零手写 Transformer，按版本逐步记录从 **2018 GPT-1 原版最小架构** 演进到现代 LLM（Pre-LN / RMSNorm、RoPE、SwiGLU、GQA、KV Cache、BPE 等）的完整过程。每个版本放在独立文件夹中，方便随时并排对照和运行实验。

## 版本目录

| 版本目录 | 核心架构 | 状态 |
| :--- | :--- | :--- |
| [`v1_minimal_transformer/`](v1_minimal_transformer/) | 2018 GPT-1 原版最小实现：Learned Pos Emb + Causal Self-Attention + GELU FFN + Post-LN + Weight Tying | ✅ 已完成 |
| `v2_...`（规划中） | 架构演进：Pre-LN / RMSNorm、RoPE 旋转位置编码、SwiGLU、GQA / KV Cache、Mini BPE 等 | 🚧 待开始 |

## 环境准备（`uv`）

```bash
uv venv transformer-from-scratch
source transformer-from-scratch/bin/activate
uv pip install torch
```

## 快速运行 v1

```bash
python -m v1_minimal_transformer.demo_train
```

更多细节与架构图示请查看 [`v1_minimal_transformer/README.md`](v1_minimal_transformer/README.md)。
