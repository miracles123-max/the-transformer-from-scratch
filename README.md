# Minimal Transformer (2018 GPT-1 Architecture)

从零构建的最小 Decoder-only Transformer（对照 2018 GPT-1 原版架构），采用三段式清晰框架：

```text
Input Token IDs [B, T]
        │
        ▼
┌──────────────────────────────────────────┐
│ 1. Embedding 块 (embedding.py)            │
│    Token Embedding + Learned Pos Emb     │
└──────────────────────────────────────────┘
        │ [B, T, D]
        ▼
┌──────────────────────────────────────────┐
│ 2. Transformer 块 × N (block.py)          │
│    ├─ Masked Multi-Head Attention        │
│    │   + Residual + Post-LN              │
│    └─ Feed-Forward (Linear-GELU-Linear)  │
│        + Residual + Post-LN              │
└──────────────────────────────────────────┘
        │ [B, T, D]
        ▼
┌──────────────────────────────────────────┐
│ 3. Fn 输出层 / LM Head (model.py)         │
│    Linear(D -> vocab_size)               │
└──────────────────────────────────────────┘
        │ [B, T, V]
        ▼
  Next-Token Logits
```

## 目录结构

- `transformer/config.py`：超参数配置（`TransformerConfig`）
- `transformer/embedding.py`：Token Embedding + 可学习位置编码（2018 GPT-1 风格）
- `transformer/attention.py`：多头因果自注意力（带下三角掩码）
- `transformer/ffn.py`：逐位置前馈网络（`Linear -> GELU -> Linear`）
- `transformer/block.py`：单层 Transformer Block（原版 Post-LN 残差结构）
- `transformer/model.py`：完整 `MinimalTransformer`（含权重共享与自回归 `generate`）
- `demo_train.py`：前向传播形状检查、因果掩码验证与极简字符级训练脚本
- `docs/`：配套架构图（全局总装图与 Block 内部拆解图）

## 架构图示

### 1. 全局总装图
![Minimal Transformer Architecture Overview](docs/01_transformer_architecture_overview.jpg)

### 2. Block 内部拆解图（`attention.py` & `ffn.py`）
![Transformer Block Internals](docs/02_attention_ffn_internals.jpg)

## 快速运行

本项目使用 `uv` 管理虚拟环境：

```bash
uv venv transformer-from-scratch
source transformer-from-scratch/bin/activate
uv pip install torch
python demo_train.py
```
