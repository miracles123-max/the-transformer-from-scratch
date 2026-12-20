# v1: Minimal Transformer (2018 GPT-1 Architecture)

第一版从零构建的最小 Decoder-only Transformer（对照 2018 GPT-1 原版架构），采用三段式清晰框架：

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

## 文件说明

- `config.py`：超参数配置（`TransformerConfig`）
- `embedding.py`：Token Embedding + 可学习位置编码（2018 GPT-1 风格）
- `attention.py`：多头因果自注意力（带下三角掩码）
- `ffn.py`：逐位置前馈网络（`Linear -> GELU -> Linear`）
- `block.py`：单层 Transformer Block（原版 Post-LN 残差结构）
- `model.py`：完整 `MinimalTransformer`（含权重共享与自回归 `generate`）
- `demo_train.py`：前向传播形状检查、因果掩码验证与极简字符级训练脚本
- `docs/`：配套全局总装图与 Block 内部拆解图

## 架构图示

### 1. 全局总装图
![Minimal Transformer Architecture Overview](docs/01_transformer_architecture_overview.jpg)

### 2. Block 内部拆解图（`attention.py` & `ffn.py`）
![Transformer Block Internals](docs/02_attention_ffn_internals.jpg)

## 运行方式

在仓库根目录激活虚拟环境后运行（两种方式任选）：

```bash
source transformer-from-scratch/bin/activate
python -m v1_minimal_transformer.demo_train
# 或者
python v1_minimal_transformer/demo_train.py
```
