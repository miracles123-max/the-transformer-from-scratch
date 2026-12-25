# v2: RoPE + RMSNorm + Pre-Norm Transformer

在 [`v1_minimal_transformer`](../v1_minimal_transformer/)（2018 GPT-1 原版）基础上，完成向现代 LLM 架构（Llama / Qwen / DeepSeek）的第一轮核心升级。

## 相比 v1 的 3 处改动

| 升级项 | v1（2018 GPT-1 原版） | v2（本目录） | 对应文件 |
| :--- | :--- | :--- | :--- |
| **1. 位置编码** | Embedding 层相加可学习绝对位置表 `pos_emb` | 去掉 `pos_emb`，在每层 Attention 对 `Q`、`K` 施加 **RoPE 旋转位置编码**（不动 `V`） | `rope.py`、`embedding.py`、`attention.py` |
| **2. 归一化层** | `nn.LayerNorm`（减均值 + 除标准差 + `γ, β`） | 手写 **`RMSNorm`**（去均值中心化、去 `bias`，只留 `weight`） | `rmsnorm.py` |
| **3. 归一化位置** | **Post-LN**：`LN(x + SubLayer(x))` | **Pre-Norm**：`x + SubLayer(RMSNorm(x))`，并在 `lm_head` 前补一层 `final_norm` | `block.py`、`model.py` |

*(注：`ffn.py` 暂保持与 v1 一致的 `GELU` 结构，做到单控变量对比，留给 v3 升级 SwiGLU。)*

## 数据流变化

```text
Input Token IDs [B, T]
        │
        ▼
┌──────────────────────────────────────────────┐
│ 1. Embedding 块 (embedding.py)                │
│    仅 Token Embedding + Dropout（无 pos_emb） │
└──────────────────────────────────────────────┘
        │ [B, T, D]
        ▼
┌──────────────────────────────────────────────┐
│ 2. Transformer Block × N (block.py)          │
│    ├─ x = x + Attn_with_RoPE(RMSNorm(x))     │
│    └─ x = x + FFN(RMSNorm(x))                │
└──────────────────────────────────────────────┘
        │ [B, T, D]
        ▼
┌──────────────────────────────────────────────┐
│ 3. Final RMSNorm (model.py · self.final_norm)│
└──────────────────────────────────────────────┘
        │ [B, T, D]
        ▼
┌──────────────────────────────────────────────┐
│ 4. Fn 输出层 / LM Head (model.py)             │
│    Linear(D -> vocab_size) (与 token_emb 共享)│
└──────────────────────────────────────────────┘
        │ [B, T, V]
        ▼
  Next-Token Logits
```

## 运行验证与 v1 vs v2 对比

```bash
source transformer-from-scratch/bin/activate
python -m v2_rope_rmsnorm.demo_train
# 或者
python v2_rope_rmsnorm/demo_train.py
```

脚本会依次执行：
1. 手写 `RMSNorm` 与 PyTorch 官方 `nn.RMSNorm` 的精度对齐校验
2. **RoPE 相对位置不变性校验**（验证 `pos=(2, 5)` 与 `pos=(10, 13)` 的点积一致）
3. 前向张量形状与因果掩码零泄漏检验
4. 同语料、同超参、同 batch 序列下的 **v1 vs v2 训练对比**
