"""V2 Transformer 验证脚本：模块数学体检 + v1 vs v2 同条件训练对比。

运行方式（在 uv 虚拟环境中，以下两种均可）：
    python -m v2_rope_rmsnorm.demo_train
    python v2_rope_rmsnorm/demo_train.py
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from v1_minimal_transformer import MinimalTransformer, TransformerConfig
from v2_rope_rmsnorm import (
    MinimalTransformerV2,
    RMSNorm,
    RotaryPositionEmbedding,
    TransformerV2Config,
)


def check_v2_components_and_causality() -> None:
    """1. 验证 RMSNorm、RoPE 相对位置不变性、前向形状与因果掩码。"""
    print("=" * 64)
    print("Step 1: V2 模块体检（RMSNorm / RoPE 相对位置 / 形状 / 因果掩码）")
    print("=" * 64)

    torch.manual_seed(42)

    # 1.1 校验手写 RMSNorm 与 PyTorch 官方 nn.RMSNorm 完全一致
    x_test = torch.randn(2, 5, 16)
    our_rms = RMSNorm(16, eps=1e-6)
    ref_rms = nn.RMSNorm(16, eps=1e-6)
    rms_diff = (our_rms(x_test) - ref_rms(x_test)).abs().max().item()
    print(f"RMSNorm 对齐官方 nn.RMSNorm 最大误差 : {rms_diff:.2e}")
    assert rms_diff < 1e-6, "手写 RMSNorm 与 PyTorch 官方实现不一致！"

    # 1.2 校验 RoPE 核心性质：点积只依赖相对距离 (m - n)，与绝对位置无关
    rope = RotaryPositionEmbedding(head_dim=16, max_seq_len=32, theta=10000.0)
    q_vec = torch.randn(1, 1, 1, 16)
    k_vec = torch.randn(1, 1, 1, 16)

    # 对比位置对 (2, 5) 与平移后的位置对 (10, 13)，两者相对距离都是 3
    q_p2 = rope.rotate(q_vec, positions=torch.tensor([2]))
    k_p5 = rope.rotate(k_vec, positions=torch.tensor([5]))
    dot_2_5 = (q_p2 * k_p5).sum().item()

    q_p10 = rope.rotate(q_vec, positions=torch.tensor([10]))
    k_p13 = rope.rotate(k_vec, positions=torch.tensor([13]))
    dot_10_13 = (q_p10 * k_p13).sum().item()

    rope_rel_diff = abs(dot_2_5 - dot_10_13)
    print(
        f"RoPE 相对位置检验: dot(pos=2,5)={dot_2_5:.6f} vs dot(pos=10,13)={dot_10_13:.6f} "
        f"| 误差={rope_rel_diff:.2e}"
    )
    assert rope_rel_diff < 1e-5, "RoPE 相对位置不变性校验失败！"

    # 1.3 前向传播形状与因果掩码检查
    config = TransformerV2Config(
        vocab_size=32,
        max_seq_len=16,
        d_model=32,
        n_heads=4,
        n_layers=1,
        d_ff=128,
        dropout=0.0,
    )
    model = MinimalTransformerV2(config)
    model.eval()

    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    targets = torch.randint(0, config.vocab_size, (batch_size, seq_len))

    emb_out = model.embedding(input_ids)
    block_out = model.blocks[0](emb_out)
    norm_out = model.final_norm(block_out)
    logits, loss = model(input_ids, targets=targets)

    print(f"Input IDs shape      : {tuple(input_ids.shape)}  -> [B, T]")
    print(f"Embedding out shape  : {tuple(emb_out.shape)} -> [B, T, D] (无 pos_emb)")
    print(f"Block out shape      : {tuple(block_out.shape)} -> [B, T, D] (Pre-RMSNorm + RoPE)")
    print(f"Final RMSNorm shape  : {tuple(norm_out.shape)} -> [B, T, D]")
    print(f"Logits (Fn) shape    : {tuple(logits.shape)} -> [B, T, V]")
    print(f"Initial loss         : {loss.item():.4f} (理论随机值 ≈ ln(32) = 3.4657)")

    assert emb_out.shape == (batch_size, seq_len, config.d_model)
    assert block_out.shape == (batch_size, seq_len, config.d_model)
    assert logits.shape == (batch_size, seq_len, config.vocab_size)

    # 修改最后一个 token，前 T-1 个位置 logits 必须完全不变
    modified_ids = input_ids.clone()
    modified_ids[:, -1] = (modified_ids[:, -1] + 1) % config.vocab_size
    logits_modified, _ = model(modified_ids)

    max_diff_past = (logits[:, :-1, :] - logits_modified[:, :-1, :]).abs().max().item()
    max_diff_last = (logits[:, -1, :] - logits_modified[:, -1, :]).abs().max().item()
    print(f"因果性检查（改末位 token）：前 T-1 最大误差 = {max_diff_past:.2e}，末位变化 = {max_diff_last:.4f}")
    assert max_diff_past < 1e-6, "因果掩码失效：未来信息泄漏到了前面位置！"
    print("✓ RMSNorm / RoPE / 形状 / 因果掩码验证全部通过！\n")


def train_and_compare_v1_vs_v2() -> None:
    """2. 同语料、同超参、同随机种子下，对比 v1 (2018 GPT-1) 与 v2 (RoPE+Pre-RMSNorm)。"""
    print("=" * 64)
    print("Step 2: 同条件对比训练 —— v1 (Post-LN + PosEmb) vs v2 (Pre-RMSNorm + RoPE)")
    print("=" * 64)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"使用设备: {device}")

    corpus = (
        "attention is all you need. "
        "transformer uses embedding, self-attention, feed-forward, and linear head. "
        "modern transformers replace post-layernorm and learned positions with pre-rmsnorm and rope. "
    ) * 16

    chars = sorted(set(corpus))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[ch] for ch in corpus], dtype=torch.long)

    vocab_size = len(chars)
    block_size = 32
    batch_size = 16
    total_steps = 250

    # 预先生成完全相同的训练 batch 序列，确保 v1 与 v2 公平对比
    batch_gen = torch.Generator().manual_seed(123)
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(total_steps):
        starts = torch.randint(0, len(data) - block_size - 1, (batch_size,), generator=batch_gen)
        xb = torch.stack([data[i : i + block_size] for i in starts]).to(device)
        yb = torch.stack([data[i + 1 : i + block_size + 1] for i in starts]).to(device)
        batches.append((xb, yb))

    def run_experiment(model: nn.Module) -> tuple[list[float], str]:
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
        model.train()
        losses: list[float] = []
        for xb, yb in batches:
            _, loss = model(xb, targets=yb)
            assert loss is not None
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())

        prompt = "modern transformers "
        prompt_ids = torch.tensor([[stoi[ch] for ch in prompt]], dtype=torch.long, device=device)
        out_ids = model.generate(prompt_ids, max_new_tokens=56, greedy=True)
        generated = "".join(itos[i] for i in out_ids[0].tolist())
        return losses, generated

    common_kwargs = dict(
        vocab_size=vocab_size,
        max_seq_len=block_size,
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=256,
        dropout=0.1,
    )

    torch.manual_seed(42)
    v1_model = MinimalTransformer(TransformerConfig(**common_kwargs)).to(device)
    torch.manual_seed(42)
    v2_model = MinimalTransformerV2(TransformerV2Config(**common_kwargs)).to(device)

    v1_params = sum(p.numel() for p in v1_model.parameters())
    v2_params = sum(p.numel() for p in v2_model.parameters())
    print(f"词表大小: {vocab_size}")
    print(f"v1 参数量: {v1_params:,} | v2 参数量: {v2_params:,} (省掉 pos_emb + LN bias 共 {v1_params - v2_params:,} 参数)\n")

    torch.manual_seed(99)
    v1_losses, v1_gen = run_experiment(v1_model)
    torch.manual_seed(99)
    v2_losses, v2_gen = run_experiment(v2_model)

    print(f"{'Step':>6} | {'v1 Loss (Post-LN+PosEmb)':>24} | {'v2 Loss (Pre-RMSNorm+RoPE)':>26}")
    print("-" * 64)
    for step in (1, 50, 100, 150, 200, 250):
        print(f"{step:6d} | {v1_losses[step - 1]:24.4f} | {v2_losses[step - 1]:26.4f}")

    assert v2_losses[-1] < v2_losses[0] * 0.2, "v2 Loss 未充分下降！"

    print(f"\n[v1 生成]: {v1_gen!r}")
    print(f"[v2 生成]: {v2_gen!r}")
    print("\n✓ v2 训练收敛且 v1 vs v2 对比验证完成！")


if __name__ == "__main__":
    check_v2_components_and_causality()
    train_and_compare_v1_vs_v2()
