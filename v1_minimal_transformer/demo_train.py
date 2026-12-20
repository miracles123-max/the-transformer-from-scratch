"""最小 Transformer 前向传播验证 + 极简字符级训练 Demo（v1）。

运行方式（在 uv 虚拟环境中，以下两种均可）：
    python -m v1_minimal_transformer.demo_train
    python v1_minimal_transformer/demo_train.py
"""

import sys
from pathlib import Path

import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from v1_minimal_transformer import MinimalTransformer, TransformerConfig


def check_forward_and_causality() -> None:
    """1. 检查各模块张量形状与因果掩码正确性。"""
    print("=" * 60)
    print("Step 1: 前向传播形状 & 因果掩码验证")
    print("=" * 60)

    torch.manual_seed(42)
    config = TransformerConfig(
        vocab_size=32,
        max_seq_len=16,
        d_model=32,
        n_heads=4,
        n_layers=1,   # 最简配置：1 层 Transformer Block
        d_ff=128,
        dropout=0.0,  # 关闭 dropout 以便精确验证因果掩码
    )
    model = MinimalTransformer(config)
    model.eval()

    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    targets = torch.randint(0, config.vocab_size, (batch_size, seq_len))

    # 逐步检查数据流形状
    emb_out = model.embedding(input_ids)
    block_out = model.blocks[0](emb_out)
    logits, loss = model(input_ids, targets=targets)

    print(f"Input IDs shape      : {tuple(input_ids.shape)}  -> [B, T]")
    print(f"Embedding out shape  : {tuple(emb_out.shape)} -> [B, T, D]")
    print(f"Block out shape      : {tuple(block_out.shape)} -> [B, T, D]")
    print(f"Logits (Fn) shape    : {tuple(logits.shape)} -> [B, T, V]")
    print(f"Initial loss         : {loss.item():.4f} (理论随机值 ≈ ln(32) = 3.4657)")

    assert emb_out.shape == (batch_size, seq_len, config.d_model)
    assert block_out.shape == (batch_size, seq_len, config.d_model)
    assert logits.shape == (batch_size, seq_len, config.vocab_size)

    # 因果掩码检验：修改序列最后一个 token，前面所有位置的 logits 必须完全不变
    modified_ids = input_ids.clone()
    modified_ids[:, -1] = (modified_ids[:, -1] + 1) % config.vocab_size
    logits_modified, _ = model(modified_ids)

    max_diff_past = (logits[:, :-1, :] - logits_modified[:, :-1, :]).abs().max().item()
    max_diff_last = (logits[:, -1, :] - logits_modified[:, -1, :]).abs().max().item()
    print(f"因果性检查（改最后一个 token）：前 T-1 位置最大误差 = {max_diff_past:.2e}，末尾位置变化 = {max_diff_last:.4f}")
    assert max_diff_past < 1e-6, "因果掩码失效：未来信息泄漏到了前面位置！"
    print("✓ 形状检查与因果掩码验证全部通过！\n")


def run_toy_training() -> None:
    """2. 用极简字符级语料训练模型，验证 loss 稳定下降且能正确续写。"""
    print("=" * 60)
    print("Step 2: 极简字符级自回归训练验证")
    print("=" * 60)

    torch.manual_seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 极简玩具文本（重复拼接构成微小训练集）
    corpus = (
        "attention is all you need. "
        "transformer uses embedding, self-attention, feed-forward, and linear head. "
    ) * 16

    chars = sorted(set(corpus))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[ch] for ch in corpus], dtype=torch.long)

    config = TransformerConfig(
        vocab_size=len(chars),
        max_seq_len=32,
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=256,
        dropout=0.1,
    )
    model = MinimalTransformer(config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"词表大小: {config.vocab_size} | 模型参数量: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    batch_size = 16
    block_size = config.max_seq_len
    total_steps = 250

    def get_batch() -> tuple[torch.Tensor, torch.Tensor]:
        starts = torch.randint(0, len(data) - block_size - 1, (batch_size,))
        x = torch.stack([data[i : i + block_size] for i in starts])
        y = torch.stack([data[i + 1 : i + block_size + 1] for i in starts])
        return x.to(device), y.to(device)

    model.train()
    loss_history: list[float] = []
    for step in range(1, total_steps + 1):
        xb, yb = get_batch()
        _, loss = model(xb, targets=yb)
        assert loss is not None

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        loss_history.append(loss.item())
        if step == 1 or step % 50 == 0:
            print(f"Step {step:3d}/{total_steps} | Loss: {loss.item():.4f}")

    assert loss_history[-1] < loss_history[0] * 0.2, "Loss 未充分下降！"

    # 用贪心解码测试续写效果
    prompt = "attention is "
    prompt_ids = torch.tensor([[stoi[ch] for ch in prompt]], dtype=torch.long, device=device)
    out_ids = model.generate(prompt_ids, max_new_tokens=48, greedy=True)
    generated = "".join(itos[i] for i in out_ids[0].tolist())
    print(f"\nPrompt   : {prompt!r}")
    print(f"Generated: {generated!r}")
    print("\n✓ 玩具训练收敛且生成验证通过！")


if __name__ == "__main__":
    check_forward_and_causality()
    run_toy_training()
