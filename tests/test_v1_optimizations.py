"""Unit tests for v1_minimal_transformer SDPA, KV cache, and last_token_only optimizations."""

import math
import pytest
import torch
import torch.nn.functional as F

from v1_minimal_transformer import (
    CausalSelfAttention,
    MinimalTransformer,
    TransformerBlock,
    TransformerConfig,
    TransformerEmbedding,
)


def _reference_causal_attention(
    attn: CausalSelfAttention, x: torch.Tensor
) -> torch.Tensor:
    """Reference eager causal self-attention matching the pre-SDPA implementation (eval mode)."""
    batch_size, seq_len, d_model = x.shape
    q = attn.q_proj(x).view(batch_size, seq_len, attn.n_heads, attn.head_dim).transpose(1, 2)
    k = attn.k_proj(x).view(batch_size, seq_len, attn.n_heads, attn.head_dim).transpose(1, 2)
    v = attn.v_proj(x).view(batch_size, seq_len, attn.n_heads, attn.head_dim).transpose(1, 2)

    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(attn.head_dim)
    mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device)).view(1, 1, seq_len, seq_len)
    scores = scores.masked_fill(mask == 0, float("-inf"))
    weights = F.softmax(scores, dim=-1)
    context = torch.matmul(weights, v)
    context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
    return attn.out_proj(context)


# ---------------------------------------------------------------------------
# 1. Fused SDPA tests
# ---------------------------------------------------------------------------


def test_sdpa_numerical_parity_with_reference() -> None:
    torch.manual_seed(0)
    config = TransformerConfig(
        vocab_size=64, max_seq_len=32, d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.1
    )
    attn = CausalSelfAttention(config)
    attn.eval()

    x = torch.randn(2, 17, config.d_model)
    with torch.no_grad():
        actual = attn(x)
        expected = _reference_causal_attention(attn, x)

    assert isinstance(actual, torch.Tensor)
    max_diff = (actual - expected).abs().max().item()
    assert max_diff < 1e-6, f"SDPA output diverged from reference: max_diff={max_diff}"


def test_sdpa_eval_disables_dropout() -> None:
    torch.manual_seed(1)
    config = TransformerConfig(
        vocab_size=32, max_seq_len=16, d_model=32, n_heads=4, n_layers=1, d_ff=64, dropout=0.5
    )
    attn = CausalSelfAttention(config)
    x = torch.randn(2, 12, config.d_model)

    attn.eval()
    with torch.no_grad():
        out1 = attn(x)
        out2 = attn(x)
    assert torch.equal(out1, out2), "Dropout must be disabled in eval() mode"


def test_causal_mask_removed_from_state_dict() -> None:
    config = TransformerConfig(
        vocab_size=32, max_seq_len=32, d_model=32, n_heads=4, n_layers=2, d_ff=64
    )
    attn = CausalSelfAttention(config)
    model = MinimalTransformer(config)

    assert "causal_mask" not in attn.state_dict()
    assert not any("causal_mask" in key for key in model.state_dict())


# ---------------------------------------------------------------------------
# 2. KV Cache & start_pos tests
# ---------------------------------------------------------------------------


def test_embedding_start_pos_parity_and_bounds() -> None:
    torch.manual_seed(2)
    config = TransformerConfig(vocab_size=32, max_seq_len=16, d_model=32, n_heads=4, dropout=0.0)
    emb = TransformerEmbedding(config)
    emb.eval()

    input_ids = torch.randint(0, config.vocab_size, (2, 10))
    full = emb(input_ids)
    part1 = emb(input_ids[:, :6], start_pos=0)
    part2 = emb(input_ids[:, 6:], start_pos=6)
    assert torch.allclose(torch.cat([part1, part2], dim=1), full, atol=1e-6)

    with pytest.raises(ValueError):
        emb(input_ids[:, :2], start_pos=-1)
    with pytest.raises(ValueError):
        emb(input_ids[:, :2], start_pos=15)
    with pytest.raises(ValueError):
        emb(torch.randint(0, config.vocab_size, (1, 17)), start_pos=0)


def test_default_signatures_backward_compatibility() -> None:
    torch.manual_seed(3)
    config = TransformerConfig(
        vocab_size=32, max_seq_len=16, d_model=32, n_heads=4, n_layers=2, d_ff=64, dropout=0.0
    )
    model = MinimalTransformer(config)
    model.eval()

    input_ids = torch.randint(0, config.vocab_size, (2, 8))
    targets = torch.randint(0, config.vocab_size, (2, 8))

    emb_out = model.embedding(input_ids)
    attn_out = model.blocks[0].attn(emb_out)
    block_out = model.blocks[0](emb_out)
    logits, loss = model(input_ids, targets=targets)

    assert isinstance(attn_out, torch.Tensor)
    assert isinstance(block_out, torch.Tensor)
    assert logits.shape == (2, 8, config.vocab_size)
    assert loss is not None and loss.ndim == 0

    with pytest.raises(ValueError):
        model(input_ids, past_kv=[])


@pytest.mark.parametrize(
    "batch_size,prompt_len,max_new_tokens,max_seq_len",
    [
        (1, 6, 8, 16),   # total_len (14) <= max_seq_len (16)
        (2, 5, 11, 16),  # total_len (16) == max_seq_len (16), batch > 1
        (1, 10, 14, 16), # total_len (24) > max_seq_len (16), crosses boundary
        (2, 16, 6, 16),  # prompt_len == max_seq_len
        (1, 20, 5, 16),  # prompt_len > max_seq_len
        (1, 6, 0, 16),   # zero new tokens
    ],
)
def test_generate_kv_cache_greedy_parity(
    batch_size: int, prompt_len: int, max_new_tokens: int, max_seq_len: int
) -> None:
    torch.manual_seed(42)
    config = TransformerConfig(
        vocab_size=48,
        max_seq_len=max_seq_len,
        d_model=32,
        n_heads=4,
        n_layers=2,
        d_ff=64,
        dropout=0.1,
    )
    model = MinimalTransformer(config)
    prompt = torch.randint(0, config.vocab_size, (batch_size, prompt_len))

    out_cached = model.generate(prompt.clone(), max_new_tokens=max_new_tokens, greedy=True, use_cache=True)
    out_uncached = model.generate(prompt.clone(), max_new_tokens=max_new_tokens, greedy=True, use_cache=False)

    assert out_cached.shape == (batch_size, prompt_len + max_new_tokens)
    assert torch.equal(out_cached, out_uncached)


def test_kv_cache_single_token_decode_logit_parity() -> None:
    torch.manual_seed(7)
    config = TransformerConfig(
        vocab_size=40, max_seq_len=24, d_model=32, n_heads=4, n_layers=3, d_ff=64, dropout=0.1
    )
    model = MinimalTransformer(config)
    model.eval()

    full_ids = torch.randint(0, config.vocab_size, (2, 15))
    with torch.no_grad():
        full_logits, _ = model(full_ids)

        # Prefill first 8 tokens, then decode remaining 7 tokens one by one
        logits_0, _, past_kv = model(full_ids[:, :8], use_cache=True)
        cached_logits = [logits_0]
        for t in range(8, full_ids.size(1)):
            step_logits, _, past_kv = model(full_ids[:, t : t + 1], past_kv=past_kv, use_cache=True)
            cached_logits.append(step_logits)
        combined = torch.cat(cached_logits, dim=1)

    max_diff = (combined - full_logits).abs().max().item()
    assert max_diff < 1e-5, f"Cached single-token decode diverged: max_diff={max_diff}"


def test_kv_cache_multi_token_continuation_parity() -> None:
    torch.manual_seed(8)
    config = TransformerConfig(
        vocab_size=40, max_seq_len=24, d_model=32, n_heads=4, n_layers=2, d_ff=64, dropout=0.1
    )
    model = MinimalTransformer(config)
    model.eval()

    full_ids = torch.randint(0, config.vocab_size, (2, 14))
    with torch.no_grad():
        full_logits, _ = model(full_ids)

        logits_a, _, past_kv = model(full_ids[:, :5], use_cache=True)
        logits_b, _, past_kv = model(full_ids[:, 5:10], past_kv=past_kv, use_cache=True)
        logits_c, _, _ = model(full_ids[:, 10:], past_kv=past_kv, use_cache=True)
        combined = torch.cat([logits_a, logits_b, logits_c], dim=1)

    max_diff = (combined - full_logits).abs().max().item()
    assert max_diff < 1e-5, f"Multi-token cached continuation diverged: max_diff={max_diff}"


def test_generate_cached_forwards_single_token_within_max_seq_len() -> None:
    torch.manual_seed(9)
    config = TransformerConfig(
        vocab_size=32, max_seq_len=16, d_model=32, n_heads=4, n_layers=2, d_ff=64, dropout=0.0
    )
    model = MinimalTransformer(config)
    prompt = torch.randint(0, config.vocab_size, (1, 6))

    seen_seq_lens: list[int] = []
    seen_last_token_only: list[bool] = []
    seen_logit_shapes: list[tuple[int, ...]] = []
    orig_forward = model.forward

    def spy_forward(input_ids, *args, **kwargs):
        seen_seq_lens.append(input_ids.size(1))
        seen_last_token_only.append(bool(kwargs.get("last_token_only", False)))
        res = orig_forward(input_ids, *args, **kwargs)
        seen_logit_shapes.append(tuple(res[0].shape))
        return res

    model.forward = spy_forward  # type: ignore[method-assign]

    # Prompt length 6 + 13 generated tokens = 19 total (> max_seq_len=16)
    # Step 0: prefill 6 (cache -> 6)
    # Steps 1..10: single-token decode len 1 (cache -> 7..16)
    # Steps 11..12: fallback to sliding window len 16
    model.generate(prompt, max_new_tokens=13, greedy=True, use_cache=True)

    assert seen_seq_lens == [6] + [1] * 10 + [16, 16]
    assert all(seen_last_token_only)
    assert all(shape == (1, 1, config.vocab_size) for shape in seen_logit_shapes)


# ---------------------------------------------------------------------------
# 3. last_token_only tests
# ---------------------------------------------------------------------------


def test_last_token_only_shape_and_parity() -> None:
    torch.manual_seed(10)
    config = TransformerConfig(
        vocab_size=64, max_seq_len=32, d_model=32, n_heads=4, n_layers=2, d_ff=64, dropout=0.0
    )
    model = MinimalTransformer(config)
    model.eval()

    for seq_len in (1, 12):
        input_ids = torch.randint(0, config.vocab_size, (2, seq_len))
        with torch.no_grad():
            full_logits, full_loss = model(input_ids)
            last_logits, last_loss = model(input_ids, last_token_only=True)

        assert full_loss is None and last_loss is None
        assert last_logits.shape == (2, 1, config.vocab_size)
        max_diff = (last_logits - full_logits[:, -1:, :]).abs().max().item()
        assert max_diff < 1e-5, f"last_token_only diverged for T={seq_len}: max_diff={max_diff}"


def test_last_token_only_raises_with_targets() -> None:
    config = TransformerConfig(vocab_size=32, max_seq_len=16, d_model=32, n_heads=4, n_layers=1)
    model = MinimalTransformer(config)
    input_ids = torch.randint(0, config.vocab_size, (2, 8))
    targets = torch.randint(0, config.vocab_size, (2, 8))

    with pytest.raises(ValueError):
        model(input_ids, targets=targets, last_token_only=True)
