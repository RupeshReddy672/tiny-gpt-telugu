"""Tests for the tokenizer, the attention maths and the model's no-peeking guarantee."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model import GPT, GPTConfig, BigramLM, MultiHeadAttention, CausalSelfAttention, sample_next  # noqa: E402
from src.tokenizer import CharTokenizer  # noqa: E402

TELUGU = "ఉప్పు కప్పురంబు నొక్కపోలిక నుండు\n"


def tiny_model(vocab=20, block=16):
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=vocab, block_size=block, n_embd=32, n_head=4, n_layer=2, dropout=0.0)).eval()


def test_tokenizer_round_trip_telugu(tmp_path):
    tok = CharTokenizer.from_text(TELUGU)
    assert tok.decode(tok.encode(TELUGU)) == TELUGU
    tok.save(tmp_path / "vocab.json")
    assert CharTokenizer.load(tmp_path / "vocab.json").chars == tok.chars


def test_tokenizer_skips_unknown_characters():
    tok = CharTokenizer.from_text("abc")
    assert tok.encode("abzc", skip_unknown=True) == [0, 1, 2]


def test_output_shapes_and_initial_loss():
    m = tiny_model()
    x = torch.randint(0, 20, (3, 16))
    logits, loss = m(x, x)
    assert logits.shape == (3, 16, 20)
    # An untrained model should be close to guessing uniformly: loss near ln(20) = 3.0
    assert abs(loss.item() - torch.log(torch.tensor(20.0)).item()) < 0.3


def test_no_peeking_at_the_future():
    """Changing character t+1 must not change the prediction made at position t."""
    m = tiny_model()
    x = torch.randint(0, 20, (1, 16))
    x2 = x.clone()
    x2[0, 10:] = (x2[0, 10:] + 1) % 20
    a, _ = m(x)
    b, _ = m(x2)
    assert torch.allclose(a[0, :10], b[0, :10], atol=1e-6)
    assert not torch.allclose(a[0, 10:], b[0, 10:])


def test_batched_attention_matches_per_head_version():
    torch.manual_seed(0)
    C, nh, T = 32, 4, 8
    slow = MultiHeadAttention(C, nh, T, dropout=0.0).eval()
    fast = CausalSelfAttention(C, nh, T, dropout=0.0).eval()
    with torch.no_grad():   # copy the per-head weights into the batched layer
        fast.qkv.weight.copy_(torch.cat([
            torch.cat([h.query.weight for h in slow.heads]),
            torch.cat([h.key.weight for h in slow.heads]),
            torch.cat([h.value.weight for h in slow.heads])]))
        fast.proj.load_state_dict(slow.proj.state_dict())
    x = torch.randn(2, T, C)
    assert torch.allclose(slow(x), fast(x), atol=1e-5)


def test_attention_rows_sum_to_one_and_are_causal():
    m = tiny_model()
    m(torch.randint(0, 20, (1, 12)))
    w = m.attention_maps()[0]                      # (n_head, T, T)
    assert torch.allclose(w.sum(-1), torch.ones(4, 12), atol=1e-5)
    assert torch.all(torch.triu(w, diagonal=1) == 0)


def test_generate_length_and_context_cropping():
    m = tiny_model(block=16)
    out = m.generate(torch.zeros(1, 1, dtype=torch.long), max_new_tokens=40)   # longer than block_size
    assert out.shape == (1, 41)
    b = BigramLM(20).generate(torch.zeros(1, 1, dtype=torch.long), max_new_tokens=5)
    assert b.shape == (1, 6)


def test_sampling_temperature_zero_is_greedy_and_top_k_limits_choices():
    logits = torch.tensor([[0.0, 5.0, 1.0, 4.0]])
    assert sample_next(logits, temperature=0).item() == 1
    g = torch.Generator().manual_seed(0)
    picks = {sample_next(logits, temperature=2.0, top_k=2, generator=g).item() for _ in range(200)}
    assert picks == {1, 3}
