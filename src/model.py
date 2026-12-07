"""A bigram baseline and a GPT-style decoder-only transformer, written from scratch.

Shapes in comments: B = batch size, T = time steps (characters of context),
C = embedding size (n_embd), V = vocabulary size, H = head size.
"""
import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 128   # how many previous characters the model can see
    n_embd: int = 128       # size of each character's vector
    n_head: int = 4         # attention heads per block
    n_layer: int = 4        # transformer blocks stacked
    dropout: float = 0.1

    def to_dict(self):
        return asdict(self)


class BigramLM(nn.Module):
    """Predicts the next character from the current character only: a V x V table of scores."""

    def __init__(self, vocab_size):
        super().__init__()
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.table(idx)                                   # (B, T, V)
        loss = None
        if targets is not None:
            B, T, V = logits.shape
            loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, generator=None):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -1:])
            idx_next = sample_next(logits[:, -1, :], temperature, top_k, generator)
            idx = torch.cat([idx, idx_next], dim=1)
        return idx


class Head(nn.Module):
    """One head of causal self-attention."""

    def __init__(self, n_embd, head_size, block_size, dropout):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # Lower-triangular mask: position t may look at positions 0..t, never the future.
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)
        self.last_weights = None   # kept for plotting attention

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)                                            # (B, T, H) what I contain
        q = self.query(x)                                          # (B, T, H) what I am looking for
        wei = q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1])     # (B, T, T) affinities, scaled
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)                               # each row sums to 1
        self.last_weights = wei.detach()
        wei = self.dropout(wei)
        v = self.value(x)                                          # (B, T, H) what I will share
        return wei @ v                                             # (B, T, H) weighted average


class MultiHeadAttention(nn.Module):
    """Several heads in parallel; their outputs are concatenated and mixed by a linear layer."""

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        head_size = n_embd // n_head
        self.heads = nn.ModuleList(
            [Head(n_embd, head_size, block_size, dropout) for _ in range(n_head)])
        self.proj = nn.Linear(head_size * n_head, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)        # (B, T, C)
        return self.dropout(self.proj(out))


class CausalSelfAttention(nn.Module):
    """The same maths as MultiHeadAttention, with all heads computed in one batched matrix multiply.

    Head and MultiHeadAttention above are the readable version (one loop per head). This class
    gives identical results (tests/test_model.py checks it) with one matrix multiply instead of a
    Python loop over heads: about 11% faster per training step for the small model on a CPU.
    """

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)   # query, key, value for every head at once
        self.proj = nn.Linear(n_embd, n_embd)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size))
        self.last_weights = None

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, n_head, T, H): each head gets its own slice of the channels
        q, k, v = [t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v)]
        wei = q @ k.transpose(-2, -1) / math.sqrt(k.size(-1))       # (B, n_head, T, T)
        wei = wei.masked_fill(self.tril[:, :, :T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        self.last_weights = wei.detach()
        y = self.attn_drop(wei) @ v                                  # (B, n_head, T, H)
        y = y.transpose(1, 2).reshape(B, T, C)                       # heads side by side again
        return self.resid_drop(self.proj(y))


class FeedForward(nn.Module):
    """Per-position MLP: after gathering information, each character thinks about it on its own."""

    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Transformer block: communication (attention) then computation (MLP), each with a residual."""

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffwd = FeedForward(n_embd, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # pre-norm, as in GPT-2
        x = x + self.ffwd(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_emb = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.Sequential(*[
            Block(config.n_embd, config.n_head, config.block_size, config.dropout)
            for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.config.block_size, f"sequence of {T} is longer than block_size"
        tok = self.token_emb(idx)                                  # (B, T, C) which character
        pos = self.pos_emb(torch.arange(T, device=idx.device))     # (T, C) where it sits
        x = self.drop(tok + pos)
        x = self.blocks(x)
        logits = self.lm_head(self.ln_f(x))                        # (B, T, V)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, generator=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size:]            # crop to the context window
            logits, _ = self(idx_cond)
            idx_next = sample_next(logits[:, -1, :], temperature, top_k, generator)
            idx = torch.cat([idx, idx_next], dim=1)
        return idx

    def attention_maps(self):
        """List over layers of (n_head, T, T) weights from the last forward pass (first item in batch)."""
        return [blk.attn.last_weights[0] for blk in self.blocks]


def sample_next(logits, temperature=1.0, top_k=None, generator=None):
    """Pick the next id from (B, V) logits. Temperature < 1 sharpens, > 1 flattens; top_k cuts the tail."""
    if temperature <= 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k is not None:
        k = min(top_k, logits.size(-1))
        kth = torch.topk(logits, k).values[:, [-1]]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
