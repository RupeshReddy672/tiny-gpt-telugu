"""Builds tiny_gpt.ipynb from the cells below (keeps the notebook diff-friendly to edit as code)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Project 13: a tiny GPT from scratch, trained on classical Telugu poetry

A character-level, decoder-only transformer written by hand in PyTorch (`src/model.py`) and trained on a CPU
on 1,021 poems from 11 Telugu satakams. This notebook explores the data, shows the attention maths on small
tensors, and analyses the models trained by `scripts/train.py`.

Run order: `python scripts/prepare_telugu.py`, `python scripts/prepare_shakespeare.py`, the training commands
in the README, then Restart and Run All here.
""")

code("""
import json, re, collections
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch.nn import functional as F

from src.tokenizer import CharTokenizer
from src.model import GPT, GPTConfig, BigramLM, Head, count_params
from src.engine import get_batch, estimate_loss, train, load_checkpoint
from src.plots import attention_figure, label

torch.manual_seed(1337)
plt.rcParams["figure.dpi"] = 110
DATA, IMAGES, RESULTS = Path("data/processed"), Path("images"), Path("results")
IMAGES.mkdir(exist_ok=True)
print(torch.__version__)
""")

md("## 1. The corpus")
code("""
poems = pd.read_csv(DATA / "telugu_poems.csv")
train_text = (DATA / "telugu_train.txt").read_text(encoding="utf-8")
val_text = (DATA / "telugu_val.txt").read_text(encoding="utf-8")
print(len(poems), "poems |", poems.split.value_counts().to_dict())
print(f"{len(train_text):,} training characters, {len(val_text):,} validation characters")
print()
print(train_text[:420])
""")
code("""
EN = {"వేమన శతకం": "Vemana", "శ్రీ కాళహస్తీశ్వర శతకం": "Sri Kalahasteeswara", "భాస్కర శతకం": "Bhaskara",
      "దాశరథి శతకం": "Dasarathi", "కృష్ణ శతకం": "Krishna", "సుమతీ శతకం": "Sumati",
      "భర్తృహరి సుభాషితాలు": "Bhartrihari Subhashitalu", "కుమార శతకం": "Kumara",
      "నరసింహ శతకం": "Narasimha", "కుమారీ శతకం": "Kumari", "పోతన పద్యాలు": "Pothana"}
counts = poems.collection.map(EN).value_counts().sort_values()
fig, ax = plt.subplots(figsize=(7, 4))
ax.barh(counts.index, counts.values, color="#c2410c")
for i, v in enumerate(counts.values):
    ax.text(v + 5, i, str(v), va="center", fontsize=9)
ax.set_xlabel("poems")
ax.set_title("1,021 poems from 11 satakams: Vemana is more than half")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(IMAGES / "collections.png"); plt.show()
""")

md("## 2. Characters are not letters: Telugu in Unicode")
code("""
word = "విశ్వదాభిరామ"
print(len(word), "code points:", [(c if not ("\\u0c3e" <= c <= "\\u0c4d") else "◌" + c) for c in word])
AKSHARA = re.compile(r"(?:[\\u0c15-\\u0c39](?:\\u0c4d[\\u0c15-\\u0c39])*[\\u0c3e-\\u0c4c\\u0c55\\u0c56]?\\u0c4d?"
                     r"|[\\u0c05-\\u0c14\\u0c60\\u0c61])[\\u0c01-\\u0c03]?")
print(AKSHARA.findall(word))
text = train_text + val_text
aks = AKSHARA.findall(text)
telugu_cp = sum("\\u0c00" <= c <= "\\u0c7f" for c in text)
print(f"{telugu_cp:,} Telugu code points form {len(aks):,} letters: {telugu_cp / len(aks):.2f} code points per letter")
print(f"distinct code points: {len(set(text))}, distinct letters (aksharas): {len(set(aks)):,}")
print("'విశ్వదాభిరామ' appears", text.count(word), "times")
""")

md("## 3. The tokenizer")
code("""
tok = CharTokenizer.load(DATA / "telugu_vocab.json")
print("vocabulary size:", tok.vocab_size)
ids = tok.encode("ఉప్పు కప్పురంబు")
print(ids)
print(tok.decode(ids))
train_data = torch.tensor(tok.encode(train_text))
val_data = torch.tensor(tok.encode(val_text))
print(train_data.shape, val_data.shape, train_data.dtype)
""")

md("## 4. Batches: every window holds block_size training examples")
code("""
g = torch.Generator().manual_seed(0)
x, y = get_batch(train_data, block_size=8, batch_size=4, generator=g)
print(x.shape, y.shape)
for t in range(4):
    context, target = x[0, :t + 1], y[0, t]
    print(f"{tok.decode(context.tolist())!r:28} -> {tok.decode([target.item()])!r}")
""")

md("## 5. Baseline: the bigram model")
code("""
uniform = np.log(tok.vocab_size)
print(f"guessing uniformly: loss = ln({tok.vocab_size}) = {uniform:.3f}")
torch.manual_seed(1337)
bigram = BigramLM(tok.vocab_size)
hist_bigram, best_bigram = train(bigram, train_data, val_data, block_size=64, max_iters=3000, lr=0.1,
                                 eval_every=1000, log=print)
g = torch.Generator().manual_seed(42)
print(tok.decode(bigram.generate(torch.tensor([tok.encode("\\n")]), 200, generator=g)[0].tolist()))
""")

md("## 6. Self-attention, by hand")
code("""
# The trick: a lower-triangular matrix of weights, multiplied in, averages each position with its past.
T = 4
tril = torch.tril(torch.ones(T, T))
wei = tril.masked_fill(tril == 0, float("-inf")).softmax(dim=-1)
print(wei)
values = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
print((wei @ values).T)   # running means: 1, 1.5, 2, 2.5
""")
code("""
# Attention makes those weights data-dependent: query . key decides how much each past character matters.
torch.manual_seed(0)
head = Head(n_embd=16, head_size=8, block_size=8, dropout=0.0)
xs = torch.randn(1, 6, 16)
out = head(xs)
print(out.shape)
print(head.last_weights[0].numpy().round(2))   # each row sums to 1; zeros above the diagonal
""")

md("## 7. The three model sizes")
code("""
import importlib.util
spec = importlib.util.spec_from_file_location("train_script", "scripts/train.py")
train_script = importlib.util.module_from_spec(spec); spec.loader.exec_module(train_script)
rows = []
for size, cfg in train_script.SIZES.items():
    m = GPT(GPTConfig(vocab_size=tok.vocab_size, **cfg))
    rows.append({"size": size, **cfg, "parameters": count_params(m)})
sizes = pd.DataFrame(rows); sizes
""")

md("## 8. Results of the training runs")
code("""
runs = pd.read_json(RESULTS / "runs.jsonl", lines=True).drop_duplicates("name", keep="last")
runs["bits_per_char"] = (runs.best_val_loss / np.log(2)).round(3)
runs["perplexity"] = np.exp(runs.best_val_loss).round(2)
runs[["name", "params", "iters", "best_val_loss", "bits_per_char", "perplexity", "final_train_loss", "minutes"]]
""")
code("""
fig, ax = plt.subplots(figsize=(8, 4.5))
colors = {"tiny": "#fdba74", "small": "#ea580c", "medium": "#7c2d12"}
RUN = {"tiny": "telugu_tiny_3000", "small": "telugu_small_3000", "medium": "telugu_medium_1500"}
for size, color in colors.items():
    h = pd.read_csv(RESULTS / f"history_{RUN[size]}.csv")
    p = int(runs.loc[runs.name == RUN[size], "params"].iloc[0])
    ax.plot(h.step, h.val_loss, color=color, lw=2, label=f"{size} ({p/1e6:.2f}M) validation")
    ax.plot(h.step, h.train_loss, color=color, lw=1, ls="--", label=f"{size} training")
bigram_val = runs.loc[runs.name == "telugu_bigram", "best_val_loss"].iloc[0]
ax.axhline(bigram_val, color="grey", lw=1, ls=":", label=f"bigram baseline ({bigram_val:.2f})")
ax.set_ylim(1.0, 3.2)
ax.set_xlabel("training step (batches of 64 windows)")
ax.set_ylabel("cross-entropy loss (nats per character)")
ax.set_title("Past ~0.8M parameters, validation stalls at 2.02 while training loss keeps falling")
ax.legend(fontsize=8, ncol=2); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(IMAGES / "learning_curves.png"); plt.show()
""")
code("""
# More data vs. a bigger model: same validation poems, scored by every model.
# The poems + meanings model sees poems only about 1/3 of the time, so it gets twice the steps.
fig, ax = plt.subplots(figsize=(8, 4))
for name, color, lab in [("telugu_small_3000", "#ea580c", "small, poems only (122K chars)"),
                         ("telugu_medium_1500", "#7c2d12", "medium, poems only"),
                         ("telugu_plus_small_6000", "#2563eb", "small, poems + prose meanings (343K chars, 6,000 steps)")]:
    h = pd.read_csv(RESULTS / f"history_{name}.csv")
    ax.plot(h.step, h.val_loss, color=color, lw=2, label=lab)
ax.set_xlabel("training step"); ax.set_ylabel("validation loss on unseen poems")
ax.set_title("Adding 2.8x more text (the prose meanings) made unseen poems harder to predict")
ax.legend(fontsize=9); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(IMAGES / "more_data_vs_bigger_model.png"); plt.show()
""")

md("## 9. Generating poems")
code("""
best_name = json.loads((RESULTS / "best.json").read_text())["telugu"]
model, tok, info = load_checkpoint(f"models/{best_name}.pt")
print(best_name, info["params"], "parameters, best validation loss", info["best_val_loss"])

def write(prompt, n=260, temperature=0.8, top_k=20, seed=42):
    g = torch.Generator().manual_seed(seed)
    out = model.generate(torch.tensor([tok.encode(prompt)]), n, temperature, top_k, g)
    return tok.decode(out[0].tolist())

for temp in (0.5, 0.8, 1.2):
    print(f"--- temperature {temp} ---")
    print(write("ఉప్పు కప్పురంబు", temperature=temp))
""")

md("## 10. Is it copying? Measuring memorisation")
code("""
def copied_fraction(generated, corpus, n=20):
    grams = [generated[i:i + n] for i in range(len(generated) - n)]
    return sum(g in corpus for g in grams) / max(1, len(grams))

samples = [write("\\n", n=600, seed=s)[1:] for s in range(5)]
train_frac = np.mean([copied_fraction(s, train_text) for s in samples])
val_frac = copied_fraction(val_text[:3000], train_text)
print(f"20-character windows of generated text found verbatim in training poems: {train_frac:.1%}")
print(f"same measure for real unseen poems (validation set):                   {val_frac:.1%}")
""")

md("## 11. What the attention heads look at")
code("""
# Measure every head on 20 windows of unseen poems: how far back it looks, how much weight it puts on
# the previous character, and how much on newlines and spaces (compared with how common they are).
windows = torch.tensor(tok.encode(val_text[:128 * 20])).view(20, 128)[:, :model.config.block_size]
model(windows)
T = windows.shape[1]
dist = (torch.arange(T)[:, None] - torch.arange(T)[None, :]).clamp(min=0).float()
is_nl = (windows == tok.stoi["\\n"]).float()[:, None, None, :]
is_sp = (windows == tok.stoi[" "]).float()[:, None, None, :]
rows = []
for li, blk in enumerate(model.blocks):
    W = blk.attn.last_weights[:, :, 16:, :]                     # (windows, heads, queries, keys)
    for hi in range(W.shape[1]):
        w = W[:, hi]
        rows.append({"layer": li + 1, "head": hi + 1,
                     "mean distance back": round(float((w * dist[16:]).sum(-1).mean()), 1),
                     "on previous char": round(float(torch.diagonal(w, offset=15, dim1=-2, dim2=-1).mean()), 2),
                     "on newlines": round(float((w * is_nl[:, 0, 0][:, None, :]).sum(-1).mean()), 2),
                     "on spaces": round(float((w * is_sp[:, 0, 0][:, None, :]).sum(-1).mean()), 2)})
heads = pd.DataFrame(rows)
print(f"newlines are {float(is_nl.mean()):.1%} of characters, spaces {float(is_sp.mean()):.1%}")
heads.to_csv(RESULTS / "attention_heads.csv", index=False)
heads
""")
code("""
prev_head = heads.loc[heads["on previous char"].idxmax()]
line_head = heads.loc[heads["on newlines"].idxmax()]
print("previous-character head:", dict(prev_head)); print("line-start head:", dict(line_head))
poem = "ఉప్పు కప్పురంబు నొక్కపోలిక నుండు\\nచూడ చూడ రుచుల జాడ వేరు\\nపురుషులందు పుణ్య పురుషులు వేరయా\\nవిశ్వదాభిరామ వినుర వేమ"
ids = tok.encode(poem)[-model.config.block_size:]
fig, axes = plt.subplots(1, 2, figsize=(17, 8.5))
for ax, h, seg in [(axes[0], prev_head, ids[:40]), (axes[1], line_head, ids[-46:])]:
    model(torch.tensor([seg]))
    attention_figure(model, tok, seg, layer=int(h["layer"]) - 1, head=int(h["head"]) - 1, ax=ax)
fig.tight_layout(); fig.savefig(IMAGES / "attention_heads.png"); plt.show()
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, ROOT / "tiny_gpt.ipynb")
print("wrote tiny_gpt.ipynb with", len(cells), "cells")
