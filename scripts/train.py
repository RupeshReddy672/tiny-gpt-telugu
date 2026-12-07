"""Train one model on one corpus and save its checkpoint and loss history.

    python scripts/train.py --corpus telugu --size small --iters 3000
    python scripts/train.py --corpus telugu --model bigram --iters 3000
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.engine import train, save_checkpoint  # noqa: E402
from src.model import GPT, GPTConfig, BigramLM, count_params  # noqa: E402
from src.tokenizer import CharTokenizer  # noqa: E402

SIZES = {
    #          n_embd, n_head, n_layer, block_size, dropout
    "tiny":   dict(n_embd=64,  n_head=4, n_layer=2, block_size=64,  dropout=0.1),
    "small":  dict(n_embd=128, n_head=4, n_layer=4, block_size=128, dropout=0.2),
    "medium": dict(n_embd=192, n_head=6, n_layer=6, block_size=128, dropout=0.2),
}


def load_corpus(corpus):
    d = ROOT / "data" / "processed"
    train_text = (d / f"{corpus}_train.txt").read_text(encoding="utf-8")
    val_text = (d / f"{corpus}_val.txt").read_text(encoding="utf-8")
    tok = CharTokenizer.load(d / f"{corpus}_vocab.json")
    return tok, torch.tensor(tok.encode(train_text)), torch.tensor(tok.encode(val_text))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=["telugu", "telugu_plus", "shakespeare"], required=True)
    ap.add_argument("--model", choices=["gpt", "bigram"], default="gpt")
    ap.add_argument("--size", choices=list(SIZES), default="small")
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    tok, train_data, val_data = load_corpus(args.corpus)
    if args.model == "bigram":
        model, block_size, name = BigramLM(tok.vocab_size), 64, f"{args.corpus}_bigram"
        lr = args.lr or 1e-1
    else:
        cfg = GPTConfig(vocab_size=tok.vocab_size, **SIZES[args.size])
        model, block_size = GPT(cfg), cfg.block_size
        name = f"{args.corpus}_{args.size}_{args.iters}"
        lr = args.lr or (3e-3 if args.size == "tiny" else 1e-3)

    n_params = count_params(model)
    print(f"{name}: {n_params:,} parameters, vocab {tok.vocab_size}, "
          f"{len(train_data):,} train / {len(val_data):,} val characters")
    t0 = time.time()
    history, best = train(model, train_data, val_data, block_size, max_iters=args.iters,
                          batch_size=args.batch_size, lr=lr, eval_every=args.eval_every)
    minutes = (time.time() - t0) / 60

    (ROOT / "results").mkdir(exist_ok=True)
    pd.DataFrame(history).to_csv(ROOT / "results" / f"history_{name}.csv", index=False)
    summary = {"name": name, "corpus": args.corpus, "model": args.model,
               "size": args.size if args.model == "gpt" else "bigram", "iters": args.iters,
               "params": n_params, "best_val_loss": round(best, 4),
               "final_train_loss": round(history[-1]["train_loss"], 4),
               "minutes": round(minutes, 1), "threads": torch.get_num_threads()}
    with open(ROOT / "results" / "runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(summary) + "\n")
    if args.model == "gpt":
        save_checkpoint(ROOT / "models" / f"{name}.pt", model, tok, extra=summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
