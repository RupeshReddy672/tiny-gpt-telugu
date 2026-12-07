"""Batching, evaluation, the training loop, and saving/loading checkpoints."""
import math
import time
from pathlib import Path

import torch

from src.model import GPT, GPTConfig, BigramLM
from src.tokenizer import CharTokenizer


def get_batch(data, block_size, batch_size, generator=None, device="cpu"):
    """Pick batch_size random windows from a 1-D tensor of ids. y is x shifted left by one."""
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=generator)
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, splits, block_size, batch_size=64, eval_iters=50, seed=1234):
    """Average loss over the same eval_iters random batches of each split (same seed every call)."""
    model.eval()
    out = {}
    for name, data in splits.items():
        g = torch.Generator().manual_seed(seed)
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(data, block_size, batch_size, generator=g)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def lr_at(step, max_iters, max_lr, warmup=100, min_ratio=0.1):
    """Linear warm-up, then cosine decay down to min_ratio * max_lr."""
    if step < warmup:
        return max_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, max_iters - warmup)
    return max_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


def train(model, train_data, val_data, block_size, max_iters=3000, batch_size=64, lr=3e-3,
          eval_every=250, eval_iters=50, weight_decay=0.1, grad_clip=1.0, seed=1337, log=print):
    """AdamW + warm-up/cosine schedule. Returns the history and the best validation loss's weights."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=lr, betas=(0.9, 0.99))
    history, best, best_state = [], float("inf"), None
    splits = {"train": train_data, "val": val_data}
    t0 = time.time()
    for step in range(max_iters + 1):
        if step % eval_every == 0 or step == max_iters:
            losses = estimate_loss(model, splits, block_size, batch_size, eval_iters)
            elapsed = time.time() - t0
            history.append({"step": step, "train_loss": losses["train"], "val_loss": losses["val"],
                            "minutes": elapsed / 60})
            log(f"step {step:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} | {elapsed/60:5.1f} min")
            if losses["val"] < best:
                best = losses["val"]
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if step == max_iters:
            break
        for group in opt.param_groups:
            group["lr"] = lr_at(step, max_iters, lr)
        x, y = get_batch(train_data, block_size, batch_size, generator=g)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
    model.load_state_dict(best_state)
    return history, best


def save_checkpoint(path, model, tokenizer, extra=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config.to_dict(), "chars": tokenizer.chars,
                "state_dict": model.state_dict(), "extra": extra or {}}, path)


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = GPT(GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, CharTokenizer(ckpt["chars"]), ckpt.get("extra", {})
