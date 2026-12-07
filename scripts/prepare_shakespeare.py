"""Tiny Shakespeare -> data/processed/shakespeare_{train,val}.txt and its vocabulary.

The file is one long play script, so we split by position: first 90% train, last 10% validation
(the same split Karpathy uses, so your numbers are comparable with his).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.tokenizer import CharTokenizer  # noqa: E402

text = (ROOT / "data" / "raw" / "tinyshakespeare.txt").read_text(encoding="utf-8")
cut = int(0.9 * len(text))
out = ROOT / "data" / "processed"
out.mkdir(parents=True, exist_ok=True)
(out / "shakespeare_train.txt").write_text(text[:cut], encoding="utf-8")
(out / "shakespeare_val.txt").write_text(text[cut:], encoding="utf-8")
tok = CharTokenizer.from_text(text)
tok.save(out / "shakespeare_vocab.json")
print(f"{len(text):,} characters, vocab {tok.vocab_size}: {cut:,} train / {len(text) - cut:,} val")
