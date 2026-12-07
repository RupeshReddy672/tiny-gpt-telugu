"""aya-telugu-poems CSV -> a clean poem corpus, split by poem.

The CSV holds 5,115 instruction records built from 1,023 poems (each poem appears in up to six
templates: "explain this poem", "write a poem with this meaning", "complete this poem").
We pull each poem and its prose meaning back out, de-duplicate, clean the characters, and split
90/10 by poem, so validation measures how well the model writes poems it has never seen.

Writes to data/processed/:
    telugu_train.txt        training poems, one blank line between poems
    telugu_val.txt          validation poems
    telugu_plus_train.txt   training poems + their prose meanings (the "more data" experiment)
    telugu_plus_val.txt     same validation poems (so both corpora are scored on the same text)
    telugu_vocab.json       one shared character vocabulary
    telugu_poems.csv        every poem with its collection and split
"""
import random
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.tokenizer import CharTokenizer  # noqa: E402

KEEP_PUNCT = set(" \n!?,;.")


def clean(text):
    """NFC-normalise, keep Telugu letters and a little punctuation, tidy the whitespace."""
    text = unicodedata.normalize("NFC", text).replace("\r", "")
    text = "".join(c for c in text if "ఀ" <= c <= "౿" or c in KEEP_PUNCT)
    text = re.sub(r"[ \t]+", " ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return re.sub(r"\n{2,}", "\n", text).strip()


def collection_name(header):
    """'క్రింద ఇచ్చిన వేమన శతకంలోని పద్యానికి...' -> 'వేమన శతకం'."""
    m = re.search(r"ఇచ్చిన (.+?)(లోని| శైలిలో| శైలి)", header)
    return m.group(1) if m else "?"


def extract(df):
    """One row per poem: poem text, prose meaning, collection. Templates 13-18 repeat 1-12."""
    rows = []
    for r in df.itertuples():
        head_in, rest_in = r.inputs.split("\n", 1)
        if r.template_id <= 6:       # input: poem -> target: meaning
            poem, meaning = rest_in, r.targets.split("\n", 1)[1]
        elif r.template_id <= 12:    # input: meaning -> target: poem
            poem, meaning = r.targets.split("\n", 1)[1], rest_in
        else:
            continue
        rows.append({"poem": clean(poem), "meaning": clean(meaning),
                     "collection": collection_name(head_in)})
    out = pd.DataFrame(rows)
    # Two poems differ only in punctuation or spacing: key on the Telugu letters alone.
    out["key"] = out["poem"].str.replace(r"[^ఀ-౿]", "", regex=True)
    return out.drop_duplicates("key").drop(columns="key").reset_index(drop=True)


def main(csv_path):
    poems = extract(pd.read_csv(csv_path))
    idx = list(range(len(poems)))
    random.Random(42).shuffle(idx)
    n_val = round(0.1 * len(poems))
    poems["split"] = "train"
    poems.loc[idx[:n_val], "split"] = "val"

    out = ROOT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    train, val = poems[poems.split == "train"], poems[poems.split == "val"]
    join = lambda parts: "\n\n".join(parts) + "\n\n"   # blank line = "poem over"
    files = {
        "telugu_train.txt": join(train.poem),
        "telugu_val.txt": join(val.poem),
        "telugu_plus_train.txt": join(p + "\n\n" + m for p, m in zip(train.poem, train.meaning)),
        "telugu_plus_val.txt": join(val.poem),
    }
    for name, text in files.items():
        (out / name).write_text(text, encoding="utf-8")
    tok = CharTokenizer.from_text(files["telugu_plus_train.txt"] + files["telugu_val.txt"])
    tok.save(out / "telugu_vocab.json")
    (out / "telugu_plus_vocab.json").write_text((out / "telugu_vocab.json").read_text(encoding="utf-8"),
                                                encoding="utf-8")
    poems.to_csv(out / "telugu_poems.csv", index=False)

    print(f"{len(poems)} unique poems: {len(train)} train / {len(val)} val, vocabulary {tok.vocab_size}")
    for name, text in files.items():
        print(f"  {name:24s} {len(text):>8,} characters")
    print(poems.collection.value_counts().to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "data" / "raw" / "poems_instructions_dataset.csv")
