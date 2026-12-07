# Tiny GPT from scratch, trained on classical Telugu poetry

**Live demo:** https://huggingface.co/spaces/RupeshReddy672/tiny-gpt-telugu (deployed automatically from this repo. As of December 2026 Hugging Face reports "Quota exceeded for flavor cpu-basic" on this account, so the Space may show as paused; `python app.py` runs the same app locally.)

I wrote a GPT-style transformer by hand in PyTorch: token and position embeddings, causal self-attention, multi-head attention, feed-forward layers, residual connections, layer norm and sampling. I trained it one character at a time on a laptop-class CPU, using 1,021 poems from 11 Telugu satakams (Vemana, Sumati, Bhaskara, Dasarathi, Sri Kalahasteeswara and others). It writes new four-line padyams that end with Vemana's refrain *విశ్వదాభిరామ వినురవేమ!*. None of its words came from a dictionary: everything it writes comes from predicting the next Unicode character.

![App](images/app_screenshot.png)

## The questions

1. How small can a GPT be and still learn to write Telugu verse?
2. With only 122,000 characters of poems, which helps more: a bigger model or more text?
3. What do the attention heads actually learn?

## Data

- **Poems:** the Apache-2.0 [aya-telugu-poems](https://huggingface.co/datasets/SuryaKrishna02/aya-telugu-poems) dataset holds 5,115 instruction records built from the poems. `scripts/prepare_telugu.py` recovers each poem and its prose meaning, removes duplicates, keeps only Telugu letters and six punctuation marks, and splits **by poem**: 919 for training (121,974 characters) and 102 for validation (14,242 characters). The poems themselves are centuries old and in the public domain.
- **Tiny Shakespeare** (1.1 M characters) is a sanity check. If the model learns English and fails at Telugu, the bug is in the data, not the model.

![Collections](images/collections.png)

**Characters are not letters.** Unicode stores a Telugu letter as a consonant plus separate vowel signs and viramas. విశ్వదాభిరామ is 6 letters but 12 code points; on average a letter is 1.93 code points. The tokenizer uses code points: 74 symbols, each seen hundreds of times. A letter-level vocabulary would need 1,389 symbols, most of them rare. The cost is that the model has to learn spelling before it can learn words.

## Results

All models were trained on 1 or 2 CPU threads with AdamW, warm-up plus cosine learning-rate decay, dropout, and the best-validation checkpoint kept. Loss is cross-entropy in nats per character on the 102 unseen poems.

| Model | Parameters | Steps | Best val loss | Bits / char | Train time (CPU) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform guessing (ln 74) | 0 | – | 4.304 | 6.21 | – |
| Bigram (one character of context) | 5,476 | 3,000 | 2.764 | 3.99 | 0.3 min |
| GPT tiny (2 layers, 64-dim, 64-char context) | 113,354 | 3,000 | 2.069 | 2.99 | 5 min |
| GPT small (4 layers, 128-dim, 128-char context) | 827,210 | 3,000 | 2.027 | 2.92 | 47 min |
| **GPT medium (6 layers, 192-dim, 128-char context)** | **2,719,178** | **1,500** | **2.016** | **2.91** | **60 min** |
| GPT small on poems + prose meanings | 827,210 | 6,000 | 2.082 | 3.00 | 59 min |
| *GPT small on Tiny Shakespeare (sanity check)* | *824,897* | *3,000* | *1.641* | *2.37* | *29 min* |

The live app uses the medium model. In my tests it generates 300 characters in about 2 seconds on 2 CPU threads.

### Bigger models stall at the same validation loss

![Learning curves](images/learning_curves.png)

Attention is worth a lot: going from one character of context (bigram) to 64 characters (tiny) cuts the loss by 0.70 nats. After that, gains shrink fast. A model 24 times larger than tiny is only 0.05 nats better. The medium model's training loss keeps falling, to 1.45 at step 1,500, while validation flattens at 2.02. The gap between them is memorisation: 2.7 M weights against 122 K characters of training text.

### More text did not help, because it was the wrong text

![More data vs bigger model](images/more_data_vs_bigger_model.png)

Adding the prose meanings nearly triples the training text, to 343 K characters. I expected this to win. Instead, unseen poems got harder to predict (2.082 vs 2.027), even with twice the training steps. The meanings are explanatory prose, a different register from metrical verse, and the model spent two-thirds of its time on them. More data helps only when it resembles what you are measuring.

### Samples (medium model, prompt ఉప్పు కప్పురంబు, top-k 20)

Temperature 0.8:

```
ఉప్పు కప్పురంబు సుమతీ!

కల్లిదండ్రుల్ తెలియలేక
గలగినట్టు లోక గుణంబు వాడు
పుట్టు కోమంటు బూనియనేమి?
పిత్తముగాదు పుట్టి పూర్వతులెఱుంగా
విశ్వదాభిరామ వినురవేమ!
```

It has the right shape: short lines, a refrain at the end of each poem, a blank line between poems, and real Telugu words such as గుణంబు, లోక and తెలియలేక. It even borrows the Sumati satakam's address *సుమతీ!*. It has no meaning: the lines do not say anything. At temperature 0.5 it gets stuck repeating పుట్టి పుట్టి; at 1.2 it starts misspelling. The notebook prints all three.

**Is it copying?** I took every 20-character window of 3,000 generated characters and looked it up in the training poems: 9.6% appear verbatim. For real unseen poems the same figure is 7.0%, mostly from the refrain and stock phrases. So the model mostly writes new text rather than reciting.

## Attention, in my own words

When the model is about to write the next character, every character so far gets to make a small announcement, its **key** ("I am a virama", "I am the start of a line"). The current position makes a **query** ("I need to know which consonant came before me"). Each query is compared with every key using a dot product, the scores go through softmax to become weights that add up to 1, and the current position gets a weighted average of the earlier characters' **values**, the information they chose to share. A triangular mask hides every future character, so the model can never peek at the answer. That is all attention is: a learned, content-based way for each position to decide which earlier positions matter right now. Many heads do this in parallel, each learning its own idea of "what matters", and stacking layers lets later heads build on what earlier heads found.

I measured all 36 heads of the medium model on unseen poems (`results/attention_heads.csv`):

![Attention heads](images/attention_heads.png)

- **Layer 1, head 6 is a previous-character head.** It puts 93% of its weight on the character right before the current one (left). It is the first step in spelling: whether a vowel sign may come next depends on what came just before.
- **The other layer-1 heads look about 5 characters back,** roughly one letter or short word.
- **Later layers look 12 to 34 characters back,** about the length of a line.
- **Layer 5, head 3 watches line breaks.** It puts 26% of its weight on newline characters, which make up only 4.1% of the text (right). This is how the model knows where it is in the line and the poem, and when it is time for the refrain.
- **Layer 5, head 6 watches spaces.** It puts 32% of its weight on spaces, which are 9.0% of the text: word boundaries.

## What did not work

- **Bigger models.** Beyond about 0.8 M parameters, validation loss stopped improving. The medium model was the best by only 0.01 nats, and it was trained for 1,500 steps instead of 3,000 because one step takes about 2.5 s on a single CPU thread. Its validation loss was already flat from step 1,250.
- **Adding the prose meanings.** See above: 2.8 times the text, worse loss on poems.
- **Generation quality.** The poems look right and scan roughly, but they do not mean anything. With 122 K characters, that is about what to expect: Tiny Shakespeare is 8 times more text, and the same small model reaches 1.64 on English against 2.03 on Telugu.
- **Training speed.** My first version looped over attention heads in Python. Batching all heads into one matrix multiply made a training step 11% faster. A test checks that both versions give the same outputs.

## How to run

```bash
pip install -r requirements-notebook.txt
cp ~/Downloads/poems_instructions_dataset.csv data/raw/
curl -sL -o data/raw/tinyshakespeare.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
python scripts/prepare_telugu.py
python scripts/prepare_shakespeare.py

python scripts/train.py --corpus telugu --model bigram --iters 3000
python scripts/train.py --corpus telugu --size tiny   --iters 3000
python scripts/train.py --corpus telugu --size small  --iters 3000
python scripts/train.py --corpus telugu --size medium --iters 1500
python scripts/train.py --corpus telugu_plus --size small --iters 6000 --eval-every 500
python scripts/train.py --corpus shakespeare --size small --iters 3000
cp models/telugu_medium_1500.pt models/telugu_best.pt
cp models/shakespeare_small_3000.pt models/shakespeare_best.pt

jupyter notebook tiny_gpt.ipynb   # Restart and Run All
python app.py                     # http://127.0.0.1:7860
pytest tests                      # 8 tests
```

Every push to `main` runs the tests in GitHub Actions. If they pass, the app is uploaded to the Hugging Face Space (`.github/workflows/ci-deploy.yml`, using an `HF_TOKEN` repository secret).

## Project structure

```
src/tokenizer.py           character tokenizer (save/load with the model)
src/model.py               bigram, Head, MultiHeadAttention, batched CausalSelfAttention, Block, GPT, sampling
src/engine.py              batches, loss estimate, warm-up + cosine schedule, training loop, checkpoints
src/plots.py               attention heatmaps with the bundled Noto Sans Telugu font
scripts/prepare_telugu.py  CSV -> clean poems, split by poem
scripts/train.py           one training run -> checkpoint, loss history, results/runs.jsonl
scripts/build_notebook.py  builds tiny_gpt.ipynb
app.py                     Gradio app
tests/test_model.py        8 tests, including "the model cannot see the future"
results/                   loss histories, run summaries, attention-head measurements
```

## Next steps

- Train on a larger body of classical Telugu verse, such as Pothana's Bhagavatam, to test whether more text of the right kind finally beats a bigger model.
- Replace the character tokenizer with a byte-pair (BPE) tokenizer trained on Telugu, and compare loss per letter instead of per code point.
- Add a key-value cache so generation does not recompute the whole context for every character.

## Credits

Architecture and approach follow Andrej Karpathy's [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) ("Let's build GPT"). Poems: [aya-telugu-poems](https://huggingface.co/datasets/SuryaKrishna02/aya-telugu-poems) by Surya Krishna (Apache-2.0), part of the Aya Open Science Initiative. Font: [Noto Sans Telugu](https://fonts.google.com/noto/specimen/Noto+Sans+Telugu) (SIL Open Font License, `assets/OFL.txt`). Built with PyTorch 2.15 and Gradio 6.
