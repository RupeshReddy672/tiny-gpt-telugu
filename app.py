"""Gradio demo: type the start of a poem, the tiny GPT continues it one character at a time."""
from pathlib import Path

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import torch  # noqa: E402

from src.engine import load_checkpoint  # noqa: E402
from src.plots import attention_figure  # noqa: E402

ROOT = Path(__file__).resolve().parent
MODELS = {
    "Telugu satakam poems": ROOT / "models" / "telugu_best.pt",
    "Tiny Shakespeare": ROOT / "models" / "shakespeare_best.pt",
}
LOADED = {name: load_checkpoint(path) for name, path in MODELS.items() if path.exists()}
torch.set_num_threads(2)


def generate(corpus, prompt, length, temperature, top_k, seed):
    model, tok, info = LOADED[corpus]
    ids = tok.encode(prompt, skip_unknown=True) or tok.encode("\n")
    idx = torch.tensor([ids])
    g = torch.Generator().manual_seed(int(seed))
    out = model.generate(idx, int(length), temperature=float(temperature),
                         top_k=int(top_k) if top_k else None, generator=g)
    text = tok.decode(out[0].tolist())
    skipped = len(prompt) - len(ids) if prompt else 0
    note = (f"{info.get('params', 0):,}-parameter model, validation loss {info.get('best_val_loss')} nats/char."
            + (f" {skipped} character(s) of your prompt are not in this model's vocabulary and were skipped." if skipped > 0 else ""))
    tail = out[:, -min(40, out.shape[1], model.config.block_size):]
    model(tail)   # one more forward pass so the stored attention weights match these characters
    layer, head = line_head(model, tok, tail[0])
    fig = attention_figure(model, tok, tail[0].tolist(), layer=layer, head=head)
    return text, note, fig


def line_head(model, tok, ids):
    """The head that puts the most weight on line breaks and spaces: the most readable one to plot."""
    marks = torch.zeros(len(ids))
    for ch in ("\n", " "):
        if ch in tok.stoi:
            marks += (ids == tok.stoi[ch]).float()
    best, best_score = (len(model.blocks) - 1, 0), -1.0
    for li, w in enumerate(model.attention_maps()):     # w: (n_head, T, T)
        scores = (w * marks).sum(-1).mean(-1)
        hi = int(scores.argmax())
        if scores[hi] > best_score:
            best, best_score = (li, hi), float(scores[hi])
    return best


with gr.Blocks(title="Tiny GPT from scratch: Telugu poetry") as demo:
    gr.Markdown(
        "# Tiny GPT from scratch\n"
        "A character-level transformer written by hand in PyTorch and trained on CPU on 11 classical Telugu "
        "satakams (Vemana, Sumati, Bhaskara, Pothana and more). It has never seen a dictionary: everything it "
        "writes comes from predicting the next Unicode character. "
        "[Code and write-up](https://github.com/RupeshReddy672/tiny-gpt-telugu)")
    with gr.Row():
        with gr.Column():
            corpus = gr.Radio(list(LOADED), value=next(iter(LOADED)), label="Model")
            prompt = gr.Textbox(value="ఉప్పు కప్పురంబు", label="Start of the poem", lines=2)
            length = gr.Slider(50, 600, value=300, step=10, label="Characters to generate")
            temperature = gr.Slider(0.1, 1.5, value=0.8, step=0.05,
                                    label="Temperature (low = safe and repetitive, high = creative and noisy)")
            top_k = gr.Slider(0, 60, value=20, step=1, label="Top-k (0 = off)")
            seed = gr.Number(value=42, label="Random seed", precision=0)
            btn = gr.Button("Generate", variant="primary")
        with gr.Column():
            output = gr.Textbox(label="Generated text", lines=14)
            note = gr.Markdown()
            plot = gr.Plot(label="Attention over the last 40 characters (the head that watches line breaks and spaces most)")
    gr.Examples([["Telugu satakam poems", "విశ్వదాభిరామ"], ["Telugu satakam poems", "సుమతీ"],
                 ["Tiny Shakespeare", "ROMEO:\n"]], [corpus, prompt])
    btn.click(generate, [corpus, prompt, length, temperature, top_k, seed], [output, note, plot])

if __name__ == "__main__":
    demo.launch()
