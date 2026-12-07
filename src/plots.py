"""Attention heatmaps. Uses the bundled Noto Sans Telugu font so Telugu labels render."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

FONT = Path(__file__).resolve().parents[1] / "assets" / "NotoSansTelugu.ttf"
if FONT.exists():
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams["font.family"] = ["DejaVu Sans", font_manager.FontProperties(fname=str(FONT)).get_name()]


def label(ch):
    """Make whitespace visible and give lone Telugu vowel signs a dotted circle to sit on."""
    if ch == "\n":
        return "⏎"
    if ch == " ":
        return "␣"
    if "ా" <= ch <= "ౖ" or ch in "ఁంః":
        return "◌" + ch
    return ch


def attention_figure(model, tok, ids, layer=-1, head=0, ax=None):
    """Heatmap of one head's weights from the most recent forward pass over `ids`."""
    w = model.attention_maps()[layer][head].cpu().numpy()
    labels = [label(c) for c in tok.decode(ids)]
    n = len(labels)
    w = w[-n:, -n:]
    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(min(12, 0.22 * n + 2), min(12, 0.22 * n + 2)))
    ax.imshow(w, cmap="Blues", vmin=0, vmax=max(w.max(), 1e-6))
    ax.set_xticks(range(n), labels, fontsize=8)
    ax.set_yticks(range(n), labels, fontsize=8)
    ax.set_xlabel("looks at (key)")
    ax.set_ylabel("predicting after (query)")
    ax.set_title(f"layer {layer % len(model.attention_maps()) + 1}, head {head + 1}")
    if created:
        fig.tight_layout()
        return fig
    return ax.figure
