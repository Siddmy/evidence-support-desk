"""Draw the current local architecture as PNG and SVG (docs/figures/architecture_local.*) with matplotlib."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"
BOXES = {
    "corpus": (0.3, 5.2, 2.6, 1.0, "Policy corpus\nYAML, versioned", "#e8eefc"),
    "validate": (3.5, 5.2, 2.6, 1.0, "Schema validation\n(pydantic)", "#e8eefc"),
    "resolve": (6.7, 5.2, 2.9, 1.0, "Conflict resolution\nstatus > date > authority", "#e8eefc"),
    "current": (10.2, 5.9, 2.6, 0.8, "Current sections", "#e3f5ee"),
    "filtered": (10.2, 4.7, 2.6, 0.8, "Filtered-out versions\n(kept, shown, never cited)", "#fde8e6"),
    "index": (6.7, 3.2, 2.9, 1.1, "Retrieval index\nBM25, word + char TF-IDF,\nLSA, optional embeddings", "#fff3d9"),
    "fusion": (6.7, 1.6, 2.9, 0.9, "Spelling normalisation,\nscore fusion (weighted / RRF)", "#fff3d9"),
    "decide": (10.2, 1.6, 2.6, 0.9, "Decision\nanswer / clarify / retired", "#fff3d9"),
    "answer": (10.2, 0.2, 2.6, 0.9, "Extractive answer\n+ exact citation", "#e3f5ee"),
    "api": (3.5, 1.6, 2.6, 0.9, "FastAPI\n/ask /policies /metrics", "#eceff5"),
    "ui": (0.3, 1.6, 2.6, 0.9, "Single-page UI\n(no CDN)", "#eceff5"),
    "eval": (0.3, 3.3, 2.6, 0.9, "Dev split: tuning\nFrozen test: metrics", "#eceff5"),
    "track": (3.5, 3.3, 2.6, 0.9, "Run tracking\nMLflow file store + JSONL", "#eceff5"),
}
ARROWS = [("corpus", "validate"), ("validate", "resolve"), ("resolve", "current"), ("resolve", "filtered"),
          ("current", "index"), ("filtered", "index"), ("index", "fusion"), ("fusion", "decide"), ("decide", "answer"),
          ("ui", "api"), ("api", "fusion"), ("eval", "track"), ("eval", "api")]


def edge_points(a, b):
    ax, ay, aw, ah = BOXES[a][:4]
    bx, by, bw, bh = BOXES[b][:4]
    ca, cb = (ax + aw / 2, ay + ah / 2), (bx + bw / 2, by + bh / 2)
    if abs(ca[0] - cb[0]) > abs(ca[1] - cb[1]):
        return ((ax + aw, ca[1]), (bx, cb[1])) if ca[0] < cb[0] else ((ax, ca[1]), (bx + bw, cb[1]))
    return ((ca[0], ay), (cb[0], by + bh)) if ca[1] > cb[1] else ((ca[0], ay + ah), (cb[0], by))


def main() -> None:
    fig, ax = plt.subplots(figsize=(13.5, 7))
    for x, y, w, h, label, color in BOXES.values():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=color, ec="#5d6b82", lw=1.1))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=9.5)
    for a, b in ARROWS:
        p, q = edge_points(a, b)
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, color="#1c2433", lw=1.1))
    ax.set_xlim(0, 13.2), ax.set_ylim(0, 7), ax.axis("off")
    ax.set_title("Evidence Support Desk - current local architecture (single process, in memory)", fontsize=12)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / "architecture_local.png", dpi=150)
    fig.savefig(OUT / "architecture_local.svg")
    print("wrote docs/figures/architecture_local.png and .svg")


if __name__ == "__main__":
    main()
