"""Exploratory data analysis of the corpus and the labelled questions.

Saves figures to docs/figures and writes docs/EDA.md. Every number in EDA.md is computed here.
Score distributions and threshold curves use the DEV split only (the frozen test split is not explored).
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from supportdesk.engine import SupportDeskEngine, Thresholds  # noqa: E402
from supportdesk.evaluate import EVAL_DIR, load_questions, run_system  # noqa: E402
from supportdesk.text import analyze, raw_tokens  # noqa: E402

FIG = ROOT / "docs" / "figures"
BLUE, RED, GREY = "#1f4fd8", "#b3261e", "#8a94a6"


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    engine = SupportDeskEngine()
    recs = engine.records
    cur = [r for r in recs if r.is_current]
    fil = [r for r in recs if not r.is_current]
    out: list[str] = []

    # 1. section lengths ---------------------------------------------------------------------
    len_cur = np.array([len(raw_tokens(r.text)) for r in cur])
    len_fil = np.array([len(raw_tokens(r.text)) for r in fil])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = np.arange(0, max(len_cur.max(), len_fil.max()) + 8, 6)
    ax.hist(len_cur, bins=bins, color=BLUE, alpha=0.85, label=f"current sections (n={len(len_cur)})")
    ax.hist(len_fil, bins=bins, color=RED, alpha=0.7, label=f"filtered-out sections (n={len(len_fil)})")
    ax.set_xlabel("words per section"), ax.set_ylabel("sections"), ax.set_title("Section length"), ax.legend()
    fig.tight_layout(), fig.savefig(FIG / "section_lengths.png", dpi=140), plt.close(fig)
    s = engine.summary
    out += ["## 1. Corpus size and section length", "",
            f"- {s['documents']} versioned documents for {s['policies']} policies; {s['current_documents']} documents are current and authoritative, "
            f"{s['filtered_documents']} are filtered out ({', '.join(f'{k}: {v}' for k, v in s['filtered_by_reason'].items())}).",
            f"- {s['sections_current']} current sections and {s['sections_total'] - s['sections_current']} filtered-out sections.",
            f"- Current sections have a median of {int(np.median(len_cur))} words (min {len_cur.min()}, max {len_cur.max()}, mean {len_cur.mean():.1f}). "
            f"Filtered-out sections are shorter: median {int(np.median(len_fil))} words.",
            "- Finding: sections are short and of similar length, so BM25 length normalisation has little to do, and the "
            "filtered-out versions are shorter than the current ones on average.", "",
            "![Section length](figures/section_lengths.png)", ""]

    # 2. vocabulary overlap between policies ---------------------------------------------------
    pols = sorted({r.policy_id for r in cur if r.region == "GLOBAL"})
    vocab = {p: set() for p in pols}
    for r in cur:
        if r.region == "GLOBAL":
            vocab[r.policy_id] |= set(analyze(r.index_text))
    n = len(pols)
    jac = np.zeros((n, n))
    for i, a in enumerate(pols):
        for j, b in enumerate(pols):
            jac[i, j] = len(vocab[a] & vocab[b]) / len(vocab[a] | vocab[b])
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(jac, cmap="Blues", vmin=0, vmax=0.4)
    ax.set_xticks(range(n)), ax.set_yticks(range(n))
    labels = [p.replace("POL-", "") for p in pols]
    ax.set_xticklabels(labels, rotation=90, fontsize=6), ax.set_yticklabels(labels, fontsize=6)
    ax.set_title("Vocabulary overlap between current policies (Jaccard of stemmed words)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout(), fig.savefig(FIG / "vocabulary_overlap.png", dpi=140), plt.close(fig)
    off = jac[~np.eye(n, dtype=bool)]
    pairs = sorted(((jac[i, j], pols[i], pols[j]) for i in range(n) for j in range(i + 1, n)), reverse=True)[:5]
    titles = {r.policy_id: r.title for r in cur if r.region == "GLOBAL"}
    df = Counter(w for p in pols for w in vocab[p])
    common = [w for w, c in df.most_common(12)]
    out += ["## 2. Vocabulary overlap between policies", "",
            f"- Mean pairwise Jaccard overlap of stemmed vocabularies across {n} current global policies: {off.mean():.3f} (max {off.max():.3f}).",
            "- Most similar policy pairs: " + "; ".join(f"{a} ({titles[a]}) / {b} ({titles[b]}): {v:.2f}" for v, a, b in pairs) + ".",
            f"- Word stems that occur in the most policies: {', '.join(common)}.",
            "- Finding: the most widespread stems (listed above) carry little signal for telling policies apart, and the most "
            "similar pairs listed above are the natural places for wrong-section answers and ambiguity.", "",
            "![Vocabulary overlap](figures/vocabulary_overlap.png)", ""]

    # 3. question categories -------------------------------------------------------------------
    dev = load_questions(EVAL_DIR / "dev.jsonl")
    test = load_questions(EVAL_DIR / "test_frozen.jsonl")
    cats = sorted({q["category"] for q in dev + test})
    cd, ct = Counter(q["category"] for q in dev), Counter(q["category"] for q in test)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(cats))
    ax.bar(x - 0.2, [cd[c] for c in cats], 0.4, color=BLUE, label=f"dev (n={len(dev)})")
    ax.bar(x + 0.2, [ct[c] for c in cats], 0.4, color=GREY, label=f"frozen test (n={len(test)})")
    ax.set_xticks(x), ax.set_xticklabels(cats, rotation=20), ax.set_ylabel("questions"), ax.set_title("Question categories"), ax.legend()
    fig.tight_layout(), fig.savefig(FIG / "question_categories.png", dpi=140), plt.close(fig)
    qlen = [len(raw_tokens(q["question"])) for q in dev + test]
    n_abst = sum(q["expect_abstain"] for q in dev + test)
    out += ["## 3. Labelled questions", "",
            f"- {len(dev) + len(test)} questions: {len(dev)} dev, {len(test)} frozen test, stratified by category.",
            "- Category mix (dev / test): " + ", ".join(f"{c} {cd[c]}/{ct[c]}" for c in cats) + ".",
            f"- {n_abst} questions ({100 * n_abst / (len(dev) + len(test)):.0f}%) should get a clarification instead of an answer (ambiguous or no-answer).",
            f"- Questions have a median of {int(np.median(qlen))} words (min {min(qlen)}, max {max(qlen)}).",
            "- Finding: per-category test groups are small (the smallest has "
            f"{min(ct.values())} questions), so per-category numbers are indicative only.", "",
            "![Question categories](figures/question_categories.png)", ""]

    # 4 + 5. score distributions and threshold curves (dev only) -------------------------------
    name = engine.default_system
    th = engine.thresholds[name]
    base = run_system(engine, engine.systems[name], Thresholds(0.0, -1.0, th.stale_delta, 1), dev)
    top = np.array([r["top_score"] for r in base])
    margin = np.array([r["margin"] for r in base])
    abstain = np.array([r["expect_abstain"] for r in base])
    cite_ok = np.array([r["cited"] in set(r["expected_sections"]) for r in base])
    cat = np.array([r["category"] for r in base])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    bins = np.linspace(0, 1, 26)
    axes[0].hist(top[~abstain], bins=bins, color=BLUE, alpha=0.8, label="answerable")
    axes[0].hist(top[cat == "ambiguous"], bins=bins, color="#e0a100", alpha=0.8, label="ambiguous")
    axes[0].hist(top[cat == "no_answer"], bins=bins, color=RED, alpha=0.8, label="no answer")
    axes[0].axvline(th.min_score, color="k", ls="--", lw=1, label=f"min_score = {th.min_score}")
    axes[0].set_xlabel("top fused score"), axes[0].set_ylabel("dev questions"), axes[0].set_title(f"Top score ({name}, dev)"), axes[0].legend(fontsize=8)
    axes[1].hist(margin[~abstain], bins=np.linspace(-0.1, 0.6, 29), color=BLUE, alpha=0.8, label="answerable")
    axes[1].hist(margin[abstain], bins=np.linspace(-0.1, 0.6, 29), color=RED, alpha=0.7, label="should abstain")
    axes[1].axvline(th.min_margin, color="k", ls="--", lw=1, label=f"min_margin = {th.min_margin}")
    axes[1].set_xlabel("margin over runner-up policy"), axes[1].set_title("Margin (dev)"), axes[1].legend(fontsize=8)
    fig.tight_layout(), fig.savefig(FIG / "score_distributions.png", dpi=140), plt.close(fig)

    grid = np.round(np.arange(0.0, 0.81, 0.02), 2)
    acc, fa, fab = [], [], []
    for ms in grid:
        answered = (top >= ms) & (margin >= th.min_margin)
        acc.append(np.where(abstain, ~answered, answered & cite_ok).mean())
        fa.append((answered & abstain).sum() / max(1, abstain.sum()))
        fab.append((~answered & ~abstain).sum() / max(1, (~abstain).sum()))
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(grid, acc, color=BLUE, lw=2, label="end-to-end accuracy")
    ax.plot(grid, fa, color=RED, lw=1.5, label="answered when it should abstain (rate)")
    ax.plot(grid, fab, color=GREY, lw=1.5, label="abstained when it should answer (rate)")
    ax.axvline(th.min_score, color="k", ls="--", lw=1, label=f"tuned min_score = {th.min_score}")
    ax.set_xlabel("min_score threshold"), ax.set_ylim(0, 1.02), ax.set_title(f"Threshold curve ({name}, dev, word-count rule off)"), ax.legend(fontsize=8)
    fig.tight_layout(), fig.savefig(FIG / "threshold_curve.png", dpi=140), plt.close(fig)

    def med(mask):
        return f"{np.median(top[mask]):.3f}" if mask.any() else "n/a"

    n_overlap = int(((top >= th.min_score) & abstain).sum())
    out += [f"## 4. Score distributions and threshold curve (dev split, system `{name}`)", "",
            f"- Median top score: answerable {med(~abstain)}, ambiguous {med(cat == 'ambiguous')}, no-answer {med(cat == 'no_answer')}.",
            f"- No-answer questions separate well from answerable ones by score alone: the highest no-answer score is {top[cat == 'no_answer'].max():.3f}, "
            f"against the tuned min_score of {th.min_score}.",
            f"- Ambiguous questions do not: {int((top[cat == 'ambiguous'] >= th.min_score).sum())} of {int((cat == 'ambiguous').sum())} ambiguous dev questions score above min_score. "
            f"In total {n_overlap} should-abstain dev questions pass the score threshold, so the margin rule and the minimum-word rule "
            f"(min_terms = {th.min_terms}) have to catch them.",
            f"- Threshold curve: with the tuned margin and the word-count rule switched off, dev accuracy peaks at {max(acc):.3f} near min_score = {grid[int(np.argmax(acc))]}. "
            "Raising the threshold trades wrong answers for unnecessary clarifications.",
            "- Finding: on dev, a single score threshold rejects the off-topic questions but not most of the ambiguous ones.", "",
            "![Score distributions](figures/score_distributions.png)", "", "![Threshold curve](figures/threshold_curve.png)", ""]

    header = ["# Exploratory data analysis", "",
              "Generated by `scripts/eda.py`; every number below was computed by that script from the committed corpus and question files. "
              "Sections 1-3 describe the data; section 4 uses the dev split only.", ""]
    (ROOT / "docs" / "EDA.md").write_text("\n".join(header + out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
