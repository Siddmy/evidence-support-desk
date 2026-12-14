"""Tune fusion weights and decision thresholds on DEV data only, then write config/systems.json.

The frozen test split is never read here. Data used:
  * data/eval/dev.jsonl             - the 75 dev questions (all thresholds and weights);
  * data/eval/dev_short_probe.jsonl - 26 extra two-content-word questions written for tuning, used
                                      only for the "short question" thresholds, because dev alone
                                      has too few short answerable questions to set them.

Objective: expected cost, not plain accuracy. A wrong answer (a citation of the wrong section, or
any answer to a question that should get a clarification) costs COST_WRONG_ANSWER; a clarification
request on an answerable question costs COST_ABSTAIN. Wrong answers are counted as twice as bad as
an unnecessary clarification because the agent would act on a wrong answer.

Every choice is also scored by repeated 5-fold cross-validation inside the tuning data (thresholds
fitted on four folds, scored on the fifth), which shows how optimistic the full-fit number is.
Fusion weights are chosen by cross-validated cost.
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from supportdesk.engine import SHORT_QUESTION_TERMS, SupportDeskEngine, Thresholds  # noqa: E402
from supportdesk.evaluate import EVAL_DIR, component_cache, compute_metrics, load_questions, run_system  # noqa: E402
from supportdesk.retrieval import SystemSpec  # noqa: E402
from supportdesk.tracking import log_run  # noqa: E402

COST_WRONG_ANSWER = 2.0
COST_ABSTAIN = 1.0
MIN_SCORES = [round(float(x), 3) for x in np.arange(0.04, 0.62, 0.02)]
MIN_MARGINS = [0.0, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.12, 0.15]
SHORT_MIN_SCORES = [round(float(x), 3) for x in np.arange(0.30, 0.72, 0.02)]
SHORT_MIN_MARGINS = [round(float(x), 3) for x in np.arange(0.04, 0.42, 0.02)]
STALE_DELTAS = [0.0, 0.01, 0.02, 0.05]
MIN_TERMS = [3, 2, 1]  # 3 = never answer a short question (behaviour of the baseline configuration)
CV_REPEATS, CV_FOLDS, CV_SEED = 5, 5, 20261214


def simplex(names: list[str], step: float = 0.2) -> list[dict[str, float]]:
    ticks = [round(i * step, 2) for i in range(1, int(1 / step))]
    out = []
    for combo in itertools.product(ticks, repeat=len(names) - 1):
        last = round(1 - sum(combo), 2)
        if last >= step - 1e-9:
            out.append(dict(zip(names, list(combo) + [last])))
    return out


WEIGHT_GRIDS = {
    "hybrid_tfidf": [{"tfidf_word": round(float(w), 1), "tfidf_char": round(float(1 - w), 1)} for w in np.arange(0.2, 0.81, 0.1)],
    "hybrid_rrf": [{"bm25": round(w, 1), "tfidf_char": round(1 - w, 1)} for w in (0.3, 0.5, 0.7)],
    "hybrid_lsa": simplex(["tfidf_word", "tfidf_char", "lsa"]),
    "hybrid_embed": simplex(["bm25", "tfidf_char", "embed"]),
}


@dataclass
class Table:
    """Per-question quantities the answer/abstain rule depends on (one decide() pass, no thresholds)."""

    top: np.ndarray
    margin: np.ndarray
    n_terms: np.ndarray
    cite_ok: np.ndarray  # would the cited section be an expected one, if the engine answered
    abstain: np.ndarray  # the label says the engine should ask for clarification
    can_answer: np.ndarray  # the engine has a section to answer from
    is_dev: np.ndarray  # False for the short-question probe rows

    def take(self, idx: np.ndarray) -> Table:
        return Table(*(getattr(self, f)[idx] for f in self.__dataclass_fields__))


def build_table(engine, spec, stale_delta, questions, cache, is_dev) -> Table:
    base = Thresholds(min_score=0.0, min_margin=-1.0, stale_delta=stale_delta, min_terms=1)
    recs = run_system(engine, spec, base, questions, cache)
    return Table(
        top=np.array([r["top_score"] for r in recs]),
        margin=np.array([r["margin"] for r in recs]),
        n_terms=np.array([r["n_terms"] for r in recs]),
        cite_ok=np.array([r["cited"] in set(r["expected_sections"]) for r in recs]),
        abstain=np.array([r["expect_abstain"] for r in recs]),
        can_answer=np.array([r["outcome"] == "answer" for r in recs]),
        is_dev=np.array(is_dev),
    )


def question_cost(t: Table, answered: np.ndarray) -> np.ndarray:
    wrong = answered & (t.abstain | ~t.cite_ok)
    missed = ~answered & ~t.abstain
    return COST_WRONG_ANSWER * wrong + COST_ABSTAIN * missed


def answered_mask(t: Table, th: Thresholds) -> np.ndarray:
    """The engine's rule, vectorised (must match SupportDeskEngine.decide)."""
    short = t.n_terms < SHORT_QUESTION_TERMS
    s_score = th.min_score if th.short_min_score is None else th.short_min_score
    s_margin = th.min_margin if th.short_min_margin is None else th.short_min_margin
    ok = (t.top >= th.min_score) & (t.margin >= th.min_margin) & (t.n_terms >= th.min_terms) & t.can_answer
    return ok & (~short | ((t.top >= s_score) & (t.margin >= s_margin)))


def _fit_grid(t: Table, scores: list[float], margins: list[float]) -> tuple[float, float, float, int]:
    """Lowest-cost (score, margin) cut-off on the rows of ``t``; ties go to the centre of the tied region."""
    if len(t.top) == 0:
        return scores[0], margins[0], 0.0, len(scores) * len(margins)
    wrong = (t.abstain | ~t.cite_ok) & t.can_answer
    cells = []
    for ms in scores:
        for mm in margins:
            answered = (t.top >= ms) & (t.margin >= mm) & t.can_answer
            cost = COST_WRONG_ANSWER * (answered & wrong).sum() + COST_ABSTAIN * (~answered & ~t.abstain).sum()
            cells.append((float(cost), ms, mm))
    best = min(c[0] for c in cells)
    region = [(ms, mm) for cost, ms, mm in cells if cost == best]
    cms, cmm = np.mean([r[0] for r in region]), np.mean([r[1] for r in region])
    s_span, m_span = (scores[-1] - scores[0]) or 1.0, (margins[-1] - margins[0]) or 1.0
    ms, mm = min(region, key=lambda r: ((r[0] - cms) / s_span) ** 2 + ((r[1] - cmm) / m_span) ** 2)
    return ms, mm, best, len(region)


def fit_thresholds(t: Table, stale_delta: float) -> tuple[Thresholds, int]:
    """Fit the long-question cut-offs, then the short-question tier; returns thresholds and the plateau size."""
    long = t.take(np.flatnonzero(t.n_terms >= SHORT_QUESTION_TERMS))
    ms, mm, _, plateau = _fit_grid(long, MIN_SCORES, MIN_MARGINS)
    best: tuple[float, Thresholds] | None = None
    for min_terms in MIN_TERMS:  # most conservative first; a less conservative setting must be strictly better
        if min_terms >= SHORT_QUESTION_TERMS:
            th = Thresholds(ms, mm, stale_delta, min_terms)
        else:
            short = t.take(np.flatnonzero((t.n_terms < SHORT_QUESTION_TERMS) & (t.n_terms >= min_terms)))
            sms, smm, _, _ = _fit_grid(short, [s for s in SHORT_MIN_SCORES if s >= ms], [m for m in SHORT_MIN_MARGINS if m >= mm])
            th = Thresholds(ms, mm, stale_delta, min_terms, sms, smm)
        cost = float(question_cost(t, answered_mask(t, th)).sum())
        if best is None or cost < best[0] - 1e-9:
            best = (cost, th)
    assert best is not None
    return best[1], plateau


def cross_validate(t: Table, stale_delta: float) -> dict:
    """Repeated stratified K-fold: thresholds fitted on the training folds, scored on the held-out fold."""
    rng = np.random.default_rng(CV_SEED)
    strata = t.cite_ok.astype(int) * 2 + (t.n_terms < SHORT_QUESTION_TERMS).astype(int)
    costs, dev_correct, dev_wrong = [], [], []
    for _ in range(CV_REPEATS):
        fold = np.empty(len(t.top), dtype=int)
        for s in np.unique(strata):
            idx = rng.permutation(np.flatnonzero(strata == s))
            fold[idx] = np.arange(len(idx)) % CV_FOLDS
        answered = np.zeros(len(t.top), dtype=bool)
        for k in range(CV_FOLDS):
            th, _ = fit_thresholds(t.take(np.flatnonzero(fold != k)), stale_delta)
            held = np.flatnonzero(fold == k)
            answered[held] = answered_mask(t.take(held), th)
        correct = np.where(t.abstain, ~answered, answered & t.cite_ok)
        costs.append(float(question_cost(t, answered).sum()))
        dev_correct.append(int(correct[t.is_dev].sum()))
        dev_wrong.append(int((answered & (t.abstain | ~t.cite_ok))[t.is_dev].sum()))
    n_dev = int(t.is_dev.sum())
    return {"cv_cost": round(float(np.mean(costs)), 2), "cv_dev_accuracy": round(float(np.mean(dev_correct)) / n_dev, 4),
            "cv_dev_wrong_answers": round(float(np.mean(dev_wrong)), 2)}


def main() -> None:
    t0 = time.time()
    engine = SupportDeskEngine(config_path=ROOT / "config" / "does-not-exist.json")  # start from defaults
    dev = load_questions(EVAL_DIR / "dev.jsonl")
    probe = load_questions(EVAL_DIR / "dev_short_probe.jsonl")
    questions = dev + probe
    is_dev = [True] * len(dev) + [False] * len(probe)
    available = engine.available_systems()
    comps = sorted({c for n in available for c in engine.systems[n].weights})
    cache_all = component_cache(engine, questions, comps)
    out = {"tuned_on": ["data/eval/dev.jsonl", "data/eval/dev_short_probe.jsonl"],
           "n_dev_questions": len(dev), "n_short_probe_questions": len(probe),
           "objective": "expected cost", "cost": {"wrong_answer": COST_WRONG_ANSWER, "abstain_on_answerable": COST_ABSTAIN},
           "cross_validation": f"{CV_REPEATS} x {CV_FOLDS}-fold, stratified, seed {CV_SEED}",
           "spelling_normalisation": engine.spelling_enabled,
           "grid": {"min_score": MIN_SCORES, "min_margin": MIN_MARGINS, "short_min_score": SHORT_MIN_SCORES,
                    "short_min_margin": SHORT_MIN_MARGINS, "stale_delta": STALE_DELTAS, "min_terms": MIN_TERMS},
           "systems": {}}
    for name in available:
        base = engine.systems[name]
        best = None
        for weights in WEIGHT_GRIDS.get(name, [base.weights]):
            spec = SystemSpec(name, dict(weights), base.fusion, base.description, base.rrf_k)
            cache = [{c: row[c] for c in weights} for row in cache_all]
            fits = []
            for sd in STALE_DELTAS:  # smallest stale_delta wins ties
                table = build_table(engine, spec, sd, questions, cache, is_dev)
                th, plateau = fit_thresholds(table, sd)
                fits.append((float(question_cost(table, answered_mask(table, th)).sum()), sd, th, plateau, table))
            cost, sd, th, plateau, table = min(fits, key=lambda f: (f[0], f[1]))
            cv = cross_validate(table, sd)
            key = (cv["cv_cost"], cost)
            if best is None or key < best[0]:
                best = (key, spec, th, plateau, cv, cost)
        _, spec, th, plateau, cv, cost = best
        cache = [{c: row[c] for c in spec.weights} for row in cache_all]
        m = compute_metrics(run_system(engine, spec, th, dev, cache[: len(dev)]))
        mp = compute_metrics(run_system(engine, spec, th, probe, cache[len(dev):]))
        out["systems"][name] = {"weights": spec.weights, "fusion": spec.fusion, "thresholds": asdict(th),
                                "dev_end_to_end_accuracy": m["end_to_end_accuracy"], "dev_recall_at_3": m["recall_at_3"],
                                "dev_mrr": m["mrr"], "dev_wrong_answers": m["wrong_section_cited"] + m["answered_when_should_abstain"],
                                "dev_abstained_when_should_answer": m["abstained_when_should_answer"],
                                "short_probe_end_to_end_accuracy": mp["end_to_end_accuracy"],
                                "fit_cost_dev_plus_probe": cost, **cv,
                                "tied_threshold_settings": plateau, "weight_settings_tried": len(WEIGHT_GRIDS.get(name, [1]))}
        log_run("tune", {"system": name, **{f"w_{k}": v for k, v in spec.weights.items()},
                         **{k: v for k, v in asdict(th).items() if v is not None}},
                {"dev_end_to_end_accuracy": m["end_to_end_accuracy"], "dev_recall_at_3": m["recall_at_3"], "dev_mrr": m["mrr"],
                 "cv_dev_accuracy": cv["cv_dev_accuracy"], "cv_cost": cv["cv_cost"]})
        print(f"{name:14s} dev acc={m['end_to_end_accuracy']:.3f} cv dev acc={cv['cv_dev_accuracy']:.3f} cv cost={cv['cv_cost']:.1f} "
              f"probe acc={mp['end_to_end_accuracy']:.3f} weights={spec.weights} th={asdict(th)}")

    # Selection rule (dev only): lowest cross-validated cost; systems within one wrong answer's cost of the
    # best are treated as tied, and among them a system that does not need the optional embedding model wins.
    ranked = sorted(out["systems"].items(), key=lambda kv: kv[1]["cv_cost"])
    near = [n for n, v in ranked if v["cv_cost"] - ranked[0][1]["cv_cost"] <= COST_WRONG_ANSWER + 1e-9]
    light = [n for n in near if "embed" not in engine.systems[n].weights]
    selected = (light or near)[0]
    out["selected_system"] = selected
    no_embed = [n for n, _ in ranked if "embed" not in engine.systems[n].weights]
    out["fallback_system"] = no_embed[0]  # used automatically when the embedding model is not installed
    out["selection_rule"] = ("lowest cross-validated cost on the tuning data; systems within the cost of one wrong answer of the "
                             "best are treated as tied and a system without the optional embedding model is preferred among them")
    out["dev_best_system"] = ranked[0][0]
    (ROOT / "config").mkdir(exist_ok=True)
    (ROOT / "config" / "systems.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"selected: {selected} (lowest cv cost: {ranked[0][0]}); wrote config/systems.json in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
