"""Offline evaluation: per-system and per-category metrics, bootstrap intervals, threshold application."""
from __future__ import annotations

import json
import random
from collections.abc import Iterable
from pathlib import Path
from typing import Optional

import numpy as np

from .engine import SupportDeskEngine, Thresholds, detect_region, term_set
from .retrieval import SystemSpec

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "data" / "eval"


def load_questions(path: Path | str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def component_cache(engine: SupportDeskEngine, questions: list[dict], components: Iterable[str]) -> list[dict]:
    """Score every question once per component so that fusion weights and thresholds can be swept cheaply."""
    cache = []
    for q in questions:
        text, _ = engine.normalise(q["question"])
        cache.append({c: engine.index.component(c).score(text) for c in components})
    return cache


def run_system(
    engine: SupportDeskEngine,
    spec: SystemSpec,
    th: Thresholds,
    questions: list[dict],
    cache: Optional[list[dict]] = None,
) -> list[dict]:
    """Run the retrieval + decision path for each question and return one flat record per question."""
    records = []
    for k, q in enumerate(questions):
        text, corrections = engine.normalise(q["question"])  # same path as SupportDeskEngine.ask()
        comps = cache[k] if cache is not None else engine.index.component_scores(spec, text)
        scores = engine.index.fuse(spec, comps)
        d = engine.decide(scores, th, detect_region(text), term_set(text))
        ranked = [engine.records[i].section_id for i in d.ranking]
        expected = set(q["expected_sections"])
        rank = next((n + 1 for n, s in enumerate(ranked) if s in expected), None)
        cited = engine.records[d.target].section_id if d.outcome == "answer" else None
        records.append({
            "id": q["id"], "category": q["category"], "question": q["question"],
            "expected_sections": q["expected_sections"], "expect_abstain": q["expect_abstain"],
            "expect_retired_notice": q.get("expect_retired_notice", False),
            "outcome": d.outcome, "reason": d.reason, "cited": cited, "top3": ranked[:3],
            "rank_of_expected": rank, "top_score": float(d.top_score), "margin": float(d.margin),  # unrounded: tuning compares them to cut-offs
            "n_terms": sum(1 for t in term_set(text) if " " not in t),
            "retired_notice": d.stale_from is not None,
            "searched_as": text if corrections else None,
            "top1_is_expected": bool(ranked) and ranked[0] in expected,
            "correct": (d.outcome == "clarification") if q["expect_abstain"] else (cited in expected),
        })
    return records


def _mean(xs: list[float]) -> Optional[float]:
    return round(float(np.mean(xs)), 4) if xs else None


def compute_metrics(records: list[dict]) -> dict:
    ans = [r for r in records if not r["expect_abstain"]]
    abst = [r for r in records if r["expect_abstain"]]
    answered = [r for r in ans if r["outcome"] == "answer"]
    stale = [r for r in ans if r["expect_retired_notice"]]
    return {
        "n": len(records),
        "n_answerable": len(ans),
        "n_should_abstain": len(abst),
        "recall_at_3": _mean([1.0 if (r["rank_of_expected"] or 99) <= 3 else 0.0 for r in ans]),
        "mrr": _mean([1.0 / r["rank_of_expected"] if r["rank_of_expected"] else 0.0 for r in ans]),
        "citation_correct": _mean([1.0 if r["correct"] else 0.0 for r in ans]),
        "citation_precision_when_answered": _mean([1.0 if r["correct"] else 0.0 for r in answered]),
        "abstained_when_should_answer": sum(r["outcome"] != "answer" for r in ans),
        # of those abstentions, the ones where the top-ranked section was the expected one (truly unnecessary)
        "unnecessary_abstentions": sum(r["outcome"] != "answer" and r.get("top1_is_expected", False) for r in ans),
        "wrong_section_cited": sum(r["outcome"] == "answer" and not r["correct"] for r in ans),
        "answered_when_should_abstain": sum(r["outcome"] == "answer" for r in abst),
        "false_abstain_rate": _mean([1.0 if r["outcome"] != "answer" else 0.0 for r in ans]),
        "false_answer_rate": _mean([1.0 if r["outcome"] == "answer" else 0.0 for r in abst]),
        "end_to_end_accuracy": _mean([1.0 if r["correct"] else 0.0 for r in records]),
        "retired_notice_recall": _mean([1.0 if r["retired_notice"] else 0.0 for r in stale]),
        "retired_notice_false_alarms": sum(r["retired_notice"] for r in records if not r["expect_retired_notice"]),
    }


def metrics_by_category(records: list[dict]) -> dict[str, dict]:
    cats = sorted({r["category"] for r in records})
    return {c: compute_metrics([r for r in records if r["category"] == c]) for c in cats}


def bootstrap_ci(records: list[dict], metric: str, n_boot: int = 1000, seed: int = 7) -> Optional[list[float]]:
    """Percentile 95% interval over question resamples. The set is small, so intervals are wide."""
    rng = random.Random(seed)
    vals = []
    n = len(records)
    for _ in range(n_boot):
        sample = [records[rng.randrange(n)] for _ in range(n)]
        v = compute_metrics(sample)[metric]
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def measure_latency(engine: SupportDeskEngine, system: str, questions: list[dict], repeats: int = 3) -> dict:
    """Wall-clock latency of the full ask() path, with and without per-term explanations."""
    for q in questions[:3]:  # warm-up
        engine.ask(q["question"], system=system)
    out = {}
    for label, explain in (("", True), ("no_explain_", False)):
        times = []
        for _ in range(repeats):
            for q in questions:
                engine.index.clear_query_caches()  # every timed call pays for encoding its query
                times.append(engine.ask(q["question"], system=system, explain=explain)["latency_ms"])
        out[f"{label}p50_ms"] = round(float(np.percentile(times, 50)), 2)
        out[f"{label}p95_ms"] = round(float(np.percentile(times, 95)), 2)
        out[f"{label}mean_ms"] = round(float(np.mean(times)), 2)
        out["calls"] = len(times)
    return out
