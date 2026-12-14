"""Ablation and cost analysis on DEV data only (the frozen test split is never opened here).

1. Ablation: baseline configuration versus final configuration, each with spelling normalisation
   off and on, for the selected system and the no-embedding fallback, overall and per category.
2. Cost curve: wrong answers, clarification requests on answerable questions and total cost as the
   answer threshold moves, for several cost ratios (docs/figures/abstention_cost_curve.png).

Writes reports/dev_ablation.json. Every number about the dev ablation in the docs comes from it.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from supportdesk.engine import SupportDeskEngine, Thresholds  # noqa: E402
from supportdesk.evaluate import EVAL_DIR, compute_metrics, load_questions, metrics_by_category, run_system  # noqa: E402
from supportdesk.retrieval import SystemSpec  # noqa: E402

COST_RATIOS = [1.0, 2.0, 3.0]


def spec_and_thresholds(engine: SupportDeskEngine, cfg: dict, name: str) -> tuple[SystemSpec, Thresholds]:
    base = engine.systems[name]
    entry = cfg["systems"][name]
    return SystemSpec(name, dict(entry["weights"]), base.fusion, base.description, base.rrf_k), Thresholds(**entry["thresholds"])


def main() -> None:
    engine = SupportDeskEngine()
    cfg2 = json.loads((ROOT / "config" / "systems.json").read_text())
    cfg1 = json.loads((ROOT / "config" / "systems_baseline.json").read_text())
    dev = load_questions(EVAL_DIR / "dev.jsonl")
    probe = load_questions(EVAL_DIR / "dev_short_probe.jsonl")
    systems = [cfg2["selected_system"], cfg2["fallback_system"]]
    for extra in (cfg1["selected_system"], cfg1["fallback_system"]):
        if extra not in systems:
            systems.append(extra)
    systems = [s for s in systems if s in engine.available_systems()]
    variants = [("baseline_config", cfg1, False), ("baseline_config_plus_spelling", cfg1, True),
                ("final_config_without_spelling", cfg2, False), ("final_config", cfg2, True)]
    report: dict = {"generated_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "data": "data/eval/dev.jsonl and data/eval/dev_short_probe.jsonl only",
                    "variants": {v[0]: {"config": "config/systems_baseline.json" if v[1] is cfg1 else "config/systems.json",
                                        "spelling_normalisation": v[2]} for v in variants},
                    "systems": {}}
    keep_spelling = engine.spelling_enabled
    for name in systems:
        report["systems"][name] = {}
        for label, cfg, spelling in variants:
            engine.spelling_enabled = spelling
            spec, th = spec_and_thresholds(engine, cfg, name)
            recs = run_system(engine, spec, th, dev)
            precs = run_system(engine, spec, th, probe)
            report["systems"][name][label] = {
                "weights": spec.weights, "thresholds": asdict(th),
                "dev": {"overall": compute_metrics(recs), "by_category": metrics_by_category(recs),
                        "errors": [r for r in recs if not r["correct"]]},
                "short_probe": {"overall": compute_metrics(precs)},
            }
            o = report["systems"][name][label]["dev"]["overall"]
            print(f"{name:14s} {label:32s} dev acc={o['end_to_end_accuracy']:.3f} wrong answers="
                  f"{o['wrong_section_cited'] + o['answered_when_should_abstain']} abstained on answerable={o['abstained_when_should_answer']} "
                  f"probe acc={report['systems'][name][label]['short_probe']['overall']['end_to_end_accuracy']:.3f}")
    engine.spelling_enabled = keep_spelling

    # ---- cost curve for the selected system (final configuration, dev questions only)
    name = cfg2["selected_system"]
    if name in engine.available_systems():
        spec, th = spec_and_thresholds(engine, cfg2, name)
        grid = [round(float(x), 3) for x in np.arange(0.10, 0.701, 0.02)]
        curve = []
        for ms in grid:
            # move the long-question threshold; the short-question bar never drops below it
            short = None if th.short_min_score is None else max(th.short_min_score, ms)
            m = compute_metrics(run_system(engine, spec, replace(th, min_score=ms, short_min_score=short), dev))
            curve.append({"min_score": ms, "wrong_answers": m["wrong_section_cited"] + m["answered_when_should_abstain"],
                          "abstained_when_should_answer": m["abstained_when_should_answer"],
                          "end_to_end_accuracy": m["end_to_end_accuracy"]})
        best = {str(r): min(curve, key=lambda c: (r * c["wrong_answers"] + c["abstained_when_should_answer"], c["min_score"]))["min_score"]
                for r in COST_RATIOS}
        report["cost_curve"] = {"system": name, "chosen_min_score": th.min_score, "other_thresholds": asdict(th),
                                "lowest_cost_min_score_by_ratio": best, "points": curve}
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        xs = [c["min_score"] for c in curve]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].plot(xs, [c["wrong_answers"] for c in curve], marker="o", ms=3, label="wrong answers")
        axes[0].plot(xs, [c["abstained_when_should_answer"] for c in curve], marker="s", ms=3,
                     label="clarification asked on an answerable question")
        axes[0].axvline(th.min_score, color="grey", ls="--", label=f"chosen threshold {th.min_score}")
        axes[0].set_xlabel("answer threshold on the fused score (min_score)")
        axes[0].set_ylabel(f"questions (dev, n={len(dev)})")
        axes[0].set_title(f"{name}: the two kinds of error")
        axes[0].legend(fontsize=8)
        for r in COST_RATIOS:
            axes[1].plot(xs, [r * c["wrong_answers"] + c["abstained_when_should_answer"] for c in curve], marker="o", ms=3,
                         label=f"wrong answer costs {r:g}x a clarification")
        axes[1].axvline(th.min_score, color="grey", ls="--")
        axes[1].set_xlabel("answer threshold on the fused score (min_score)")
        axes[1].set_ylabel("total cost on dev")
        axes[1].set_title("Cost for three cost ratios (2x is the one used)")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        out = ROOT / "docs" / "figures" / "abstention_cost_curve.png"
        fig.savefig(out, dpi=130)
        print(f"wrote {out.relative_to(ROOT)}")
    (ROOT / "reports" / "dev_ablation.json").write_text(json.dumps(report, indent=2) + "\n")
    print("wrote reports/dev_ablation.json")


if __name__ == "__main__":
    main()
