"""Evaluate every available system on the dev data and on the frozen test split.

Writes reports/metrics.json (the single source for every test number quoted in the docs) and logs
each system as a tracked run. Thresholds and weights come from config/systems.json (tuned on dev only).

Every full run looks at the frozen test split, so each one is appended to
reports/test_evaluation_log.jsonl: the log shows how many times the test split has been used.
While developing, use ``--dev-only``: it writes reports/dev_metrics.json and never opens the test file.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from supportdesk.engine import SupportDeskEngine  # noqa: E402
from supportdesk.evaluate import EVAL_DIR, bootstrap_ci, component_cache, compute_metrics, load_questions, measure_latency, metrics_by_category, run_system  # noqa: E402
from supportdesk.tracking import log_run, mlflow_available  # noqa: E402

TEST_LOG = ROOT / "reports" / "test_evaluation_log.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dev-only", action="store_true", help="evaluate dev data only; the frozen test split is not opened")
    args = parser.parse_args()
    t0 = time.time()
    engine = SupportDeskEngine()
    if "tuned" not in engine.config_source:
        sys.exit("config/systems.json not found: run scripts/tune.py first")
    splits = {"dev": load_questions(EVAL_DIR / "dev.jsonl"), "short_probe": load_questions(EVAL_DIR / "dev_short_probe.jsonl")}
    if not args.dev_only:
        splits["test"] = load_questions(EVAL_DIR / "test_frozen.jsonl")
    config_sha = hashlib.sha256((ROOT / "config" / "systems.json").read_bytes()).hexdigest()
    earlier = [json.loads(line) for line in TEST_LOG.read_text().splitlines() if line.strip()] if TEST_LOG.exists() else []
    available = engine.available_systems()
    comps = sorted({c for n in available for c in engine.systems[n].weights})
    report = {
        "generated_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "machine": {"python": platform.python_version(), "platform": platform.platform(), "note":
                    "latency measured in-process on a shared 4-CPU virtual machine while other jobs were running"},
        "test_sha256": None if args.dev_only else hashlib.sha256((EVAL_DIR / "test_frozen.jsonl").read_bytes()).hexdigest(),
        "config_sha256": config_sha,
        "spelling_normalisation": engine.spelling_enabled,
        "selected_system": engine.default_system,
        "systems_available": available,
        "systems_unavailable": {n: "optional embedding model not installed" for n in engine.systems if n not in available},
        "tracking": "mlflow file store (./mlruns) + experiments/runs.jsonl" if mlflow_available() else "experiments/runs.jsonl (JSON log)",
        "corpus": engine.summary,
        "systems": {},
    }
    for split, questions in splits.items():
        cache_all = component_cache(engine, questions, comps)
        for name in available:
            spec, th = engine.systems[name], engine.thresholds[name]
            recs = run_system(engine, spec, th, questions, [{c: row[c] for c in spec.weights} for row in cache_all])
            entry = report["systems"].setdefault(name, {"description": spec.description, "weights": spec.weights,
                                                         "fusion": spec.fusion, "thresholds": asdict(th)})
            entry[split] = {"overall": compute_metrics(recs), "by_category": metrics_by_category(recs),
                            "errors": [r for r in recs if not r["correct"]]}
            if split == "test":
                entry["test"]["ci95"] = {m: bootstrap_ci(recs, m) for m in ("end_to_end_accuracy", "recall_at_3", "mrr", "citation_correct")}
                entry["latency"] = measure_latency(engine, name, questions, repeats=3)
                log_run("evaluate", {"system": name, "split": "test_frozen", **{f"w_{k}": v for k, v in spec.weights.items()}, **asdict(th)},
                        {**{k: v for k, v in entry["test"]["overall"].items()}, "latency_p50_ms": entry["latency"]["p50_ms"],
                         "latency_p95_ms": entry["latency"]["p95_ms"]})
            if name == engine.default_system:
                entry[f"{split}_records"] = recs
    (ROOT / "reports").mkdir(exist_ok=True)
    if args.dev_only:
        (ROOT / "reports" / "dev_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"{'system':14s} {'acc':>6s} {'R@3':>6s} {'MRR':>6s} {'cite':>6s} {'f.ans':>5s} {'f.abs':>5s} {'probe':>6s}   (dev, {len(splits['dev'])} questions)")
        for name in available:
            o = report["systems"][name]["dev"]["overall"]
            print(f"{name:14s} {o['end_to_end_accuracy']:6.3f} {o['recall_at_3']:6.3f} {o['mrr']:6.3f} {o['citation_correct']:6.3f} "
                  f"{o['answered_when_should_abstain']:5d} {o['abstained_when_should_answer']:5d} "
                  f"{report['systems'][name]['short_probe']['overall']['end_to_end_accuracy']:6.3f}")
        print(f"selected system: {engine.default_system}; wrote reports/dev_metrics.json in {time.time() - t0:.1f}s (test split not opened)")
        return
    sel_overall = report["systems"][engine.default_system]["test"]["overall"]
    entry = {"time_utc": report["generated_utc"], "config_sha256": config_sha, "selected_system": engine.default_system,
             "test_end_to_end_accuracy": sel_overall["end_to_end_accuracy"], "look_number": len(earlier) + 1}
    report["test_evaluation_number"] = entry["look_number"]
    report["evaluation_note"] = (f"evaluation number {entry['look_number']} on this frozen test split"
                                 + ("" if entry["look_number"] == 1 else " (earlier results are in reports/test_evaluation_log.jsonl)"))
    with TEST_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{'system':14s} {'acc':>6s} {'R@3':>6s} {'MRR':>6s} {'cite':>6s} {'f.ans':>5s} {'f.abs':>5s} {'p50ms':>7s} {'p95ms':>7s}   (frozen test)")
    for name in available:
        o, lat = report["systems"][name]["test"]["overall"], report["systems"][name]["latency"]
        print(f"{name:14s} {o['end_to_end_accuracy']:6.3f} {o['recall_at_3']:6.3f} {o['mrr']:6.3f} {o['citation_correct']:6.3f} "
              f"{o['answered_when_should_abstain']:5d} {o['abstained_when_should_answer']:5d} {lat['p50_ms']:7.2f} {lat['p95_ms']:7.2f}")
    print(f"selected system: {engine.default_system}; wrote reports/metrics.json in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
