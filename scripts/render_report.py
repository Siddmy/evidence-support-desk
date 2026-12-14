"""Render docs/RESULTS.md from reports/*.json and refresh the results block in README.md.

Keeps every number in the documentation tied to a run: nothing in the tables is typed by hand.
Inputs (all written by other scripts): reports/metrics.json (latest full evaluation),
reports/metrics_baseline.json (evaluation of the baseline configuration, kept for comparison), reports/dev_metrics.json,
reports/dev_ablation.json, reports/latency_dev.json, reports/test_evaluation_log.jsonl,
reports/public_benchmark*.json, reports/rejected_experiments.json.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def load(name: str) -> dict | None:
    path = REPORTS / name
    return json.loads(path.read_text()) if path.exists() else None


def pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def f3(x) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def wrong_answers(o: dict) -> int:
    """Answers that cite the wrong section plus answers to questions that should have been declined."""
    if "wrong_section_cited" in o:
        wrong_section = o["wrong_section_cited"]
    else:  # the baseline report did not store this count; it follows from the others
        wrong_section = o["n_answerable"] - o["abstained_when_should_answer"] - round((o["citation_correct"] or 0) * o["n_answerable"])
    return wrong_section + o["answered_when_should_abstain"]


def systems_table(rep: dict) -> list[str]:
    rows = ["| System | End-to-end accuracy | 95% CI | Recall@3 | MRR | Citation correct | Answered, should abstain | Abstained, should answer | p50 ms | p95 ms |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in rep["systems"].items():
        o, ci, lat = s["test"]["overall"], s["test"]["ci95"]["end_to_end_accuracy"], s["latency"]
        label = f"**{name}** (selected)" if name == rep["selected_system"] else name
        rows.append(f"| {label} | {pct(o['end_to_end_accuracy'])} | {pct(ci[0])} – {pct(ci[1])} | {pct(o['recall_at_3'])} | {f3(o['mrr'])} | "
                    f"{pct(o['citation_correct'])} | {o['answered_when_should_abstain']} of {o['n_should_abstain']} | "
                    f"{o['abstained_when_should_answer']} of {o['n_answerable']} | {lat['p50_ms']} | {lat['p95_ms']} |")
    return rows


def category_table(by_category: dict) -> list[str]:
    rows = ["| Category | Questions | End-to-end accuracy | Recall@3 | MRR | Citation correct | Answered, should abstain | Abstained, should answer |",
            "|---|---|---|---|---|---|---|---|"]
    for cat, m in by_category.items():
        rows.append(f"| {cat} | {m['n']} | {pct(m['end_to_end_accuracy'])} | {pct(m['recall_at_3'])} | {f3(m['mrr'])} | {pct(m['citation_correct'])} | "
                    f"{m['answered_when_should_abstain']} | {m['abstained_when_should_answer']} |")
    return rows


def side_by_side(before: dict, after: dict, with_latency: tuple[dict, dict] | None = None) -> list[str]:
    """Baseline next to final configuration for one system on one split: overall metrics."""
    b, a = before["overall"], after["overall"]
    rows = ["| Metric | Baseline | Final |", "|---|---|---|",
            f"| End-to-end accuracy | {pct(b['end_to_end_accuracy'])} | {pct(a['end_to_end_accuracy'])} |"]
    if "ci95" in before and "ci95" in after:
        cb, ca = before["ci95"]["end_to_end_accuracy"], after["ci95"]["end_to_end_accuracy"]
        rows.append(f"| 95% interval for accuracy | {pct(cb[0])} – {pct(cb[1])} | {pct(ca[0])} – {pct(ca[1])} |")
    rows += [f"| Recall@3 | {pct(b['recall_at_3'])} | {pct(a['recall_at_3'])} |",
             f"| MRR | {f3(b['mrr'])} | {f3(a['mrr'])} |",
             f"| Citation correct (answerable questions) | {pct(b['citation_correct'])} | {pct(a['citation_correct'])} |",
             f"| Citation correct when it answered | {pct(b['citation_precision_when_answered'])} | {pct(a['citation_precision_when_answered'])} |",
             f"| Answered, should have abstained | {b['answered_when_should_abstain']} of {b['n_should_abstain']} | {a['answered_when_should_abstain']} of {a['n_should_abstain']} |",
             f"| Abstained, should have answered | {b['abstained_when_should_answer']} of {b['n_answerable']} | {a['abstained_when_should_answer']} of {a['n_answerable']} |",
             f"| Wrong answers in total (wrong section or should have abstained) | {wrong_answers(b)} | {wrong_answers(a)} |",
             f"| Stale questions that got the retired-policy notice | {pct(b['retired_notice_recall'])} | {pct(a['retired_notice_recall'])} |"]
    if with_latency:
        lb, la = with_latency
        rows += [f"| Latency p50 / p95, with explanations (ms) | {lb['p50_ms']} / {lb['p95_ms']} | {la['p50_ms']} / {la['p95_ms']} |",
                 f"| Latency p50 / p95, without explanations (ms) | {lb.get('no_explain_p50_ms', 'n/a')} / {lb.get('no_explain_p95_ms', 'n/a')} | "
                 f"{la.get('no_explain_p50_ms', 'n/a')} / {la.get('no_explain_p95_ms', 'n/a')} |"]
    return rows


def category_side_by_side(before: dict, after: dict) -> list[str]:
    rows = ["| Category | Questions | Accuracy B | Accuracy F | Recall@3 B | Recall@3 F | MRR B | MRR F | Citation correct B | Citation correct F | "
            "Answered, should abstain B | F | Abstained, should answer B | F |", "|" + "---|" * 14]
    for cat, a in after.items():
        b = before.get(cat)
        if b is None:
            continue
        rows.append(f"| {cat} | {a['n']} | {pct(b['end_to_end_accuracy'])} | {pct(a['end_to_end_accuracy'])} | {pct(b['recall_at_3'])} | {pct(a['recall_at_3'])} | "
                    f"{f3(b['mrr'])} | {f3(a['mrr'])} | {pct(b['citation_correct'])} | {pct(a['citation_correct'])} | "
                    f"{b['answered_when_should_abstain']} | {a['answered_when_should_abstain']} | {b['abstained_when_should_answer']} | {a['abstained_when_should_answer']} |")
    return rows


def failure_table(errors: list[dict]) -> list[str]:
    rows = ["| ID | Category | Question | Expected | Got | Rank of expected | Top score | Margin |", "|---|---|---|---|---|---|---|---|"]
    for e in errors:
        exp = "clarification" if e["expect_abstain"] else " or ".join(e["expected_sections"])
        got = f"answer citing {e['cited']}" if e["outcome"] == "answer" else f"clarification ({e['reason']})"
        rows.append(f"| {e['id']} | {e['category']} | {e['question']} | {exp} | {got} | {e['rank_of_expected'] or 'n/a'} | {e['top_score']:.3f} | {e['margin']:.3f} |")
    return rows


def public_benchmark_section() -> list[str]:
    pb = load("public_benchmark.json")
    if pb is None:
        return ["## Public-data retrieval benchmark", "", "Not run yet (`make benchmark`).", ""]
    t, a = pb["task"], pb["cleaning_audit"]
    out = ["## Public-data retrieval benchmark (separate from the results above)", "",
           f"Dataset: `{pb['dataset']}` (CDLA-Sharing-1.0, see `data/PROVENANCE.md`). Raw file SHA256 `{pb['raw_sha256']}`.", "",
           f"- Cleaning audit: {a['rows_raw']} raw rows; {a['rows_after_dropping_empty_fields']} after dropping rows with empty fields; "
           f"{a['rows_after_dropping_duplicate_utterances']} after dropping duplicate utterances; {a['intents']} intents in {a['categories']} categories; "
           f"{a['rows_flagged_with_typos_Z']} utterances carry the dataset's typo flag.",
           f"- Task: {t['queries']} customer utterances ({t['queries_with_typo_flag']} with the typo flag) against {t['documents']} articles built from agent responses "
           f"({t['intents']} intents); {t['relevance']}.",
           f"- {pb['settings']}.", "",
           "| System | Recall@1 | Recall@3 | MRR | Recall@3, typo-flagged queries | Recall@3, other queries | Retrieval p50 ms |", "|---|---|---|---|---|---|---|"]
    for name, m in pb["systems"].items():
        if not m.get("available"):
            out.append(f"| {name} | not run (embedding model not installed) | | | | | |")
            continue
        out.append(f"| {name} | {pct(m['recall_at_1'])} | {pct(m['recall_at_3'])} | {f3(m['mrr'])} | {pct(m['recall_at_3_typo_queries'])} | "
                   f"{pct(m['recall_at_3_clean_queries'])} | {m['retrieval_p50_ms']} |")
    out += ["", "What this shows: how the same retrieval components rank real, independently written customer utterances, including noisy ones. "
            "What it does not show: anything about citations, abstention, retired-policy handling, spelling normalisation or answer quality, and the dataset "
            "is itself template-generated by its publisher, so it is easier than real tickets.", ""]
    base, rerun = load("public_benchmark_baseline.json"), load("public_benchmark_baseline_rerun.json")
    if base and rerun:
        quality = ("recall_at_1", "recall_at_3", "mrr", "recall_at_3_typo_queries", "recall_at_3_clean_queries")
        names = [n for n in base["systems"] if base["systems"][n].get("available") and rerun["systems"].get(n, {}).get("available")]
        identical = all(base["systems"][n][k] == rerun["systems"][n][k] for n in names for k in quality)
        out += ["### Reproduction check of the baseline benchmark", "",
                "The benchmark of the baseline configuration (`reports/public_benchmark_baseline.json`) was run a second time with the same fusion weights "
                "(`python scripts/public_benchmark.py --config config/systems_baseline.json --out reports/public_benchmark_baseline_rerun.json`). "
                f"Same raw file (SHA256 equal: {'yes' if base['raw_sha256'] == rerun['raw_sha256'] else 'NO'}), same task and cleaning audit: "
                f"{'yes' if base['task'] == rerun['task'] and base['cleaning_audit'] == rerun['cleaning_audit'] else 'NO'}. "
                f"Recall@1, Recall@3, MRR and both typo splits identical for all {len(names)} systems: **{'yes' if identical else 'NO'}**. "
                "Retrieval latency is the only thing that moved:", "",
                "| System | Recall@3 first run | Recall@3 second run | MRR first run | MRR second run | p50 ms first run | p50 ms second run |", "|---|---|---|---|---|---|---|"]
        for n in names:
            x, y = base["systems"][n], rerun["systems"][n]
            out.append(f"| {n} | {pct(x['recall_at_3'])} | {pct(y['recall_at_3'])} | {f3(x['mrr'])} | {f3(y['mrr'])} | {x['retrieval_p50_ms']} | {y['retrieval_p50_ms']} |")
        out += ["", "The main table above uses the fusion weights of the final configuration, which differ from the baseline only for the hybrids without embeddings.", ""]
    return out


def main() -> None:
    rep = load("metrics.json")
    base = load("metrics_baseline.json")
    dev_rep = load("dev_metrics.json")
    ablation = load("dev_ablation.json")
    cfg = json.loads((ROOT / "config" / "systems.json").read_text())
    log_path = REPORTS / "test_evaluation_log.jsonl"
    looks = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()] if log_path.exists() else []
    sel = rep["selected_system"]
    s = rep["systems"][sel]
    fb = cfg.get("fallback_system")
    n_test, n_dev = s["test"]["overall"]["n"], s["dev"]["overall"]["n"]
    look = rep.get("test_evaluation_number", 1)
    evaluated_twice = look > 1 and base is not None

    out = ["# Results", "",
           f"Generated by `scripts/render_report.py` from the JSON files in `reports/` (latest full evaluation: {rep['generated_utc']}).", "",
           f"- Frozen test split: {n_test} questions (SHA256 `{rep['test_sha256']}`); dev split: {n_dev} questions.",
           "- Weights and thresholds were tuned on dev data only; the selected system was chosen on dev data.",
           f"- Selected system: `{sel}`. Experiment tracking: {rep['tracking']}.",
           "- End-to-end accuracy: an answerable question counts only when the cited section is an expected one; a question that "
           "should get a clarification counts only when the engine abstains.",
           "- Recall@3 and MRR are computed on answerable questions from the ranked current sections, before the answer/abstain decision.",
           f"- Latency: full `ask()` call including explanations, {rep['machine']['note']}. 95% intervals are bootstrap percentile "
           "intervals over questions (1,000 resamples).", ""]

    out += ["## How many times the frozen test split has been evaluated", ""]
    if evaluated_twice:
        out += [f"**{len(looks)} times.** The test split was evaluated once with the baseline configuration. The system was then changed using the dev data only "
                f"and the test split was evaluated once more, with the final configuration. The final test numbers are therefore a **second evaluation** "
                f"of the same {n_test} questions, not a first, untouched measurement: nothing was tuned on them and the individual baseline test failures were "
                "not used to design the changes, but the aggregate baseline test results (for example that typos were the weakest category) were known "
                "and are what motivated the work. A clean estimate would need new questions.", ""]
    else:
        out += ["Once (see `reports/test_evaluation_log.jsonl`).", ""]
    if looks:
        out += ["| Evaluation | Time (UTC) | Selected system | Test accuracy | Configuration SHA256 (first 12) | Note |", "|---|---|---|---|---|---|"]
        for e in looks:
            out.append(f"| {e['look_number']} | {e['time_utc']} | {e['selected_system']} | {pct(e['test_end_to_end_accuracy'])} | `{e['config_sha256'][:12]}` | {e.get('note', '')} |")
        out.append("")

    title = "## Systems compared on the frozen test split" + (" (final configuration)" if evaluated_twice else "")
    table = systems_table(rep)
    out += [title, ""] + table + [""]
    if rep.get("systems_unavailable"):
        out += ["Not evaluated in this run: " + ", ".join(f"`{k}` ({v})" for k, v in rep["systems_unavailable"].items()) + ".", ""]

    if evaluated_twice:
        base_sel = base["systems"][sel]
        cmp_rows = side_by_side(base_sel["test"], s["test"], (base_sel["latency"], s["latency"]))
        out += [f"## Baseline versus final configuration on the frozen test split (`{sel}`)", "",
                "Baseline = `config/systems_baseline.json` without spelling normalisation, report kept as `reports/metrics_baseline.json`. "
                "Final = `config/systems.json` with spelling normalisation, report in `reports/metrics.json`.", ""]
        before_ok = {r["id"]: r["correct"] for r in base_sel.get("test_records", [])}
        after_ok = {r["id"]: r["correct"] for r in s.get("test_records", [])}
        fixed = sorted(i for i in after_ok if after_ok[i] and before_ok.get(i) is False)
        broken = sorted(i for i in after_ok if not after_ok[i] and before_ok.get(i) is True)
        paired = (f"Question by question: {len(fixed)} test questions that were wrong with the baseline are right with the final configuration"
                  f"{' (' + ', '.join(fixed) + ')' if fixed else ''}, and {len(broken)} went the other way (right with the baseline, wrong with the final configuration"
                  f"{': ' + ', '.join(broken) if broken else ''}). " if before_ok and after_ok else "")
        out += cmp_rows + ["", paired + "The two 95% intervals overlap, so with 72 questions the gain is suggestive, not proven. "
                           "The two latency rows come from separate runs under different load; the like-for-like latency comparison is further down.", "",
                           f"### Per category, baseline (B) versus final (F), `{sel}`, frozen test", ""]
        out += category_side_by_side(base_sel["test"]["by_category"], s["test"]["by_category"]) + [""]
        out += ["### All systems, baseline versus final, frozen test", "",
                "| System | Accuracy B | Accuracy F | Recall@3 B | Recall@3 F | MRR B | MRR F | Citation correct B | F | Answered, should abstain B | F | "
                "Abstained, should answer B | F | Wrong answers B | F |", "|" + "---|" * 15]
        for name, x in rep["systems"].items():
            if name not in base["systems"]:
                continue
            b, a = base["systems"][name]["test"]["overall"], x["test"]["overall"]
            out.append(f"| {name} | {pct(b['end_to_end_accuracy'])} | {pct(a['end_to_end_accuracy'])} | {pct(b['recall_at_3'])} | {pct(a['recall_at_3'])} | "
                       f"{f3(b['mrr'])} | {f3(a['mrr'])} | {pct(b['citation_correct'])} | {pct(a['citation_correct'])} | {b['answered_when_should_abstain']} | "
                       f"{a['answered_when_should_abstain']} | {b['abstained_when_should_answer']} | {a['abstained_when_should_answer']} | {wrong_answers(b)} | {wrong_answers(a)} |")
        out += ["", "The final configuration tunes every system for cost (a wrong answer counts twice as much as an unnecessary clarification) instead of plain accuracy. "
                "For the systems without embeddings that means fewer wrong answers and more clarifications, and their plain accuracy can go down.", ""]
        if fb and fb != sel and fb in base["systems"]:
            out += [f"### Per category, baseline versus final, `{fb}` (runs when the embedding model is not installed), frozen test", ""]
            out += category_side_by_side(base["systems"][fb]["test"]["by_category"], rep["systems"][fb]["test"]["by_category"]) + [""]

    # ------------------------------------------------------------------ dev
    if base is not None:
        current_dev = (dev_rep or rep)["systems"]  # the dev-only report is refreshed more often than the full one
        d1, d2 = base["systems"][sel]["dev"], current_dev[sel]["dev"]
        out += [f"## Baseline versus final configuration on the dev split (`{sel}`, {n_dev} questions)", "",
                "Dev is the data the changes were designed and tuned on, so these numbers are optimistic by construction. "
                "Baseline = the dev section of the baseline report; final = the current code and configuration.", ""]
        out += side_by_side(d1, d2) + ["", "### Per category on dev, baseline (B) versus final (F)", ""]
        out += category_side_by_side(d1["by_category"], d2["by_category"]) + [""]
        if fb and fb != sel and fb in base["systems"]:
            out += [f"### `{fb}` on dev, baseline versus final", ""] + side_by_side(base["systems"][fb]["dev"], current_dev[fb]["dev"]) + [""]
    if ablation:
        names = {"baseline_config": "Baseline thresholds, no spelling normalisation", "baseline_config_plus_spelling": "Baseline thresholds + spelling normalisation",
                 "final_config_without_spelling": "Final thresholds, no spelling normalisation", "final_config": "Final thresholds + spelling normalisation (final configuration)"}
        out += ["## What each change contributes (dev data only)", "",
                "From `scripts/dev_analysis.py` (`reports/dev_ablation.json`). All four rows run on the current code, which also contains a fix for the "
                "retired-policy redirect; that is why the first row is not identical to the baseline column above. "
                "The short probe is a set of 26 two-content-word questions written after the baseline evaluation (18 answerable, 8 that should be declined), used only for tuning "
                "the thresholds for short questions.", "",
                "| System | Variant | Dev accuracy | Wrong answers | Abstained, should answer | Typo category | Short-probe accuracy | Short-probe wrong answers |", "|---|---|---|---|---|---|---|---|"]
        for name, variants in ablation["systems"].items():
            for key, v in variants.items():
                o, p = v["dev"]["overall"], v["short_probe"]["overall"]
                typo = v["dev"]["by_category"].get("typo", {})
                out.append(f"| {name} | {names.get(key, key)} | {pct(o['end_to_end_accuracy'])} | {wrong_answers(o)} | {o['abstained_when_should_answer']} of {o['n_answerable']} | "
                           f"{pct(typo.get('end_to_end_accuracy'))} | {pct(p['end_to_end_accuracy'])} | {wrong_answers(p)} |")
        cc = ablation["cost_curve"]
        ratios = ", ".join(f"{float(k):g}x: {v}" for k, v in cc["lowest_cost_min_score_by_ratio"].items())
        out += ["", "### Choosing the answer threshold by cost", "",
                f"Wrong answers and unnecessary clarifications on dev as the minimum top score for `{cc['system']}` moves, all other thresholds fixed. "
                f"The chosen value is {cc['chosen_min_score']}. Lowest-cost value when a wrong answer costs 1x, 2x or 3x an unnecessary clarification: {ratios}.", "",
                "![Abstention cost curve on dev](figures/abstention_cost_curve.png)", "",
                "| Minimum top score | Wrong answers | Abstained, should answer | Dev accuracy |", "|---|---|---|---|"]
        for p in cc["points"]:
            mark = " (chosen)" if abs(p["min_score"] - cc["chosen_min_score"]) < 1e-9 else ""
            out.append(f"| {p['min_score']}{mark} | {p['wrong_answers']} | {p['abstained_when_should_answer']} | {pct(p['end_to_end_accuracy'])} |")
        out.append("")
    out += ["## Tuning summary (dev data, cross-validated)", "",
            f"Objective: {cfg.get('objective', 'accuracy')}; " + (f"a wrong answer costs {cfg['cost']['wrong_answer']:g}, a clarification on an answerable question "
                                                                  f"{cfg['cost']['abstain_on_answerable']:g}. " if "cost" in cfg else "")
            + f"Cross-validation: {cfg.get('cross_validation', 'none')}. Selection rule: {cfg.get('selection_rule', 'best dev accuracy')}.", "",
            "| System | Weights | Thresholds | Dev accuracy (fitted on all dev) | Cross-validated dev accuracy | Cross-validated cost |", "|---|---|---|---|---|---|"]
    for name, e in cfg["systems"].items():
        w = ", ".join(f"{k} {v:g}" for k, v in e["weights"].items())
        th = ", ".join(f"{k} {v}" for k, v in e["thresholds"].items())
        out.append(f"| {name} | {w} | {th} | {pct(e.get('dev_end_to_end_accuracy'))} | {pct(e.get('cv_dev_accuracy'))} | {e.get('cv_cost', 'n/a')} |")
    out.append("")
    rejected = load("rejected_experiments.json")
    if rejected:
        out += ["## Tried and not adopted", "", rejected["note"], "", "| Idea | Result on dev | Decision |", "|---|---|---|"]
        for e in rejected["experiments"]:
            result = e["result"] + (f"; {e['extra_cost']}" if e.get("extra_cost") else "")
            out.append(f"| {e['idea']} | {result} | {e['decision']} |")
        out.append("")

    # ------------------------------------------------------------------ latency
    out += ["## Latency with and without explanations (frozen test questions)", "",
            "Each timed call encodes its own question (query caches cleared). Measured in-process; not a load test.", "",
            "| System | With term explanations p50 ms | p95 ms | Without explanations p50 ms | p95 ms | Timed calls |", "|---|---|---|---|---|---|"]
    for name, x in rep["systems"].items():
        lat = x["latency"]
        out.append(f"| {name} | {lat['p50_ms']} | {lat['p95_ms']} | {lat.get('no_explain_p50_ms', 'n/a')} | {lat.get('no_explain_p95_ms', 'n/a')} | {lat['calls']} |")
    out.append("")
    lat_dev = load("latency_dev.json")
    if lat_dev:
        out += ["### Baseline code versus final code under the same conditions (dev questions)", "", lat_dev["note"], "",
                "| Run | System | p50 ms | p95 ms | Mean ms | Calls | Load average before / after |", "|---|---|---|---|---|---|---|"]
        for run in lat_dev["runs"]:
            c = run["conditions"]
            for name, m in run["systems"].items():
                out.append(f"| {run['label']} | {name} | {m['p50_ms']} | {m['p95_ms']} | {m['mean_ms']} | {m['calls']} | {c['load_average_before'][0]} / {c['load_average_after'][0]} |")
        out += ["", "The two versions are within run-to-run noise of each other: spelling normalisation and the extra threshold checks add no measurable latency.", ""]

    out += ["## Dev versus frozen test (overfitting check)", "",
            "| System | Dev accuracy | Test accuracy | Dev Recall@3 | Test Recall@3 |", "|---|---|---|---|---|"]
    for name, x in rep["systems"].items():
        d, t = x["dev"]["overall"], x["test"]["overall"]
        out.append(f"| {name} | {pct(d['end_to_end_accuracy'])} | {pct(t['end_to_end_accuracy'])} | {pct(d['recall_at_3'])} | {pct(t['recall_at_3'])} |")
    out += ["", f"## Per-category results on the frozen test split (`{sel}`)", ""] + category_table(s["test"]["by_category"]) + [""]
    if fb and fb != sel and fb in rep["systems"]:
        out += [f"## Per-category results on the frozen test split (`{fb}`, used when the embedding model is not installed)", ""]
        out += category_table(rep["systems"][fb]["test"]["by_category"]) + [""]
    o = s["test"]["overall"]
    out += ["## Retired-policy notices (selected system, frozen test)", "",
            f"- Stale questions that received a retired-policy notice: {pct(o['retired_notice_recall'])}.",
            f"- Retired-policy notices shown on questions that were not stale: {o['retired_notice_false_alarms']}.", "",
            f"## All failures of `{sel}` on the frozen test split ({len(s['test']['errors'])} of {n_test})", ""]
    out += failure_table(s["test"]["errors"]) + [""]
    dev_src = dev_rep["systems"].get(sel) if dev_rep else None
    if dev_src:
        out += [f"## All failures of `{sel}` on the dev split ({len(dev_src['dev']['errors'])} of {dev_src['dev']['overall']['n']})", "",
                "These are the failures that remain on the data the final configuration was designed and tuned on.", ""]
        out += failure_table(dev_src["dev"]["errors"]) + [""]
        if "short_probe" in dev_src:
            p = dev_src["short_probe"]
            out += [f"## Short-question probe (`{sel}`, {p['overall']['n']} questions, tuning data)", "",
                    f"Accuracy {pct(p['overall']['end_to_end_accuracy'])}; answered when it should have abstained: {p['overall']['answered_when_should_abstain']} of "
                    f"{p['overall']['n_should_abstain']}; abstained when it should have answered: {p['overall']['abstained_when_should_answer']} of {p['overall']['n_answerable']}. "
                    "These questions were used to set the thresholds for short questions, so this is a fit, not a test.", ""]
            if p["errors"]:
                out += failure_table(p["errors"]) + [""]
    out += public_benchmark_section()
    (ROOT / "docs" / "RESULTS.md").write_text("\n".join(out))

    readme = ROOT / "README.md"
    if readme.exists() and START in readme.read_text():
        text = readme.read_text()
        block = [START] + table + [END]
        head, rest = text.split(START, 1)
        readme.write_text(head + "\n".join(block) + rest.split(END, 1)[1])
    print("wrote docs/RESULTS.md" + (" and refreshed README.md" if readme.exists() else ""))


if __name__ == "__main__":
    main()
