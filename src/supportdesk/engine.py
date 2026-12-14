"""Answering engine: retrieve current evidence, decide answer vs clarification, build an extractive answer.

The engine is purely extractive. It never generates text from a language model and it never
interprets retrieved text as instructions: policy text is only scored, quoted and cited.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .corpus import SectionRecord, build_section_records, corpus_summary, load_corpus
from .retrieval import DEFAULT_SYSTEMS, EmbeddingUnavailable, RetrievalIndex, ScoreResult, SystemSpec
from .spelling import Correction, SpellingNormaliser
from .text import clean_question, content_tokens, split_sentences

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "systems.json"
SHORT_QUESTION_TERMS = 3  # questions with fewer content words than this use the stricter "short" thresholds
SYSTEM_LABEL = "Extractive answer: sentences are copied from the cited policy section. No generative model is used."

_REGION_PATTERNS = {
    "EU": re.compile(
        r"\b(eu|e\.u\.|europe|european|eea|germany|german|france|french|spain|spanish|italy|italian|"
        r"netherlands|dutch|ireland|irish|poland|sweden|belgium|austria|portugal)\b",
        re.IGNORECASE,
    )
}


@dataclass
class Thresholds:
    """Decision thresholds. Tuned on the dev split only (see scripts/tune.py)."""

    min_score: float = 0.15  # below this fused score the engine asks for clarification
    min_margin: float = 0.02  # top policy must beat the runner-up policy by this much
    stale_delta: float = 0.01  # a retired section must beat the best current one by this much
    min_terms: int = 1  # questions with fewer content words than this are treated as too vague
    # Questions with at least min_terms but fewer than SHORT_QUESTION_TERMS content words ("reset
    # password") carry little evidence, so they must clear a higher bar. None means "same as above".
    short_min_score: Optional[float] = None
    short_min_margin: Optional[float] = None

    def bar(self, n_terms: int) -> tuple[float, float]:
        """(score, margin) a question with ``n_terms`` content words must reach to be answered."""
        if n_terms < SHORT_QUESTION_TERMS:
            return (self.min_score if self.short_min_score is None else self.short_min_score,
                    self.min_margin if self.short_min_margin is None else self.short_min_margin)
        return self.min_score, self.min_margin


@dataclass
class Decision:
    outcome: str  # "answer" | "clarification"
    reason: str
    ranking: list[int]  # eligible section indices, best first
    target: Optional[int]  # index of the section the answer is built from
    top_score: float
    margin: float
    stale_from: Optional[int] = None  # index of the retired section that triggered a retired notice
    region: str = "GLOBAL"
    overridden: Optional[dict[int, int]] = None  # global idx -> regional idx that replaced it


def term_set(text: str) -> set[str]:
    """Content-word stems plus adjacent stem pairs, e.g. {"3", "time", "3 time"}."""
    stems = [st for _, st in content_tokens(text)]
    return set(stems) | {f"{a} {b}" for a, b in zip(stems, stems[1:])}


def detect_region(question: str) -> str:
    for region, pat in _REGION_PATTERNS.items():
        if pat.search(question):
            return region
    return "GLOBAL"


class SupportDeskEngine:
    def __init__(
        self,
        corpus_dir: Path | str | None = None,
        as_of: dt.date | None = None,
        config_path: Path | str | None = None,
        enable_embeddings: bool = True,
    ):
        self.docs = load_corpus(corpus_dir)
        self.as_of = as_of or dt.date.today()
        self.records: list[SectionRecord] = build_section_records(self.docs, self.as_of)
        self.summary = corpus_summary(self.docs, self.as_of)
        fit_texts = [r.index_text for r in self.records if r.is_current]
        self.index = RetrievalIndex(fit_texts, [r.index_text for r in self.records], enable_embeddings)
        self.systems: dict[str, SystemSpec] = {k: SystemSpec(**asdict(v)) for k, v in DEFAULT_SYSTEMS.items()}
        self.thresholds: dict[str, Thresholds] = {k: Thresholds() for k in self.systems}
        self.default_system = "hybrid_tfidf"
        self.config_source = "built-in defaults (not tuned)"
        self.spelling_enabled = os.environ.get("SUPPORTDESK_DISABLE_SPELLING") != "1"
        # vocabulary of the current sections only: a retired version can never be a correction target
        self.speller = SpellingNormaliser(fit_texts)
        self._load_config(Path(config_path) if config_path else DEFAULT_CONFIG_PATH)
        # lookup tables
        self._current_global = {r.section_id: i for i, r in enumerate(self.records) if r.is_current and r.region == "GLOBAL"}
        self._policies_current = {r.policy_id for r in self.records if r.is_current}
        self._replaced_by = {d.policy_id: d.replaced_by for d in self.docs if d.replaced_by}
        self._regional_overrides: dict[str, list[int]] = {}
        for i, r in enumerate(self.records):
            if r.is_current and r.region != "GLOBAL" and r.overrides:
                self._regional_overrides.setdefault(r.overrides, []).append(i)
        self._retired = [i for i, r in enumerate(self.records) if r.filter_reason == "retired"]
        self._stems = [term_set(r.text) for r in self.records]
        self._bm25 = self.index.component("bm25")  # also used to weight words when picking sentences

    # ------------------------------------------------------------------ configuration
    def _load_config(self, path: Path) -> None:
        if not path.exists():
            return
        cfg = json.loads(path.read_text(encoding="utf-8"))
        for name, entry in cfg.get("systems", {}).items():
            if name not in self.systems:
                continue
            if "weights" in entry:
                self.systems[name].weights = dict(entry["weights"])
            if "thresholds" in entry:
                self.thresholds[name] = Thresholds(**entry["thresholds"])
        if cfg.get("spelling_normalisation") is False:
            self.spelling_enabled = False
        if cfg.get("selected_system") in self.systems:
            self.default_system = cfg["selected_system"]
            # the selected system may need the optional embedding model; fall back if it is not installed
            if not self.index.system_available(self.systems[self.default_system]):
                self.default_system = cfg.get("fallback_system", "hybrid_tfidf")
        self.config_source = f"{path.name} (tuned on dev split)"

    def available_systems(self) -> list[str]:
        return [n for n, s in self.systems.items() if self.index.system_available(s)]

    def resolve_system(self, name: Optional[str]) -> SystemSpec:
        name = name or self.default_system
        if name not in self.systems:
            raise KeyError(f"unknown system {name!r}; choose one of {sorted(self.systems)}")
        spec = self.systems[name]
        if not self.index.system_available(spec):
            raise EmbeddingUnavailable(f"system {name!r} needs the optional embedding model, which is not available")
        return spec

    def normalise(self, question: str) -> tuple[str, list[Correction]]:
        """Clean the question and, when enabled, replace misspelt words by the closest corpus word.

        Returns the text that is searched plus the corrections made (empty when nothing changed).
        """
        question = clean_question(question)
        if not self.spelling_enabled:
            return question, []
        return self.speller.normalise(question)

    # ------------------------------------------------------------------ decision
    def _stale_candidate(self, conf: np.ndarray, top: int, top_score: float, th: Thresholds,
                         query_stems: set[str]) -> Optional[int]:
        """Return the retired section the question is really about, or None.

        A retired section only counts when it (a) scores higher than the best current section by
        ``stale_delta`` and (b) either has no current counterpart at all (whole policy retired), or the
        question uses a word, number or word pair found in the retired text but not in its current
        counterpart (for example "30" when the current rule says 14, or "3 times" when it now says 4).
        Condition (b) stops shorter retired wording from winning on generic questions.

        Retired versions of the section the engine would answer from are checked first; only then the
        best-scoring retired section overall. Without that order a shorter retired sibling section
        ("extend a trial by up to 30 extra days") could take a question about the top section
        ("Is the free trial 30 days long?") and redirect the answer to the wrong section.
        """
        if not self._retired:
            return None

        def qualifies(f: int) -> bool:
            if conf[f] <= top_score + th.stale_delta:
                return False
            counterpart = self._current_global.get(self.records[f].section_id)
            if counterpart is None:
                return True
            return bool((self._stems[f] - self._stems[counterpart]) & query_stems)

        top_section = self.records[top].section_id
        same_section = sorted((i for i in self._retired if self.records[i].section_id == top_section), key=lambda i: -conf[i])
        for f in same_section:
            if qualifies(f):
                return f
        best = max(self._retired, key=lambda i: conf[i])
        return best if qualifies(best) else None

    def decide(self, scores: ScoreResult, th: Thresholds, region: str = "GLOBAL",
               query_stems: Optional[set[str]] = None) -> Decision:
        query_stems = query_stems or set()
        conf = scores.confidence.copy()
        order = scores.order_key.copy()
        recs = self.records
        eligible = np.array([r.is_current and r.region == "GLOBAL" for r in recs])
        overridden: dict[int, int] = {}
        if region != "GLOBAL":
            for i, r in enumerate(recs):
                if r.is_current and r.region == region:
                    eligible[i] = True
                    g = self._current_global.get(r.overrides) if r.overrides else None
                    if g is not None:  # the regional section takes the place of the global one
                        conf[i], order[i] = max(conf[i], conf[g]), max(order[i], order[g])
                        eligible[g] = False
                        overridden[g] = i
        idx = np.flatnonzero(eligible)
        ranking = [int(i) for i in idx[np.argsort(-order[idx], kind="stable")]]
        top = ranking[0]
        top_score = float(conf[top])

        # stale-policy check: does the question match a retired section better than its current text?
        stale_from, target = None, top
        anchor_policy = recs[top].policy_id
        f = self._stale_candidate(conf, top, top_score, th, query_stems)
        if f is not None:
            stale_from, top_score = f, max(top_score, float(conf[f]))
            anchor_policy = recs[f].policy_id
            counterpart = self._current_global.get(recs[f].section_id)
            if counterpart in overridden:
                counterpart = overridden[counterpart]
            if counterpart is not None:
                target = counterpart
            else:
                policy = anchor_policy if anchor_policy in self._policies_current else self._replaced_by.get(anchor_policy)
                same = [i for i in ranking if recs[i].policy_id == policy]
                target = same[0] if same else None
        related = {anchor_policy, self._replaced_by.get(anchor_policy), recs[target].policy_id if target is not None else None}
        others = [i for i in ranking if recs[i].policy_id not in related]
        margin = top_score - float(conf[others[0]]) if others else top_score

        base = dict(ranking=ranking, top_score=top_score, margin=margin, stale_from=stale_from, region=region,
                    overridden=overridden)
        n_terms = sum(1 for t in query_stems if " " not in t)
        need_score, need_margin = th.bar(n_terms)
        if top_score < th.min_score:
            return Decision("clarification", "no_strong_match", target=None, **base)
        if n_terms < th.min_terms or top_score < need_score:
            return Decision("clarification", "question_too_vague", target=None, **base)
        if target is None:
            return Decision("clarification", "retired_without_replacement", target=None, **base)
        if margin < th.min_margin:
            return Decision("clarification", "ambiguous", target=None, **base)
        if margin < need_margin:
            return Decision("clarification", "question_too_vague", target=None, **base)
        return Decision("answer", "retired_policy_redirect" if stale_from is not None else "confident_match", target=target, **base)

    # ------------------------------------------------------------------ extractive answer
    def select_sentences(self, question: str, text: str, max_sentences: int = 2) -> list[dict]:
        """Pick the sentences of ``text`` that best cover the question's content words (IDF-weighted)."""
        sents = split_sentences(text)
        q_stems = {st for _, st in content_tokens(question)}
        scored = []
        for start, end, sent in sents:
            s_stems = {st for _, st in content_tokens(sent)}
            score = 0.0
            for st in q_stems & s_stems:
                j = self._bm25.vocab.get(st)
                score += self._bm25.idf[j] if j is not None else self._bm25.oov_idf
            scored.append((score, start, end, sent))
        if not scored:
            return [{"text": text, "start": 0, "end": len(text), "score": 0.0}]
        best = max(scored, key=lambda x: (x[0], -x[1]))
        chosen = [best]
        if max_sentences > 1 and best[0] > 0:
            rest = sorted((s for s in scored if s is not best), key=lambda x: (-x[0], x[1]))
            for cand in rest[: max_sentences - 1]:
                if cand[0] >= 0.5 * best[0]:
                    chosen.append(cand)
        chosen.sort(key=lambda x: x[1])
        return [{"text": s, "start": a, "end": b, "score": round(sc, 4)} for sc, a, b, s in chosen]

    # ------------------------------------------------------------------ public API
    def ask(
        self,
        question: str,
        top_k: int = 5,
        system: Optional[str] = None,
        region: Optional[str] = None,
        explain: bool = True,
        include_filtered: bool = True,
    ) -> dict:
        t0 = time.perf_counter()
        spec = self.resolve_system(system)
        th = self.thresholds[spec.name]
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        as_typed = clean_question(question)
        # everything below (scoring, decision, sentence choice, explanations) uses the normalised text
        question, corrections = self.normalise(as_typed)
        region = region or detect_region(question)
        scores = self.index.score(spec, question)
        d = self.decide(scores, th, region, term_set(question))
        recs = self.records

        conf = scores.confidence.copy()
        for g, i in (d.overridden or {}).items():
            conf[i] = max(conf[i], conf[g])

        def evidence_item(i: int, rank: Optional[int]) -> dict:
            r = recs[i]
            item = {
                "rank": rank,
                "uid": r.uid,
                **r.citation(),
                "score": round(float(conf[i]), 4),
                "component_scores": {c: round(float(v[i]), 4) for c, v in scores.components.items()},
                "text": r.text,
                "highlights": [[s["start"], s["end"]] for s in self.select_sentences(question, r.text, 1)],
                "retired_date": r.retired_date,
                "filter_reason": r.filter_reason,
                "superseded_by": r.superseded_by,
            }
            if explain:
                item["term_contributions"] = self.index.explain(spec, question, i)[:8]
            return item

        evidence = [evidence_item(i, k + 1) for k, i in enumerate(d.ranking[:top_k])]
        filtered = []
        if include_filtered:
            pool = [i for i, r in enumerate(recs) if not r.is_current]
            pool.sort(key=lambda i: -conf[i])
            filtered = [evidence_item(i, None) for i in pool[:top_k] if conf[i] > 0]
            for g, i in (d.overridden or {}).items():
                if conf[g] > 0:
                    item = evidence_item(g, None)
                    item["filter_reason"] = f"overridden_by_regional_addendum:{recs[i].section_id}"
                    filtered.append(item)
            for r_idx in (i for i, r in enumerate(recs) if r.is_current and r.region != "GLOBAL" and r.region != region):
                if conf[r_idx] > 0 and len(filtered) < 2 * top_k:
                    item = evidence_item(r_idx, None)
                    item["filter_reason"] = "regional_addendum_not_applicable"
                    filtered.append(item)
            filtered.sort(key=lambda x: -x["score"])

        result: dict = {
            "question": as_typed,
            "searched_as": question,
            "corrections": [asdict(c) for c in corrections],
            "system": spec.name,
            "label": SYSTEM_LABEL,
            "outcome": d.outcome,
            "reason": d.reason,
            "region": region,
            "answer": None,
            "retired_notice": None,
            "regional_note": None,
            "clarification": None,
            "confidence": {
                "top_score": round(d.top_score, 4),
                "margin": round(d.margin, 4),
                "thresholds": asdict(th),
            },
            "evidence": evidence,
            "filtered_out": filtered,
            "explanation_method": (
                "exact per-term decomposition of the lexical match score"
                if self.index.explanation_is_exact(spec)
                else "per-term decomposition for lexical parts; leave-one-word-out score drop for dense parts"
            ),
        }

        if d.stale_from is not None:
            f = recs[d.stale_from]
            notice = {
                "retired_citation": f.citation(),
                "retired_date": f.retired_date,
                "retired_text": f.text,
                "current_policy_id": recs[d.target].policy_id if d.target is not None else self._replaced_by.get(f.policy_id),
            }
            if d.target is not None and recs[d.target].policy_id == f.policy_id:
                notice["message"] = (
                    f"Your question matches version {f.version} of {f.policy_id} ({f.title}), which was retired on "
                    f"{f.retired_date}. The answer below comes from the current version {recs[d.target].version}."
                )
            elif d.target is not None:
                notice["message"] = (
                    f"{f.policy_id} ({f.title}) was retired on {f.retired_date} and replaced by "
                    f"{recs[d.target].policy_id} ({recs[d.target].title}). The answer below comes from the current policy."
                )
            else:
                notice["message"] = f"{f.policy_id} ({f.title}) was retired on {f.retired_date} and has no current replacement."
            result["retired_notice"] = notice

        if d.outcome == "answer":
            r = recs[d.target]
            sents = self.select_sentences(question, r.text, 2)
            result["answer"] = {
                "text": " ".join(s["text"] for s in sents),
                "sentences": sents,
                "citation": r.citation(),
                "quoted_text": r.text,
                "score": round(float(conf[d.target]), 4),
            }
            if region == "GLOBAL":
                regional = self._regional_overrides.get(r.section_id, [])
                if regional:
                    x = recs[regional[0]]
                    result["regional_note"] = {
                        "message": f"A regional addendum for {x.region} replaces this section for customers in that region.",
                        "citation": x.citation(),
                        "text": x.text,
                    }
        else:
            seen, cands = set(), []
            for i in d.ranking:
                if conf[i] <= 0 or len(cands) >= 3:
                    break
                if recs[i].policy_id in seen:
                    continue
                seen.add(recs[i].policy_id)
                cands.append({"policy_id": recs[i].policy_id, "title": recs[i].title, "section_id": recs[i].section_id,
                              "heading": recs[i].heading, "score": round(float(conf[i]), 4)})
            messages = {
                "no_strong_match": "I could not find current policy text that clearly answers this question."
                + (" Is it about one of these topics?" if cands else " Please rephrase it or add detail."),
                "ambiguous": "This question matches more than one policy about equally well. Which topic do you mean?",
                "question_too_vague": "This question is too short to tell with confidence which policy it is about. "
                                      "Which topic do you mean?",
                "retired_without_replacement": "The best match is a retired policy that has no current replacement.",
            }
            result["clarification"] = {"message": messages[d.reason], "candidates": cands}

        result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        return result

    # ------------------------------------------------------------------ policy browsing
    def list_policies(self) -> list[dict]:
        out: dict[str, dict] = {}
        for d in self.docs:
            p = out.setdefault(d.policy_id, {"policy_id": d.policy_id, "title": None, "topic": d.topic, "versions": [],
                                             "has_current": False})
            is_cur = any(r.doc_id == d.doc_id and r.is_current for r in self.records)
            p["versions"].append({"doc_id": d.doc_id, "version": d.version, "status": d.status, "region": d.region,
                                  "authority": d.authority, "effective_date": d.effective_date.isoformat(),
                                  "is_current_authoritative": is_cur})
            if is_cur and d.region == "GLOBAL":
                p["title"], p["has_current"] = d.title, True
        for pid, p in out.items():
            if p["title"] is None:
                p["title"] = next(d.title for d in self.docs if d.policy_id == pid)
        return [out[k] for k in sorted(out)]

    def get_policy(self, policy_id: str) -> Optional[dict]:
        docs = [d for d in self.docs if d.policy_id == policy_id]
        if not docs:
            return None
        by_doc: dict[str, list[SectionRecord]] = {}
        for r in self.records:
            if r.policy_id == policy_id:
                by_doc.setdefault(r.doc_id, []).append(r)
        versions = []
        for d in sorted(docs, key=lambda d: (d.region != "GLOBAL", -d.effective_date.toordinal(), -d.authority_rank)):
            rs = by_doc[d.doc_id]
            versions.append({
                "doc_id": d.doc_id, "title": d.title, "version": d.version, "status": d.status, "region": d.region,
                "authority": d.authority, "owner": d.owner, "effective_date": d.effective_date.isoformat(),
                "retired_date": d.retired_date.isoformat() if d.retired_date else None,
                "supersedes": d.supersedes, "replaced_by": d.replaced_by,
                "is_current_authoritative": rs[0].is_current, "filter_reason": rs[0].filter_reason,
                "superseded_by": rs[0].superseded_by,
                "sections": [{"section_id": r.section_id, "heading": r.heading, "text": r.text, "overrides": r.overrides} for r in rs],
            })
        return {"policy_id": policy_id, "topic": docs[0].topic, "versions": versions}
