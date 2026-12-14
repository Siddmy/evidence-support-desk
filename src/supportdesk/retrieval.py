"""Retrieval components and fused systems.

Every component returns a score in [0, 1] per section so that scores can be fused and thresholded:
  * bm25        - Okapi BM25, divided by the best score the query could reach (out-of-vocabulary
                  query terms count against it, which helps abstention);
  * tfidf_word  - cosine similarity over stemmed unigrams + bigrams;
  * tfidf_char  - cosine similarity over character 3-5-grams (robust to typos);
  * lsa         - cosine in a truncated-SVD space of the word TF-IDF matrix;
  * embed       - optional sentence-embedding cosine (all-MiniLM-L6-v2), only if installed.
Statistics (vocabulary, IDF, average length) are fitted on current sections only; filtered-out
sections are scored with the same statistics so they can be compared but never influence them.
"""
from __future__ import annotations

import math
import os
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .text import analyze, analyze_with_bigrams, content_tokens, raw_tokens

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LOCAL_MODEL_DIR = Path(__file__).resolve().parents[2] / "models"


class Component(ABC):
    """Interface: fit on current texts, index all texts, score a query against the indexed texts."""

    name = "component"

    @abstractmethod
    def fit(self, fit_texts: Sequence[str], all_texts: Sequence[str]) -> None:
        """Learn statistics from the current texts and index every text (current and filtered-out)."""

    @abstractmethod
    def score(self, query: str) -> np.ndarray:
        """Score of the query against every indexed text, each in the range 0 to 1."""

    @abstractmethod
    def explain(self, query: str, idx: int) -> dict[str, float]:
        """Contribution of each query word (surface form) to this component's score for section idx."""


class BM25(Component):
    name = "bm25"

    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1, self.b = k1, b

    def fit(self, fit_texts: Sequence[str], all_texts: Sequence[str]) -> None:
        fit_tokens = [analyze(t) for t in fit_texts]
        n = len(fit_tokens)
        df = Counter(t for toks in fit_tokens for t in set(toks))
        self.vocab = {t: i for i, t in enumerate(sorted(df))}
        self.idf = np.array([math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) for t in sorted(df)])
        self.oov_idf = math.log(1 + (n + 0.5) / 0.5)
        self.avgdl = float(np.mean([len(t) for t in fit_tokens])) if n else 1.0
        rows, cols, vals, lens = [], [], [], []
        for r, text in enumerate(all_texts):
            toks = analyze(text)
            lens.append(len(toks))
            for t, c in Counter(toks).items():
                j = self.vocab.get(t)
                if j is not None:
                    rows.append(r), cols.append(j), vals.append(c)
        tf = sparse.csc_matrix((vals, (rows, cols)), shape=(len(all_texts), len(self.vocab)), dtype=float)
        norm = self.k1 * (1 - self.b + self.b * np.array(lens) / self.avgdl)
        # pre-compute the saturated term weight tf*(k1+1)/(tf+norm) for every non-zero entry
        tf = tf.tocoo()
        tf.data = tf.data * (self.k1 + 1) / (tf.data + norm[tf.row])
        self.weights = tf.tocsc()

    def _query_terms(self, query: str) -> list[tuple[str, str]]:
        seen, out = set(), []
        for surface, st in content_tokens(query):
            if st not in seen:
                seen.add(st)
                out.append((surface, st))
        return out

    def _denominator(self, terms: list[tuple[str, str]]) -> float:
        total = 0.0
        for _, st in terms:
            j = self.vocab.get(st)
            total += (self.idf[j] if j is not None else self.oov_idf) * (self.k1 + 1)
        return total

    def score(self, query: str) -> np.ndarray:
        terms = self._query_terms(query)
        out = np.zeros(self.weights.shape[0])
        denom = self._denominator(terms)
        if denom <= 0:
            return out
        for _, st in terms:
            j = self.vocab.get(st)
            if j is not None:
                col = self.weights.getcol(j)
                out[col.indices] += self.idf[j] * col.data
        return out / denom

    def explain(self, query: str, idx: int) -> dict[str, float]:
        terms = self._query_terms(query)
        denom = self._denominator(terms)
        out: dict[str, float] = {}
        for surface, st in terms:
            j = self.vocab.get(st)
            val = float(self.idf[j] * self.weights[idx, j]) / denom if (j is not None and denom > 0) else 0.0
            out[surface] = out.get(surface, 0.0) + val
        return out


class _TfidfBase(Component):
    @abstractmethod
    def _make(self) -> TfidfVectorizer:
        """Build the vectorizer (word or character n-grams) for the concrete subclass."""

    def fit(self, fit_texts: Sequence[str], all_texts: Sequence[str]) -> None:
        self.vec = self._make()
        self.vec.fit(fit_texts)
        self.matrix = self.vec.transform(all_texts).tocsr()  # rows are L2-normalised
        self.features = self.vec.get_feature_names_out()
        self._analyzer = self.vec.build_analyzer()
        self._last_query: tuple[str, object] | None = None

    def _transform(self, query: str) -> sparse.csr_matrix:
        """Vectorise the query; the last query is memoised because score() and explain() share it."""
        cached = self._last_query  # local copy: another request thread may replace the attribute at any time
        if cached is None or cached[0] != query:
            cached = (query, self.vec.transform([query]))
            self._last_query = cached
        return cached[1]

    def score(self, query: str) -> np.ndarray:
        q = self._transform(query)
        return np.asarray((self.matrix @ q.T).todense()).ravel().clip(0.0, 1.0)

    def _feature_contributions(self, query: str, idx: int) -> dict[str, float]:
        q = self._transform(query)
        prod = q.multiply(self.matrix[idx]).tocoo()
        return {self.features[j]: float(v) for j, v in zip(prod.col, prod.data)}


class TfidfWord(_TfidfBase):
    name = "tfidf_word"

    def _make(self) -> TfidfVectorizer:
        return TfidfVectorizer(analyzer=analyze_with_bigrams, sublinear_tf=True, norm="l2")

    def explain(self, query: str, idx: int) -> dict[str, float]:
        stem_to_surface: dict[str, str] = {}
        for surface, st in content_tokens(query):
            stem_to_surface.setdefault(st, surface)
        out = dict.fromkeys(stem_to_surface.values(), 0.0)
        for feat, val in self._feature_contributions(query, idx).items():
            parts = feat.split(" ")
            for p in parts:  # a bigram's contribution is shared equally by its two words
                s = stem_to_surface.get(p)
                if s is not None:
                    out[s] += val / len(parts)
        return out


class TfidfChar(_TfidfBase):
    name = "tfidf_char"

    def _make(self) -> TfidfVectorizer:
        return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, norm="l2", lowercase=True)

    def explain(self, query: str, idx: int) -> dict[str, float]:
        words = list(dict.fromkeys(raw_tokens(query)))
        grams_of = {w: Counter(self._analyzer(w)) for w in words}
        out = dict.fromkeys(words, 0.0)
        for gram, val in self._feature_contributions(query, idx).items():
            holders = {w: c[gram] for w, c in grams_of.items() if c.get(gram)}
            total = sum(holders.values())
            for w, c in holders.items():  # split a shared n-gram between the words that contain it
                out[w] += val * c / total
        return out


class LSA(Component):
    """Dense latent-semantic vectors: truncated SVD of the word TF-IDF matrix."""

    name = "lsa"

    def __init__(self, n_components: int = 64, seed: int = 13):
        self.n_components, self.seed = n_components, seed

    def fit(self, fit_texts: Sequence[str], all_texts: Sequence[str]) -> None:
        self.vec = TfidfVectorizer(analyzer=analyze_with_bigrams, sublinear_tf=True, norm="l2")
        x_fit = self.vec.fit_transform(fit_texts)
        k = max(2, min(self.n_components, x_fit.shape[0] - 1, x_fit.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=self.seed)
        self.svd.fit(x_fit)
        self.dense = self._norm(self.svd.transform(self.vec.transform(all_texts)))

    @staticmethod
    def _norm(m: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(m, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return m / n

    def _embed_many(self, texts: list[str]) -> np.ndarray:
        return self._norm(self.svd.transform(self.vec.transform(texts)))

    def score(self, query: str) -> np.ndarray:
        return (self.dense @ self._embed_many([query])[0]).clip(0.0, 1.0)

    def explain(self, query: str, idx: int) -> dict[str, float]:
        return _occlusion(self, query, idx)


class Embedding(Component):
    """Optional sentence-embedding component. Raises EmbeddingUnavailable if the model cannot load."""

    name = "embed"

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or os.environ.get("SUPPORTDESK_EMBED_MODEL") or self._default_model()
        self.model = None

    @staticmethod
    def _default_model() -> str:
        local = LOCAL_MODEL_DIR / "all-MiniLM-L6-v2"
        return str(local) if local.exists() else EMBED_MODEL_NAME

    def fit(self, fit_texts: Sequence[str], all_texts: Sequence[str]) -> None:
        try:
            import torch
            from sentence_transformers import SentenceTransformer  # heavy optional dependency

            # One thread by default: on a small shared CPU, more threads made single-query encoding slower.
            torch.set_num_threads(int(os.environ.get("SUPPORTDESK_TORCH_THREADS", "1")))

            # local_files_only: never touch the network here; scripts/download_model.py fetches the model
            self.model = SentenceTransformer(self.model_name, device="cpu", local_files_only=True)
        except Exception as exc:  # not installed, or model files not available offline
            raise EmbeddingUnavailable(str(exc)) from exc
        self.dense = self.model.encode(list(all_texts), batch_size=16, normalize_embeddings=True, show_progress_bar=False)
        self._cache: dict[str, np.ndarray] = {}

    def _embed_many(self, texts: list[str]) -> np.ndarray:
        """Encode texts, batching the ones not seen before (the cache makes explanations cheap)."""
        found = {t: self._cache.get(t) for t in dict.fromkeys(texts)}  # local view: safe if the cache is cleared meanwhile
        missing = [t for t, v in found.items() if v is None]
        if missing:
            if len(self._cache) > 4096:
                self._cache.clear()
            vecs = self.model.encode(missing, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
            found.update(zip(missing, vecs))
            self._cache.update(zip(missing, vecs))
        return np.stack([found[t] for t in texts])

    def score(self, query: str) -> np.ndarray:
        return (self.dense @ self._embed_many([query])[0]).clip(0.0, 1.0)

    def explain(self, query: str, idx: int) -> dict[str, float]:
        return _occlusion(self, query, idx)


class EmbeddingUnavailable(RuntimeError):
    """Raised when sentence-transformers or the local model files are missing; callers fall back to TF-IDF."""


def _occlusion(component: LSA | Embedding, query: str, idx: int) -> dict[str, float]:
    """Leave-one-word-out drop in score. Used for dense components, where no exact per-term sum exists.

    All variants of the question are encoded in one batch.
    """
    words = query.split()
    variants = [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
    texts = [query] + [v for v in variants if v.strip()]
    sims = (component._embed_many(texts) @ component.dense[idx]).clip(0.0, 1.0)
    by_text = dict(zip(texts, sims))
    full = float(by_text[query])
    out: dict[str, float] = {}
    for w, v in zip(words, variants):
        key = "".join(raw_tokens(w)) or w.lower()
        out[key] = out.get(key, 0.0) + full - (float(by_text[v]) if v.strip() else 0.0)
    return out


COMPONENT_CLASSES = {c.name: c for c in (BM25, TfidfWord, TfidfChar, LSA, Embedding)}
EXACT_EXPLANATION = {"bm25", "tfidf_word", "tfidf_char"}  # per-term sums that add up to the score


@dataclass
class SystemSpec:
    """A named retrieval configuration: components, fusion weights and fusion method."""

    name: str
    weights: dict[str, float]
    fusion: str = "weighted"  # "weighted" (score sum) or "rrf" (reciprocal-rank fusion for ordering)
    description: str = ""
    rrf_k: int = 60

    def normalised_weights(self) -> dict[str, float]:
        total = sum(self.weights.values())
        return {k: v / total for k, v in self.weights.items()}


DEFAULT_SYSTEMS: dict[str, SystemSpec] = {
    s.name: s
    for s in [
        SystemSpec("bm25", {"bm25": 1.0}, description="Lexical baseline: Okapi BM25 on stemmed words"),
        SystemSpec("tfidf_word", {"tfidf_word": 1.0}, description="Lexical baseline: word TF-IDF cosine (uni+bigrams)"),
        SystemSpec("tfidf_char", {"tfidf_char": 1.0}, description="Character 3-5-gram TF-IDF cosine"),
        SystemSpec("hybrid_tfidf", {"tfidf_word": 0.5, "tfidf_char": 0.5},
                   description="Hybrid: weighted word TF-IDF + character n-gram TF-IDF"),
        SystemSpec("hybrid_rrf", {"bm25": 0.5, "tfidf_char": 0.5}, fusion="rrf",
                   description="Hybrid: reciprocal-rank fusion of BM25 and character TF-IDF"),
        SystemSpec("hybrid_lsa", {"tfidf_word": 0.4, "tfidf_char": 0.4, "lsa": 0.2},
                   description="Hybrid: word + character TF-IDF + LSA dense vectors"),
        SystemSpec("embed", {"embed": 1.0}, description="Dense: all-MiniLM-L6-v2 sentence embeddings (optional)"),
        SystemSpec("hybrid_embed", {"bm25": 0.3, "tfidf_char": 0.3, "embed": 0.4},
                   description="Hybrid: BM25 + character TF-IDF + sentence embeddings (optional)"),
    ]
}


@dataclass
class ScoreResult:
    order_key: np.ndarray  # used for ranking (higher is better)
    confidence: np.ndarray  # fused [0, 1] score, used for display and abstention
    components: dict[str, np.ndarray] = field(default_factory=dict)


class RetrievalIndex:
    """Holds fitted components over a fixed list of texts and scores queries for any system."""

    def __init__(self, fit_texts: Sequence[str], all_texts: Sequence[str], enable_embeddings: bool = True):
        self.fit_texts, self.all_texts = list(fit_texts), list(all_texts)
        self.enable_embeddings = enable_embeddings
        self.components: dict[str, Component] = {}
        self.unavailable: dict[str, str] = {}

    def component(self, name: str) -> Optional[Component]:
        if name in self.components:
            return self.components[name]
        if name in self.unavailable:
            return None
        if name == "embed" and not self.enable_embeddings:
            self.unavailable[name] = "embeddings disabled"
            return None
        comp = COMPONENT_CLASSES[name]()
        try:
            comp.fit(self.fit_texts, self.all_texts)
        except EmbeddingUnavailable as exc:
            self.unavailable[name] = f"embedding model unavailable: {exc}"[:300]
            return None
        self.components[name] = comp
        return comp

    def clear_query_caches(self) -> None:
        """Forget memoised query vectors (used so latency measurements include query encoding)."""
        for comp in self.components.values():
            if hasattr(comp, "_cache"):
                comp._cache.clear()
            if hasattr(comp, "_last_query"):
                comp._last_query = None

    def system_available(self, spec: SystemSpec) -> bool:
        return all(self.component(c) is not None for c in spec.weights)

    def component_scores(self, spec: SystemSpec, query: str) -> dict[str, np.ndarray]:
        comps = {}
        for cname in spec.weights:
            comp = self.component(cname)
            if comp is None:
                raise EmbeddingUnavailable(self.unavailable.get(cname, cname))
            comps[cname] = comp.score(query)
        return comps

    def score(self, spec: SystemSpec, query: str) -> ScoreResult:
        return self.fuse(spec, self.component_scores(spec, query))

    def fuse(self, spec: SystemSpec, comps: dict[str, np.ndarray]) -> ScoreResult:
        weights = spec.normalised_weights()
        conf = sum(weights[c] * comps[c] for c in weights)
        if spec.fusion == "rrf":
            order = np.zeros(len(self.all_texts))
            for c in weights:
                s = comps[c]
                ranks = np.empty(len(s), dtype=int)
                ranks[np.argsort(-s, kind="stable")] = np.arange(1, len(s) + 1)
                order += weights[c] / (spec.rrf_k + ranks)
            order = order + 1e-9 * conf  # deterministic tie-break
        else:
            order = conf
        return ScoreResult(order_key=order, confidence=conf, components={c: comps[c] for c in weights})

    def explain(self, spec: SystemSpec, query: str, idx: int) -> list[dict]:
        """Per-query-word contribution to the fused confidence score of section idx."""
        weights = spec.normalised_weights()
        totals: dict[str, float] = {}
        per_comp: dict[str, dict[str, float]] = {}
        for cname, w in weights.items():
            contrib = self.component(cname).explain(query, idx)
            for term, val in contrib.items():
                totals[term] = totals.get(term, 0.0) + w * val
                per_comp.setdefault(term, {})[cname] = round(w * val, 5)
        rows = [
            {"term": t, "contribution": round(v, 5), "by_component": per_comp.get(t, {})}
            for t, v in totals.items()
            if abs(v) > 1e-6
        ]
        rows.sort(key=lambda r: -abs(r["contribution"]))
        return rows

    def explanation_is_exact(self, spec: SystemSpec) -> bool:
        return all(c in EXACT_EXPLANATION for c in spec.weights)
