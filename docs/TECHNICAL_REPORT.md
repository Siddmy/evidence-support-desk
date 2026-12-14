# Technical report

All numbers quoted here are taken from `docs/RESULTS.md`, which is generated from
`reports/metrics.json` (fictional-corpus evaluation) and `reports/public_benchmark.json`
(public-data benchmark). Where this report and that file ever disagree, the generated file is right.

## 1. Task

Given a support agent's question, return either (a) one or two sentences copied from a current,
authoritative policy section with the exact citation, or (b) a clarification request listing
candidate topics. Never cite retired, draft or out-voted text. The system is extractive; there is
no generative model anywhere in it.

## 2. Data

**Corpus.** 56 versioned documents for 42 policies of a fictional company, written for this
project: 43 current and authoritative, 13 filtered out (9 retired, 2 draft, 1 guideline that loses
on effective date, 1 guideline that loses on authority). 133 current sections with a median of 32
words. Two EU addenda override global sections. One policy (phone support) is fully retired and
points to its replacement. One section contains an instruction-like sentence on purpose.

**Schema validation** (`corpus.py`): required fields, ID formats, dates, `supersedes` and
`replaced_by` targets must exist and a superseding document must be newer, retired documents need
a retired date, section IDs are unique within a document, only regional documents may override a
section and the overridden section must exist, and no section ID may be current in two documents.
A failure stops the load with the document ID in the message.

**Conflict resolution.** Status first (only `current`), then effective date (latest wins), then
authority (company policy > regional addendum > team guideline), then version number. Losing
versions are kept with the reason and indexed in a separate pool that can be displayed but not cited.

**Questions.** 147 hand-written questions in seven categories: paraphrase 49, typo 22, no-answer
20, direct 17, stale 16, ambiguous 16, regional 7. Each has expected section IDs or an expected
abstention. The stratified split (75 dev, 72 test) was written to disk with its SHA256 and
committed on its own before any tuning commit; a test recomputes the hash.

## 3. Retrieval

Five scoring components, each scaled to 0-1 so they can be fused and thresholded:

| Component | What it is | Strength |
|---|---|---|
| `bm25` | Okapi BM25 on stemmed words, divided by the best score the query could reach | exact vocabulary |
| `tfidf_word` | cosine over stemmed unigrams and bigrams | phrases |
| `tfidf_char` | cosine over character 3-5-grams | typos |
| `lsa` | cosine in a truncated-SVD space of the word TF-IDF matrix | cheap dense signal |
| `embed` | cosine of all-MiniLM-L6-v2 sentence embeddings, CPU | rewording |

IDF, vocabulary and average length are fitted on current sections only, so retired text cannot
influence how current text is scored.

Eight configurations were compared: the three lexical components alone, `hybrid_tfidf`
(word TF-IDF + character TF-IDF, weighted), `hybrid_rrf` (reciprocal-rank fusion of the three lexical
components), `hybrid_lsa`, `embed` alone, and `hybrid_embed` (BM25 0.2, character TF-IDF 0.2,
embeddings 0.6).

**Embeddings were used.** The model is loaded from a local folder with `local_files_only`, so
serving and tests never touch the network. When the model or the package is missing, the engine
falls back to `hybrid_tfidf` and reports that in `/health`.

## 3b. Input cleaning and spelling normalisation (part of the final configuration)

The question is first cleaned (Unicode NFKC, control, zero-width and direction characters removed,
whitespace collapsed). Then each word that is neither in the vocabulary of the current policies
nor in a general English word list (21,358 words, see `data/PROVENANCE.md`) is replaced by the
closest current-policy word: same first letter, at most 1 edit for words under 8 letters and 2 for
longer ones, and only when one candidate is strictly closest. Retired versions are never
correction targets. The response reports the original question, `searched_as` and each
correction, and the UI shows them. It can be switched off (`SUPPORTDESK_DISABLE_SPELLING=1`).
Measured cost: about 0.02 ms per question.

## 4. Decision rules

For the fused ranking the engine computes the top score and the margin over the best section of
any *other* policy (sections of the same policy do not count as competitors). It answers only if
the score reaches `min_score`, the margin reaches `min_margin`, and the question has at least
`min_terms` content words. In the final configuration a question with exactly two content words
is allowed an answer, but only against the stricter `short_min_score` and `short_min_margin`; a one-word question
always gets a clarification. Otherwise it returns a clarification with up to three candidate topics.

Retired notice: if a filtered-out retired section scores at least as high as the best current
section and the question contains a word, number or two-word phrase found in the retired text but
not in the current one, the response carries a retired-policy notice (which version, when it was
retired) followed by the current rule. The second condition is there because retired and current
versions of a section share most of their words.

Region: a keyword list detects EU countries in the question, or the caller passes `region`. When a
region applies, its addendum replaces the global section it overrides; otherwise the answer notes
that an addendum exists.

Answer sentences: the top section is split into sentences; each is scored by IDF-weighted overlap
with the question, and the best one or two are returned in document order, with character offsets
so the UI can highlight them inside the quoted source.

## 5. Tuning (dev split only)

Baseline configuration: `scripts/tune.py` ran a grid search per system (fusion weights for the hybrids, four
thresholds for every system) maximising end-to-end accuracy on the 75 dev questions, and selected
`hybrid_embed` (84.0% on dev). That configuration is kept as `config/systems_baseline.json`.

The final configuration changed the objective to an explicit cost: a wrong answer (wrong citation, or an answer to
a question that should be declined) costs 2, an unnecessary clarification costs 1. Settings are
compared by the mean cost over 5 x 5-fold stratified cross-validation inside dev (seed 20261214),
so that a threshold is not chosen because it happens to fit one or two of the 75 questions. The
two short-question thresholds are fitted with the help of `data/eval/dev_short_probe.jsonl`, 26
two-word questions written for this purpose (18 answerable, 8 not); the probe is tuning data and
is never reported as a result. Result for `hybrid_embed`: `min_score` 0.34, `min_margin` 0.04,
`min_terms` 2, `short_min_score` 0.36, `short_min_margin` 0.22, same fusion weights as before;
cross-validated cost 18.0, dev accuracy 88.0%. The cost curve is in `docs/RESULTS.md`.

The frozen test split was not opened for any of this. The final configuration was designed from
dev failures only.

## 6. Results on the frozen test split

**The test split has been evaluated twice.** It was evaluated once with the baseline configuration
(2026-12-14T04:16:20Z). The system was then changed using dev data only and the final
configuration was evaluated once (2026-12-14T05:48:36Z). The final number is therefore a second
evaluation of the same 72 questions and is slightly less clean than a first one; both evaluations
are logged in
`reports/test_evaluation_log.jsonl`.

| System | Baseline accuracy | Final accuracy | Final Recall@3 | Final MRR |
|---|---|---|---|---|
| bm25 (lexical baseline) | 70.8% | 70.8% | 94.4% | 0.920 |
| hybrid_tfidf (fallback without the model) | 75.0% | 73.6% | 92.6% | 0.911 |
| hybrid_rrf | 80.6% | 72.2% | 94.4% | 0.941 |
| embed | 84.7% | 83.3% | 100.0% | 0.938 |
| hybrid_embed (selected) | 84.7% | 90.3% | 100.0% | 0.960 |

The full eight-system table with confidence intervals, citation correctness, abstention errors and
latency is in `docs/RESULTS.md`.

Reading the results honestly:

- The selected system went from 61 to 65 of 72 (84.7% to 90.3%). The 95% intervals, 76.4-93.1%
  and 83.3-95.9%, overlap widely: on 72 questions a gain of four questions is encouraging, not
  proven.
- The gain is the typo category: 6 of 11 to 11 of 11. Five questions were fixed (Q068, Q072, Q073,
  Q074, Q079) and one was lost (Q053, a paraphrase whose margin of 0.040 falls just under the new
  0.04 threshold). Paraphrases went from 79.2% to 75.0% and are now the weakest large category;
  regional stayed at 2 of 3.
- Wrong answers did not increase: still 0 of 18 questions answered that should have been declined,
  and still one wrong citation (Q008). Unnecessary clarifications went from 10 to 6 of 54.
- When the selected system answered, the citation was the expected one 97.9% of the time (47 of
  48 answers).
- Every stale test question got a retired-policy notice, and no notice was shown on a question
  that was not stale.
- The cost-based tuning made the systems without embeddings more cautious. The fallback
  `hybrid_tfidf` went from 75.0% to 73.6% accuracy while its wrong answers went from 4 to 0 and
  its unnecessary clarifications from 14 to 19 of 54; `hybrid_rrf` went from 80.6% to 72.2%. That
  is what a cost of 2 for a wrong answer asks for, but it lowers accuracy, and it was not changed
  after seeing the test numbers.
- Dev and test agree for the selected system (88.0% and 90.3%).

## 7. Error analysis (real failures from the frozen test runs)

The baseline configuration had 11 failures of the selected system; the final configuration has 7 (Q003, Q008, Q014, Q040, Q050, Q053,
Q109), all listed in `docs/RESULTS.md`. Three baseline failures, with the cause found by re-running
the question and their status in the final configuration:

**Q008 (paraphrase) - wrong section cited.** "What happens to the workspace if the customer never
pays the overdue balance?" Expected POL-BILL-003-S2 (workspace goes read-only on day 15, full
suspension on day 30). The system answered from POL-BILL-003-S3 ("Paying the outstanding balance
restores full access..."), fused score 0.450 against 0.443 for the expected section. Cause: the
question's words "pays" and "balance" appear in the restore-access section, and the question is
about *not* paying. Neither word matching nor a small embedding model handles the negation. Both
sections belong to the same policy, so the margin rule, which only compares against other
policies, did not trigger a clarification. This is the only wrong citation in the test run and the
most serious error type, because the agent gets a confident answer to a different question.
Final configuration: unchanged, still the one wrong citation.

**Q079 (typo) - unnecessary clarification.** "delet my acount". The expected section,
POL-ACCT-004-S1, was ranked first with a score of 0.340, which equals the tuned `min_score` of
0.34, but the question has only two content words, and the tuned `min_terms` of 3 turns every
question that short into a clarification. The rule was learned on dev, where it removes vague
questions such as "How do I cancel?"; here it blocks a short question whose meaning is clear.
Final configuration: answered correctly. The question is searched as "delet my account" (one word corrected),
scores 0.564 with a margin of 0.226 and passes the stricter short-question bar. The fix was
designed on dev typo and short-probe questions, not on this case.

**Q109 (regional) - unnecessary clarification.** "Erasure request from a customer in Spain, what
is the deadline?" The region was detected as EU, but the top-ranked section was POL-DATA-002-S2
(permanent erasure of workspace content, 0.357) just ahead of the expected EU addendum
POL-DATA-004-EU-S1 (0.346). The word "erasure" pulls towards the data-retention policy. The margin
between two different policies was 0.012, under the threshold (0.03 in the baseline configuration, 0.04 in the final one),
so the engine asked for clarification both times. That is the abstention rule working as designed on a question that really does sit
between two policies, but the label says it should have been answered.

Pattern across the 11 baseline failures: 10 were clarifications where an answer was expected (5
typo, 4 paraphrase, 1 regional). Pattern across the 7 failures of the final configuration: 6 clarifications (5
paraphrase, 1 regional) and the one wrong citation. Three of the six clarifications have a top
score between 0.327 and 0.331, just under `min_score` 0.34; the other three fail the margin.
Lowering either threshold was more expensive on dev because it lets wrong answers through.

Also tried: a cross-encoder re-ranker, a logistic-regression decision model, a
sentence-level embedding channel and other fusion weights. None of them beat the cross-validated
cost of 18.0 on dev, so none was adopted (`reports/rejected_experiments.json`).

## 8. Public-data benchmark (separate)

To test retrieval on questions this project did not write, `scripts/public_benchmark.py` uses the
Bitext customer-support dataset (CDLA-Sharing-1.0; provenance in `data/PROVENANCE.md`). After
dropping duplicate utterances, 24,274 of 26,872 rows remain. For each of the 27 intents, 3
"articles" are built from agent responses and 40 customer utterances are sampled as queries
(1,080 queries, 225 carrying the dataset's typo flag, 81 articles). An article is relevant when it
comes from the query's intent. Fusion weights are the ones from the fictional dev split; nothing
is tuned on this data. Running the script a second time with the baseline weights gave exactly the same
Recall@1, Recall@3 and MRR for all eight systems (only the retrieval time moved by about a
millisecond); the table below is the current run.

| System | Recall@1 | Recall@3 | MRR |
|---|---|---|---|
| bm25 | 80.3% | 90.6% | 0.863 |
| hybrid_tfidf | 80.9% | 93.1% | 0.875 |
| embed | 86.7% | 96.9% | 0.917 |
| hybrid_embed | 90.0% | 98.1% | 0.940 |

The ordering of systems is the same as on the fictional corpus, which is some evidence that the
choice of `hybrid_embed` is not an artefact of self-written questions. It does not show anything
about citations, abstention, version handling or answer quality, and the dataset is
template-generated by its publisher, so it is easier than real tickets.

## 9. Explainability

Each evidence card shows the contribution of every question word to the fused score. For BM25 and
TF-IDF this is an exact decomposition (the per-term parts add up to the component score). For the
embedding component there is no such decomposition, so the contribution is the drop in cosine
similarity when the word is removed from the question. SHAP was not used: retrieval scores here
are either already additive or come from a similarity that leave-one-out describes directly, and
this is the honest alternative. Explanations dominate latency for the embedding systems (about 79
ms median with them, about 18 ms without, in the evaluation of the final configuration; 82 and 19 in the
baseline evaluation). A like-for-like comparison of baseline and final code on dev, alternated on
the same hardware, shows no measurable change (`reports/latency_dev.json`).

## 10. Experiment tracking

MLflow (`mlflow-skinny`) with a local file store in `./mlruns` (git-ignored), plus an append-only
JSON-lines log in `experiments/runs.jsonl` that is committed. Each tuning and evaluation run logs
parameters, thresholds and metrics per system.

## 11. Reproducibility

Fixed seeds for the split, the bootstrap, the SVD and the public-benchmark sampling. Pinned
requirements. The frozen split hash is checked by a test. Accuracy metrics are deterministic;
latency is not.
