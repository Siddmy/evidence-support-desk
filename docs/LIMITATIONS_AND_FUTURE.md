# Limitations and future work

## What has not been tested

| Item | Status |
|---|---|
| Docker image (`Dockerfile`, `docker-compose.yml`) | UNTESTED. Not built or run yet. |
| GitHub Actions workflow | Not yet run on GitHub. The same commands were run locally. |
| macOS | Not run on a Mac. Developed and tested on Linux with Python 3.12.3; the quickstart uses only standard `venv` and `pip` commands. |
| Real support tickets | Never evaluated on real customer or agent questions. |
| Load, concurrency, long uptime | Not tested. Latency was measured one request at a time, in-process. |
| Browsers other than Chromium | Not tested. The UI checks ran in headless Chromium only. |
| Screen readers and keyboard-only use | Not tested beyond the Enter key submitting a question. |
| A clean install from `requirements.txt` | Done in a fresh clone with a fresh virtual environment on Linux (`pip check` clean). Not repeated on a second operating system. |
| Mermaid diagrams on GitHub | Rendered locally with Mermaid 12.4.1; GitHub's own rendering has not been checked. |

## Limitations of the evaluation

- **Self-written data.** The same author wrote the policies and the questions. Real questions are
  messier, mix several issues and refer to account details. The reported accuracy is an upper
  bound on what to expect from real traffic.
- **The test split has been evaluated twice.** Once with the baseline configuration and once with
  the final configuration. The final configuration was designed on dev only, but its test number
  is a second evaluation of the same questions, not a first one, and should be read as slightly
  optimistic. Any further change needs new held-out questions.
- **Small test split.** 72 questions; the 95% interval for the selected system is 83.3% to 95.9%
  (76.4% to 93.1% for the baseline configuration); the intervals overlap, so the improvement of four questions is not statistically proven.
  Per-category groups are tiny (3 regional questions). Differences of a few points between systems
  are not meaningful.
- **A few dev questions were looked at during development.** Six smoke-test questions were pinned
  to the dev split for that reason. The test split was not used for any tuning or selection.
- **Public benchmark is retrieval only**, on template-generated utterances, with "relevance"
  defined by intent label.
- **Latency numbers are from one small shared virtual machine** while other jobs were running.
- **The short-question probe was not written blind.** Its 26 questions were written after the
  baseline test results were known in aggregate. They are tuning data only, but this is a weaker
  guarantee than questions written before any test evaluation.
- **Thresholds are fitted on 75 dev questions.** The grid search is exhaustive and per system; at
  this size the optimum is noisy, and the approach would not scale to many more parameters.

## Limitations of the system

- **Still cautious.** The selected system asked for clarification on 6 of 54 answerable test
  questions (10 with the baseline configuration). Five of the six are reworded questions; that is now the weakest
  category (75.0% on test, 68.0% on dev).
- **The fallback without the embedding model is much more cautious.** `hybrid_tfidf` declined 19
  of 54 answerable test questions (17 of 24 paraphrases) and gave no wrong answer. The cost-based
  tuning chose that; someone who prefers more answers and more mistakes should lower the cost of
  a wrong answer in `scripts/tune.py` and re-tune.
- **Short questions.** One-word questions always get a clarification. Two-word questions are
  answered only with a high score and a wide margin; that bar was set with 26 probe questions
  written by the author, which is thin evidence.
- **Spelling normalisation is simple.** One or two character edits towards words of the current
  policies, same first letter, no context. A wrong first letter ("efund"), two words run together,
  or a misspelling that is itself an English word is not corrected, and a rare correctly spelt
  word that is not in the English list could be changed to a policy word. Every correction is
  shown to the agent. The dev typo questions it was designed on were written by the same author
  as the test typo questions, so the 11 of 11 on test probably overstates real-world typos.
- **No understanding of negation or conditions.** "What if the customer never pays" matched the
  section about what happens when they do pay (failure Q008).
- **Ambiguity is detected only between policies.** Two sections of the same policy that both fit
  are not flagged; the top one is answered.
- **Retired-rule detection is lexical.** It needs a word, number or two-word phrase that occurs
  only in the retired text. A stale question phrased without one gets the current answer without
  the retired notice. It worked on all 8 stale test questions, which were written with such cues.
- **Date before authority.** With the documented rule order, a newer team guideline would beat an
  older company policy if both were marked current. The corpus contains the opposite cases only.
  A production rule set would probably put authority first or forbid the situation in validation.
- **Region detection is a keyword list** of EU country names and a few terms; it knows two
  regions (GLOBAL and EU).
- **One section per answer.** Questions that need two sections (for example a rule and its
  exception) get only the best one.
- **English only**, with a small hand-written stemmer and stop-word list.
- **Everything is in memory** and rebuilt at start-up; fine for a few hundred sections, not for a
  large knowledge base. With the embedding model, loading the engine took between 25 and 63
  seconds (two measurements, under different load) and used about 560 MB of memory. The API builds
  the engine at start-up in the serving process and has no health state for "still loading".
- **No authentication, rate limiting or audit log** on the API.
- **Code structure.** `engine.py` holds the decision, answer building and response formatting. It
  is readable at its current size and should be split if it grows.
- **Tests are tied to the committed corpus.** Several tests assert specific policy IDs and values
  (for example the 14-day refund window). That is deliberate, since the corpus is part of the
  product, but editing a policy means editing tests.
- **The embedded-instruction test covers this design only.** The system is safe against
  instructions in policy text because nothing interprets text. Adding a generative model later
  would remove that guarantee and need its own defences and tests.

## Future work, in the order I would do it

1. Collect real agent questions with outcomes, re-label, and re-measure. Everything else depends
   on this.
2. Partly done: thresholds are chosen by an explicit cost with cross-validation and there is a
   separate bar for short questions. A learned decision model (logistic regression
   on score features) was tried and did not beat the thresholds on 75 dev questions; it needs more
   labelled data.
3. Done: spelling normalisation before retrieval.
4. Detect ambiguity inside a policy, and allow two-section answers.
5. Tried and not adopted: a cross-encoder re-ranker (ms-marco-MiniLM-L-6-v2) for the top
   candidates did not lower the dev cost and took about 7 seconds per question on 2 CPU threads. Worth
   repeating with a model trained on policy-style text and with real questions.
6. Put authority before date in conflict resolution, or reject the conflict at validation time.
7. Run the Docker image and the CI workflow, add a load test.
8. Log questions, outcomes and agent feedback; monitor abstention rate and retired-notice rate.
