# Verification

What has been checked by actually running it, and what has not.

## Verified by execution (Linux, Python 3.12)

- **Clean install:** a fresh clone with a fresh virtual environment installed from `requirements.txt` with no workaround; `pip check` was clean.
- **Tests:** 177 passed with the embedding model installed; 176 passed and 1 skipped in a fresh clone without it.
- **Lint:** `ruff check .` is clean.
- **Evaluation reproduces:** re-running the evaluation gave the same non-latency numbers as the committed `reports/metrics.json`. The public benchmark numbers reproduced for all 8 systems.
- **Test split integrity:** the SHA256 of the frozen test split is unchanged from the value committed before tuning, and `reports/test_evaluation_log.jsonl` records exactly 2 evaluations of it.
- **API:** every route answered as expected on a running server, including the 422 cases (empty, too long, unknown system), 404, a misspelt question, abstention on a no-answer question, and an instruction-like question returned as quoted text only.
- **UI:** a Playwright script clicked through every control on the running app and took the screenshots in `docs/screenshots/` (`docs/screenshots/ui_check.json`).
- **GitHub Actions:** the workflow (lint, corpus check, tests without the embedding model) passed on GitHub (Ubuntu, Python 3.12) on the first push; it runs on every push and pull request.

## Not verified

- **Docker:** `Dockerfile` and `docker-compose.yml` have never been built or run.
- **macOS:** the quickstart was run on Linux only.
- **Mermaid on GitHub:** the diagrams were rendered locally to SVG and PNG, not checked on GitHub.
- **Generalisation:** the accuracy gain from spelling normalisation and recalibrated abstention has not been confirmed on questions that were never evaluated before.
