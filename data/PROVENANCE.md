# Data provenance

## 1. Fictional policy corpus and labelled questions (in this repository)

| Item | Location | Origin | Licence |
|---|---|---|---|
| Tallyfern help-center policies | `corpus/policies/*.yaml` | Written by hand for this project. Tallyfern is a made-up company; no real policy text was copied. | MIT (this repository) |
| Labelled evaluation questions | `data/eval/questions.jsonl`, `dev.jsonl`, `test_frozen.jsonl` | Written by hand for this project, before any tuning. Split hashes in `data/eval/SPLIT_SHA256.json`. | MIT (this repository) |
| Short-question probe | `data/eval/dev_short_probe.jsonl` | 26 two-content-word questions (18 answerable, 8 that should be declined) written by hand after the test evaluation of the baseline configuration and before the test evaluation of the final configuration. Tuning data only: used to set the thresholds for short questions, never reported as a test result. | MIT (this repository) |
| English word list for spelling normalisation | `src/supportdesk/resources/english_words.txt` | 21,358 lower-case words of 3 or more letters, extracted by `scripts/build_lexicon.py` from the WordPiece vocabulary in `tokenizer.json` of `sentence-transformers/all-MiniLM-L6-v2` (the uncased BERT vocabulary). SHA256 `0ce54c069c9fe48480697f8d69c82dbf271d771a5e57f0fb6d5c1f5f94e419c5`. Licence checked on the model card (`license: apache-2.0`). | Apache-2.0 |

## 2. Public benchmark dataset (NOT in this repository)

| Field | Value |
|---|---|
| Name | Bitext Customer Support LLM Chatbot Training Dataset |
| Publisher | Bitext Innovations |
| Source page | https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset |
| Exact file downloaded | `Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv` |
| Download URL (pinned revision) | https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/resolve/430d1a89bd93bd1fa23c16f29dd53e73f0087443/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv |
| Repository revision | `430d1a89bd93bd1fa23c16f29dd53e73f0087443` (last modified on the hub: 2024-07-18T18:19:33.000Z) |
| Licence | CDLA-Sharing-1.0 (Community Data License Agreement - Sharing - Version 1.0), https://cdla.dev/sharing-1-0/ |
| How the licence was verified | The `license` field of the dataset card, read from the Hugging Face dataset API by `scripts/download_public_data.py` at download time, returned `cdla-sharing-1.0`. The dataset repository has no separate licence file; the tag on the card is the publisher's declaration. |
| Login required | No (`gated: false` in the API response; downloaded anonymously) |
| Size | 19,202,474 bytes |
| SHA256 | `6f81102b0100b97b8468eb04368033a23206bf1fde9d53500d5806ec1001a434` |
| Downloaded (UTC) | 2026-12-14T04:02:38Z |
| Stored at | `data/public/raw/bitext_customer_support.csv` (git-ignored; recreate with `python scripts/download_public_data.py`) |

Notes:

- The raw file is never committed or redistributed. Only aggregate metrics computed from it are in `reports/public_benchmark.json`.
- CDLA-Sharing-1.0 is a share-alike data licence: anyone who republishes the data or a modified copy must do so under the same
  licence. This project does not republish it.
- The dataset is "hybrid synthetic" according to its publisher: utterances were generated from templates with linguistic
  variation tags (for example `Z` marks spelling errors). It is independent of this project's own questions, but it is not
  a log of real customer tickets.
- Cleaning steps and row counts are recorded by `scripts/public_benchmark.py` in `reports/public_benchmark.json`
  (`cleaning_audit`) and shown in `docs/RESULTS.md`.
