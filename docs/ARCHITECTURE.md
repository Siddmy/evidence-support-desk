# Architecture

Two diagrams: what exists and runs today, and a design for how it could be run in production.
Only the first one has been built.

## 1. Current local architecture (built and tested)

Everything runs in one Python process and lives in memory. There is no database, no queue and no
external service. The same engine object is used by the API, the evaluation scripts and the tests.

```mermaid
flowchart LR
    subgraph Data["Versioned files in git"]
        C["corpus/policies/*.yaml<br/>policy versions + sections"]
        Q["data/eval/*.jsonl<br/>dev split, short probe,<br/>frozen test split + SHA256"]
        CFG["config/systems.json<br/>weights + thresholds tuned on dev"]
    end
    subgraph Load["Load time"]
        V["Schema validation<br/>(pydantic, cross-references)"]
        R["Conflict resolution<br/>status, then effective date, then authority"]
        CUR["Current sections"]
        FIL["Filtered-out versions<br/>kept for display, never cited"]
    end
    subgraph Index["In-memory index"]
        B["BM25"]
        W["Word TF-IDF"]
        CH["Character n-gram TF-IDF"]
        L["LSA (SVD)"]
        E["Sentence embeddings<br/>(optional, CPU)"]
    end
    subgraph Ask["Per question"]
        N["Clean input<br/>+ spelling normalisation"]
        F["Score fusion<br/>weighted sum or RRF"]
        D{"Decision rules<br/>score, margin, word count,<br/>retired match, region"}
        A["Extractive answer<br/>+ exact citation + quote"]
        CL["Clarification request<br/>+ candidate topics"]
        X["Term contributions"]
    end
    C --> V --> R
    R --> CUR --> Index
    R --> FIL --> Index
    N --> F
    CUR -->|vocabulary| N
    Index --> F --> D
    CFG --> F
    CFG --> D
    D -->|strong, unambiguous| A
    D -->|weak or ambiguous| CL
    F --> X
    API["FastAPI<br/>/ask /policies /metrics /health"] --> N
    UI["Single-page UI<br/>static HTML + JS, no CDN"] --> API
    Q --> EV["scripts/tune.py (dev data only)<br/>scripts/evaluate.py (frozen test)"]
    EV --> API
    EV --> T["MLflow file store ./mlruns<br/>+ experiments/runs.jsonl"]
    EV --> M["reports/metrics.json"] --> API
```

The same diagram rendered from the Mermaid source above by `scripts/render_mermaid.py` (Mermaid
12.4.1 bundle in a local headless Chromium, no Docker; SVG next to it in `docs/figures/`):

![Current local architecture, rendered from the Mermaid source](figures/architecture_local_mermaid.png)

A simpler hand-laid-out drawing of the same flow, made with matplotlib by
`scripts/draw_architecture.py` (a drawing, not a Mermaid render):

![Current local architecture, matplotlib drawing](figures/architecture_local.png)

### Components

| Component | File | Responsibility |
|---|---|---|
| Corpus schema | `src/supportdesk/corpus.py` | Parse YAML, validate fields and cross-references, decide which version of each policy is current |
| Text handling | `src/supportdesk/text.py` | Input cleaning (Unicode, control characters), tokenising, light stemming, stop words, sentence splitting |
| Spelling | `src/supportdesk/spelling.py`, `resources/english_words.txt` | Replace misspelt question words by the closest word of the current policies; never touches known English words |
| Retrieval | `src/supportdesk/retrieval.py` | Five scoring components, fusion, per-term explanations |
| Engine | `src/supportdesk/engine.py` | Answer / clarify / retired-notice decision, extractive answer, citations |
| Evaluation | `src/supportdesk/evaluate.py` | Metrics, bootstrap intervals, latency measurement |
| Tracking | `src/supportdesk/tracking.py` | MLflow file store and JSONL run log |
| API + UI | `src/supportdesk/api.py`, `src/supportdesk/static/index.html` | HTTP endpoints, validation, single-page interface |

### Design choices worth knowing

- Retired, draft and out-voted versions are indexed too, but in a separate pool. They are used for
  two things only: telling the agent "that rule was retired, here is the current one", and the
  "show filtered-out versions" panel. They can never be cited as the answer.
- Policy text is treated as data from end to end. The engine only ever scores, slices and quotes it.
  There is no generative model and no code path that interprets policy text, so an instruction
  written inside a policy has nothing to act on. The UI inserts it with `textContent`, never as HTML.
- Fusion weights and thresholds live in a config file, not in code, and that file is written only
  by the tuning script, which reads only the dev split.

## 2. Proposed production architecture (proposed design, not deployed)

**Nothing in this section has been built, deployed or load-tested.** It is a design sketch of how
the same logic could be operated for a real support team.

```mermaid
flowchart LR
    subgraph Authoring["Policy authoring (proposed design, not deployed)"]
        CMS["Policy repository<br/>pull-request review"]
        CI["CI: schema validation,<br/>conflict report, regression eval"]
    end
    subgraph Offline["Index build job (proposed design, not deployed)"]
        IB["Index builder"]
        ART["Versioned index artifact<br/>object storage"]
        REG["Experiment and model registry"]
    end
    subgraph Online["Serving (proposed design, not deployed)"]
        GW["API gateway<br/>auth, rate limits"]
        SVC["Answer service replicas<br/>stateless, index in memory"]
        VS["Vector + keyword search service<br/>only if the corpus outgrows memory"]
    end
    subgraph Feedback["Monitoring (proposed design, not deployed)"]
        LOG["Request log<br/>question, citation, scores, outcome"]
        DASH["Dashboards: abstention rate,<br/>latency, retired-notice rate"]
        REV["Agent feedback<br/>helpful / wrong citation"]
        LAB["Labelling queue<br/>new evaluation questions"]
    end
    CMS --> CI --> IB --> ART --> SVC
    IB --> REG
    Agent["Support agent desktop"] --> GW --> SVC
    SVC -.-> VS
    SVC --> LOG --> DASH
    Agent --> REV --> LAB --> CI
```

Rendered from the Mermaid source above by `scripts/render_mermaid.py` (still a proposal, nothing here is deployed):

![Proposed production architecture, rendered from the Mermaid source](figures/architecture_production_mermaid.png)

What would have to be true before this is real: authentication and tenant isolation, a
blue/green index swap so a policy edit never serves a half-built index, a labelled set built from
real agent questions, alerting on abstention-rate drift, and a privacy review of the request log
(questions can contain customer data).
