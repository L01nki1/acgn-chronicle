# acgn-chronicle

Repository: https://github.com/L01nki1/acgn-chronicle
Live demo (course-code protected): https://acgn-chronicle.rkd.icu

`acgn-chronicle` — Python package `acgn_rag`, distribution `acgn-rag` — is a CS5481 Data
Engineering Topic 5 project: an ACGN cross-time archive QA system built on RAG, where every claim
in an answer is traceable to a stored source chunk and the system refuses instead of guessing.

The repository holds the ingestion-to-evaluation pipeline, its wire contract, the retrieval web
page and the archived evaluation evidence. The production QA pipeline is `src/acgn_rag/core/`; the
website and the daily digest consume it only through `KnowledgePort`, as does the external Isla
boundary described in [`contracts/IslaIntegration.md`](contracts/IslaIntegration.md). Model training
or fine-tuning is never part of this repository (compliance C6).

Delivery status and acceptance evidence are recorded in [`docs/DECISIONS.md`](docs/DECISIONS.md)
and [`docs/ROADMAP.md`](docs/ROADMAP.md); archived runs and QA instruments live under
[`eval/`](eval/); per-member records are in [`docs/CONTRIBUTION_LOG.md`](docs/CONTRIBUTION_LOG.md).
This README describes the repository itself and does not track individual pieces of work.

## Architecture

One offline pipeline owns the product. Four adapter families discover and normalize ACGN news;
normalization, entity linking and SimHash clustering produce a deduplicated corpus; a snapshot
freezes the content and its window (`snapshot_id` combines the date and a content hash). Fact
extraction and chunking then produce a publishable fact zone and an internal-only raw zone; chunks
are embedded, cached by encoder identity and stored in Chroma. Retrieval applies vector top-k with
source-type, date and media filters; grounded generation attaches one citation per claim, clips
quoted text to 200 code points, validates citations against the retrieved set and abstains with a
reason when the evidence is insufficient.

`KnowledgePort` is the only boundary a consumer sees. Its structure is defined once in
`src/acgn_rag/core/ports.py`; `contracts/knowledge_port.schema.json` is exported from it, and CI
fails when the two drift. The web page, the daily digest and the external Isla consumer read the
schema and [`contracts/KnowledgePort.md`](contracts/KnowledgePort.md), never the pipeline's Python
internals.

Every experiment is bound to a snapshot id and an encoder identity. Evaluation archives live in
[`eval/runs/`](eval/runs/), one directory per run, holding answers, labels, metrics and the
resolved evidence.

## Final results

The delivered system covers ingestion → three-year snapshot → chunk / embed / store → retrieval →
grounded answers with per-claim citations → human-graded evaluation. Every acceptance gate is
recorded in [`docs/DECISIONS.md`](docs/DECISIONS.md), and the evidence runs are archived under
[`eval/runs/`](eval/runs/).

Delivery set — 34 questions (27 answerable, 7 unanswerable), every gold span asserted as a verbatim
slice of the stored page body:

| Metric | Result |
|---|---|
| Retrieval hit@5 | 26/27 (96.3%) |
| MRR | 0.85 |
| Unanswerable questions refused | 7/7 |
| False refusals (answerable) | 1/27 — the same item as the single retrieval miss |
| False answers | 0 |
| Citation containment | 1.0 (n = 26), 0 violations |
| Answer correctness (human-graded) | 92.3% — 24 fully correct, 2 partially correct, 0 incorrect (n = 26) |

Retrieval, abstention and citation figures come from the archived, window-verified adopted run
[`eval/runs/eval-bge-m3-Ap-live-adopted-r1`](eval/runs/eval-bge-m3-Ap-live-adopted-r1); answer
correctness is the human grading of the 2026-11-21 post-fix delivery run. The frozen 32-item
research set with first-party gold stays the gate instrument — its lower hit rate reflects
first-party pages that carry headlines but no full bodies — while the delivery set measures the
product against media-gold pages that are fully present in the snapshot. Protocol:
[`docs/EVAL_PROTOCOL.md`](docs/EVAL_PROTOCOL.md).

Chunking was compared before adoption: A (512/64), A′ (256/0) and A0 (512/0) ran on the same frozen
index and QA set, and A′ was adopted for the final lane (equal hit@5, higher MRR and more
gold-at-rank-1).

## Project organization

| Path | Contents |
|---|---|
| `src/acgn_rag/core/` | The production pipeline: contract ports, ingestion, fact extraction, chunking, embedding, two-zone storage, retrieval, grounded generation and evaluation. `ports.py` is the contract source of truth. |
| `src/acgn_rag/web/` | FastAPI host and the static citation page; a `KnowledgePort` consumer. |
| `src/acgn_rag/daily/` | Daily digest consumer scaffold; not part of the delivered QA path. |
| `contracts/` | Cross-language `KnowledgePort` schema, protocol reference, Isla boundary and examples. |
| `scripts/` | Repeatable entry points: backfill, index build, evaluation, schema export, demo and the local check runner. |
| `eval/` | Frozen research set, delivery set, calibration data, dedup sweep and archived run records. |
| `data/` | Untracked corpus, snapshots, indexes and caches; rebuildable, never committed. |
| `tests/` | Offline suites, including contract checks and the compliance assertions. |
| `docs/` | Project, roadmap, decisions, evaluation protocol, compliance, sources, runbook and onboarding. |
| `.github/workflows/` | CI: lint, format, contract sync and offline tests on Ubuntu, macOS and Windows. |

## Run locally

Python **3.13** is the project baseline (`.python-version`; `uv.lock` pins the environment). Install
[uv](https://docs.astral.sh/uv/), then:

```bash
uv sync --extra dev                      # provisions 3.13 + .venv from uv.lock; no model download, no torch
uv run python scripts/install_hooks.py   # optional: run the gates locally on commit/push
cp .env.example .env                     # fill in keys only when you need the LLM (loaded by load_settings)
```

> `[embed]` (sentence-transformers + torch), `[store]` (chromadb) and `[llm]` (the
> OpenAI-compatible client) are heavy or service-facing extras; install on demand:
> `uv sync --extra dev --extra embed --extra store --extra llm`. On Linux `pyproject.toml` already
> resolves the CPU torch wheel — that wheel runs the tests, but a GPU index build needs a CUDA
> wheel, see `docs/RUNBOOK.md` §3.5. Plain `pip install -e ".[dev]"` still works for the lightweight
> local setup. The corpus itself is distributed out of band — `docs/RUNBOOK.md` §2 is the only place
> with those steps.

### Reproduce the demo in one command

```bash
uv run python scripts/demo.py            # /snapshots -> /retrieve -> /ask, offline, then exits
uv run python scripts/demo.py --json     # the same transcript as JSON
```

It drives the real ASGI app through an HTTP test client with the fixed mock backend, so the printed
payloads are the wire shapes a browser receives. Expect one citation per result card with publisher,
`source_type`, date, URL and `chunk_id`; a citation the page cannot attribute (a blank field, a
non-HTTP(S) URL) is dropped whole, and the transcript counts what the page would draw; an empty
result and an explicit refusal print as different states.

### Open the page

```bash
uv run python -m acgn_rag.web          # http://127.0.0.1:8000
```

The first screen runs a default query. Quotes are clipped again client-side to 200 code points, and a
citation URL opens the original source in a new window (`noopener noreferrer`). Details:
[`src/acgn_rag/web/README.md`](src/acgn_rag/web/README.md).

### Call the wire contract directly

```bash
uv run python -m acgn_rag.web &        # the mock host from above
curl -sS http://127.0.0.1:8000/snapshots
curl -sS -X POST http://127.0.0.1:8000/ask -H 'Content-Type: application/json' \
  -d '{"text":"第二季什么时候开播？","top_k":3,"snapshot_id":"20261030-abcdef012345"}'
```

The commands above serve the **mock** backend. `scripts/smoke_e2e.py` is an in-process smoke test,
not a route server: it builds an isolated index with a hash encoder, calls `/ask` through
`TestClient` with a stub answer client, and exits with a report.

### Build an index and run the evaluation

```bash
python scripts/backfill.py --since 2026-07-30 --until 2026-10-28   # WP1 backfill
python scripts/build_index.py --config A                           # WP2 index build
python scripts/run_eval.py --config A --snapshot <snapshot_id>     # WP5 evaluation
```

To produce live answers, add the `llm` extra and pass `--answerer live`; the full sequence, including
the Colab GPU lane and the encoder-identity rules, is in `docs/RUNBOOK.md` §1–§3 and §3.8.

## Check the repository

CI runs the four gates on **every branch push** (feedback before a PR) and again on **every PR**
(the merge gate), on Ubuntu, macOS and Windows with Python 3.13. Merging with a red check is
blocked by the repository ruleset. Optional local hooks only make feedback faster — nothing breaks
if you skip them. Which moment runs what: [`docs/ONBOARDING.md`](docs/ONBOARDING.md) §2.1.

The order below is the order they run in, and **they stop at the first red one** — a green `pytest`
says nothing about formatting or about the contract schema. This table is what to read when
something is red:

| # | Gate | Command | What it catches | If it fails |
|---|---|---|---|---|
| 1 | Lint | `ruff check .` | unused imports, shadowed names, import order | fix by hand |
| 2 | Format | `ruff format --check .` | any file that was edited but never formatted | `ruff format .` |
| 3 | Contract | `python scripts/export_schema.py --check` | `ports.py` edited without re-exporting the schema | `python scripts/export_schema.py`, commit the JSON **in the same commit** |
| 4 | Tests | `pytest -q` | real failures, zero network | read the test; never relabel it `network` to hide it |

Two things this catches that people miss: **editing `ports.py` and forgetting step 3** (the JSON is a
committed artifact, not a build output), and **step 2** — a docs or comment edit can still fail
formatting while lint stays green. `*.md` is excluded from formatting on purpose (`docs/` may hold
illustrative pseudo-code with column-aligned comments); `.py` files are formatted strictly.

Running them locally before pushing is never required. If you want the same four in one command (or
after a red CI run, to reproduce it):

```bash
python scripts/check.py            # all four gates, same order as CI, stops at the first failure
python scripts/check.py --fix      # apply ruff fixes first, then gate
```

CI installs `dev`, `store` and `llm` with `uv sync --frozen --extra dev --extra store --extra llm`,
so the Chroma tests run on all three platforms. It does not install the `embed` extra or torch;
encoder tests use deterministic fakes and numpy from `dev`. Tests make no external requests,
download no models and make no live LLM calls.

## Workstreams

| Workstream | Scope | Main path |
|---|---|---|
| WP1 · A | source discovery, ingestion, normalization, dedup, snapshots | `src/acgn_rag/core/ingest/` |
| WP2 · F | fact extraction, chunking, embedding, storage | `src/acgn_rag/core/{facts,chunk,embed,store}/` |
| WP3 · E | retrieval | `src/acgn_rag/core/retrieve/` |
| WP4 · B | grounded generation, abstention, compliance | `src/acgn_rag/core/ground/` |
| WP5 · D+E | QA sets, metrics, evaluation, run archives | `src/acgn_rag/core/eval/`, `eval/` |
| WP6 · C | web page, daily digest | `src/acgn_rag/web/`, `src/acgn_rag/daily/` |

Gate ownership and acceptance criteria are in [`docs/ROADMAP.md`](docs/ROADMAP.md); weekly per-member
records are in [`docs/CONTRIBUTION_LOG.md`](docs/CONTRIBUTION_LOG.md).

## Repository rules

1. **Tests do not use the network.** `tests/conftest.py` intercepts sockets; cases that genuinely
   need it are marked `@pytest.mark.network` and excluded by default. CI is allowed to go online only
   while installing dependencies — during tests there is zero outbound traffic (no live crawling, no
   model download, no LLM call).
2. **Any contract change must be re-exported.** Edit `ports.py` without running
   `python scripts/export_schema.py` and CI fails.

## Documentation

| Document | Purpose |
|---|---|
| [`docs/PROJECT.md`](docs/PROJECT.md) | What we built and why: Topic 5 requirements, data flow, six invariants, compliance in one screen. |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | Work breakdown, acceptance phases, gates and ownership. |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | The decision log and recorded gate outcomes. |
| [`docs/EVAL_PROTOCOL.md`](docs/EVAL_PROTOCOL.md) | QA annotation, retrieval / abstention / citation rules and the run archive format. |
| [`docs/RUNBOOK.md`](docs/RUNBOOK.md) | Commands, failure modes and the corpus rebuild procedure. |
| [`docs/COMPLIANCE.md`](docs/COMPLIANCE.md) | The implementation spec for C1–C6. |
| [`docs/SOURCES.md`](docs/SOURCES.md) | Source inventory, crawl rules and acceptance thresholds. |
| [`docs/ONBOARDING.md`](docs/ONBOARDING.md) | Environment, branches, PR checklist and platform differences. |
| [`docs/CONTRIBUTION_LOG.md`](docs/CONTRIBUTION_LOG.md) | Per-member weekly record of delivered work, blockers and next steps. |
