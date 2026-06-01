# Changelog

## Unreleased

- `civic-rag stats` now breaks documents down by kind (matter / event)
  and by jurisdiction, and reports the date range covered by
  `introduced_date`. Useful when an index has been built from several
  convene pulls and you want to confirm it covers what you expect
  before running a question against it.
- `civic-rag eval --kind <kind>` filters the gold set to one (or several,
  via repeated flags) kinds. Useful when iterating on a specific cohort
  like `--kind negative` or `--kind yes-no-with-cite`.
- `negative_handled` now reads each gold item's `must_not_say` list
  rather than checking for the literal string `"240"`. The old check was
  pinned to Philly 2024 matter ids and silently misgraded answers once
  the index covered any other jurisdiction or year. Negatives without a
  `must_not_say` sit out of the metric instead of being treated as
  vacuous passes.

## 0.2.0 — 2026-05-30

Eval harness and a real baseline.

- 25-question gold set in eval/gold.jsonl covering specific lookups,
  topical searches, yes-no questions with citations, and negative cases.
- src/civic_rag/eval.py: retrieval@k, MRR, must_say / must_not_say
  keyword scoring, optional `--answer` flag to also call the model.
- `civic-rag eval <gold>` CLI; `--report path.md` writes a Markdown
  report with summary, per-question table, and misses.
- Baseline against the Q1 2024 Philly index: recall@1 72.7%,
  recall@5 81.8%, MRR 0.745. Two misses out of eleven items with
  expected matters; both are vocabulary mismatches that a reranker
  should close.
- 5 new unit tests for the metric functions (22 total).

## 0.1.0 — 2026-05-29

First cut. End-to-end Q&A over Legistar matters and events.

- Ingest from convene NDJSON files or by shelling out to the convene CLI
- Paragraph-aware chunking with overlap
- SQLite storage with sqlite-vec for dense kNN and FTS5 for BM25
- Hybrid retrieval with Reciprocal Rank Fusion
- Local sentence-transformers embeddings by default; Voyage AI optional
- Claude with prompt caching on the system block, citation markers parsed out
- Typer CLI: `ingest`, `ask`, `stats`, `--show-sources` flag
- Unit tests across ingest, chunk, retrieve fusion, store, and answer prompting
