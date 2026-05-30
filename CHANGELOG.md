# Changelog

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
