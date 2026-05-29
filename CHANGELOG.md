# Changelog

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
