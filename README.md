# civic-rag

Ask plain-English questions about city council legislation, get cited answers.

Pulls data from [Legistar](https://webapi.legistar.com/) via [convene](https://github.com/c-tonneslan/convene), indexes it with hybrid retrieval (BM25 + dense embeddings, fused with RRF), and asks Claude for an answer that cites the matters and meetings it used. The whole index sits in a single SQLite file via [sqlite-vec](https://github.com/asg017/sqlite-vec) and FTS5, so there's no vector DB to run.

```
$ civic-rag ingest philly --kind matters --since 2024-01-01
loaded 1,832 records from convene philly/matters
indexed: 1,832 documents, 1,912 chunks at ./civic-rag.db

$ civic-rag ask "what did Council do about street vending in 2024?"
╭─ answer ─────────────────────────────────────────────────────────────────╮
│ Council passed two bills tightening sidewalk vending rules in 2024.      │
│ Bill 240114 banned vending within 50 feet of certain SEPTA entrances     │
│ and passed 13-3 on May 9 [1]. Bill 240389 added a separate permit class │
│ for prepared food and passed unanimously on October 31 [2].             │
╰──────────────────────────────────────────────────────────────────────────╯
```

## Why

Most "chat with your PDF" RAG demos use synthetic or scraped content. City
council data is messy in a useful way: short titles, long action histories,
votes attached to agenda items, bill numbers that look the same across years.
It's a real test of whether your retrieval and citation handling hold up.

The project also doubles as a working example of hybrid retrieval (BM25 +
dense) over [sqlite-vec](https://github.com/asg017/sqlite-vec) without a
managed vector DB.

## Install

```sh
pip install civic-rag
# or, from source:
git clone https://github.com/c-tonneslan/civic-rag
cd civic-rag
pip install -e ".[dev]"
```

You need an Anthropic API key:

```sh
export ANTHROPIC_API_KEY=sk-ant-...
```

By default civic-rag embeds with a small local sentence-transformers model
(`all-MiniLM-L6-v2`, 384 dim, ~80MB, CPU). Set `VOYAGE_API_KEY` to switch to
Voyage AI's `voyage-3` (1024 dim) for production-quality retrieval, no code
change required.

## Use

You can either point civic-rag at a file convene already wrote:

```sh
convene matters philly --since 2024-01-01 --format ndjson > philly-2024.ndjson
civic-rag ingest philly-2024.ndjson
```

Or let civic-rag shell out to convene for you:

```sh
civic-rag ingest philly --kind matters --since 2024-01-01
civic-rag ingest philly --kind events --since 2024-01-01
```

Then ask:

```sh
civic-rag ask "did Council pass anything about housing trust fund?"
civic-rag ask "who sponsored the 2024 short-term rental bill?" --show-sources
```

## How it works

- **Ingest** flattens each Matter (legislation) or Event (meeting) into a
  single text body. For matters, that's the bill number, title, status,
  sponsor list, and the full action trail with dates and tallies. For events,
  it's the meeting time, location, and the agenda with per-item votes.
- **Chunking** is paragraph-aware with overlap, but most matters fit in a
  single chunk so the index stays small.
- **Storage** is one SQLite file: a regular `documents` table, a `chunks`
  table, an FTS5 virtual table for BM25, and a `vec0` virtual table for the
  embeddings. Chunk rowids tie all three together.
- **Retrieval** runs BM25 and a dense kNN in parallel, then fuses with
  Reciprocal Rank Fusion (RRF, k=60). RRF is the cheap honest thing to do
  when you don't have training data to calibrate the score scales.
- **Answer** passes the top-k chunks to Claude as a numbered source list and
  asks for an answer that cites them by number. The CLI then parses the `[n]`
  markers back out and prints the source URLs alongside.

## Eval

`civic-rag eval eval/gold.jsonl --db data/philly.db` runs the gold set (25
questions about Q1 2024 Philadelphia legislation) and reports retrieval@k,
MRR, and answer correctness. `--report eval/report.md` writes a Markdown
report with per-question status and a misses section.

Mechanical metrics need no API key. Add `--answer` to also call the model on
each question and score against the gold `must_say` / `must_not_say` keyword
lists.

Baseline on the current index (sentence-transformers + sqlite-vec + BM25
hybrid, RRF k=60):

| metric | value |
|---|---|
| recall@1 | 72.7% |
| recall@3 | 72.7% |
| recall@5 | 81.8% |
| recall@10 | 81.8% |
| MRR | 0.745 |

Misses on the baseline are mostly vocabulary mismatches between the question
("predatory landlords") and the bill text ("penalties on applicants"). A
reranker pass between retrieve and answer should close most of that gap.

## Status

v0.2 has the eval harness and a defensible baseline. Reranker, Voyage
embeddings as default, and Anthropic judge for faithfulness are next.

## License

MIT.
