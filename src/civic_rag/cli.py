"""Typer CLI: ingest, ask, stats."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from civic_rag import __version__
from civic_rag.answer import answer as run_answer
from civic_rag.chunk import chunk_document
from civic_rag.embed import get_embedder
from civic_rag.eval import (
    evaluate_item,
    load_gold,
    render_markdown,
    score_answer,
    summarize,
)
from civic_rag.ingest import from_convene, load_jsonl
from civic_rag.retrieve import retrieve
from civic_rag.store import Store

app = typer.Typer(
    add_completion=False,
    help="Ask questions about city council legislation. Pulls from Legistar via convene.",
    no_args_is_help=True,
)
console = Console()


def _default_db() -> Path:
    return Path.cwd() / "civic-rag.db"


@app.command()
def version() -> None:
    """Print version."""
    console.print(__version__)


@app.command()
def ingest(
    source: str = typer.Argument(
        ...,
        help="Path to a convene NDJSON/JSON file, or a jurisdiction slug like 'philly'.",
    ),
    kind: str = typer.Option(
        "matters", help="When pulling from convene live: 'matters' or 'events'."
    ),
    since: str | None = typer.Option(None, help="--since passthrough to convene (YYYY-MM-DD)."),
    until: str | None = typer.Option(None, help="--until passthrough to convene (YYYY-MM-DD)."),
    db: Path = typer.Option(None, help="SQLite path. Defaults to ./civic-rag.db."),
) -> None:
    """Load documents into the index.

    If `source` is a path to an existing file, read it. Otherwise treat it as a
    convene jurisdiction slug and shell out to `convene`.
    """
    db = db or _default_db()
    src_path = Path(source)
    if src_path.exists():
        docs = list(load_jsonl(src_path))
        console.print(f"loaded {len(docs)} records from {src_path}")
    else:
        docs = list(from_convene(source, kind=kind, since=since, until=until))
        console.print(f"loaded {len(docs)} records from convene {source}/{kind}")

    if not docs:
        console.print("[yellow]nothing to index[/]")
        raise typer.Exit(0)

    embedder = get_embedder()
    with Store(db, dim=embedder.dim) as store:
        store.upsert_documents(docs)
        all_chunks = []
        for d in docs:
            all_chunks.extend(chunk_document(d))
        # Batch the embed call once for speed.
        vecs = embedder.encode([c.text for c in all_chunks])
        store.upsert_chunks(all_chunks, vecs)
        d_count, c_count = store.count()
    console.print(f"[green]indexed[/]: {d_count} documents, {c_count} chunks at {db}")


@app.command()
def ask(
    question: str = typer.Argument(..., help="The question to ask."),
    db: Path = typer.Option(None, help="SQLite path. Defaults to ./civic-rag.db."),
    k: int = typer.Option(8, help="How many chunks to send to the model."),
    show_sources: bool = typer.Option(False, "--show-sources", help="Print retrieved chunks."),
) -> None:
    """Retrieve and answer."""
    db = db or _default_db()
    if not db.exists():
        console.print(f"[red]no index at {db}[/]. run `civic-rag ingest` first.")
        raise typer.Exit(1)

    embedder = get_embedder()
    with Store(db, dim=embedder.dim) as store:
        hits = retrieve(question, store, embedder, k=k)

    if not hits:
        console.print("[yellow]no matches[/]")
        raise typer.Exit(0)

    if show_sources:
        t = Table(title="retrieved", show_lines=False)
        t.add_column("#", justify="right")
        t.add_column("id")
        t.add_column("title")
        t.add_column("score", justify="right")
        for i, h in enumerate(hits, start=1):
            t.add_row(str(i), h.document.identifier, h.document.title[:60], f"{h.score:.4f}")
        console.print(t)

    a = run_answer(question, hits)
    console.print(Panel(a.text, title="answer"))
    if a.citations:
        t = Table(title="cited", show_lines=False)
        t.add_column("id")
        t.add_column("title")
        t.add_column("url")
        for c in a.citations:
            t.add_row(c.identifier, c.title[:60], c.source_url or "")
        console.print(t)


@app.command()
def stats(
    db: Path = typer.Option(None, help="SQLite path."),
) -> None:
    """Print index stats."""
    db = db or _default_db()
    if not db.exists():
        console.print(f"[red]no index at {db}[/]")
        raise typer.Exit(1)
    embedder = get_embedder()
    with Store(db, dim=embedder.dim) as store:
        d, c = store.count()
        by_kind = store.count_by("kind")
        by_juris = store.count_by("jurisdiction")
        earliest, latest = store.date_range()

    console.print(f"documents: {d}\nchunks:    {c}\npath:      {db}")
    if by_kind:
        kinds = "  ".join(f"{k or 'unknown'}={n}" for k, n in by_kind)
        console.print(f"by kind:   {kinds}")
    if len(by_juris) > 1 or (by_juris and by_juris[0][0]):
        juris = "  ".join(f"{j or 'unknown'}={n}" for j, n in by_juris)
        console.print(f"by city:   {juris}")
    if earliest and latest:
        console.print(f"dates:     {earliest} → {latest}")


@app.command(name="eval")
def eval_cmd(
    gold: Path = typer.Argument(..., help="Path to the gold-set JSONL."),
    db: Path = typer.Option(None, help="SQLite path. Defaults to ./civic-rag.db."),
    report: Path = typer.Option(None, help="Write a Markdown report to this path."),
    answer_each: bool = typer.Option(
        False, "--answer", help="Also generate Claude answers and score must_say/must_not_say."
    ),
    kinds: list[str] = typer.Option(
        None,
        "--kind",
        help=(
            "Only score items whose `kind` matches. Repeat for several "
            "(e.g. --kind specific --kind yes-no-with-cite). Default: all."
        ),
    ),
) -> None:
    """Run the eval harness over a gold-set JSONL and print metrics.

    Mechanical metrics (retrieval@k, MRR) run without an API key. Adding
    `--answer` also calls the model for each question and scores the answer
    against the gold must_say / must_not_say keywords.
    """
    db = db or _default_db()
    if not db.exists():
        console.print(f"[red]no index at {db}[/]")
        raise typer.Exit(1)

    items = load_gold(gold)
    if kinds:
        wanted = set(kinds)
        before = len(items)
        items = [it for it in items if it.kind in wanted]
        if not items:
            console.print(
                f"[red]no items match --kind {sorted(wanted)} "
                f"(gold set has {before} items)[/]"
            )
            raise typer.Exit(2)
    embedder = get_embedder()
    results = []
    with Store(db, dim=embedder.dim) as store:
        for item in items:
            r = evaluate_item(item, store, embedder)
            if answer_each:
                hits = [
                    h
                    for h in (
                        retrieve(item.question, store, embedder, k=8)
                    )
                ]
                ans = run_answer(item.question, hits)
                r.answer_text = ans.text
                r.must_say_passed, r.must_not_say_passed = score_answer(item, ans.text)
            results.append(r)

    summary = summarize(results)
    console.print(f"\n[bold]civic-rag eval[/] · n={summary.n}")
    for k in (1, 3, 5, 10):
        console.print(f"  recall@{k}: {summary.retrieval_at_k.get(k, 0):.2%}")
    console.print(f"  MRR:       {summary.mrr:.3f}")
    if summary.correctness is not None:
        console.print(f"  answer correctness: {summary.correctness:.2%}")
    if summary.negative_handled is not None:
        console.print(f"  negative handled:   {summary.negative_handled:.2%}")

    if report:
        md = render_markdown(results, summary)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(md)
        console.print(f"\n[green]report written:[/] {report}")
