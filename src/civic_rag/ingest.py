"""Load convene's JSON output (matters + events) and turn it into Documents.

Two entry points. `load_jsonl(path)` reads a file already produced by
`convene matters ... --format ndjson` or the matching events command.
`from_convene(jurisdiction, kind, ...)` shells out to the convene CLI and
streams its NDJSON output, useful when you've got convene installed already.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterator
from pathlib import Path

from civic_rag.models import Document


def _matter_to_document(record: dict) -> Document:
    parts: list[str] = []
    title = record.get("title") or ""
    identifier = record.get("identifier") or ""
    parts.append(f"{identifier}: {title}".strip(": "))
    if status := record.get("status"):
        parts.append(f"Status: {status}")
    if classification := record.get("classification"):
        parts.append(f"Type: {classification}")
    if sponsors := record.get("sponsors") or []:
        parts.append("Sponsors: " + ", ".join(sponsors))
    if introduced := record.get("introduced_date"):
        parts.append(f"Introduced: {introduced}")

    actions = record.get("actions") or []
    if actions:
        parts.append("Actions:")
        for a in actions:
            line = f"  {a.get('date', '')[:10]} - {a.get('action', '')}"
            if body := a.get("body"):
                line += f" ({body})"
            if tally := a.get("tally"):
                line += f" [{tally}]"
            parts.append(line)

    sources = record.get("sources") or []
    source_url = sources[0]["url"] if sources else None

    return Document(
        id=record["id"],
        source_id=record["id"],
        kind="matter",
        jurisdiction=record["jurisdiction"],
        identifier=identifier or record["id"],
        title=title,
        body="\n".join(parts),
        source_url=source_url,
        introduced_date=record.get("introduced_date"),
        status=record.get("status"),
        sponsors=record.get("sponsors") or [],
    )


def _event_to_document(record: dict) -> Document:
    parts: list[str] = []
    name = record.get("name") or ""
    org = record.get("organization_name") or ""
    start = (record.get("start_date") or "")[:10]
    parts.append(f"{name} - {org} on {start}".strip(" -"))
    if location := record.get("location"):
        parts.append(f"Location: {location}")
    if status := record.get("status"):
        parts.append(f"Status: {status}")

    items = record.get("items") or []
    if items:
        parts.append("Agenda:")
        for it in items:
            title = it.get("matter_title") or it.get("title") or ""
            mt = it.get("matter_type")
            ms = it.get("matter_status")
            line = f"  {it.get('order', '?')}. {title}"
            tags = [t for t in (mt, ms) if t]
            if tags:
                line += f" ({' / '.join(tags)})"
            parts.append(line)
            for v in it.get("votes") or []:
                parts.append(f"    {v['person_name']}: {v['option']}")

    sources = record.get("sources") or []
    source_url = sources[0]["url"] if sources else record.get("agenda_url")

    return Document(
        id=record["id"],
        source_id=record["id"],
        kind="event",
        jurisdiction=record["jurisdiction"],
        identifier=name or record["id"],
        title=name,
        body="\n".join(parts),
        source_url=source_url,
        introduced_date=start or None,
        status=record.get("status"),
    )


def _to_document(record: dict) -> Document | None:
    """Sniff a convene record's id prefix and route it.

    Convene currently writes `ocd-bill/...` for legislation (matching OCD's
    own bill naming) and `ocd-event/...` for meetings. We accept `ocd-matter`
    too in case anyone hand-builds fixtures the older way.
    """
    rid = record.get("id", "")
    if rid.startswith(("ocd-bill", "ocd-matter")):
        return _matter_to_document(record)
    if rid.startswith("ocd-event"):
        return _event_to_document(record)
    return None


def load_jsonl(path: str | Path) -> Iterator[Document]:
    """Read convene's NDJSON output (one record per line) into Documents.

    Convene's `--format json` dumps an array, `--format ndjson` dumps one record
    per line. We handle both: if the first non-blank character is `[` we json.load
    the whole thing.
    """
    p = Path(path)
    text = p.read_text()
    stripped = text.lstrip()
    if stripped.startswith("["):
        records = json.loads(text)
    else:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    for rec in records:
        doc = _to_document(rec)
        if doc is not None:
            yield doc


def from_convene(
    jurisdiction: str,
    kind: str = "matters",
    since: str | None = None,
    until: str | None = None,
    extra_args: list[str] | None = None,
) -> Iterator[Document]:
    """Shell out to convene and stream its NDJSON output.

    Requires `convene` on PATH. `kind` is "matters" or "events".
    """
    cmd = ["convene", kind, jurisdiction, "--format", "ndjson"]
    if since:
        cmd += ["--since", since]
    if until:
        cmd += ["--until", until]
    if extra_args:
        cmd += extra_args

    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        doc = _to_document(json.loads(line))
        if doc is not None:
            yield doc
