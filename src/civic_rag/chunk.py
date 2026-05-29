"""Chunking. Most matters are short (a title + a status + a short action trail),
so we don't shred them. Rule: if the body fits in `max_chars`, emit one chunk.
Otherwise split on blank lines first, then pack greedy with an overlap on each
boundary so a sentence that spans a split isn't lost.
"""

from __future__ import annotations

from civic_rag.models import Chunk, Document


def chunk_document(doc: Document, max_chars: int = 1200, overlap: int = 150) -> list[Chunk]:
    if len(doc.body) <= max_chars:
        return [Chunk(id=f"{doc.id}#0", document_id=doc.id, ord=0, text=doc.body)]

    # Split on blank lines first so we don't cut mid-paragraph if we don't have to.
    paragraphs = [p.strip() for p in doc.body.split("\n\n") if p.strip()]
    chunks: list[str] = []
    buf = ""
    for p in paragraphs:
        if len(buf) + len(p) + 2 <= max_chars:
            buf = f"{buf}\n\n{p}" if buf else p
            continue
        if buf:
            chunks.append(buf)
        if len(p) <= max_chars:
            buf = p
            continue
        # paragraph is bigger than max_chars on its own; hard-wrap it
        i = 0
        while i < len(p):
            chunks.append(p[i : i + max_chars])
            i += max_chars - overlap
        buf = ""
    if buf:
        chunks.append(buf)

    # Tack on overlap between consecutive chunks (tail of previous prepended).
    out: list[Chunk] = []
    for i, text in enumerate(chunks):
        if i > 0 and overlap > 0:
            tail = chunks[i - 1][-overlap:]
            text = f"{tail}\n{text}"
        out.append(Chunk(id=f"{doc.id}#{i}", document_id=doc.id, ord=i, text=text))
    return out
