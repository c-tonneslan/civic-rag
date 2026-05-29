"""Final answer generation. Passes the retrieved chunks to Claude as numbered
sources and asks for an answer that cites them by number, then parses the
citation markers back out so the CLI can print them with URLs.

Uses the prompt-caching beta on the system prompt so repeated runs against the
same fixture share a cache prefix. Real-time per-question cost is dominated by
the user message, but the system block is stable so it's the right cut point.
"""

from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING

from civic_rag.models import Answer, Citation, Hit

if TYPE_CHECKING:
    from anthropic import Anthropic

MODEL = "claude-sonnet-4-6"

SYSTEM_PROMPT = """You answer questions about city council legislation and meetings.

You'll get a question and a numbered list of sources pulled from a Legistar
feed. Each source is one piece of legislation (a "matter") or one meeting (an
"event") and includes its bill number, title, status, and action history.

Rules:
- Use only the supplied sources. If they don't say, say so plainly.
- Cite every claim with [n] markers matching the source numbers. You can cite
  more than one on the same sentence: "Council passed it on first reading [2][5]."
- Don't invent bill numbers, sponsor names, or vote tallies. Quote dates exactly
  as they appear in the actions trail.
- Keep it short. Two or three sentences for most questions. A short bulleted
  list only if the question genuinely has parts.
"""


def _format_sources(hits: list[Hit]) -> str:
    lines: list[str] = []
    for i, h in enumerate(hits, start=1):
        d = h.document
        lines.append(f"[{i}] {d.identifier} - {d.title} ({d.kind}, {d.jurisdiction})")
        if d.source_url:
            lines.append(f"    url: {d.source_url}")
        # The chunk text already contains the body; include it indented so the
        # model sees the source boundary clearly.
        for line in h.chunk.text.splitlines():
            lines.append(f"    {line}")
        lines.append("")
    return "\n".join(lines)


def _parse_citations(text: str, hits: list[Hit]) -> list[Citation]:
    seen: set[int] = set()
    for m in re.finditer(r"\[(\d+)\]", text):
        seen.add(int(m.group(1)))
    out: list[Citation] = []
    for n in sorted(seen):
        if 1 <= n <= len(hits):
            d = hits[n - 1].document
            out.append(
                Citation(
                    document_id=d.id,
                    identifier=d.identifier,
                    title=d.title,
                    source_url=d.source_url,
                )
            )
    return out


def answer(
    question: str,
    hits: list[Hit],
    *,
    client: Anthropic | None = None,
    model: str = MODEL,
) -> Answer:
    """Run Claude and return a structured Answer with parsed citations."""
    if client is None:
        from anthropic import Anthropic

        client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    user_block = (
        f"Question: {question}\n\n"
        f"Sources:\n{_format_sources(hits)}\n"
        "Write the answer now."
    )

    resp = client.messages.create(
        model=model,
        max_tokens=600,
        system=[
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": user_block}],
    )

    # Concatenate any text blocks the model returns.
    text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text").strip()
    return Answer(question=question, text=text, citations=_parse_citations(text, hits))
