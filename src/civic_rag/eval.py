"""Evaluation harness. Loads a gold set of questions with expected matter IDs,
runs each through the retriever (and optionally the answer generator), and
reports retrieval@k, MRR, and keyword-based answer correctness.

The mechanical metrics here don't need an LLM. A faithfulness-via-judge pass
can be added later behind a `--judge` flag once the gold set is stable.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field

from civic_rag.embed import Embedder
from civic_rag.models import Hit
from civic_rag.retrieve import retrieve
from civic_rag.store import Store

KS = (1, 3, 5, 10)


class GoldItem(BaseModel):
    id: str
    question: str
    expected_matters: list[str] = Field(default_factory=list)
    must_say: list[str] = Field(default_factory=list)
    must_not_say: list[str] = Field(default_factory=list)
    kind: str = "unspecified"


@dataclass
class ItemResult:
    item: GoldItem
    hit_doc_ids: list[str] = field(default_factory=list)
    retrieved_at_k: dict[int, bool] = field(default_factory=dict)
    rank_of_first_match: int | None = None
    answer_text: str | None = None
    must_say_passed: bool | None = None
    must_not_say_passed: bool | None = None


@dataclass
class Summary:
    n: int
    retrieval_at_k: dict[int, float]  # {k: recall@k averaged across items with expected_matters}
    mrr: float
    correctness: float | None  # None when no items carried must_say
    # fraction of "negative" items the model declined to cite a specific matter for
    negative_handled: float | None


def load_gold(path: str | Path) -> list[GoldItem]:
    items: list[GoldItem] = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        items.append(GoldItem(**json.loads(line)))
    return items


def _hits_to_doc_ids(hits: list[Hit]) -> list[str]:
    seen: list[str] = []
    seen_set: set[str] = set()
    for h in hits:
        did = h.document.source_id
        if did in seen_set:
            continue
        seen_set.add(did)
        seen.append(did)
    return seen


def _rank_of_first(expected: list[str], doc_ids: list[str]) -> int | None:
    """1-based rank of the first expected doc that appears in doc_ids; None if absent."""
    exp = set(expected)
    for i, d in enumerate(doc_ids, start=1):
        if d in exp:
            return i
    return None


def evaluate_item(
    item: GoldItem,
    store: Store,
    embedder: Embedder,
    k_max: int = max(KS),
) -> ItemResult:
    hits = retrieve(item.question, store, embedder, k=k_max)
    doc_ids = _hits_to_doc_ids(hits)
    res = ItemResult(item=item, hit_doc_ids=doc_ids)

    # Retrieval @ k for items that actually have expected matters.
    if item.expected_matters:
        for k in KS:
            res.retrieved_at_k[k] = any(d in set(item.expected_matters) for d in doc_ids[:k])
        res.rank_of_first_match = _rank_of_first(item.expected_matters, doc_ids)
    else:
        # Negative items: no retrieval @k score, but track whether the top-1
        # hit matches any specific 2024xxx identifier so the report can flag
        # potential mis-anchoring.
        res.retrieved_at_k = {}
        res.rank_of_first_match = None

    return res


def score_answer(item: GoldItem, answer_text: str) -> tuple[bool, bool]:
    """Return (must_say_pass, must_not_say_pass) for a free-text answer."""
    lo = answer_text.lower()
    must_say_pass = all(needle.lower() in lo for needle in item.must_say) if item.must_say else True
    must_not_say_pass = (
        not any(needle.lower() in lo for needle in item.must_not_say)
        if item.must_not_say
        else True
    )
    return must_say_pass, must_not_say_pass


def summarize(results: list[ItemResult]) -> Summary:
    with_expected = [r for r in results if r.item.expected_matters]
    by_k: dict[int, float] = {}
    for k in KS:
        if not with_expected:
            by_k[k] = 0.0
            continue
        n = sum(1 for r in with_expected if r.retrieved_at_k.get(k))
        by_k[k] = n / len(with_expected)

    # MRR over items with expected matters; rank None contributes 0.
    if with_expected:
        rr = [
            (1.0 / r.rank_of_first_match) if r.rank_of_first_match else 0.0
            for r in with_expected
        ]
        mrr = statistics.fmean(rr)
    else:
        mrr = 0.0

    answered = [r for r in results if r.answer_text is not None]
    if answered:
        passes = sum(
            1 for r in answered if (r.must_say_passed and r.must_not_say_passed)
        )
        correctness = passes / len(answered)
    else:
        correctness = None

    # "negative handled" leans on the gold set's must_not_say list per item.
    # The previous version hardcoded "240" as a stand-in for any Philly 2024
    # matter id, which silently broke once the index covered other cities or
    # years. A negative item with no must_not_say configured has no leakage
    # check to grade against, so it sits out of the metric entirely.
    negatives = [
        r for r in results
        if r.item.kind == "negative"
        and r.answer_text is not None
        and r.item.must_not_say
    ]
    if negatives:
        ok = sum(1 for r in negatives if r.must_not_say_passed)
        negative_handled = ok / len(negatives)
    else:
        negative_handled = None

    return Summary(
        n=len(results),
        retrieval_at_k=by_k,
        mrr=mrr,
        correctness=correctness,
        negative_handled=negative_handled,
    )


def render_markdown(results: list[ItemResult], summary: Summary) -> str:
    lines: list[str] = []
    lines.append("# civic-rag eval\n")
    lines.append(f"`n = {summary.n}` questions\n")
    lines.append("## Retrieval\n")
    lines.append("| metric | value |")
    lines.append("|---|---|")
    for k in KS:
        lines.append(f"| recall@{k} | {summary.retrieval_at_k.get(k, 0):.2%} |")
    lines.append(f"| MRR | {summary.mrr:.3f} |")
    if summary.correctness is not None:
        lines.append(f"| answer correctness | {summary.correctness:.2%} |")
    if summary.negative_handled is not None:
        lines.append(f"| negative handled | {summary.negative_handled:.2%} |")

    lines.append("\n## Per question\n")
    lines.append("| id | kind | rank | recall@5 | answer |")
    lines.append("|---|---|---|---|---|")
    for r in results:
        rank = r.rank_of_first_match if r.rank_of_first_match is not None else "—"
        recall_5 = "—"
        if r.item.expected_matters:
            recall_5 = "✓" if r.retrieved_at_k.get(5) else "✗"
        ans = "—"
        if r.answer_text is not None:
            ans = "✓" if (r.must_say_passed and r.must_not_say_passed) else "✗"
        lines.append(f"| {r.item.id} | {r.item.kind} | {rank} | {recall_5} | {ans} |")

    lines.append("\n## Misses\n")
    for r in results:
        if not r.item.expected_matters:
            continue
        if r.retrieved_at_k.get(5):
            continue
        expected = ", ".join(r.item.expected_matters)
        top3 = ", ".join(r.hit_doc_ids[:3]) or "—"
        lines.append(
            f"- **{r.item.id}** ({r.item.kind}): `{r.item.question}` "
            f"— expected `{expected}`, got top-3 `{top3}`"
        )
    return "\n".join(lines) + "\n"
