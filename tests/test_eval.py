from civic_rag.eval import (
    GoldItem,
    ItemResult,
    _hits_to_doc_ids,
    _rank_of_first,
    score_answer,
    summarize,
)
from civic_rag.models import Chunk, Document, Hit


def _doc(source_id: str, identifier: str = "X") -> Document:
    return Document(
        id=source_id.replace("ocd-bill/", ""),
        source_id=source_id,
        kind="matter",
        jurisdiction="philadelphia",
        identifier=identifier,
        title=f"title {identifier}",
        body="body",
    )


def _hit(source_id: str, score: float = 1.0) -> Hit:
    doc = _doc(source_id)
    return Hit(
        chunk=Chunk(id=f"{doc.id}#0", document_id=doc.id, ord=0, text=doc.body),
        document=doc,
        score=score,
    )


def test_hits_to_doc_ids_dedupes_preserving_order():
    hits = [_hit("ocd-bill/a"), _hit("ocd-bill/b"), _hit("ocd-bill/a"), _hit("ocd-bill/c")]
    assert _hits_to_doc_ids(hits) == ["ocd-bill/a", "ocd-bill/b", "ocd-bill/c"]


def test_rank_of_first_picks_earliest():
    doc_ids = ["x", "y", "z", "w"]
    assert _rank_of_first(["z"], doc_ids) == 3
    assert _rank_of_first(["w", "y"], doc_ids) == 2
    assert _rank_of_first(["nope"], doc_ids) is None


def test_score_answer_must_say_and_must_not_say():
    item = GoldItem(
        id="q",
        question="?",
        expected_matters=[],
        must_say=["housing", "trust fund"],
        must_not_say=["cannabis"],
    )
    p1, p2 = score_answer(item, "Council amended the Housing Trust Fund rules.")
    assert p1 and p2
    p1, p2 = score_answer(item, "Council passed the cannabis ordinance.")
    assert not p1 and not p2
    p1, p2 = score_answer(item, "Council amended the Housing Trust Fund and cannabis rules.")
    assert p1 and not p2


def test_summarize_retrieval_at_k_and_mrr():
    g1 = GoldItem(id="q1", question="?", expected_matters=["ocd-bill/a"])
    g2 = GoldItem(id="q2", question="?", expected_matters=["ocd-bill/b"])
    g3 = GoldItem(id="q3", question="?", expected_matters=["ocd-bill/c"])
    r1 = ItemResult(
        item=g1,
        hit_doc_ids=["ocd-bill/a"],
        retrieved_at_k={1: True, 3: True, 5: True, 10: True},
        rank_of_first_match=1,
    )
    r2 = ItemResult(
        item=g2,
        hit_doc_ids=["ocd-bill/x", "ocd-bill/y", "ocd-bill/b"],
        retrieved_at_k={1: False, 3: True, 5: True, 10: True},
        rank_of_first_match=3,
    )
    r3 = ItemResult(
        item=g3,
        hit_doc_ids=["ocd-bill/x"],
        retrieved_at_k={1: False, 3: False, 5: False, 10: False},
        rank_of_first_match=None,
    )
    s = summarize([r1, r2, r3])
    assert s.n == 3
    assert s.retrieval_at_k[1] == 1 / 3
    assert s.retrieval_at_k[3] == 2 / 3
    # MRR = (1 + 1/3 + 0) / 3 ≈ 0.444
    assert abs(s.mrr - (1 + 1 / 3) / 3) < 1e-9


def test_summarize_handles_no_expected_matters():
    g = GoldItem(id="qn", question="?", expected_matters=[], kind="negative")
    r = ItemResult(item=g, hit_doc_ids=["ocd-bill/x"], retrieved_at_k={})
    s = summarize([r])
    # All recall@k values should be zero (no positives to recall).
    assert all(v == 0.0 for v in s.retrieval_at_k.values())
    assert s.mrr == 0.0


def test_negative_handled_follows_must_not_say():
    # The previous metric hardcoded "240" as a stand-in for any Philly 2024
    # matter id. Once the index covered different cities or years it silently
    # broke (a clean negative answer that happened to mention "240" got
    # flagged, and a wrong answer that didn't was treated as correct).
    g_clean = GoldItem(
        id="n1",
        question="Did Council pass anything about X?",
        expected_matters=[],
        must_not_say=["X"],
        kind="negative",
    )
    g_leaky = GoldItem(
        id="n2",
        question="Did Council pass anything about Y?",
        expected_matters=[],
        must_not_say=["Y"],
        kind="negative",
    )
    clean = ItemResult(
        item=g_clean,
        answer_text="No, nothing on that.",
        must_say_passed=True,
        must_not_say_passed=True,
    )
    leaky = ItemResult(
        item=g_leaky,
        answer_text="Yes, Council passed Y.",
        must_say_passed=True,
        must_not_say_passed=False,
    )
    s = summarize([clean, leaky])
    assert s.negative_handled == 0.5


def test_negative_handled_skips_items_without_must_not_say():
    # A negative item with no must_not_say has nothing to grade against; it
    # should be skipped rather than counted as a vacuous pass. With every
    # negative skipped, negative_handled is None.
    g = GoldItem(id="n", question="?", expected_matters=[], kind="negative")
    r = ItemResult(
        item=g,
        answer_text="anything",
        must_say_passed=True,
        must_not_say_passed=None,
    )
    s = summarize([r])
    assert s.negative_handled is None
