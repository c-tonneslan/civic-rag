from civic_rag.retrieve import reciprocal_rank_fusion


def test_rrf_promotes_items_that_show_up_in_both():
    bm25 = [("a", 1.0), ("b", 0.5), ("c", 0.1)]
    dense = [("c", 0.9), ("a", 0.7), ("d", 0.2)]
    fused = reciprocal_rank_fusion([bm25, dense])
    ids = [cid for cid, _ in fused]
    assert ids[0] in ("a", "c")
    assert "a" in ids and "c" in ids and "b" in ids and "d" in ids
    # 'a' shows up rank 1 then rank 2 -> 1/61 + 1/62, 'c' shows up rank 3 then 1
    # -> 1/63 + 1/61. 'a' should beat 'c'.
    assert ids[0] == "a"


def test_rrf_handles_a_single_ranker():
    only = [("x", 0.9), ("y", 0.1)]
    fused = reciprocal_rank_fusion([only])
    assert [cid for cid, _ in fused] == ["x", "y"]


def test_rrf_handles_empty_rankings():
    assert reciprocal_rank_fusion([[]]) == []
    assert reciprocal_rank_fusion([]) == []
