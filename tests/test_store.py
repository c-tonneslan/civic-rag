from pathlib import Path

import pytest

from civic_rag.chunk import chunk_document
from civic_rag.models import Document
from civic_rag.store import Store


def _make_docs() -> list[Document]:
    return [
        Document(
            id=f"d{i}",
            source_id=f"ocd-matter/{i}",
            kind="matter",
            jurisdiction="philadelphia",
            identifier=f"23000{i}",
            title=f"title {i}",
            body=f"body {i} keyword{i} bike lane spruce",
        )
        for i in range(3)
    ]


def _fake_vec(seed: int, dim: int) -> list[float]:
    # deterministic, normalized-ish vector. picks one dim to be hot per doc.
    v = [0.001] * dim
    v[seed % dim] = 1.0
    return v


@pytest.fixture
def store(tmp_path: Path) -> Store:
    s = Store(tmp_path / "test.db", dim=8)
    yield s
    s.close()


def test_roundtrip_documents_and_chunks(store: Store):
    docs = _make_docs()
    store.upsert_documents(docs)
    all_chunks = []
    for d in docs:
        all_chunks.extend(chunk_document(d))
    vecs = [_fake_vec(i, 8) for i in range(len(all_chunks))]
    store.upsert_chunks(all_chunks, vecs)
    d_count, c_count = store.count()
    assert d_count == 3
    assert c_count == len(all_chunks)


def test_bm25_finds_keyword(store: Store):
    docs = _make_docs()
    store.upsert_documents(docs)
    chunks = [c for d in docs for c in chunk_document(d)]
    store.upsert_chunks(chunks, [_fake_vec(i, 8) for i in range(len(chunks))])
    hits = store.search_bm25("keyword1", 5)
    assert hits
    # the chunk with 'keyword1' should be the top result
    top_id, _ = hits[0]
    found = store.get_chunk(top_id)
    assert found is not None
    assert "keyword1" in found[0].text


def test_vec_search_returns_nearest(store: Store):
    docs = _make_docs()
    store.upsert_documents(docs)
    chunks = [c for d in docs for c in chunk_document(d)]
    vecs = [_fake_vec(i, 8) for i in range(len(chunks))]
    store.upsert_chunks(chunks, vecs)
    # query that exactly matches the second vector
    q = _fake_vec(1, 8)
    hits = store.search_vec(q, 3)
    assert hits
    top = hits[0][0]
    assert store.get_chunk(top)[0].id == chunks[1].id


def test_count_by_groups_by_kind_and_jurisdiction(store: Store):
    docs = [
        Document(id="m1", source_id="ocd-matter/1", kind="matter",
                 jurisdiction="philadelphia", identifier="1", title="t", body="b"),
        Document(id="m2", source_id="ocd-matter/2", kind="matter",
                 jurisdiction="philadelphia", identifier="2", title="t", body="b"),
        Document(id="e1", source_id="ocd-event/1", kind="event",
                 jurisdiction="chicago", identifier="3", title="t", body="b"),
    ]
    store.upsert_documents(docs)
    assert dict(store.count_by("kind")) == {"matter": 2, "event": 1}
    assert dict(store.count_by("jurisdiction")) == {"philadelphia": 2, "chicago": 1}


def test_count_by_rejects_arbitrary_columns(store: Store):
    # The function interpolates the column name into the SQL, so it has to
    # reject anything outside the small allowlist.
    with pytest.raises(ValueError):
        store.count_by("title")
    with pytest.raises(ValueError):
        store.count_by("body; DROP TABLE documents; --")


def test_date_range_returns_min_max_introduced_date(store: Store):
    docs = [
        Document(id="a", source_id="ocd/a", kind="matter", jurisdiction="phl",
                 identifier="1", title="t", body="b", introduced_date="2024-02-15"),
        Document(id="b", source_id="ocd/b", kind="matter", jurisdiction="phl",
                 identifier="2", title="t", body="b", introduced_date="2024-05-01"),
        Document(id="c", source_id="ocd/c", kind="event", jurisdiction="phl",
                 identifier="3", title="t", body="b"),  # no introduced_date
    ]
    store.upsert_documents(docs)
    assert store.date_range() == ("2024-02-15", "2024-05-01")


def test_date_range_empty_when_no_documents(store: Store):
    assert store.date_range() == (None, None)


def test_upsert_replaces_existing_chunk(store: Store):
    docs = _make_docs()[:1]
    store.upsert_documents(docs)
    chunks = chunk_document(docs[0])
    store.upsert_chunks(chunks, [_fake_vec(0, 8) for _ in chunks])
    # second upsert with new text shouldn't double-count
    store.upsert_chunks(chunks, [_fake_vec(0, 8) for _ in chunks])
    _, c = store.count()
    assert c == len(chunks)
