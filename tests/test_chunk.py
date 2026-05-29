from civic_rag.chunk import chunk_document
from civic_rag.models import Document


def _doc(body: str) -> Document:
    return Document(
        id="d",
        source_id="ocd/1",
        kind="matter",
        jurisdiction="philadelphia",
        identifier="X",
        title="t",
        body=body,
    )


def test_short_doc_is_one_chunk():
    chunks = chunk_document(_doc("short body"), max_chars=1200)
    assert len(chunks) == 1
    assert chunks[0].id == "d#0"
    assert chunks[0].text == "short body"


def test_long_doc_splits_on_paragraphs():
    body = "\n\n".join([f"paragraph {i} " + "x" * 200 for i in range(10)])
    chunks = chunk_document(_doc(body), max_chars=400, overlap=50)
    assert len(chunks) > 1
    # Every chunk after the first carries the tail of the previous as overlap.
    for c in chunks[1:]:
        assert c.text.startswith(chunks[c.ord - 1].text[-50:])


def test_paragraph_bigger_than_max_is_hard_wrapped():
    body = "x" * 5000
    chunks = chunk_document(_doc(body), max_chars=500, overlap=50)
    assert len(chunks) >= 10
    assert all(len(c.text) <= 600 for c in chunks)  # 500 + 50 overlap header at most
