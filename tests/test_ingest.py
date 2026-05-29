from civic_rag.ingest import _event_to_document, _matter_to_document


def test_matter_to_document_has_action_trail(matter_record):
    doc = _matter_to_document(matter_record)
    assert doc.kind == "matter"
    assert doc.identifier == "230001"
    assert "Spruce" in doc.title
    assert "Passed" in doc.body
    assert "16-1" in doc.body  # tally rendered
    assert "Gauthier" in doc.body  # sponsor rendered
    assert doc.source_url.startswith("https://phila.legistar.com/")


def test_event_to_document_has_agenda(event_record):
    doc = _event_to_document(event_record)
    assert doc.kind == "event"
    assert "Council Chambers" in doc.body
    assert "Gauthier: yes" in doc.body
    assert doc.introduced_date == "2023-03-02"


def test_matter_without_actions_still_renders():
    rec = {
        "id": "ocd-matter/empty",
        "jurisdiction": "philadelphia",
        "identifier": "230999",
        "title": "Bare bill",
        "sources": [],
    }
    doc = _matter_to_document(rec)
    assert doc.body.startswith("230999: Bare bill")
    assert doc.source_url is None
