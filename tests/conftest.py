from __future__ import annotations

import pytest

from civic_rag.models import Chunk, Document, Hit


@pytest.fixture
def matter_record() -> dict:
    return {
        "id": "ocd-bill/philly-1",
        "jurisdiction": "philadelphia",
        "identifier": "230001",
        "title": "Ordinance establishing a protected bike lane on Spruce Street",
        "classification": "Bill",
        "status": "Passed",
        "introduced_date": "2023-01-19",
        "sponsors": ["Jamie Gauthier", "Mark Squilla"],
        "actions": [
            {
                "date": "2023-01-19T10:00:00",
                "action": "Introduced and Referred",
                "body": "Streets and Services",
            },
            {
                "date": "2023-03-02T10:00:00",
                "action": "Passed",
                "body": "City Council",
                "tally": "16-1",
            },
        ],
        "sources": [{"url": "https://phila.legistar.com/LegislationDetail.aspx?ID=1"}],
    }


@pytest.fixture
def event_record() -> dict:
    return {
        "id": "ocd-event/philly-1",
        "jurisdiction": "philadelphia",
        "name": "Stated Meeting of City Council",
        "organization_name": "City Council",
        "start_date": "2023-03-02T10:00:00",
        "location": "Council Chambers",
        "status": "passed",
        "items": [
            {
                "order": 1,
                "title": "230001",
                "matter_title": "Protected bike lane on Spruce",
                "matter_type": "Bill",
                "matter_status": "Passed",
                "votes": [
                    {"person_name": "Gauthier", "option": "yes"},
                    {"person_name": "Squilla", "option": "yes"},
                ],
            }
        ],
        "sources": [{"url": "https://phila.legistar.com/MeetingDetail.aspx?ID=1"}],
    }


@pytest.fixture
def docs() -> list[Document]:
    return [
        Document(
            id="d1",
            source_id="ocd-matter/1",
            kind="matter",
            jurisdiction="philadelphia",
            identifier="230001",
            title="Protected bike lane on Spruce",
            body="230001: Protected bike lane on Spruce\nStatus: Passed\nSponsors: Gauthier",
            source_url="https://example.invalid/1",
        ),
        Document(
            id="d2",
            source_id="ocd-matter/2",
            kind="matter",
            jurisdiction="philadelphia",
            identifier="230002",
            title="Resolution honoring the Eagles",
            body="230002: Resolution honoring the Eagles\nStatus: Adopted",
            source_url="https://example.invalid/2",
        ),
    ]


@pytest.fixture
def hits(docs: list[Document]) -> list[Hit]:
    return [
        Hit(
            chunk=Chunk(id=f"{d.id}#0", document_id=d.id, ord=0, text=d.body),
            document=d,
            score=1.0 - i * 0.1,
        )
        for i, d in enumerate(docs)
    ]
