from types import SimpleNamespace

from civic_rag.answer import _format_sources, _parse_citations, answer


def test_format_sources_numbers_them(hits):
    text = _format_sources(hits)
    assert "[1]" in text and "[2]" in text
    assert "230001" in text and "230002" in text
    assert "example.invalid/1" in text


def test_parse_citations_only_keeps_valid_indices(hits):
    text = (
        "Council passed the bike lane bill [1]. "
        "The Eagles resolution was adopted [2]. Bogus [99]."
    )
    cits = _parse_citations(text, hits)
    ids = [c.identifier for c in cits]
    assert ids == ["230001", "230002"]


def test_parse_citations_deduplicates(hits):
    text = "Sentence one [1]. Sentence two [1][2]. Sentence three [2]."
    cits = _parse_citations(text, hits)
    assert [c.identifier for c in cits] == ["230001", "230002"]


def test_answer_passes_system_with_cache_control(hits, monkeypatch):
    """The Anthropic call uses cache_control on the system prompt prefix."""
    seen: dict[str, object] = {}

    class FakeClient:
        def __init__(self):
            self.messages = self

        def create(self, **kwargs):
            seen.update(kwargs)
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text="Yes, it passed 16-1 [1].")]
            )

    a = answer("did the bike lane pass?", hits, client=FakeClient())
    assert a.text.startswith("Yes")
    assert a.citations[0].identifier == "230001"
    system = seen["system"]
    assert isinstance(system, list)
    assert system[0]["cache_control"] == {"type": "ephemeral"}
    # The user message should include numbered sources.
    user_content = seen["messages"][0]["content"]
    assert "[1]" in user_content and "Sources:" in user_content
