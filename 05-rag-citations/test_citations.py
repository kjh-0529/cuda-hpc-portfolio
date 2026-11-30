"""Run with: python -m pytest 05-rag-citations"""
from citations import (best_scores, format_context, is_not_found, normalize_answer,
                       parse_citations, strip_citations)


def test_parse_single_and_multiple():
    assert parse_citations("Paris [2].", k=5) == [2]
    assert parse_citations("Paris [2][1] and [2]", k=5) == [2, 1]
    assert parse_citations("Paris [1, 3]", k=5) == [1, 3]


def test_parse_drops_out_of_range_and_non_numeric():
    assert parse_citations("x [0] [6] [a] [3]", k=5) == [3]
    assert parse_citations("no citation here", k=5) == []


def test_strip_citations():
    assert strip_citations("Paris [2][1].") == "Paris."
    assert strip_citations("Paris [1, 3]") == "Paris"


def test_not_found_variants():
    assert is_not_found("NOT_FOUND")
    assert is_not_found("not found")
    assert not is_not_found("Paris [1]")


def test_numbered_context_matches_citation_numbers():
    chunks = [{"title": "A", "para": 0, "text": "alpha"}, {"title": "B", "para": 4, "text": "beta"}]
    ctx = format_context(chunks)
    assert ctx.startswith("[1] (A, paragraph 0)\nalpha")
    assert "[2] (B, paragraph 4)\nbeta" in ctx
    assert format_context(chunks, numbered=False) == "alpha\n\nbeta"


def test_squad_scoring():
    assert normalize_answer("The  Eiffel Tower!") == "eiffel tower"
    em, f1 = best_scores("Eiffel Tower", ["the Eiffel Tower", "tower"])
    assert em == 1.0 and f1 == 1.0
    em, f1 = best_scores("in Paris France", ["Paris"])
    assert em == 0.0 and 0 < f1 < 1
