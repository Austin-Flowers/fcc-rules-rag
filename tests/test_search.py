import math
from collections import Counter

import pytest

from fcc_rules_rag import models, search
from fcc_rules_rag.evals import place, questions

ASKED = [q for q in questions("dev") if q.section]


def test_bm25_equals_the_formula(db):
    """The same ranking worked out in Python, from the same word stems."""
    question = "How many watts can a CB radio transmitter put out?"
    stems = [r[0] for r in db.execute("select lexeme from unnest(to_tsvector('english', %s))", (question,))]
    counts: dict[int, Counter] = {}
    for id, term, n in db.execute(
        "select p.id, lexeme, cardinality(positions) from passages p, unnest(to_tsvector('english', content))"
    ):
        counts.setdefault(id, Counter())[term] = n
    lengths = {id: c.total() for id, c in counts.items()}
    average = sum(lengths.values()) / len(lengths)

    def score(id: int) -> float:
        total = 0.0
        for stem in stems:
            having = sum(stem in c for c in counts.values())
            idf = math.log(1 + (len(counts) - having + 0.5) / (having + 0.5))
            n = counts[id][stem]
            total += idf * n * 2.2 / (n + 1.2 * (0.25 + 0.75 * lengths[id] / average))
        return total

    hits = search.search(db, question, "bm25", 20)
    assert [h.score for h in hits] == pytest.approx(sorted(map(score, counts), reverse=True)[:20])
    assert [h.score for h in hits] == pytest.approx([score(h.id) for h in hits])


@pytest.mark.parametrize(("method", "least"), [("bm25", 17), ("vectors", 25), ("hybrid", 22)])
def test_the_evidence_is_found(db, question_vectors, method, least):
    """In 500 passages it's easier than in 13,000. A drop below these counts means a broken query."""
    found = [place(q, search.search(db, q.question, method, 5, question_vectors[q.id])) for q in ASKED]
    assert sum(p is not None for p in found) >= least


def test_the_reranker_has_the_last_word(db, question_vectors, monkeypatch):
    monkeypatch.setattr(models, "rerank", lambda question, passages: [-len(p) for p in passages])
    q = ASKED[0]
    hits = search.search(db, q.question, "vectors + reranker", 5, question_vectors[q.id])
    candidates = search.search(db, q.question, "vectors", search.RERANKED, question_vectors[q.id])
    assert [len(h.content) for h in hits] == sorted(len(c.content) for c in candidates)[:5]


def test_more_rows_than_the_index_gives_by_default(db, question_vectors):
    assert len(search.search(db, "anything", "vectors", 100, question_vectors[ASKED[0].id])) == 100


def test_a_question_without_a_known_word(db):
    assert search.search(db, "xyzzy?", "bm25") == []
