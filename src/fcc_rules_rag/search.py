"""Six ways to find passages for a question. Each can be measured alone."""

from dataclasses import dataclass

import psycopg

from . import models
from .store import vector

DEPTH = 100  # how many candidates each side contributes to the hybrid
RERANKED = 40

BM25 = """
    select p.id,
           sum(t.idf * w.count * 2.2 / (w.count + 1.2 * (0.25 + 0.75 * p.length / c.average_length))) as score
    from (select distinct lexeme from unnest(to_tsvector('english', %(question)s))) q
    join terms t on t.term = q.lexeme
    join postings w on w.term = q.lexeme
    join passages p on p.id = w.passage
    cross join corpus c
    group by p.id
    order by score desc, p.id
    limit %(limit)s
"""

# Postgres's own ranking: no notion of rare words. Any word may match, as in BM25.
BUILT_IN = """
    with q as (
        select string_agg(quote_literal(lexeme), ' | ')::tsquery as query
        from unnest(to_tsvector('english', %(question)s))
    )
    select p.id, ts_rank_cd(to_tsvector('english', p.content), q.query, 1) as score
    from passages p, q
    where to_tsvector('english', p.content) @@ q.query
    order by score desc, p.id
    limit %(limit)s
"""

VECTORS = """
    select id, -(embedding <#> %(vector)s::halfvec) as score
    from passages
    order by embedding <#> %(vector)s::halfvec
    limit %(limit)s
"""

# Reciprocal rank fusion: scores of the two sides can't be compared, places can.
HYBRID = f"""
    with words as (select id, row_number() over (order by score desc, id) as place from ({BM25}) b),
         meaning as (select id, row_number() over (order by score desc, id) as place from ({VECTORS}) v)
    select id, coalesce(1.0 / (60 + words.place), 0) + coalesce(1.0 / (60 + meaning.place), 0) as score
    from words full join meaning using (id)
    order by score desc, id
"""

METHODS = ["built-in", "bm25", "vectors", "hybrid", "hybrid + reranker", "vectors + reranker"]
BEST = METHODS[-1]


@dataclass(frozen=True)
class Hit:
    id: int
    section: str
    path: str
    content: str
    body: list[list[str]]
    score: float


def search(db: psycopg.Connection, question: str, method: str = BEST, limit: int = 10,
           embedding: list[float] | None = None) -> list[Hit]:  # fmt: skip
    """The best passages first. `embedding` skips the model when the question's vector is already known."""
    if method not in ("built-in", "bm25") and embedding is None:
        embedding = models.embed_question(question)
    values = {"question": question, "vector": vector(embedding) if embedding else None, "limit": limit}
    if method.endswith(" + reranker"):
        candidates = search(db, question, method.removesuffix(" + reranker"), RERANKED, embedding)
        scores = models.rerank(question, [c.content for c in candidates])
        ranked = sorted(zip(scores, candidates, strict=True), key=lambda pair: -pair[0])
        return [Hit(**{**vars(hit), "score": score}) for score, hit in ranked[:limit]]
    if method == "hybrid":
        ranking = f"select * from ({HYBRID}) h limit {int(limit)}"
        values["limit"] = DEPTH
    else:
        ranking = {"built-in": BUILT_IN, "bm25": BM25, "vectors": VECTORS}[method]
    sql = f"""select r.id, p.section, p.path, p.content, p.body, r.score::float8
              from ({ranking}) r join passages p using (id) order by r.score desc, r.id"""
    return [Hit(*record) for record in db.execute(sql, values)]
