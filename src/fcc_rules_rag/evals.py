"""Measures each step alone: does the search find the evidence, and does the answer say what the rule says?"""

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from . import models, store
from .answer import SHOWN, write
from .search import METHODS, Hit, search

QUESTIONS = Path(__file__).parents[2] / "evals" / "questions.jsonl"
RESULTS = Path(__file__).parents[2] / "results"


@dataclass(frozen=True)
class Question:
    id: int
    split: str  # everything was tuned on "dev"; "test" was run once at the end
    drawn: str  # "random": from a passage picked by chance. "topic": from something people ask about
    question: str
    section: str | None  # None: the rules have no answer
    also: list[str]  # sections that say the same
    evidence: str | None  # words of the rule that settle it
    facts: list[str]  # patterns a right answer matches, all of them


def questions(split: str) -> list[Question]:
    rows = [Question(**json.loads(line)) for line in QUESTIONS.read_text().splitlines()]
    return [q for q in rows if q.split == split]


def place(question: Question, hits: list[Hit]) -> int | None:
    """Rank of the first passage that holds the evidence. The right section but the wrong paragraph doesn't count."""
    for rank, hit in enumerate(hits, 1):
        if hit.section == question.section and squeeze(question.evidence) in squeeze(hit.content):
            return rank
    return None


def squeeze(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def eval_search(split: str, variants: list[str], methods: list[str] = METHODS) -> dict:
    asked = [q for q in questions(split) if q.section]
    vectors = {q.id: models.embed_question(q.question) for q in asked}
    table = []
    for variant in variants:
        with store.connect(variant) as db:
            for method in methods:
                start = time.perf_counter()
                places = {q.id: place(q, search(db, q.question, method, 20, vectors[q.id])) for q in asked}
                seconds = (time.perf_counter() - start) / len(asked)
                table.append({"variant": variant, "method": method, **scores(list(places.values())),
                              "milliseconds": round(1000 * seconds, 1), "places": places})  # fmt: skip
    return {"split": split, "questions": len(asked), "runs": table}


def scores(places: list[int | None]) -> dict[str, float]:
    found = {f"found in {k}": sum(p is not None and p <= k for p in places) for k in (1, 3, 5, 10, 20)}
    return {**found, "mrr": round(mean(1 / p if p and p <= 10 else 0 for p in places), 3)}


FROM_MEMORY = """You answer questions about the rules of the US Federal Communications Commission.

1. answered: false if you don't know, or if those rules don't cover it.
2. section: the section of Title 47 of the Code of Federal Regulations that says so, such as 90.35.
3. answer: one or two short sentences in plain words for someone who isn't a lawyer. Give the number, time or limit. \
A question that can be answered with yes or no gets that as the first word."""

MEMORY_SHAPE = {
    "type": "object",
    "properties": {"answered": {"type": "boolean"}, "section": {"type": "string"}, "answer": {"type": "string"}},
    "required": ["answered", "section", "answer"],
    "additionalProperties": False,
}


def eval_answers(split: str, shown: int) -> dict:
    """The whole system, or with shown=0 the same model without any passages."""
    vectors = {q.id: models.embed_question(q.question) for q in questions(split)}

    def one(q: Question) -> dict:
        if shown == 0:
            reply = models.write(FROM_MEMORY, q.question, MEMORY_SHAPE)
            section = re.search(r"\d+\.\d+", reply.get("section", ""))
            text, claimed = reply.get("answer", ""), bool(reply.get("answered"))
            # Generous on purpose: what it says counts, even if it says that it doesn't know
            return grade(q, text, claimed or bool(q.section and matches(q, text)), [section[0]] if section else [])
        with store.connect() as db:
            hits = search(db, q.question, limit=shown, embedding=vectors[q.id])
        a = write(q.question, hits)
        cited = [{"cite": str(c), "quote": c.quote} for c in a.citations]
        verdict = grade(q, a.text, a.answered, [c.section for c in a.citations])
        return {**verdict, "evidence at": place(q, hits), "citations": cited, "invented quotes": a.invented}

    start = time.perf_counter()
    with ThreadPoolExecutor(2) as pool:
        rows = list(pool.map(one, questions(split)))
    seconds = (time.perf_counter() - start) / len(rows)
    return {"split": split, "passages": shown, **totals(rows), "seconds each": round(seconds, 1), "answers": rows}


def grade(q: Question, text: str, answered: bool, cited: list[str]) -> dict:
    if q.section is None:
        verdict = "invented" if answered else "declined"
    elif not answered:
        verdict = "gave up"
    else:
        verdict = "right" if matches(q, text) else "wrong"
    names_it = bool({q.section, *q.also} & set(cited))
    return {"id": q.id, "question": q.question, "answer": text, "verdict": verdict, "names the rule": names_it}


def matches(q: Question, text: str) -> bool:
    return all(re.search(fact, text, re.IGNORECASE) for fact in q.facts)


def totals(rows: list[dict]) -> dict[str, int]:
    count = {v: sum(r["verdict"] == v for r in rows) for v in ("right", "wrong", "gave up", "declined", "invented")}
    return {**count, "right and names the rule": sum(r["verdict"] == "right" and r["names the rule"] for r in rows)}


def eval_index(split: str) -> dict:
    """What the approximate vector index costs in accuracy and saves in time, against comparing with every passage."""
    asked = [store.vector(models.embed_question(q.question)) for q in questions(split)]
    nearest = "select id from passages order by embedding <#> %s::halfvec limit 40"
    lists, times = {}, {}
    with store.connect() as db:
        for name, setting in (("exact", "off"), ("hnsw", "on")):
            db.execute(f"set enable_indexscan = {setting}")
            db.execute(nearest, (asked[0],)).fetchall()  # warm up
            start = time.perf_counter()
            # prepare=False: a prepared statement would keep the plan of the first setting
            lists[name] = [{row[0] for row in db.execute(nearest, (v,), prepare=False)} for v in asked]
            times[name] = round(1000 * (time.perf_counter() - start) / len(asked), 1)
    same = mean(len(a & b) / 40 for a, b in zip(lists["exact"], lists["hnsw"], strict=True))
    return {"questions": len(asked), "same of 40": round(same, 3), "milliseconds": times}


def run(split: str) -> None:
    """Everything the README reports, saved as JSON."""
    RESULTS.mkdir(exist_ok=True)
    save(f"search-{split}", eval_search(split, ["windows", "paragraphs", "structured"]))
    save(f"index-{split}", eval_index(split))
    for name, shown in (("memory", 0), ("passages", SHOWN)):
        result = eval_answers(split, shown)
        print(name, {k: v for k, v in result.items() if k != "answers"})
        save(f"answers-{name}-{split}", result)


def save(name: str, result: dict) -> None:
    (RESULTS / f"{name}.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
