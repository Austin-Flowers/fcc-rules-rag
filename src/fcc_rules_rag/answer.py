"""Writes an answer from the passages found, and lets nothing through that can't be traced to the text.

The model never writes a citation. It copies the words that settle the question, and the code looks up which paragraph
they stand in. Words that aren't there are thrown away, and an answer with none left is not given.
"""

import re
from dataclasses import dataclass, field

import psycopg

from . import models
from .search import BEST, Hit, search

SHOWN = 12  # passages the model reads
SHORTEST = 3  # words; anything shorter could stand anywhere
NUMBER = re.compile(r"^(\s*\(\w{1,5}\))+")

RULES = """You answer questions about the rules of the US Federal Communications Commission, using only the \
passages given.

1. quotes: copy the words of the passages that answer the question, exactly, letter by letter, each at most 40 words. \
Give the number of the passage each one is from.
2. answered: true only if those words really answer the question that was asked. The passages were found by a search \
engine and may be about something else: another service, another country, another kind of company. Then it is false.
3. answer: one or two short sentences in plain words for someone who isn't a lawyer. Give the number, time or limit. \
A question that can be answered with yes or no gets that as the first word. If it isn't answered, say in one sentence \
what the passages do not cover."""

AGAIN = "\n\nThese quotes are not in the passages, word for word: {}\nCopy the words exactly as they stand there."

SHAPE = {
    "type": "object",
    "properties": {
        "quotes": {
            "type": "array",
            "maxItems": 4,
            "items": {
                "type": "object",
                "properties": {"passage": {"type": "integer"}, "quote": {"type": "string"}},
                "required": ["passage", "quote"],
                "additionalProperties": False,
            },
        },
        "answered": {"type": "boolean"},
        "answer": {"type": "string"},
    },
    "required": ["quotes", "answered", "answer"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Citation:
    section: str
    path: str
    quote: str

    def __str__(self) -> str:
        return f"47 CFR {self.section}{self.path}"

    @property
    def url(self) -> str:
        return f"https://www.ecfr.gov/current/title-47/section-{self.section}"


@dataclass
class Answer:
    text: str
    answered: bool
    citations: list[Citation] = field(default_factory=list)
    invented: list[str] = field(default_factory=list)  # quotes that are not in the passages
    hits: list[Hit] = field(default_factory=list)


def ask(db: psycopg.Connection, question: str, method: str = BEST, shown: int = SHOWN) -> Answer:
    return write(question, search(db, question, method, shown))


def write(question: str, hits: list[Hit]) -> Answer:
    passages = "\n\n".join(f"[{n}] {hit.content}" for n, hit in enumerate(hits, 1))
    prompt = f"{passages}\n\nQuestion: {question}"
    answer = check(models.write(RULES, prompt, SHAPE), hits)
    if answer.invented and not answer.citations:  # one more try
        answer = check(models.write(RULES, prompt + AGAIN.format(answer.invented), SHAPE), hits)
    return answer


def check(reply: dict, hits: list[Hit]) -> Answer:
    """Keep the quotes that are in the passages. Without any, the question counts as not answered."""
    citations, invented = [], []
    for item in reply.get("quotes", []):
        named = hits[item["passage"] - 1 : item["passage"]] if item["passage"] > 0 else []
        found = next((c for hit in [*named, *hits] if (c := locate(item["quote"], hit))), None)
        if found is None:
            invented.append(item["quote"])
        elif found not in citations:
            citations.append(found)
    answered = bool(reply.get("answered")) and bool(citations)
    return Answer(reply.get("answer", ""), answered, citations, invented, hits)


def locate(quote: str, hit: Hit) -> Citation | None:
    """The paragraph a quote is from, if the passage has those words in that order. "…" may stand for words left out."""
    pieces = [plain(piece).strip(" .,;:\"'") for piece in re.split(r"\.\.\.|…|\[[^]]*\]", quote)]
    pieces = [piece for piece in pieces if piece]
    longest = max(pieces, key=len, default="")
    if len(longest.split()) < SHORTEST:
        return None
    for numbered in (True, False):  # copied across two paragraphs, a quote often lacks the "(1)" in between
        text, starts = "", []
        for path, paragraph in hit.body:
            starts.append((len(text), path))
            text += plain(paragraph if numbered else NUMBER.sub("", paragraph)) + " "
        at, places = 0, {}
        for piece in pieces:
            at = text.find(piece, at)
            if at < 0:
                break
            places[piece] = at
            at += len(piece)
        else:
            path = next(path for start, path in reversed(starts) if start <= places[longest])
            return Citation(hit.section, path, quote)
    return None


def plain(text: str) -> str:
    """Equal for texts that differ only in spacing, capitals, table lines, or the kind of quote mark and dash."""
    text = text.translate(str.maketrans("“”‘’—–−", "\"\"''---")).replace("|", " ")
    return re.sub(r"\s+", " ", text).strip().lower()
