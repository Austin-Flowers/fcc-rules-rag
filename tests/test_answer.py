import pytest

from fcc_rules_rag import answer, models
from fcc_rules_rag.evals import Question, grade
from fcc_rules_rag.search import Hit

CALLS = Hit(
    1, "64.1200", "(c)", "…",
    [
        ["(c)", "(c) No person or entity shall initiate any telephone solicitation to:"],
        ["(c)(1)", "(1) Any residential telephone subscriber before the hour of 8 a.m. or after 9 p.m. (local time)"],
        ["(c)(2)", "(2) A subscriber who has registered on the “do-not-call” registry—indefinitely."],
    ],
    1.0,
)  # fmt: skip


@pytest.mark.parametrize(
    ("quote", "path"),
    [
        ("before the hour of 8 a.m. or after 9 p.m.", "(c)(1)"),
        ("Before the  hour of 8 A.M.", "(c)(1)"),
        ('registered on the "do-not-call" registry-indefinitely', "(c)(2)"),
        ("No person ... shall initiate ... before the hour of 8 a.m.", "(c)(1)"),
        ("shall initiate any telephone solicitation to: Any residential telephone subscriber", "(c)"),
    ],
)
def test_a_quote_is_traced_to_its_paragraph(quote, path):
    assert str(answer.locate(quote, CALLS)) == f"47 CFR 64.1200{path}"


@pytest.mark.parametrize(
    "quote",
    [
        "before the hour of 9 a.m. or after 9 p.m.",  # one digit off
        "before the hour of 8 a.m. ... No person or entity",  # right words, wrong order
        "8 a.m.",  # too short to prove anything
        "",
    ],
)
def test_a_changed_quote_is_not_found(quote):
    assert answer.locate(quote, CALLS) is None


def scripted(monkeypatch, *replies: dict) -> list[str]:
    prompts: list[str] = []
    waiting = iter(replies)
    monkeypatch.setattr(models, "write", lambda system, user, shape: prompts.append(user) or next(waiting))
    return prompts


GOOD = {"passage": 1, "quote": "before the hour of 8 a.m. or after 9 p.m."}
BAD = {"passage": 1, "quote": "calls are allowed at any time of day"}


def test_a_supported_answer(monkeypatch):
    scripted(monkeypatch, {"quotes": [GOOD, BAD], "answered": True, "answer": "From 8 to 9."})
    found = answer.write("When?", [CALLS])
    assert found.answered
    assert [str(c) for c in found.citations] == ["47 CFR 64.1200(c)(1)"]
    assert found.invented == [BAD["quote"]]


def test_the_wrong_passage_number_is_corrected(monkeypatch):
    other = Hit(2, "1.1", "", "…", [["", "Something else entirely stands here"]], 0.5)
    scripted(monkeypatch, {"quotes": [GOOD], "answered": True, "answer": "From 8 to 9."})
    assert answer.write("When?", [other, CALLS]).citations[0].section == "64.1200"


def test_an_answer_with_only_invented_quotes_is_tried_again_once(monkeypatch):
    bad = {"quotes": [BAD], "answered": True, "answer": "Any time."}
    prompts = scripted(monkeypatch, bad, bad)
    assert not answer.write("When?", [CALLS]).answered
    assert len(prompts) == 2
    assert BAD["quote"] in prompts[1]


def test_a_reply_that_was_cut_off(monkeypatch):
    scripted(monkeypatch, {})
    assert not answer.write("When?", [CALLS]).answered


def test_grades():
    hours = Question(1, "dev", "topic", "When?", "64.1200", [], "…", ["8 a\\.m", "9 p\\.m"])
    trick = Question(2, "dev", "topic", "How high may a drone fly?", None, [], None, [])
    assert grade(hours, "8 a.m. to 9 p.m.", True, ["64.1200"])["verdict"] == "right"
    assert grade(hours, "8 a.m. to 8 p.m.", True, ["64.1200"])["verdict"] == "wrong"
    assert grade(hours, "8 a.m. to 9 p.m.", False, [])["verdict"] == "gave up"
    assert grade(trick, "400 feet", True, [])["verdict"] == "invented"
