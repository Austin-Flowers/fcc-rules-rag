import xml.etree.ElementTree as ET

from fcc_rules_rag.parse import dangling_references, passages, section_paragraphs, windows


def section(*paragraphs: str) -> ET.Element:
    body = "".join(f"<P>{p}</P>" for p in paragraphs)
    return ET.fromstring(f'<DIV8 N="1.1" TYPE="SECTION"><HEAD>§ 1.1 Test.</HEAD>{body}<CITA>[88 FR 1]</CITA></DIV8>')


def paths(*paragraphs: str) -> list[str]:
    return [p.path for p in section_paragraphs(section(*paragraphs))]


def test_nested_paragraphs():
    assert paths("(a) A", "(1) One", "(i) Roman", "(ii) Roman", "(A) Capital", "(2) Two", "(b) B") == [
        "(a)", "(a)(1)", "(a)(1)(i)", "(a)(1)(ii)", "(a)(1)(ii)(A)", "(a)(2)", "(b)",
    ]  # fmt: skip


def test_i_after_h_is_a_letter_when_j_follows():
    assert paths("(h) H", "(i) I", "(j) J") == ["(h)", "(i)", "(j)"]


def test_i_after_h_is_a_letter_when_it_has_numbers_below():
    assert paths("(h) H", "(1) One", "(i) I", "(1) One", "(i) Roman", "(ii) Roman")[2:5] == [
        "(i)",
        "(i)(1)",
        "(i)(1)(i)",
    ]


def test_i_after_h1_is_roman_when_ii_follows():
    assert paths("(h) H", "(1) One", "(i) Roman", "(ii) Roman", "(i) I", "(j) J") == [
        "(h)", "(h)(1)", "(h)(1)(i)", "(h)(1)(ii)", "(i)", "(j)",
    ]  # fmt: skip


def test_two_numbers_in_one_paragraph():
    assert paths("(a) <I>Scope.</I> (1) First", "(2) Second", "(b)(1) Third") == ["(a)(1)", "(a)(2)", "(b)(1)"]


def test_italic_numbers_are_a_deeper_level():
    assert paths("(a) A", "(1) One", "(i) Roman", "(A) Capital", "(<I>1</I>) Italic", "(2) Two")[4:] == [
        "(a)(1)(i)(A)(1)",
        "(a)(2)",
    ]


def test_counting_goes_on_after_a_reserved_range():
    assert paths("(a) A", "(b)-(d) [Reserved]", "(e) E", "(1) One") == ["(a)", "(b)", "(e)", "(e)(1)"]


def test_text_without_a_number_belongs_to_the_paragraph_before():
    assert paths("(a) A", "(1) One", "Note: more", "(See § 1.2) also") == ["(a)", "(a)(1)", "(a)(1)", "(a)(1)"]


def test_the_rules_own_references_find_wrong_numbering():
    found = section_paragraphs(
        section("(a) See paragraph (b)(2) of this section", "(b) See paragraph (a) of this section")
    )
    assert dangling_references(found) == (2, ["(b)(2)"])


def test_a_passage_repeats_how_its_parents_begin():
    long = "word " * 250
    found = section_paragraphs(section("(a) No person may:", f"(1) Call {long}", f"(2) Text {long}"))
    last = list(passages("1.1", "Test.", "Part 1", found))[-1]
    assert last.cite == "47 CFR 1.1(a)(2)"
    assert last.text.startswith("Part 1 > § 1.1 Test.\n(a) No person may:\n(2) Text")


def test_cutting_loses_and_repeats_nothing():
    found = section_paragraphs(section(*(f"({n}) {'word ' * n}" for n in range(1, 60))))
    cut = passages("1.1", "Test.", "Part 1", found)
    assert [p for passage in cut for p in passage.paragraphs] == found


def test_windows_overlap():
    first, second = windows("1.1", "", "", section_paragraphs(section(" ".join(map(str, range(300))))))
    assert first.body.split()[-40:] == second.body.split()[:40]
