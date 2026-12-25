"""Turn the eCFR's XML of Title 47 into passages that know which paragraph they are.

The XML marks sections, but not paragraphs: `(i)` is only text. It can be the letter after `(h)` or the first
roman numeral under `(h)(1)`. `Numbering` works that out, because a citation to the wrong paragraph is a wrong citation.
"""

import re
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

TARGET_WORDS = 220  # a passage is closed at the next paragraph once it is this long
LEAD_WORDS = 30  # how much of each parent paragraph is repeated on top of a passage

ROMAN = [
    f"{tens}{ones}"
    for tens in ("", "x", "xx")
    for ones in ("i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x")
]
LETTERS = [chr(97 + i) * n for n in (1, 2, 3) for i in range(26)]
# (a)(1)(i)(A)(1)(i): the levels the Code of Federal Regulations nests, the last two in italics
LEVELS = [
    LETTERS,
    [str(n) for n in range(1, 1000)],
    ROMAN,
    [x.upper() for x in LETTERS],
    [str(n) for n in range(1, 100)],
    ROMAN,
]

MARKER = re.compile(r"\s*\((\x01?)([a-z]{1,5}|[A-Z]{1,2}|\d{1,3})\x02?\)(?:\s*[-–]\s*\(\x01?(\w{1,5})\x02?\))?")
# a heading between two markers, mostly in italics: (b) Content. (1) …
HEADING = re.compile(
    r"\s*(?:\x01[^\x02]{2,200}\x02\s*[-—–.]*|[A-Z][^.()\x01]{2,60}(?:\.|—))\s*(?=\(\x01?[aAi1]\x02?\))"
)


@dataclass(frozen=True)
class Paragraph:
    path: str  # "(a)(1)(iii)", or "" for text without a number
    text: str


@dataclass
class Passage:
    section: str
    title: str
    part: str
    paragraphs: list[Paragraph]
    lead: list[str] = field(default_factory=list)  # how the parent paragraphs begin

    @property
    def cite(self) -> str:
        return f"47 CFR {self.section}{self.paragraphs[0].path}"

    @property
    def body(self) -> str:
        return "\n".join(p.text for p in self.paragraphs)

    @property
    def text(self) -> str:
        """What is searched and shown to the model: where it stands in the rules, then the words."""
        return "\n".join([f"{self.part} > § {self.section} {self.title}", *self.lead, self.body])


class Numbering:
    """Follows paragraph numbers through one section."""

    def __init__(self) -> None:
        self.path: list[tuple[int, str]] = []

    def step(self, label: str, italic: bool, upcoming: list[str]) -> str:
        """Place the next marker and return its full path. `upcoming` = the labels that follow in the section."""
        options = []
        for level, names in enumerate(LEVELS):
            if label not in names or italic != (level >= 4):
                continue
            here = dict(self.path).get(level)
            at = names.index(label)
            if here is None:
                score = 2.0 if at == 0 else 0.5
            else:
                gap = at - names.index(here)
                score = 3.0 if gap == 1 else 1.0 if 1 < gap < 5 else 0.2 if gap > 1 else 0.0
            deepest = self.path[-1][0] if self.path else -1
            options.append((score - 0.1 * max(0, level - deepest - 1), level))
        if options:  # otherwise it only looks like a number, and the paragraph belongs where the last one did
            level = max(options)[1]
            if label in ROMAN and label in LETTERS and not italic:
                level = self._letter_or_roman(label, options, upcoming, level)
            self.path = [(n, name) for n, name in self.path if n < level] + [(level, label)]
        return "".join(f"({name})" for _, name in self.path)

    @staticmethod
    def _letter_or_roman(label: str, options: list[tuple[float, int]], upcoming: list[str], best: int) -> int:
        """(i) after (h)(1): what follows tells. (1) or (j) after a letter, (A) or (ii) after a roman numeral."""
        good = {level for score, level in options if score >= 1.8}
        if not {0, 2} <= good:
            return best
        if upcoming[:1] == ["1"]:
            return 0
        if upcoming[:1] == ["A"]:
            return 2
        for name in upcoming:
            if name == LETTERS[LETTERS.index(label) + 1]:
                return 0
            if ROMAN.index(label) + 1 < len(ROMAN) and name == ROMAN[ROMAN.index(label) + 1]:
                return 2
        return 0


def flat(element: ET.Element) -> str:
    """The text of an element, with italics marked by \\x01 … \\x02 (paragraph numbers depend on them)."""
    out = [element.text or ""]
    for child in element:
        if child.tag == "TR":
            out.append(" | ".join(clean(flat(cell)) for cell in child) + "\n")
        elif child.tag in ("sup", "SU", "sub"):
            inner = flat(child)
            out.append(("^" if child.tag != "sub" else "_") + inner if inner.strip() else "")
        elif child.tag != "img":
            inner = flat(child)
            out.append(f"\x01{inner}\x02" if child.tag == "I" and inner.strip() else inner)
        out.append(child.tail or "")
    return "".join(out)


def clean(text: str) -> str:
    return re.sub(r"[ \t\r\n\u2003\u2009\xa0]+", " ", text.replace("\x01", "").replace("\x02", "")).strip()


def markers(raw: str) -> list[tuple[str, bool, str | None]]:
    """The numbers a paragraph opens with: `(b) Content. (1) …` gives b and 1. The third item ends a range, (c)-(e)."""
    found, at = [], 0
    while m := MARKER.match(raw, at):
        found.append((m[2], bool(m[1]), m[3]))
        at = m.end()
        if h := HEADING.match(raw, at):
            at = h.end()
    return found


def section_paragraphs(section: ET.Element) -> list[Paragraph]:
    blocks = [
        (c, flat(c)) for c in section if c.tag not in ("HEAD", "CITA", "SECAUTH", "EDNOTE", "EFFDNOT", "XREF", "img")
    ]
    opening = [markers(raw) if c.tag == "P" else [] for c, raw in blocks]
    labels = [m[0] for ms in opening for m in ms]
    numbering, seen, out, path = Numbering(), 0, [], ""
    for (block, raw), ms in zip(blocks, opening, strict=True):
        for label, italic, end in ms:
            seen += 1
            path = numbering.step(label, italic, labels[seen : seen + 60])
            level = numbering.path[-1][0] if numbering.path else 0
            if (
                numbering.path and end in LEVELS[level]
            ):  # "(c)-(e) [Reserved]": go on counting from the end of the range
                numbering.path[-1] = (level, end)
        if block.tag == "DIV":  # a table: one line per row
            rows = [clean(r) for r in raw.split("\n") if clean(r)]
            out += [Paragraph(path, r) for r in rows]
        elif text := clean(raw):
            # "(b) Content. (1) …" is where both (b) and (b)(1) start; it is cited by the deeper one
            out.append(Paragraph(path, text))
    return out


def passages(section: str, title: str, part: str, paragraphs: list[Paragraph]) -> Iterator[Passage]:
    starts = {}
    for p in paragraphs:
        starts.setdefault(p.path, p.text)

    def lead(path: str) -> list[str]:
        names = re.findall(r"\([^)]+\)", path)[:-1]
        parents = ["".join(names[: n + 1]) for n in range(len(names))]
        texts = [starts[p].split() for p in parents if p in starts]
        return [" ".join(t[:LEAD_WORDS]) + (" …" if len(t) > LEAD_WORDS else "") for t in texts]

    group: list[Paragraph] = []
    words = 0
    for p in paragraphs:
        n = len(p.text.split())
        if group and (
            words + n > TARGET_WORDS * 1.5
            or words >= TARGET_WORDS
            or (words > TARGET_WORDS / 2 and p.path.count("(") == 1)
        ):
            yield Passage(section, title, part, group, lead(group[0].path))
            group, words = [], 0
        group.append(p)
        words += n
    if group:
        yield Passage(section, title, part, group, lead(group[0].path))


def read_title(xml: Path) -> Iterator[tuple[str, str, str, list[Paragraph]]]:
    """Every section in force: number, title, part, paragraphs."""
    root = ET.parse(xml).getroot()
    for part in root.iter("DIV5"):
        part_name = clean(flat(part.find("HEAD"))).capitalize().replace("Part ", "Part ", 1)
        for section in part.iter("DIV8"):
            head = clean(flat(section.find("HEAD")))
            title = re.sub(r"^§+\s*[\d.]+\w*\s*", "", head)
            paragraphs = section_paragraphs(section)
            if paragraphs and "[Reserved]" not in head:
                yield section.get("N"), title, part_name, paragraphs


def dangling_references(paragraphs: list[Paragraph]) -> tuple[int, list[str]]:
    """How many "paragraph (a)(1) of this section" there are, and the ones the numbering above doesn't know.

    The rules cite their own paragraphs thousands of times, which makes a free test of the numbering.
    """
    known = {p.path for p in paragraphs}
    known |= {path[:i] for path in known for i in range(len(path)) if path[i] == "("}
    cited = [m for p in paragraphs for m in re.findall(r"paragraph ((?:\(\w{1,5}\))+) of this section", p.text)]
    return len(cited), [c for c in cited if c not in known]


def windows(
    section: str, title: str, part: str, paragraphs: list[Paragraph], size: int = 220, overlap: int = 40
) -> Iterator[Passage]:
    """The usual way to cut text, for comparison: so many words at a time, whatever they are."""
    words = [(p.path, w) for p in paragraphs for w in p.text.split()]
    for start in range(0, max(1, len(words) - overlap), size - overlap):
        piece = words[start : start + size]
        yield Passage(section, title, part, [Paragraph(piece[0][0], " ".join(w for _, w in piece))])
