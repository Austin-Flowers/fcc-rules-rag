"""From the XML of Title 47 to a searchable database, in three variants."""

import sys
import time
from pathlib import Path

from . import models, store
from .parse import dangling_references, passages, read_title, windows

SOURCE = "https://www.ecfr.gov/api/versioner/v1/full/2026-12-01/title-47.xml"
VARIANTS = {
    "windows": "220 words at a time, 40 overlapping",
    "paragraphs": "whole paragraphs, up to about 220 words",
    "structured": "the same, with part, section title and parent paragraphs on top",
}


def build(xml: Path, variants: list[str]) -> None:
    sections = list(read_title(xml))
    checks = [dangling_references(paragraphs) for *_, paragraphs in sections]
    cited, missed = sum(n for n, _ in checks), sum(len(d) for _, d in checks)
    print(
        f"{len(sections):,} sections. {cited - missed:,} of the {cited:,} paragraphs they cite in themselves were found"
    )
    for variant in variants:
        cut = windows if variant == "windows" else passages
        found = [p for section in sections for p in cut(*section)]
        contents = [p.text if variant == "structured" else p.body for p in found]
        start = time.perf_counter()
        vectors = models.embed(contents)
        print(f"{variant}: {len(found):,} passages embedded in {time.perf_counter() - start:.0f} s", file=sys.stderr)
        rows = (store.row(p, c, v) for p, c, v in zip(found, contents, vectors, strict=True))
        with store.connect() as db:
            store.load(db, variant, rows)
