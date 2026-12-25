import base64
import gzip
import json
import struct
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest

from fcc_rules_rag import store

DATA = Path(__file__).parent / "data"


def unpack(text: str) -> list[float]:
    raw = base64.b64decode(text)
    return list(struct.unpack(f"<{len(raw) // 2}e", raw))


@pytest.fixture(scope="session")
def rows() -> list[store.Row]:
    with gzip.open(DATA / "passages.jsonl.gz", "rt") as file:
        return [(*fields, unpack(vector)) for *fields, vector in map(json.loads, file)]


@pytest.fixture(scope="session")
def question_vectors() -> dict[int, list[float]]:
    return {int(id): unpack(v) for id, v in json.loads((DATA / "questions.json").read_text()).items()}


@pytest.fixture(scope="session")
def db(rows: list[store.Row]) -> Iterator[psycopg.Connection]:
    """The sample, in a schema of its own next to whatever is in the database."""
    with store.connect("test_sample") as connection:
        store.load(connection, "test_sample", rows)
        yield connection
        connection.execute("drop schema test_sample cascade")
