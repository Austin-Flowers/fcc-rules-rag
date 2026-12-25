"""Postgres holds everything: the text, the word index and the vectors."""

import json
import os
from collections.abc import Iterable
from importlib.resources import files

import psycopg

from .parse import Passage

URL = os.environ.get("RULES_DB", "postgresql://rules:rules@127.0.0.1:5447/rules")

Row = tuple[str, str, str, list[list[str]], list[float]]  # section, path, content, body, embedding


def connect(variant: str = "structured") -> psycopg.Connection:
    connection = psycopg.connect(URL, autocommit=True)
    connection.execute("select set_config('search_path', %s, false)", (f"{variant}, public",))
    # An HNSW search returns at most this many rows, whatever the limit says. The default is 40.
    connection.execute("select set_config('hnsw.ef_search', '200', false)")
    return connection


def row(passage: Passage, content: str, embedding: list[float]) -> Row:
    first = passage.paragraphs[0].path
    return passage.section, first, content, [[p.path, p.text] for p in passage.paragraphs], embedding


def load(connection: psycopg.Connection, variant: str, rows: Iterable[Row]) -> int:
    """Replace everything in the variant's schema."""
    sql = files(__package__)
    connection.execute(sql.joinpath("schema.sql").read_text().replace(":variant", variant))
    count = 0
    with connection.cursor() as cursor:
        with cursor.copy("copy passages (id, section, path, content, body, embedding) from stdin") as copy:
            for count, (section, path, content, body, embedding) in enumerate(rows, 1):
                copy.write_row((count, section, path, content, json.dumps(body), vector(embedding)))
        cursor.execute("set maintenance_work_mem = '1GB'")
        cursor.execute(sql.joinpath("index.sql").read_text())
    return count


def vector(values: list[float]) -> str:
    """pgvector's text format."""
    return "[" + ",".join(f"{v:.6g}" for v in values) + "]"
