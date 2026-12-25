"""Cut the small sample that the tests search, with vectors, so that they need no model and no download."""

import base64
import gzip
import json
import struct
from pathlib import Path

from fcc_rules_rag import models, store
from fcc_rules_rag.evals import questions

OUT = Path(__file__).parents[1] / "tests" / "data"
PASSAGES = 500


def pack(values: list[float]) -> str:
    return base64.b64encode(struct.pack(f"<{len(values)}e", *values)).decode()


def main() -> None:
    asked = [q for q in questions("dev") if q.section]
    with store.connect() as db:
        # every passage of the sections the questions are about, then others picked by hash
        rows = db.execute(
            """select section, path, content, body, embedding::text from passages
               where section = any(%s) or md5(id::text) < '09' order by section = any(%s) desc, id limit %s""",
            ([q.section for q in asked], [q.section for q in asked], PASSAGES),
        ).fetchall()
    with gzip.open(OUT / "passages.jsonl.gz", "wt") as file:
        for section, path, content, body, vector in rows:
            file.write(json.dumps([section, path, content, body, pack(json.loads(vector))]) + "\n")
    vectors = {q.id: pack(models.embed_question(q.question)) for q in asked}
    (OUT / "questions.json").write_text(json.dumps(vectors))
    print(len(rows), "passages")


if __name__ == "__main__":
    main()
