# fcc-rules-rag

Ask a question about US telecom rules in everyday words and get a short answer **with the exact paragraph that says so**.
2.2 million words of federal regulations in Postgres, three small open models on one graphics card, and evals for every step.

[![ci](https://github.com/Austin-Flowers/fcc-rules-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Austin-Flowers/fcc-rules-rag/actions/workflows/ci.yml)

```text
$ rules ask "How far apart must two Class A FM stations on the same channel be?"
Two Class A FM stations on the same channel must be at least 115 kilometers (71 miles) apart domestically,
or 100 kilometers (61 miles) if near the Mexican border.

  47 CFR 73.207(b)(1)  https://www.ecfr.gov/current/title-47/section-73.207
  “A to A | 115 (71) | 72 (45) | 31 (19) | 10 (6)”
  …

$ rules ask "How many days off do cable installers get?"
Not answered. The provided passages do not cover how many days off cable installers get; they only define normal business hours.
```

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/results-dark.svg">
  <img alt="Search: Postgres full text finds the rule for 11 of 64 questions, BM25 19, BM25 with vectors 37, vectors 48, vectors with a reranker 52. Answers: from memory 4 right with the rule named, with passages 51." src="docs/results-light.svg">
</picture>

77 test questions the system was not tuned on: 64 with an answer in the rules and 13 without.

- **51 of 64 answers are right and name the right rule.** The same 9B model from memory manages 4.
- **All 13 questions the rules don't cover were declined**, such as "What power may a CB radio use in Germany?", for which the search returns plenty about CB radios.
- **Three answers were wrong.** The other ten: three right by way of another rule, seven not answered.
- **Search decides.** All 51 are among the 56 questions where the evidence was in the passages the model read. Where it wasn't, none.

Three things came out differently than I expected:

| Evidence in the first five passages, of 64 | Windows of 220 words | Whole paragraphs | … with headings on top |
|---|--:|--:|--:|
| Postgres full text (`ts_rank_cd`) | 8 | 9 | 11 |
| BM25 | 20 | 18 | 19 |
| BM25 + vectors (rank fusion) | 34 | 32 | 37 |
| Vectors | 43 | 41 | 48 |
| BM25 + vectors, then a reranker | 51 | 45 | 50 |
| **Vectors, then a reranker** | 49 | 45 | **52** |

- **Hybrid search made it worse.** People say "the phone company" where the rules say "common carrier". Word search finds little, and
  fusion gives its list the same say. A reranker repairs the damage, but plain vectors in front of it do as well.
- **Careful cutting hardly matters for finding.** Fixed windows do about as well. Whole paragraphs are used because a citation needs them.
- **Having the model rephrase the question first** (HyDE) was no better after the reranker on the tuning questions, so it isn't here.

## How it works

```mermaid
flowchart LR
    X[Title 47 XML<br>4,692 sections] --> P[number the<br>paragraphs]
    P --> D[(Postgres<br>text, word index, vectors)]
    Q[question] --> E[embed<br>0.6B]
    E --> V[40 nearest<br>passages]
    D --- V
    V --> R[rerank]
    R -->|best 12| W[write<br>9B]
    W -->|quotes + answer| C{quotes in<br>the text?}
    C -->|yes| A[answer with<br>paragraph numbers]
    C -->|no| T[one more try,<br>then no answer]
```

| File | |
|---|---|
| [`parse.py`](src/fcc_rules_rag/parse.py) | XML to numbered paragraphs to passages |
| [`index.sql`](src/fcc_rules_rag/index.sql), [`search.py`](src/fcc_rules_rag/search.py) | BM25 as a table and a query, vectors, rank fusion, reranking |
| [`answer.py`](src/fcc_rules_rag/answer.py) | The prompt, and the check of every quote |
| [`evals.py`](src/fcc_rules_rag/evals.py), [`questions.jsonl`](evals/questions.jsonl) | 116 questions with the words that settle them, graded by code |
| [`results/`](results) | Every ranking and every answer |

## Decisions

**The model never writes a citation.** It copies the words that settle the question. The code finds them in the passage and looks up
the paragraph. A quote with one digit changed is not found, and an answer without a single real quote is not given. In the test
that cost two right answers whose quotes were not word for word.

**Paragraph numbers are worked out, then checked against the rules themselves.** The XML has no structure below a section: `(i)` can be
the letter after `(h)` or the roman numeral under `(h)(1)`. The rules refer to their own paragraphs 3,556 times ("paragraph (b)(2) of
this section"), which makes a free test. 98.2% of those paragraphs exist after parsing. Some of the rest are mistakes in the rules:
§ 74.782 refers to a paragraph (f)(6) it doesn't have.

**Everything in Postgres.** Text, word index and vectors are loaded together and can't drift apart. The HNSW index returns 99.8% of what comparing
with every vector returns, in 2.5 ms instead of 43. Two traps: it never gives more than `hnsw.ef_search` rows (40 by default), whatever
the `LIMIT`, and a prepared statement keeps its old plan when you switch the index off to compare.

**Three small models, one kind of server.** Qwen3 Embedding 0.6B, bge-reranker-v2-m3 and Qwen3.5 9B all run in llama.cpp and
share one 16 GB card. An answer takes about two seconds and nothing leaves the machine.

## Run it

Needs [uv](https://docs.astral.sh/uv/), Docker or Podman, and [llama.cpp](https://github.com/ggml-org/llama.cpp) for the models.

```bash
uv sync
docker compose up -d
uv run pytest                          # 500 passages with stored vectors, no models needed

llama-server -m Qwen3-Embedding-0.6B-f16.gguf --port 8096 -ngl 99 --embeddings --pooling last -c 8192 -np 4 --kv-unified -b 8192 -ub 8192
llama-server -m bge-reranker-v2-m3-FP16.gguf  --port 8097 -ngl 99 --rerank -c 8192 -np 4 --kv-unified -b 2048 -ub 2048
llama-server -m Qwen3.5-9B-Q6_K.gguf          --port 8098 -ngl 99 -c 24576 -np 2 --kv-unified --jinja

curl -o title-47.xml https://www.ecfr.gov/api/versioner/v1/full/2026-12-01/title-47.xml
uv run rules build title-47.xml        # 13,212 passages, under two minutes of embedding
uv run rules ask "What hours can a telemarketer call my house?"
uv run rules eval test                 # needs all three variants: build --variant windows --variant paragraphs --variant structured
```

`RULES_DB`, `RULES_EMBEDDER`, `RULES_RERANKER` and `RULES_WRITER` point it elsewhere.

## Limits

- The questions were written for this project, not collected from users: a third from passages drawn at random, the rest from topics people
  ask about. The random ones are harder: 14 of 22 fully right, against 37 of 42.
- 64 questions is not many. Differences of two or three in the tables are noise. Between runs two or three answers
  change as well: even at temperature 0, llama.cpp isn't fully repeatable, and now and then a good answer is dropped for one loose quote.
- The test questions were run twice. A unit test written after the first run (48 right) found a bug that rejected quotes running across a
  colon into the next paragraph. Nothing else changed in between.
- Answers are graded by patterns ("8 a.m." and "9 p.m." must both be there), which can't see a wrong detail next to a right one.
- The rules as of December 1, 2026. Changes since then, FCC orders and court decisions aren't in it.
- A few footnote-like paragraphs and formulas lose their layout in the XML, and pictures are left out.
