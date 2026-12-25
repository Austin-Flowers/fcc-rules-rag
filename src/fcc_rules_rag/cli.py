import argparse
from pathlib import Path

from . import answer, build, evals, search, store


def main() -> None:
    parser = argparse.ArgumentParser(prog="rules", description="US telecom rules, searched and quoted")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("build", help="parse the XML, embed the passages, fill the database")
    p.add_argument("xml", type=Path)
    p.add_argument("--variant", choices=build.VARIANTS, action="append", help="default: only the best one, structured")

    p = commands.add_parser("search", help="show the passages found for a question")
    p.add_argument("question")
    p.add_argument("--method", choices=search.METHODS, default=search.BEST)
    p.add_argument("--limit", type=int, default=5)

    p = commands.add_parser("ask", help="answer a question, with the paragraphs that say so")
    p.add_argument("question")

    p = commands.add_parser("eval", help="run the evals and save them in results/")
    p.add_argument("split", choices=["dev", "test"])

    args = parser.parse_args()
    if args.command == "build":
        build.build(args.xml, args.variant or ["structured"])
    elif args.command == "search":
        with store.connect() as db:
            for hit in search.search(db, args.question, args.method, args.limit):
                print(f"\n{hit.score:8.3f}  47 CFR {hit.section}{hit.path}\n{hit.content[:600]}")
    elif args.command == "ask":
        with store.connect() as db:
            show(answer.ask(db, args.question))
    else:
        evals.run(args.split)


def show(found: answer.Answer) -> None:
    print(found.text if found.answered else f"Not answered. {found.text}")
    for citation in found.citations if found.answered else []:
        print(f"\n  {citation}  {citation.url}\n  “{citation.quote}”")
