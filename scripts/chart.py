"""Draw docs/results-*.svg from the saved results, once for a light page and once for a dark one."""

import json
from pathlib import Path

ROOT = Path(__file__).parents[1]
THEMES = {
    "light": {"ink": "#191919", "soft": "#666666", "grid": "#e4e4e4", "main": "#257de0", "pale": "#9cc6f5",
              "gray": "#c9c9c9", "bad": "#ec4647", "surface": "#ffffff"},
    "dark": {"ink": "#efefef", "soft": "#9c9c9c", "grid": "#333333", "main": "#338ced", "pale": "#1d5490",
             "gray": "#555555", "bad": "#eb6263", "surface": "#0d1117"},
}  # fmt: skip
SEARCHES = [
    ("built-in", "Postgres full text"),
    ("bm25", "BM25"),
    ("hybrid", "BM25 + vectors"),
    ("vectors", "Vectors"),
    ("vectors + reranker", "Vectors, then a reranker"),
]
WIDTH, LEFT, RIGHT, BAR, STEP = 860, 210, 800, 18, 34


def load(name: str) -> dict:
    return json.loads((ROOT / "results" / f"{name}-test.json").read_text())


def draw(t: dict[str, str]) -> str:
    out: list[str] = []

    def text(x: float, y: float, words: str, color: str = "ink", anchor: str = "start", weight: int = 400) -> None:
        out.append(
            f'<text x="{x:.1f}" y="{y}" fill="{t[color]}" text-anchor="{anchor}" font-weight="{weight}">{words}</text>'
        )

    def bar(x: float, y: float, width: float, color: str) -> None:
        out.append(f'<rect x="{x:.1f}" y="{y}" width="{max(width, 0):.1f}" height="{BAR}" rx="3" fill="{t[color]}"/>')

    search = load("search")
    total = search["questions"]
    scale = (RIGHT - LEFT) / total
    runs = {r["method"]: r["found in 5"] for r in search["runs"] if r["variant"] == "structured"}

    text(0, 18, f"Is the rule that settles it among the first five passages? ({total} questions)", weight=600)
    y = 36
    for method, name in SEARCHES:
        text(LEFT - 12, y + 14, name, anchor="end")
        bar(LEFT, y, total * scale, "grid")
        bar(LEFT, y, runs[method] * scale, "main")
        text(LEFT + runs[method] * scale + 8, y + 14, str(runs[method]))
        y += STEP

    y += 34
    text(0, y, "And the answer?", weight=600)
    y += 18
    parts = [("right, and names the rule", "main"), ("right, by another rule or none", "pale"),
             ("no answer", "gray"), ("wrong", "bad")]  # fmt: skip
    for name, file in (("9B model from memory", "answers-memory"), ("The same with passages", "answers-passages")):
        r = load(file)
        named = r["right and names the rule"]
        counts = [named, r["right"] - named, r["gave up"], r["wrong"]]
        text(LEFT - 12, y + 14, name, anchor="end")
        x = float(LEFT)
        for count, (_, color) in zip(counts, parts, strict=True):
            bar(x, y, count * scale - 2, color)
            if count * scale > 24:
                ink = {"main": "#ffffff", "bad": "#ffffff"}.get(color, t["ink"])
                out.append(f'<text x="{x + 8:.1f}" y="{y + 13.5}" fill="{ink}" font-weight="600">{count}</text>')
            x += count * scale
        y += STEP
    x = float(LEFT)
    for name, color in parts:
        out.append(f'<rect x="{x:.1f}" y="{y + 4}" width="11" height="11" rx="2" fill="{t[color]}"/>')
        text(x + 17, y + 14, name, "soft")
        x += 17 + 7.0 * len(name) + 18
    height = y + 26
    font = 'font-family="system-ui, -apple-system, \'Segoe UI\', sans-serif" font-size="14"'
    label = "Search and answer results on the test questions; the same numbers are in the tables below"
    box = f'xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}"'
    head = f'<svg {box} {font} role="img" aria-label="{label}">'
    return "\n".join([head, *out, "</svg>"]) + "\n"


for theme, colors in THEMES.items():
    (ROOT / "docs" / f"results-{theme}.svg").write_text(draw(colors))
