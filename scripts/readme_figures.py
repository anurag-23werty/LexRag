"""Draw the animated figures used in README.md → docs/figures/*.svg

  uv run python scripts/readme_figures.py

The SVGs carry their own fonts (needs `npm --prefix web ci`) and animate with CSS only, so GitHub plays them as plain
images. Every figure reads correctly when motion is turned off. Pipeline numbers come from
lexrag/config/pipelines/production.yaml; update RECALL after a new eval run (evals/results/latest.md).
"""
from __future__ import annotations

import base64
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
FONTS = ROOT / "web" / "node_modules" / "@fontsource"

INK, SOFT, GREEN, PAPER, RULE, MARKER, RED = "#1b1b19", "#4d5549", "#1f4d2b", "#e6efdd", "#a9bd98", "#ffe94a", "#a82318"

RECALL = [  # Recall@5 on the 138 answerable questions
    ("Plain vector search", 60.9, ""), ("One passage per section", 67.4, ""), ("Keyword search added", 72.1, ""),
    ("Reranker added (MiniLM)", 89.9, ""), ("Long questions split up", 92.4, "needs extra model calls"),
    ("Cohere reranker", 95.7, "live on the site")]


def font(family: str, weight: int) -> str:
    data = (FONTS / family / "files" / f"{family}-latin-{weight}-normal.woff2").read_bytes()
    return (f"@font-face{{font-family:{family};font-weight:{weight};"
            f"src:url(data:font/woff2;base64,{base64.b64encode(data).decode()}) format('woff2')}}")


def svg(name: str, w: int, h: int, title: str, desc: str, body: str, css: str = "") -> None:
    style = "".join([font("eczar", 500), font("mukta", 400), font("mukta", 600)]) + f"""
text{{font-family:mukta,system-ui,sans-serif;font-size:16px;fill:{INK}}}
.h{{font-family:eczar,Georgia,serif;font-weight:500;font-size:19px}} .b{{font-weight:600}} .s{{fill:{SOFT};font-size:15px}}
.m{{text-anchor:middle}} .e{{text-anchor:end}}
.box{{fill:#fff;stroke:{GREEN};stroke-width:1.5}} .alt{{stroke:{RED}}} .dark{{fill:{GREEN}}} .dark+text,.w{{fill:#fff}}
.wire{{fill:none;stroke:{GREEN};stroke-width:2}} .flow{{fill:none;stroke:{GREEN};stroke-width:2;stroke-dasharray:7 6}}
.no{{stroke:{RED}}}
@keyframes march{{to{{stroke-dashoffset:-26}}}}
@keyframes lit{{0%,9%{{fill:{MARKER}}}13%,100%{{fill:#fff}}}}
@media (prefers-reduced-motion:no-preference){{.flow{{animation:march 1.3s linear infinite}}.lit{{animation:lit 12s linear infinite}}}}
{css}"""
    (OUT / f"{name}.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-labelledby="t d">'
        f'<title id="t">{escape(title)}</title><desc id="d">{escape(desc)}</desc><style>{style}</style>'
        f'<defs><marker id="a" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="8" markerHeight="8" orient="auto" '
        f'markerUnits="userSpaceOnUse"><path d="M0 0L10 5L0 10z" fill="{GREEN}"/></marker>'
        f'<marker id="r" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="8" markerHeight="8" orient="auto" '
        f'markerUnits="userSpaceOnUse"><path d="M0 0L10 5L0 10z" fill="{RED}"/></marker></defs>'
        f'<rect width="{w}" height="{h}" fill="{PAPER}"/>{body}</svg>\n', encoding="utf-8")


def t(x: float, y: float, s: str, cls: str = "") -> str:
    return f'<text x="{x}" y="{y}" class="{cls}">{escape(s)}</text>'


def box(x: float, y: float, w: float, h: float, title: str, lines: tuple[str, ...] = (), step: float | None = None,
        cls: str = "") -> str:
    """step: when this box lights up, as a fraction of the 12 s loop."""
    lit = f' lit" style="animation-delay:{step * 12 - 12:.2f}s' if step is not None else ""
    top = y + h / 2 - (len(lines) * 20) / 2 + 6
    out = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" class="box {cls}{lit}"/>' + t(x + w / 2, top, title, "h m")
    return out + "".join(t(x + w / 2, top + 22 + 20 * i, s, "s m") for i, s in enumerate(lines))


def wire(d: str, cls: str = "flow", no: bool = False) -> str:
    return f'<path d="{d}" class="{cls}{" no" if no else ""}" marker-end="url(#{"r" if no else "a"})"/>'


def pipeline() -> None:
    b = [
        box(24, 108, 132, 84, "Question", ("typed by the user",), 0),
        wire("M156 150H184"),
        box(186, 108, 182, 84, "Make it complete", ("only for follow-ups",), .09),
        wire("M368 150H388V80H414"), wire("M368 150H388V220H414"),
        box(416, 38, 210, 84, "Search by meaning", ("Qwen3 vectors, pgvector", "best 30 clauses"), .18),
        box(416, 178, 210, 84, "Search by keyword", ("Postgres full text", "best 30 clauses"), .18),
        wire("M626 80H654V136H678"), wire("M626 220H654V164H678"),
        box(680, 108, 256, 84, "Merge the two lists", ("reciprocal rank fusion", "best 30 clauses"), .27),
        wire("M808 192V318"),
        box(680, 320, 256, 104, "Rerank", ("Cohere reads question and clause", "together: best 18 clauses"), .36),
        wire("M680 372H640"),
        box(448, 320, 190, 104, "Open the sections", ("each clause becomes its", "whole section: best 6"), .45),
        wire("M448 372H410"),
        box(218, 320, 190, 104, "Write the answer", ("gpt-oss-20b on Groq,", "a quote for each claim"), .54),
        wire("M313 424V508"),
        box(218, 510, 190, 84, "Check the quotes", ("against the section text",), .63),
        wire("M408 552H446"),
        '<rect x="448" y="510" width="488" height="84" rx="3" class="box dark"/>',
        t(692, 547, "Answer with sections you can open", "h m w"), t(692, 571, "quoted words highlighted in the act", "m w"),
        wire("M218 372H176", no=True), box(24, 330, 150, 84, "Refuse", ("if the acts don’t", "cover it"), cls="alt"),
        wire("M218 552H196V400H216"),
        t(24, 520, "No quote matches?", "b"), t(24, 541, "Write it once more,", "s"), t(24, 561, "then flag what isn’t", "s"), t(24, 581, "backed by a quote.", "s"),
        t(680, 448, "Backup: a small reranker on the server", "s"), t(326, 448, "Backup: gpt-oss-120b", "s"),
    ]
    svg("pipeline", 960, 624, "How LexRAG answers a question",
        "Question, completed if it is a follow-up; searched by meaning and by keyword, 30 clauses each; merged; reranked to "
        "18 clauses; expanded to 6 whole sections; answered with quotes; quotes checked; shown with the section open. "
        "Refuses when the acts do not cover the question.", "".join(b))


def indexing() -> None:
    cols = [("4 official PDFs", ("Constitution, BNS,", "BNSS, BSA")), ("1,568 provisions", ("split where the law does:", "articles, sections,", "schedules")),
            ("4,964 clauses", ("small pieces to search,", "each labelled with act", "and chapter")), ("Vectors and words", ("1,024 numbers per clause,", "plus a keyword index"))]
    b = []
    for i, (title, lines) in enumerate(cols):
        x = 24 + i * 234
        b.append(box(x, 40, 204, 118, title, lines, i * .13))
        if i < 3:
            b.append(wire(f"M{x + 204} 99H{x + 232}"))
    b += [wire("M828 158V198H482V218"), '<rect x="24" y="220" width="912" height="62" rx="3" class="box dark"/>',
          t(480, 258, "One Postgres database: clauses, whole sections, vectors, conversations and test results", "h m w")]
    svg("indexing", 960, 306, "How the law is indexed",
        "Four official PDFs become 1,568 provisions, split at article and section boundaries, then 4,964 labelled clauses, then "
        "vectors and a keyword index, all in one Postgres database.", "".join(b))


def verify() -> None:
    lines = [(96, "(2)", "Every person who is arrested and detained in custody shall be"), (126, "", "produced before the nearest magistrate within a period of"),
             (156, "", "twenty-four hours of such arrest excluding the time necessary"), (186, "", "for the journey from the place of arrest to the court of the"), (216, "", "magistrate and no such person shall be detained…")]
    b = [f'<path d="M92 24V276" stroke="{RULE}"/>', t(112, 52, "Article 22, Constitution", "h")]
    quoted = [469, 439, 246, 0, 0]                  # width of the quoted part of each line, measured in a browser
    for i, ((y, num, s), q) in enumerate(zip(lines, quoted, strict=True)):
        if q:
            b.append(f'<rect class="hl" style="animation-delay:{1 + i * .7 - 11:.1f}s" x="110" y="{y - 19}" width="{q + 4}" height="27" fill="{MARKER}"/>')
        b.append(t(80, y, num, "e law") if num else "")
        b.append(f'<text x="112" y="{y}" class="law">{escape(s)}</text>')
    b += [f'<rect x="600" y="24" width="336" height="252" fill="#fff" stroke="{GREEN}" stroke-width="1.5" rx="3"/>',
          t(620, 56, "The model says", "b"), t(620, 82, "Within twenty-four hours of arrest."), t(620, 106, "Quote: “Every person who is arrested…", "s"), t(620, 126, "twenty-four hours of such arrest”", "s"),
          t(620, 166, "The code checks", "b"),
          '<g class="c1">' + t(620, 192, "The quote is in Article 22") + t(916, 192, "Kept", "b e ok") + "</g>",
          '<g class="c2">' + t(620, 218, "A quote that isn’t there") + t(916, 218, "Removed", "b e bad") + "</g>",
          '<g class="c3">' + t(620, 244, "The section number comes from", "s") + t(620, 264, "the database, never the model.", "s") + "</g>"]
    css = f"""
.law{{font-family:eczar,Georgia,serif;font-size:17px}} .ok{{fill:{GREEN}}} .bad{{fill:{RED}}}
@keyframes sweep{{0%{{transform:scaleX(0)}}6%,66%{{transform:scaleX(1);opacity:1}}72%{{transform:scaleX(1);opacity:0}}100%{{transform:scaleX(0);opacity:0}}}}
@keyframes show{{0%{{opacity:0}}4%,44%{{opacity:1}}50%,100%{{opacity:0}}}}
@media (prefers-reduced-motion:no-preference){{.hl{{transform-box:fill-box;transform-origin:left;animation:sweep 11s linear infinite}}
.c1,.c2,.c3{{animation:show 11s linear infinite}}.c1{{animation-delay:-7.6s}}.c2{{animation-delay:-6.8s}}.c3{{animation-delay:-6s}}}}"""
    svg("quote-check", 960, 300, "How quotes are checked",
        "The quoted words are found in Article 22 and highlighted, so the citation is kept. A quote that is not in the source is "
        "removed. Section numbers come from the database, not the model.", "".join(b), css)


def thorough() -> None:
    b = [
        box(24, 60, 168, 84, "Plan", ("pick the act, split", "long questions"), 0), wire("M192 102H234"),
        box(236, 60, 168, 84, "Search", ("as in the main", "pipeline"), .12), wire("M404 102H446"),
        box(448, 60, 200, 84, "Grade each result", ("is it relevant to", "the question?"), .24), wire("M648 102H722"),
        box(724, 60, 212, 84, "Write and check", ("using only the", "relevant sections"), .36), t(685, 92, "some", "s m"),
        wire("M548 144V214"), t(560, 184, "none", "s"),
        box(448, 216, 200, 84, "Reword the question", ("up to 2 more tries",), .48),
        wire("M448 258H320V146"), t(334, 248, "search again", "s"),
        wire("M648 258H722", no=True), box(724, 216, 212, 84, "Refuse", ("still nothing relevant",), cls="alt"),
    ]
    svg("thorough", 960, 330, "The Thorough method",
        "Plan, search, grade each result. If some are relevant, write and check the answer. If none are, reword the question and "
        "search again up to two more times, then refuse.", "".join(b))


def system() -> None:
    b = [
        box(24, 90, 180, 104, "Browser", ("Next.js site,", "static files"), 0), wire("M204 130H278"), wire("M280 156H206"),
        t(242, 120, "ask", "s m"), t(242, 178, "stream", "s m"),
        box(280, 60, 300, 164, "FastAPI on Render", ("serves the site and the API", "runs the LangGraph pipeline", "limits requests, streams progress"), .12),
        wire("M580 100H626V56H678"), wire("M580 142H678"), wire("M580 184H626V228H678"),
        box(680, 20, 256, 72, "Neon", ("Postgres with pgvector",), .24), box(680, 106, 256, 72, "Cloudflare and Cohere", ("embeddings, reranking",), .36),
        box(680, 192, 256, 72, "Groq", ("gpt-oss-20b writes the answer",), .48)]
    svg("system", 960, 284, "What runs where",
        "The browser talks to one FastAPI container on Render, which uses Neon Postgres, Cloudflare for embeddings, Cohere for "
        "reranking and Groq for the language model.", "".join(b))


def recall() -> None:
    b, x0, full = [t(24, 40, "Needed sections found in the top five results (Recall@5)", "h")], 250, 560
    for i, (name, v, note) in enumerate(RECALL):
        y, live = 64 + i * 44, i == len(RECALL) - 1
        b += [t(234, y + 21, name, "e b" if live else "e"),
              f'<rect x="{x0}" y="{y}" width="{full * v / 100:.1f}" height="30" fill="{GREEN if live else RULE}" class="bar" style="animation-delay:{i * .35}s"/>',
              t(x0 + full * v / 100 + 10, y + 21, f"{v:.1f}", "b")]
        if note:
            b.append(t(x0 + 12, y + 21, note, "w" if live else ""))
    css = """@keyframes grow{from{transform:scaleX(0)}}
@media (prefers-reduced-motion:no-preference){.bar{transform-box:fill-box;transform-origin:left;animation:grow 1.1s cubic-bezier(.2,.7,.2,1) backwards}}"""
    svg("recall", 960, 344, "Recall@5 by version", "; ".join(f"{n} {v}" for n, v, _ in RECALL), "".join(b), css)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for draw in (pipeline, indexing, verify, thorough, system, recall):
        draw()
    for f in sorted(OUT.glob("*.svg")):
        print(f.relative_to(ROOT), f"{f.stat().st_size / 1024:.0f} KB")
