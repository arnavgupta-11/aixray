#!/usr/bin/env python3
"""Assembles docs/PROJECT_GUIDE.md from the individual documents, in reading order."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARTS = [
    ("Architecture", "docs/architecture.md"),
    ("Workload manifest schema", "docs/workload-schema.md"),
    ("Command-line reference", "docs/cli.md"),
    ("The web app", "docs/web-app.md"),
    ("Backends and plugins", "docs/backend-api.md"),
    ("Diagnostic codes", "docs/diagnostic-codes.md"),
    ("Benchmarking and regression detection", "docs/benchmarking.md"),
    ("Testing", "docs/testing.md"),
    ("Demonstrations", "docs/demos.md"),
    ("Roadmap", "docs/roadmap.md"),
]
DECISIONS = sorted((ROOT / "docs/design-decisions").glob("*.md"))


def demote(text: str, doc: Path) -> str:
    out = []
    fence = False
    for line in text.splitlines():
        if line.startswith("```"):
            fence = not fence
        if not fence and line.startswith("#"):
            line = "#" + line
        out.append(line)
    text = "\n".join(out)
    # Rewrite relative links so they work from docs/.
    def fix(m):
        label, target = m.group(1), m.group(2)
        if re.match(r"^[a-z]+:|^#", target):
            return m.group(0)
        resolved = (doc.parent / target).resolve()
        try:
            rel = resolved.relative_to(ROOT)
        except ValueError:
            return m.group(0)
        rel = Path("..") / rel if not str(rel).startswith("docs/") else Path(str(rel)[5:])
        return f"[{label}]({rel.as_posix()})"
    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", fix, text)


readme = (ROOT / "README.md").read_text()
intro = readme.split("## Contents")[0]
intro = intro.replace("](docs/", "](").replace("](LICENSE)", "](../LICENSE)")
sections = ["# AIXRay — Complete Project Guide",
            "",
            "Everything about AIXRay in one document, assembled from the files in `docs/` "
            "(regenerate with `scripts/build_guide.py`).",
            "",
            "## Contents",
            ""]
sections += [f"{i}. [{title}](#{title.lower().replace(' ', '-')})" for i, (title, _) in enumerate(PARTS, 2)]
sections = sections[:6] + ["1. [Overview](#overview)"] + sections[6:] + [f"{len(PARTS) + 2}. [Design decisions](#design-decisions)", ""]
sections += ["## Overview", "", "\n".join(intro.splitlines()[2:]).strip(), ""]
for title, path in PARTS:
    doc = ROOT / path
    body = demote(doc.read_text(), doc)
    body = re.sub(r"^## [^\n]*\n", "", body, count=1)  # drop the document's own title
    sections += [f"## {title}", "", body.strip(), ""]
sections += ["## Design decisions", ""]
for doc in DECISIONS:
    sections += [demote(demote(doc.read_text(), doc), doc).strip(), ""]
(ROOT / "docs/PROJECT_GUIDE.md").write_text("\n".join(sections) + "\n")
print("wrote docs/PROJECT_GUIDE.md")
