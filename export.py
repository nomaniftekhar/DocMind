"""Export a chat (with sources) to a Word document."""
import io
import re
from datetime import datetime

from docx import Document
from docx.shared import Pt


def _add_runs(paragraph, text: str, size: int | None = None) -> None:
    """Add text to a paragraph, turning **bold** and `code` markers into formatting."""
    for i, part in enumerate(re.split(r"\*\*", text)):
        for j, piece in enumerate(re.split(r"`", part)):
            if not piece:
                continue
            run = paragraph.add_run(piece)
            run.bold = i % 2 == 1
            if j % 2 == 1:
                run.font.name = "Consolas"
            if size:
                run.font.size = Pt(size)


def _add_markdown(doc, text: str) -> None:
    """Tiny markdown renderer: headings, bullets, tables and paragraphs."""
    lines, i = text.splitlines(), 0
    while i < len(lines):
        line = lines[i].rstrip()
        if line.lstrip().startswith("|"):
            block = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                block.append(lines[i].strip())
                i += 1
            rows = [
                [c.strip() for c in r.strip("|").split("|")]
                for r in block
                if not re.fullmatch(r"\|?[\s:\-|]+\|?", r)
            ]
            if rows:
                cols = max(len(r) for r in rows)
                table = doc.add_table(rows=len(rows), cols=cols)
                table.style = "Table Grid"
                for r_i, row in enumerate(rows):
                    for c_i in range(cols):
                        cell = table.cell(r_i, c_i)
                        cell.text = ""
                        _add_runs(cell.paragraphs[0], row[c_i] if c_i < len(row) else "", 10)
                        if r_i == 0:
                            for run in cell.paragraphs[0].runs:
                                run.bold = True
            continue
        i += 1
        if not line.strip():
            continue
        m = re.match(r"^(#{1,4})\s+(.*)", line)
        if m:
            doc.add_heading(m.group(2).replace("**", ""), level=min(len(m.group(1)) + 1, 4))
        elif re.match(r"^\s*[-*•]\s+", line):
            _add_runs(doc.add_paragraph(style="List Bullet"), re.sub(r"^\s*[-*•]\s+", "", line))
        else:
            _add_runs(doc.add_paragraph(), line)


def chat_to_docx(messages: list[dict], app_name: str = "DocMind") -> bytes:
    doc = Document()
    doc.add_heading(f"{app_name} chat export", 0)
    doc.add_paragraph(datetime.now().strftime("%Y-%m-%d %H:%M"))
    for m in messages:
        who = "You" if m["role"] == "user" else app_name
        p = doc.add_paragraph()
        p.add_run(f"{who}").bold = True
        _add_markdown(doc, m["content"])
        if m.get("sources"):
            doc.add_paragraph().add_run("Sources").italic = True
            for s in m["sources"]:
                text = re.sub(r"\s+", " ", re.sub(r"^\s*>\s?", "", s, flags=re.M)).strip()
                _add_runs(doc.add_paragraph(style="List Bullet"), text, 9)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
