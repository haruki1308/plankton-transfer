"""Recompute the page numbers in the Table of Contents, List of Tables and List of
Figures of the filled report (filling in figures moves pages).

Needs LibreOffice and poppler (on Colab: apt-get install -y libreoffice-writer poppler-utils).

Usage: python scripts/update_toc.py Plankton_Report_filled.docx
Writes the file in place and a PDF copy next to it.
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from docx import Document

ROMAN = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii", "xiii", "xiv", "xv", "xvi"]
norm = lambda s: re.sub(r"\s+", " ", s).strip().lower()


def to_pdf(docx: Path, outdir: Path) -> Path:
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(outdir), str(docx)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return outdir / (docx.stem + ".pdf")


def page_lines(pdf: Path):
    n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout).group(1))
    out = []
    for i in range(1, n + 1):
        txt = subprocess.run(["pdftotext", "-f", str(i), "-l", str(i), str(pdf), "-"], capture_output=True, text=True).stdout
        out.append([norm(l) for l in txt.splitlines() if l.strip()])
    return out


def list_paragraphs(doc, heading):
    """Paragraphs of a list section (between its heading and the next Heading 1)."""
    paras, inside = [], False
    for p in doc.paragraphs:
        is_h1 = p.style.name.lower().startswith("heading 1")
        if is_h1:
            if inside:
                break
            inside = norm(p.text) == norm(heading)
            continue
        if inside and "\t" in p.text:
            paras.append(p)
    return paras


def set_page(p, page):
    runs = p.runs
    for r in runs:
        if "\t" in r.text:
            r.text = r.text.split("\t")[0] + "\t" + page
            for later in runs[runs.index(r) + 1:]:
                later.text = ""
            return


def main():
    path = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as td:
        for _ in range(2):  # second pass in case the numbers changed line breaks
            doc = Document(path)
            lines = page_lines(to_pdf(path, Path(td)))
            n = len(lines)
            front = next(i for i in range(n) if lines[i] and lines[i][0].startswith("certificate"))
            body = next(i for i in range(n) if lines[i] and lines[i][0] == "chapter 1: introduction")
            label = lambda i: str(i - body + 1) if i >= body else ROMAN[i - front]

            cur = front
            for p in list_paragraphs(doc, "TABLE OF CONTENTS"):
                key = norm(p.text.split("\t")[0])
                if cur < body and not key.startswith("chapter"):     # front-matter page: heading is the first line
                    hit = next((j for j in range(cur, body) if lines[j] and
                                (lines[j][0].startswith(key) or key.startswith(lines[j][0]))), None)
                else:                                                  # body: heading anywhere on the page
                    hit = next((j for j in range(max(cur, body), n) if any(
                        l.startswith(key[:45]) or (len(l) > 15 and key.startswith(l)) for l in lines[j])), None)
                if hit is None:
                    print("  not found:", key)
                    continue
                set_page(p, label(hit)); cur = hit
            for heading, word in (("LIST OF TABLES", "table"), ("LIST OF FIGURES", "figure")):
                cur = body
                for p in list_paragraphs(doc, heading):
                    num = re.match(rf"{word} (\d+):", norm(p.text))
                    if not num:
                        continue
                    hit = next((j for j in range(cur, n) if any(l.startswith(f"{word} {num.group(1)}:") for l in lines[j])), None)
                    if hit is not None:
                        set_page(p, label(hit)); cur = hit
            doc.save(path)
        pdf = to_pdf(path, path.parent)
    print(f"Updated page numbers in {path.name}; PDF copy: {pdf.name}")


if __name__ == "__main__":
    main()
