"""Fill the report (.docx), poster and final deck (.pptx) with your real results.

The documents contain tokens such as {{CROSS_E3}} or {{M_WHOI_ZOOSCAN}} and
figure slots such as {{FIG:fig_matrix}}. This script replaces every token
with the value in results/summary.json and every figure slot with
results/figures/<name>.png. Tokens with no value are left visible so you can
spot anything still missing.

Usage:
    python scripts/fill_documents.py Report.docx Poster.pptx Final_Presentation.pptx
Writes <name>_filled.docx / <name>_filled.pptx next to each input.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOKEN = re.compile(r"\{\{([A-Z0-9_]+)\}\}")
FIG = re.compile(r"\{\{FIG:([a-zA-Z0-9_]+)\}\}")


def sub_text(text, values):
    return TOKEN.sub(lambda m: values.get(m.group(1), m.group(0)), text)


def iter_paragraphs_docx(doc):
    def walk(container):
        for p in container.paragraphs:
            yield p
        for t in container.tables:
            for row in t.rows:
                for cell in row.cells:
                    yield from walk(cell)
    yield from walk(doc)
    for s in doc.sections:
        for part in (s.header, s.footer):
            yield from walk(part)


def fill_paragraph_runs(runs, values, clear_highlight=False):
    """Replace tokens run by run (keeps formatting); fall back to merging runs only
    when a token was split across runs by an editor."""
    for r in runs:
        if "{{" in r.text:
            new = sub_text(r.text, values)
            if new != r.text:
                r.text = new
                if clear_highlight:
                    r.font.highlight_color = None
    full = "".join(r.text for r in runs)
    if TOKEN.search(full) and not any(TOKEN.search(r.text) for r in runs):
        new = sub_text(full, values)
        if new != full:
            runs[0].text = new
            for r in runs[1:]:
                r.text = ""


def fill_docx(path, values, figdir):
    from docx import Document
    from docx.shared import Inches

    doc = Document(path)
    for p in iter_paragraphs_docx(doc):
        m = FIG.search(p.text)
        if m:
            img = figdir / f"{m.group(1)}.png"
            for r in p.runs:
                r.text = ""
                r.font.highlight_color = None
            if img.exists():
                (p.runs[0] if p.runs else p.add_run()).add_picture(str(img), width=Inches(5.6))
            else:  # e.g. PACE step skipped
                p.runs[0].text = "(This figure was not generated in this run.)"
                p.runs[0].italic = True
                print(f"  note: {img.name} missing - slot replaced with a note")
            continue
        fill_paragraph_runs(p.runs, values, clear_highlight=True)
    out = path.with_name(path.stem + "_filled.docx")
    doc.save(out)
    return out


def fill_pptx(path, values, figdir):
    from pptx import Presentation

    prs = Presentation(path)
    for slide in prs.slides:
        for shape in list(slide.shapes):
            yield_shapes = [shape]
            if shape.shape_type == 6:  # group
                yield_shapes = list(shape.shapes)
            for sh in yield_shapes:
                if sh.has_text_frame:
                    m = FIG.search(sh.text_frame.text)
                    if m and not (figdir / f"{m.group(1)}.png").exists():
                        sh.text_frame.text = "(Figure not generated in this run.)"
                        continue
                    if m and (figdir / f"{m.group(1)}.png").exists():
                        from PIL import Image
                        fp = figdir / f"{m.group(1)}.png"
                        iw, ih = Image.open(fp).size
                        scale = min(sh.width / iw, sh.height / ih)  # fit inside the slot, keep aspect
                        w, h = int(iw * scale), int(ih * scale)
                        slide.shapes.add_picture(str(fp), sh.left + (sh.width - w) // 2,
                                                 sh.top + (sh.height - h) // 2, width=w, height=h)
                        sh._element.getparent().remove(sh._element)
                        continue
                    for p in sh.text_frame.paragraphs:
                        fill_paragraph_runs(p.runs, values)
                if getattr(sh, "has_table", False) and sh.has_table:
                    for row in sh.table.rows:
                        for cell in row.cells:
                            for p in cell.text_frame.paragraphs:
                                fill_paragraph_runs(p.runs, values)
    out = path.with_name(path.stem + "_filled.pptx")
    prs.save(out)
    return out


def main():
    values = json.loads((ROOT / "results/summary.json").read_text())
    figdir = ROOT / "results/figures"
    for arg in sys.argv[1:]:
        p = Path(arg)
        out = fill_docx(p, values, figdir) if p.suffix == ".docx" else fill_pptx(p, values, figdir)
        print(f"Wrote {out}")
        import zipfile
        with zipfile.ZipFile(out) as z:
            xml = " ".join(z.read(n).decode("utf8", "ignore") for n in z.namelist() if n.endswith(".xml"))
        left = sorted(set(re.findall(r"\{\{([A-Za-z0-9_:]+)\}\}", xml)))
        if left:
            print("  tokens still unfilled:", left)


if __name__ == "__main__":
    main()
