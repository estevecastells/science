#!/usr/bin/env python3
"""
Module 07 (#16 Energy, Nuclear & Grid Audit, v2.0):
Compile MANUSCRIPT.md into publication-grade preprint PDF via Chromium + pypdfium2
with automated QA gates (Abstract <= 300 words, zero raw $...$, zero ! in prose).

v2.0 Peer-Review Fixes:
  - Handles nested italic inside bold (`**...*...*...**`) cleanly.
  - Prevents table caption orphans (`p.table-caption { break-after: avoid; }`) and figure caption
    detachment (`p.fig-caption { break-before: avoid; }`).
  - Honors Markdown right-alignment (`---:` -> `class="num"`) on all table columns.
  - Uses portable `tempfile.TemporaryDirectory()` instead of hardcoded `/tmp`.
"""
from __future__ import annotations

import html
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MD_PATH = ROOT / "MANUSCRIPT.md"
PDF_PATH = ROOT / "Energy_Nuclear_Grid_Audit_Preprint.pdf"


def check_qa(md_text: str) -> None:
    m_abs = re.search(r"## Abstract\s+(.*?)\n---", md_text, re.S)
    if not m_abs:
        sys.exit("[QA FAIL] Abstract section missing")
    wc = len(m_abs.group(1).split())
    if wc > 300:
        print(f"[QA FAIL] Abstract exceeds 300-word limit ({wc} > 300)")
        sys.exit(1)
    print(f"[QA] Abstract word count = {wc} words (limit <= 300)")
    if "$" in md_text:
        print("[QA FAIL] Raw '$' character found in MANUSCRIPT.md")
        sys.exit(1)
    prose_no_imgs = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", md_text)
    if "!" in prose_no_imgs:
        print("[QA FAIL] Exclamation mark found in scholarly prose")
        sys.exit(1)


def md_inline(s: str) -> str:
    s = html.escape(s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    # Match bold (**...**) non-greedily EVEN when containing single-star italics (*...*)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<em>\1</em>", s)
    return s


def md_to_html(md_text: str) -> str:
    lines = md_text.splitlines()
    out = []
    i = 0
    in_ul = False
    in_ol = False
    in_abstract = False

    def close_lists():
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if not s:
            close_lists()
            i += 1
            continue
        if s == "---":
            close_lists()
            if in_abstract:
                out.append("</div>")
                in_abstract = False
            else:
                out.append("<hr/>")
            i += 1
            continue
        if s.startswith("# "):
            close_lists()
            out.append('<div class="kicker">OPEN SCIENCE PREPRINT &middot; EMPIRICAL ENERGY ECONOMICS, NUCLEAR BASELOAD &amp; GRID AUDIT</div>')
            out.append(f"<h1>{md_inline(s[2:])}</h1>")
            i += 1
            continue
        if s.startswith("## "):
            close_lists()
            title = s[3:].strip()
            if title == "Abstract":
                out.append('<div class="abstract"><h2>Abstract</h2>')
                in_abstract = True
            else:
                out.append(f"<h2>{md_inline(title)}</h2>")
            i += 1
            continue
        if s.startswith("### "):
            close_lists()
            out.append(f"<h3>{md_inline(s[4:])}</h3>")
            i += 1
            continue
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", s)
        if m_img:
            close_lists()
            alt, rel = m_img.group(1), m_img.group(2)
            abs_p = (ROOT / rel).resolve().as_uri()
            out.append(f'<div class="fig-wrap"><img src="{abs_p}" alt="{html.escape(alt)}" /></div>')
            i += 1
            continue
        if s.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            close_lists()
            hdr = [c.strip() for c in s.strip("|").split("|")]
            align_cells = [c.strip() for c in lines[i + 1].strip().strip("|").split("|")]
            col_cls = ["num" if (a.endswith(":") and not a.startswith(":")) else "" for a in align_cells]
            i += 2
            rows_h = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                rows_h.append(cells)
                i += 1
            thtml = ["<table><thead><tr>"]
            for ci, h_c in enumerate(hdr):
                cls_attr = f' class="{col_cls[ci]}"' if ci < len(col_cls) and col_cls[ci] else ""
                thtml.append(f"<th{cls_attr}>{md_inline(h_c)}</th>")
            thtml.append("</tr></thead><tbody>")
            for r_c in rows_h:
                thtml.append(
                    "<tr>"
                    + "".join(
                        f'<td{f" class={chr(34)}{col_cls[ci]}{chr(34)}" if ci < len(col_cls) and col_cls[ci] else ""}>{md_inline(c)}</td>'
                        for ci, c in enumerate(r_c)
                    )
                    + "</tr>"
                )
            thtml.append("</tbody></table>")
            out.append("".join(thtml))
            continue
        if s.startswith("- "):
            if in_ol:
                out.append("</ol>")
                in_ol = False
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{md_inline(s[2:])}</li>")
            i += 1
            continue
        m_ol = re.match(r"^(\d+)\.\s+(.*)$", s)
        if m_ol:
            if in_ul:
                out.append("</ul>")
                in_ul = False
            if not in_ol:
                out.append("<ol>")
                in_ol = True
            out.append(f"<li>{md_inline(m_ol.group(2))}</li>")
            i += 1
            continue
        close_lists()
        para = [md_inline(s)]
        while ln.endswith("  ") and i + 1 < len(lines) and lines[i + 1].strip():
            i += 1
            ln = lines[i]
            para.append("<br/>" + md_inline(ln.strip()))
        if s.startswith("**Table "):
            cls = ' class="table-caption"'
        elif s.startswith("**Figure "):
            cls = ' class="fig-caption"'
        else:
            cls = ""
        out.append(f"<p{cls}>{''.join(para)}</p>")
        i += 1
    close_lists()
    if in_abstract:
        out.append("</div>")
    return "\n".join(out)


def main() -> None:
    md_text = MD_PATH.read_text(encoding="utf-8")
    check_qa(md_text)
    body = md_to_html(md_text)
    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<style>
  @page {{ size: letter; margin: 0.62in 0.64in 0.66in 0.64in; @top-left {{ content: "Open Science Lab (2026) — Nuclear Baseload, Intermittent Renewables & Industrial Grid Costs (v2.0)"; font-size: 7.4pt; color: #64748b; }} @top-right {{ content: "Open Science Preprint"; font-size: 7.4pt; color: #64748b; }} @bottom-center {{ content: counter(page); font-size: 8.4pt; color: #334155; }} }}
  @page :first {{ @top-left {{ content: none; }} @top-right {{ content: none; }} }}
  body {{ font-family: Georgia, "Times New Roman", serif; font-size: 9.25pt; line-height: 1.42; color: #0f172a; margin: 0; }}
  .kicker {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; font-size: 7.2pt; letter-spacing: 0.08em; font-weight: 700; color: #0f766e; text-transform: uppercase; margin-bottom: 4pt; }}
  h1 {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; font-size: 16.0pt; line-height: 1.20; color: #0f172a; margin: 0 0 7pt; }}
  h2 {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; font-size: 11.0pt; color: #1e3a5f; border-bottom: 1px solid #cbd5e1; padding-bottom: 2.5pt; margin: 11pt 0 5.5pt; page-break-after: avoid; break-after: avoid; }}
  h3 {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; font-size: 9.8pt; color: #0f766e; margin: 9pt 0 4pt; page-break-after: avoid; break-after: avoid; }}
  .abstract {{ background: #f8fafc; border: 1px solid #cbd5e1; border-left: 3.5pt solid #0f766e; padding: 8pt 11pt; margin: 8pt 0 10pt; border-radius: 3pt; }}
  .abstract h2 {{ border: none; margin: 0 0 3.5pt; padding: 0; font-size: 9.7pt; color: #0f766e; }}
  code {{ font-family: "DejaVu Sans Mono", monospace; font-size: 7.9pt; background: #f1f5f9; padding: 0.5pt 2.3pt; border-radius: 2pt; }}
  table {{ width: 100%; border-collapse: collapse; margin: 3.5pt 0 8.5pt; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; font-size: 7.0pt; page-break-inside: avoid; break-inside: avoid; }}
  th {{ background: #1e3a5f; color: #fff; padding: 3.4pt 4.0pt; text-align: left; font-weight: 700; }}
  td {{ padding: 2.8pt 4.0pt; border-bottom: 0.5pt solid #cbd5e1; text-align: left; }}
  th.num, td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  .fig-wrap {{ text-align: center; margin: 6pt 0 2.5pt; page-break-inside: avoid; break-inside: avoid; page-break-after: avoid; break-after: avoid; }}
  .fig-wrap img {{ max-width: 100%; height: auto; border: 0.5pt solid #e2e8f0; border-radius: 3pt; }}
  p.table-caption {{ font-size: 8.1pt; color: #334155; margin: 8pt 0 2.5pt; page-break-after: avoid; break-after: avoid; }}
  p.fig-caption {{ font-size: 8.1pt; color: #334155; margin: 2pt 0 8pt; page-break-before: avoid; break-before: avoid; page-break-inside: avoid; break-inside: avoid; }}
  hr {{ border: none; border-top: 0.8pt solid #cbd5e1; margin: 8pt 0; }}
  ul, ol {{ margin: 3.5pt 0 7pt; padding-left: 18pt; }}
  li {{ margin-bottom: 2.1pt; }}
</style>
</head>
<body>{body}</body>
</html>"""
    with tempfile.TemporaryDirectory() as td:
        tmp_html = Path(td) / "manuscript.html"
        tmp_html.write_text(full_html, encoding="utf-8")
        subprocess.run(
            ["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={PDF_PATH}", tmp_html.as_uri()],
            check=True, capture_output=True,
        )
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(str(PDF_PATH))
    print(f"[PDF BUILT] {PDF_PATH.name} | pages={len(doc)} | size={PDF_PATH.stat().st_size / (1024*1024):.2f} MB")


if __name__ == "__main__":
    main()
