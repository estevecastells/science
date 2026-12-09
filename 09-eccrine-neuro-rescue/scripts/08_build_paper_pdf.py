#!/usr/bin/env python3
"""Step 08 — Publication-Grade Preprint PDF Builder (Open Science / Nature-Methods Style).

Converts `09-eccrine-neuro-rescue/MANUSCRIPT.md` into a clean, print-ready
semantic HTML document with embedded 300-DPI figures, formal academic tables,
running headers/footers, and typographic polish, then compiles a camera-ready
PDF using headless Chromium (`google-chrome --headless=new --print-to-pdf`).

Zero external Python dependencies required (pure Python stdlib + pypdf QA).
"""

from __future__ import annotations

import base64
import html
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT_MD = ROOT / "MANUSCRIPT.md"
OUT_PDF = ROOT / "Neuro_Eccrine_Rescue_AxisB_Cholinergic_Urticaria_Preprint.pdf"


def inline_md(text: str) -> str:
    """Convert inline Markdown (code, bold, italic, links, bare URLs) safely to HTML."""
    # Protect inline code spans first
    code_tokens: list[str] = []

    def _stash_code(m: re.Match[str]) -> str:
        code_tokens.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"\x00CODE{len(code_tokens) - 1}\x00"

    s = re.sub(r"`([^`]+)`", _stash_code, text)
    s = html.escape(s)

    # Restore Markdown links [label](url)
    s = re.sub(
        r"\[([^\]]+)\]\((https?://[^)\s]+)\)",
        r'<a href="\2">\1</a>',
        s,
    )
    # Auto-link bare URLs not already inside href="..."
    s = re.sub(
        r'(?<!href=")(https?://[^\s<),;]+)',
        r'<a href="\1">\1</a>',
        s,
    )
    # Bold + italic, bold (allowing nested *italic*), then italic
    s = re.sub(r"\*\*\*(.+?)\*\*\*", r"<strong><em>\1</em></strong>", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"<em>\1</em>", s)

    for idx, tok in enumerate(code_tokens):
        s = s.replace(f"\x00CODE{idx}\x00", tok)
    return s


def img_to_data_uri(rel_path: str) -> str:
    p = (ROOT / rel_path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Missing figure referenced in MANUSCRIPT.md: {p}")
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def render_table(lines: list[str]) -> str:
    rows = []
    for ln in lines:
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        rows.append(cells)
    if len(rows) < 2:
        return ""
    header = rows[0]
    body = rows[2:]  # skip separator row
    parts = ['<div class="table-wrap"><table><thead><tr>']
    for h in header:
        parts.append(f"<th>{inline_md(h)}</th>")
    parts.append("</tr></thead><tbody>")
    for r in body:
        parts.append("<tr>")
        for idx, c in enumerate(r):
            cls = ' class="col-first"' if idx == 0 else ""
            parts.append(f"<td{cls}>{inline_md(c)}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table></div>")
    return "\n".join(parts)


def markdown_to_html_body(md_text: str) -> tuple[str, str]:
    """Parse MANUSCRIPT.md into (title_text, body_html)."""
    lines = md_text.splitlines()
    title_text = "Preprint Manuscript"
    out: list[str] = []
    i = 0
    in_title_block = False
    meta_lines: list[str] = []
    in_abstract = False
    in_refs = False

    def flush_meta() -> None:
        nonlocal in_title_block, meta_lines
        if in_title_block:
            if meta_lines:
                out.append('<div class="meta-block">')
                for ml in meta_lines:
                    out.append(f"<p>{inline_md(ml)}</p>")
                out.append("</div>")
                meta_lines = []
            out.append("</header>")
        in_title_block = False

    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()

        # Blank line
        if not stripped:
            i += 1
            continue

        # Horizontal rule
        if stripped == "---":
            flush_meta()
            if in_abstract:
                out.append("</section>")
                in_abstract = False
            i += 1
            continue

        # H1 Title
        if stripped.startswith("# ") and not stripped.startswith("## "):
            title_text = stripped[2:].strip()
            out.append('<header class="paper-header">')
            out.append('<div class="preprint-kicker">OPEN SCIENCE PREPRINT &middot; NEURO-IMMUNOLOGY, PERTURBATION TRANSCRIPTOMICS &amp; GPU MOLECULAR DYNAMICS</div>')
            out.append(f"<h1>{inline_md(title_text)}</h1>")
            in_title_block = True
            i += 1
            continue

        # Metadata lines immediately after H1
        if in_title_block and stripped.startswith("**"):
            meta_lines.append(stripped.rstrip("  "))
            i += 1
            continue
        elif in_title_block:
            flush_meta()

        # H2
        if stripped.startswith("## "):
            if in_abstract:
                out.append("</section>")
                in_abstract = False
            if in_refs:
                out.append("</ol></section>")
                in_refs = False
            h2 = stripped[3:].strip()
            if h2.lower() == "abstract":
                out.append('<section class="abstract-box">')
                out.append(f"<h2>{inline_md(h2)}</h2>")
                in_abstract = True
            elif h2.lower() == "references":
                out.append('<section class="references-section">')
                out.append(f"<h2>{inline_md(h2)}</h2><ol class=\"ref-list\">")
                in_refs = True
            else:
                out.append(f"<h2>{inline_md(h2)}</h2>")
            i += 1
            continue

        # H3
        if stripped.startswith("### "):
            out.append(f"<h3>{inline_md(stripped[4:].strip())}</h3>")
            i += 1
            continue

        # H4
        if stripped.startswith("#### "):
            out.append(f"<h4>{inline_md(stripped[5:].strip())}</h4>")
            i += 1
            continue

        # Blockquote (preserve explicit trailing two-space line breaks for multi-line equation blocks)
        if stripped.startswith("> "):
            bq_parts: list[str] = []
            while i < len(lines) and lines[i].strip().startswith("> "):
                raw_bq = lines[i].rstrip("\r\n")
                hard_br = raw_bq.endswith("  ")
                content_bq = raw_bq.strip()[2:].strip()
                bq_parts.append(inline_md(content_bq) + ("<br/>" if hard_br else " "))
                i += 1
            out.append(f'<blockquote class="callout">{"".join(bq_parts).strip()}</blockquote>')
            continue

        # Embedded figure block: ![alt](figures/...) optionally followed by caption paragraph (*Figure N...*)
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", stripped)
        if m_img:
            alt_txt, img_rel = m_img.group(1), m_img.group(2)
            caption_html = ""
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and (lines[j].strip().startswith("**Figure ") or lines[j].strip().startswith("*Figure ")):
                cap_lines = [lines[j].strip()]
                j += 1
                while j < len(lines) and lines[j].strip() and not lines[j].strip().startswith(("#", "![", "|", "---", "> ")):
                    cap_lines.append(lines[j].strip())
                    j += 1
                caption_html = f'<figcaption>{inline_md(" ".join(cap_lines))}</figcaption>'
                i = j
            else:
                i += 1
            uri = img_to_data_uri(img_rel)
            out.append(
                f'<figure class="paper-figure"><img src="{uri}" alt="{html.escape(alt_txt)}" />{caption_html}</figure>'
            )
            continue

        # GFM Table
        if stripped.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|$", lines[i + 1].strip()):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            out.append(render_table(tbl_lines))
            continue

        # References numbered items
        if in_refs and re.match(r"^\d+\.\s+", stripped):
            ref_txt = re.sub(r"^\d+\.\s+", "", stripped)
            out.append(f"<li>{inline_md(ref_txt)}</li>")
            i += 1
            continue

        # Unordered list
        if stripped.startswith("- "):
            out.append("<ul>")
            while i < len(lines) and lines[i].strip().startswith("- "):
                item_txt = lines[i].strip()[2:]
                out.append(f"<li>{inline_md(item_txt)}</li>")
                i += 1
            out.append("</ul>")
            continue

        # Ordered list (outside References)
        if re.match(r"^\d+\.\s+", stripped):
            out.append("<ol>")
            while i < len(lines) and re.match(r"^\d+\.\s+", lines[i].strip()):
                item_txt = re.sub(r"^\d+\.\s+", "", lines[i].strip())
                out.append(f"<li>{inline_md(item_txt)}</li>")
                i += 1
            out.append("</ol>")
            continue

        # Standard paragraph (with special class for **Table N.** captions)
        p_lines = [stripped]
        i += 1
        while (
            i < len(lines)
            and lines[i].strip()
            and not lines[i].strip().startswith(("#", "- ", "> ", "|", "![", "---"))
            and not re.match(r"^\d+\.\s+", lines[i].strip())
        ):
            p_lines.append(lines[i].strip())
            i += 1
        joined = " ".join(p_lines)
        if re.match(r"^\*\*?Table\s+\d+\.", joined):
            out.append(f'<p class="table-caption">{inline_md(joined)}</p>')
        else:
            out.append(f"<p>{inline_md(joined)}</p>")

    if in_abstract:
        out.append("</section>")
    if in_refs:
        out.append("</ol></section>")
    return title_text, "\n".join(out)


CSS = """
@page {
  size: letter;
  margin: 0.72in 0.72in 0.78in 0.72in;
  @top-left {
    content: "Castells (2026) — Neuro-Eccrine Interactomics & GPU MD Rescue of Axis B CholU";
    font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
    font-size: 7.5pt;
    color: #64748b;
  }
  @top-right {
    content: "Open Science Preprint (v1.1)";
    font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
    font-size: 7.5pt;
    color: #64748b;
  }
  @bottom-center {
    content: counter(page);
    font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
    font-size: 8.5pt;
    color: #475569;
  }
}
@page :first {
  @top-left { content: none; }
  @top-right { content: none; }
}
* { box-sizing: border-box; }
body {
  font-family: "Liberation Serif", "DejaVu Serif", Georgia, "Times New Roman", serif;
  font-size: 9.8pt;
  line-height: 1.44;
  color: #0f172a;
  margin: 0;
  padding: 0;
}
.paper-header {
  border-bottom: 2px solid #0f172a;
  padding-bottom: 10pt;
  margin-bottom: 12pt;
}
.preprint-kicker {
  font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
  font-size: 7.5pt;
  font-weight: 700;
  letter-spacing: 0.08em;
  color: #0e7490;
  margin-bottom: 5pt;
}
h1 {
  font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
  font-size: 16.5pt;
  line-height: 1.2;
  font-weight: 700;
  color: #0f172a;
  margin: 0 0 8pt 0;
}
.meta-block p {
  font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
  font-size: 8.4pt;
  line-height: 1.38;
  margin: 2pt 0;
  color: #334155;
}
.abstract-box {
  background: #f8fafc;
  border-left: 3.2px solid #0e7490;
  border-top: 1px solid #e2e8f0;
  border-right: 1px solid #e2e8f0;
  border-bottom: 1px solid #e2e8f0;
  padding: 10pt 12pt;
  margin: 10pt 0 14pt 0;
  border-radius: 3px;
}
.abstract-box h2 {
  margin-top: 0;
  border-bottom: none;
  font-size: 11pt;
  color: #0e7490;
  padding-bottom: 0;
}
.abstract-box p {
  font-size: 9.2pt;
  line-height: 1.42;
  margin: 4pt 0;
  text-align: justify;
}
h2 {
  font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
  font-size: 12pt;
  font-weight: 700;
  color: #0f172a;
  border-bottom: 1px solid #cbd5e1;
  padding-bottom: 2.5pt;
  margin: 15pt 0 6pt 0;
  break-after: avoid;
}
h3 {
  font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
  font-size: 10.2pt;
  font-weight: 700;
  color: #1e293b;
  margin: 11pt 0 4pt 0;
  break-after: avoid;
}
h4 {
  font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
  font-size: 9.4pt;
  font-weight: 700;
  color: #334155;
  margin: 8pt 0 3pt 0;
  break-after: avoid;
}
p {
  margin: 0 0 6.5pt 0;
  text-align: justify;
  orphans: 3;
  widows: 3;
}
ul, ol {
  margin: 3pt 0 7pt 0;
  padding-left: 16pt;
}
li {
  margin-bottom: 3.5pt;
  text-align: justify;
}
code {
  font-family: "Liberation Mono", "DejaVu Sans Mono", monospace;
  font-size: 8.2pt;
  background: #f1f5f9;
  padding: 0.3pt 2pt;
  border-radius: 2px;
  color: #0f172a;
}
p.table-caption {
  font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
  font-size: 8.3pt;
  line-height: 1.35;
  color: #1e293b;
  margin: 10pt 0 3pt 0;
  break-after: avoid;
  page-break-after: avoid;
}
a {
  color: #0369a1;
  text-decoration: none;
  word-break: break-word;
}
blockquote.callout {
  margin: 8pt 0;
  padding: 7pt 10pt;
  background: #fffbeb;
  border-left: 3px solid #d97706;
  font-size: 8.9pt;
  color: #451a03;
}
.table-wrap {
  margin: 3pt 0 11pt 0;
  break-inside: avoid;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
  font-size: 7.7pt;
  line-height: 1.32;
}
th {
  background: #0f172a;
  color: #ffffff;
  font-weight: 700;
  text-align: left;
  padding: 4.5pt 5pt;
  border-bottom: 1.5px solid #0f172a;
}
th code {
  background: rgba(255, 255, 255, 0.16);
  color: #ffffff;
  padding: 0.3pt 2.5pt;
}
td {
  padding: 4pt 5pt;
  border-bottom: 0.6px solid #cbd5e1;
  vertical-align: top;
}
tbody tr:nth-child(even) {
  background: #f8fafc;
}
td.col-first {
  font-weight: 700;
  color: #0f172a;
}
figure.paper-figure {
  margin: 10pt 0 13pt 0;
  padding: 6pt;
  border: 0.75px solid #cbd5e1;
  border-radius: 4px;
  background: #ffffff;
  break-inside: avoid;
  page-break-inside: avoid;
}
figure.paper-figure img {
  display: block;
  width: 100%;
  height: auto;
  max-height: 6.45in;
  object-fit: contain;
  margin: 0 auto 5pt auto;
}
figcaption {
  font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
  font-size: 8.0pt;
  line-height: 1.36;
  color: #334155;
  text-align: justify;
  padding-top: 3pt;
  border-top: 0.5px solid #e2e8f0;
}
.references-section ol.ref-list {
  font-size: 7.85pt;
  line-height: 1.29;
  padding-left: 18pt;
}
.references-section ol.ref-list li {
  margin-bottom: 2.1pt;
  text-align: left;
}
"""


def main() -> None:
    md_text = MANUSCRIPT_MD.read_text(encoding="utf-8")
    m_abs = re.search(r"## Abstract\s+(.*?)\n---", md_text, flags=re.S)
    if m_abs:
        abs_plain = re.sub(r"[`*#]", "", m_abs.group(1)).strip()
        abs_ws_words = len(abs_plain.split())
        print(f"[QA] Abstract word count = {abs_ws_words} whitespace words (preprint limit <= 300)", flush=True)
        if abs_ws_words > 300:
            sys.exit(f"[QA FAIL] Abstract exceeds 300-word limit ({abs_ws_words} > 300)")
    title, body = markdown_to_html_body(md_text)
    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{html.escape(title)}</title>
<style>{CSS}</style>
</head>
<body>
{body}
</body>
</html>
"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".html", encoding="utf-8", delete=False) as tf:
        tf.write(full_html)
        tmp_html = Path(tf.name)

    try:
        cmd = [
            "google-chrome",
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={OUT_PDF}",
            tmp_html.as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not OUT_PDF.exists():
            print("STDOUT:", res.stdout)
            print("STDERR:", res.stderr)
            sys.exit(f"Chrome PDF compilation failed (exit {res.returncode})")
    finally:
        tmp_html.unlink(missing_ok=True)

    from pypdf import PdfReader

    reader = PdfReader(str(OUT_PDF))
    size_mb = OUT_PDF.stat().st_size / (1024 * 1024)
    print(f"[PDF BUILT] {OUT_PDF.name} | pages={len(reader.pages)} | size={size_mb:.2f} MB")


if __name__ == "__main__":
    main()
