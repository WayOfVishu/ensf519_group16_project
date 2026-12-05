"""Build report.pdf from report.md (Markdown -> HTML -> headless Chrome) and check the page limit.

The body (Abstract to Conclusion) must fit in 4 pages; Response to Feedback, the statements, the
references, and the appendix start on new pages and don't count.

Usage (from the repo root, needs Google Chrome):
    uv run --no-project --with markdown --with pypdf python build_report.py
"""
import re
import subprocess
import sys
from pathlib import Path

import markdown
from pypdf import PdfReader

repo = Path(__file__).resolve().parent
out = repo / "build"
text = (repo / "report.md").read_text(encoding="utf-8")
# The body ends at the Conclusion; everything from "Response to Feedback" starts on a new page.
text = text.replace("\n---\n\n## Response to Feedback", '\n<div class="pb"></div>\n\n## Response to Feedback', 1)
text = text.replace("\n## Appendix", '\n<div class="pb"></div>\n\n## Appendix', 1)
body = markdown.markdown(text, extensions=["tables"])
# Images are referenced relative to the repo; Chrome needs absolute file URIs.
body = re.sub(r'src="assets/', f'src="{(repo / "assets").as_uri()}/', body)

css = """
@page { size: letter; margin: 0.7in 0.75in; }
body { font-family: "Times New Roman", Times, serif; font-size: 10pt; line-height: 1.25; color: #000; }
h1 { font-size: 15pt; text-align: center; margin: 0 0 4pt; }
h1 + p { text-align: center; margin-top: 0; }
h2 { font-size: 11.5pt; margin: 9pt 0 3pt; }
p { margin: 0 0 5pt; text-align: justify; }
table { border-collapse: collapse; margin: 3pt auto 6pt; font-size: 8.5pt; }
th, td { border-top: 0.5pt solid #999; border-bottom: 0.5pt solid #999; padding: 1.5pt 4pt; }
th { background: #f0f0f0; }
img { display: block; margin: 4pt auto 2pt; max-width: 100%; }
img[src*="f4_training"] { width: 88%; }
img[src*="f1_confusion"] { width: 45%; }
img[src*="bilstm_attention"] { width: 42%; }
.pb { break-before: page; }
p:has(+ table), p:has(+ p > img) { break-after: avoid; }
table, img { break-inside: avoid; }
a { color: #000; }
"""
html = f'<!DOCTYPE html><html><head><meta charset="utf-8"><style>{css}</style></head><body>{body}</body></html>'
out.mkdir(parents=True, exist_ok=True)
html_path = out / "report.html"
html_path.write_text(html, encoding="utf-8")

pdf_path = repo / "report.pdf"
chrome = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                "--allow-file-access-from-files", f"--print-to-pdf={pdf_path}", html_path.as_uri()],
               check=True, capture_output=True, timeout=120)

reader = PdfReader(str(pdf_path))
pages = [page.extract_text() for page in reader.pages]
body_pages = next(i for i, t in enumerate(pages) if "Response to Feedback" in t)
last = pages[body_pages - 1]
print(f"total pages {len(pages)}; body pages {body_pages}; last body page has {len(last.split())} words")
print("last body page ends:", " ".join(last.split()[-15:]))
if body_pages > 4:
    sys.exit("The body is over the 4-page limit")
print(f"Wrote {pdf_path.name}")
