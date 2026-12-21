"""Render reports/final_report.md to HTML and PDF (needs `markdown` and a Chrome/Chromium binary)."""
import pathlib
import shutil
import subprocess
import sys

import markdown

ROOT = pathlib.Path(__file__).resolve().parents[1]
CSS = """body{font-family:Calibri,Arial,sans-serif;max-width:900px;margin:30px auto;color:#191919;font-size:11pt;line-height:1.45}
h1{color:#14324A;font-size:22pt}h2{color:#14324A;border-bottom:1px solid #ddd;padding-bottom:3px;margin-top:28px}h3{color:#0E7C86}
table{border-collapse:collapse;margin:10px 0;font-size:9.5pt}th,td{border:1px solid #d0d7de;padding:4px 8px;text-align:left}th{background:#EEF3F6}
img{max-width:80%;max-height:330px;display:block;margin:10px auto}code{background:#f3f4f6;padding:1px 4px;border-radius:3px;font-size:9.5pt}
h2,h3{page-break-after:avoid} img,table{page-break-inside:avoid}"""


def main() -> None:
    md = (ROOT / "reports/final_report.md").read_text(encoding="utf-8")
    body = markdown.markdown(md, extensions=["tables", "toc"])
    html = ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>Final report: E-commerce churn (SEA)</title>"
            f"<style>{CSS}</style></head><body>{body}</body></html>")
    out_html = ROOT / "reports/final_report.html"
    out_html.write_text(html, encoding="utf-8")
    chrome = next((c for c in ("google-chrome", "chromium", "chromium-browser") if shutil.which(c)), None)
    if chrome is None:
        sys.exit("HTML written; no Chrome found for the PDF.")
    subprocess.run([chrome, "--headless=new", "--no-sandbox", "--disable-gpu",
                    f"--print-to-pdf={ROOT / 'reports/final_report.pdf'}", "--no-pdf-header-footer",
                    out_html.as_uri()], check=True, capture_output=True)
    print("Wrote", out_html, "and final_report.pdf")


if __name__ == "__main__":
    main()
