"""Turn nbconvert's reveal.js slides into ONE self-contained HTML file that works offline.

nbconvert links reveal.js, jQuery and require.js from CDNs. This script downloads reveal.js 4.0.2
and jQuery from the npm registry once, inlines them, and drops the CDN-only extras (mermaid, MathJax).

Usage: python scripts/make_offline_slides.py presentations/technical_deck.slides.html
"""
from __future__ import annotations

import io
import re
import sys
import tarfile
import urllib.request

PKGS = {"reveal": "https://registry.npmjs.org/reveal.js/-/reveal.js-4.0.2.tgz",
        "jquery": "https://registry.npmjs.org/jquery/-/jquery-3.7.1.tgz"}


def fetch(url: str, members: list[str]) -> dict[str, str]:
    data = urllib.request.urlopen(url, timeout=60).read()
    out = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for m in members:
            out[m] = tar.extractfile(f"package/{m}").read().decode("utf-8")
    return out


def main(path: str):
    html = open(path, encoding="utf-8").read()
    rv = fetch(PKGS["reveal"], ["dist/reveal.css", "dist/theme/white.css", "dist/reveal.js", "plugin/notes/notes.js"])
    jq = fetch(PKGS["jquery"], ["dist/jquery.min.js"])["dist/jquery.min.js"]
    theme = re.sub(r"@import url\([^)]*\);", "", rv["dist/theme/white.css"])  # web font -> system font fallback

    html = re.sub(r'<script src="https://cdnjs[^"]*jquery[^"]*"></script>', lambda m: f"<script>{jq}</script>", html)
    html = re.sub(r'<script src="https://cdnjs[^"]*require[^"]*"></script>', "", html)
    html = re.sub(r'<script type="module">\s*import mermaid.*?</script>', "", html, flags=re.S)
    html = re.sub(r'<link href="https://unpkg.com/reveal.js@4.0.2/dist/reveal.css" rel="stylesheet"/>',
                  lambda m: f"<style>{rv['dist/reveal.css']}</style>", html)
    html = re.sub(r'<link href="https://unpkg.com/reveal.js@4.0.2/dist/theme/white.css" id="theme" rel="stylesheet"/>',
                  lambda m: f"<style>{theme}\n.reveal{{font-family:'Source Sans Pro',Helvetica,Arial,sans-serif}}</style>", html)
    html = re.sub(r'<script src="https://cdnjs[^"]*mathjax[^"]*">\s*</script>', "", html)
    html = html.replace("if(MathJax.Hub.getAllJax(", "if(window.MathJax && MathJax.Hub.getAllJax(")
    # require([...], function(Reveal, RevealNotes){ ... }); -> plain scripts + IIFE
    start = html.index("require(\n")
    body_start = html.index("function(Reveal, RevealNotes){", start)
    end = html.index("\n);\n</script>", body_start)
    body = html[body_start:end]
    html = (html[:start] + "\n</script>\n<script>" + rv["dist/reveal.js"] + "</script>\n<script>" + rv["plugin/notes/notes.js"]
            + "</script>\n<script>\n(" + body + ")(window.Reveal, window.RevealNotes);\n</script>" + html[end + len("\n);\n</script>"):])
    open(path, "w", encoding="utf-8").write(html)
    print(f"Inlined reveal.js into {path} ({len(html) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main(sys.argv[1])
