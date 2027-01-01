#!/usr/bin/env python3
"""Pack a genhtml directory into one offline HTML document for PR Artifacts."""

import argparse
import base64
import gzip
import html
import json
import posixpath
import re
from pathlib import Path


# LCOV 1.x uses <a name="42">, 2.x uses <span id="L42">. Repeating the
# line number twice in every row costs about 1 MB even after compression.
LINE_START = re.compile(r'<(a|span) (?:name="|id="L)(\d+)"><span class="lineNum"> *\2 ?</span>')


def compact_lines(body):
    if any(int(match[2]) != i for i, match in enumerate(LINE_START.finditer(body), 1)):
        return body
    return LINE_START.sub(r'<\1 data-line>', body)


def encode(data):
    return base64.b64encode(data).decode("ascii")


def pack_page(root, path, page_ids, images):
    def rewrite_link(match):
        dest, _, line = html.unescape(match[1]).partition("#")
        target = posixpath.normpath(posixpath.join(posixpath.dirname(path), dest)) if dest else path
        if target not in page_ids or (line and not re.fullmatch(r"L?\d+", line)):
            raise ValueError(f"Unexpected genhtml link in {path}: {match[1]}")
        fragment = "-" + line.lstrip("L") if line else ""
        return f'href="#p{page_ids[target]}{fragment}"'

    source = (root / path).read_text(encoding="utf-8")
    body, end, _ = source.partition("<body>")[2].partition("</body>")
    if not end or re.search(r"<(?!/?(?:table|tr|td|span|a|br|pre|img|center)\b)|<[^>]*\son\w+=", body, re.I):
        raise ValueError(f"Unsupported genhtml markup in {path}")
    # Keep the generator credit, but omit the external link in the sandbox.
    body = re.sub(r'<a href="https?://[^"]+"[^>]*>(LCOV version [^<]+)</a>', r"\1", body)
    body = re.sub(r'href="([^"]+)"', rewrite_link, body)
    body = re.sub(r'src="([^"]+)"', lambda m: f'src="{images[posixpath.basename(m[1])]}"', body)
    return compact_lines(body)


# Keep the index immediately readable. On the first click, decompress the
# other pages locally. GitHub's embedded preview does not load sibling files.
NAVIGATE = """
const link = event.target.closest('a[href^="#p"]')
if (!link) return
event.preventDefault()
const [page, line] = link.getAttribute('href').slice(2).split('-').map(Number)
const status = document.getElementById('status')
async function unpack() {
  const data = document.getElementById('pages').textContent
  const bytes = Uint8Array.from(atob(data), c => c.charCodeAt(0))
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))
  return new Response(stream).json()
}
status.textContent = 'Opening coverage details…'
this.pages ??= unpack()
this.pages.then(pages => {
  let n = 0
  this.innerHTML = pages[page].replace(/<(a|span) data-line>/g, (_, tag) => {
    n++
    const anchor = tag === 'a' ? '<a name="' + n + '">' : '<span id="L' + n + '">'
    return anchor + '<span class="lineNum">' + String(n).padStart(8) + (tag === 'a' ? ' ' : '') + '</span>'
  })
  status.textContent = ''
  window.scrollTo(0, 0)
  if (line) this.querySelector('a[name="' + line + '"], #L' + line)?.scrollIntoView()
}).catch(() => {
  status.textContent = 'Download coverage-report from the Actions run and open coverage/html/index.html.'
})
"""


def bundle(root):
    paths = sorted(p.relative_to(root).as_posix() for p in root.rglob("*.html"))
    images = {p.name: "data:image/png;base64," + encode(p.read_bytes()) for p in root.glob("*.png")}
    css = (root / "gcov.css").read_text(encoding="utf-8")
    if re.search(r"url\(|@import|</style", css, re.I):
        raise ValueError("Expected a standalone genhtml stylesheet")
    page_ids = {path: i for i, path in enumerate(paths)}
    pages = [pack_page(root, path, page_ids, images) for path in paths]
    index = pages[page_ids["index.html"]]
    payload = gzip.compress(json.dumps(pages, ensure_ascii=False).encode("utf-8"), mtime=0)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LCOV - tair-kvcache coverage</title>
<style>
{css}
body {{max-width: 1440px; margin: 12px auto; padding: 0 8px}}
td.coverFile, td.coverFn, td.coverFnAlias, td.headerValue {{white-space: normal; overflow-wrap: anywhere}}
td.coverNumLo, td.coverPerLo, td.headerCovTableEntryLo, span.coverLegendCovLo {{background: #ffd9d5}}
td.coverNumMed, td.coverPerMed, td.headerCovTableEntryMed, span.coverLegendCovMed {{background: #fff0b3}}
td.coverNumHi, td.coverPerHi, td.headerCovTableEntryHi, span.coverLegendCovHi {{background: #c7f1d3}}
center > table {{width: 100%}}
pre {{overflow-x: auto; max-width: calc(100vw - 24px)}}
a[name], span[id] {{scroll-margin-top: 12px}}
</style>
</head>
<body>
<div id="status" role="status"></div>
<main onclick="{html.escape(NAVIGATE)}">{index}</main>
<div hidden id="pages">{encode(payload)}</div>
</body>
</html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="genhtml output directory")
    parser.add_argument("output", type=Path, help="HTML file outside the report directory")
    args = parser.parse_args()
    args.output.write_text(bundle(args.report), encoding="utf-8")
    print(f"Bundled coverage report: {args.output.stat().st_size:,} bytes")
