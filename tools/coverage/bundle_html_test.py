#!/usr/bin/env python3

import base64
import gzip
import json
import re
import tempfile
import unittest
from pathlib import Path

import bundle_html


class BundleHtmlTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "gcov.css").write_text("body { color: black }", encoding="utf-8")

    def page(self, name, body):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"<html><body>{body}</body></html>", encoding="utf-8")

    def test_offline_navigation_and_resources(self):
        (self.root / "updown.png").write_bytes(b"png")
        self.page("index.html", '<a href="dir/index.html">dir</a>')
        self.page(
            "dir/index.html",
            '<img src="../updown.png"><a href="../index.html">top level</a>'
            '<a href="foo.cc.gcov.html#1">first</a><a href="bar.cc.gcov.html#L1">second</a>',
        )
        self.page("dir/foo.cc.gcov.html", '<a name="1"><span class="lineNum">       1 </span>代码</a>')
        self.page("dir/bar.cc.gcov.html", '<span id="L1"><span class="lineNum">       1</span>text</span>')

        report = bundle_html.bundle(self.root)
        self.assertIn("body { color: black }", report)
        data = re.search(r'<div hidden id="pages">([^<]+)</div>', report)[1]
        pages = json.loads(gzip.decompress(base64.b64decode(data)))

        def follow(page, label):
            link = re.search(rf'href="#p(\d+)(?:-1)?">{label}</a>', page)
            return pages[int(link[1])]

        directory = follow(report, "dir")
        self.assertIn('src="data:image/png;base64,cG5n"', directory)
        self.assertEqual(follow(follow(directory, "top level"), "dir"), directory)
        self.assertEqual(follow(directory, "first"), "<a data-line>代码</a>")
        self.assertEqual(follow(directory, "second"), "<span data-line>text</span>")
        self.assertEqual(directory.count('-1">'), 2)

    def test_preserve_nonconsecutive_line_numbers(self):
        source = '<a name="2"><span class="lineNum">       2 </span>text</a>'
        self.assertEqual(bundle_html.compact_lines(source), source)

    def test_reject_unresolved_links_and_unexpected_content(self):
        for body in ('<a href="missing.html">missing</a>', '<script>bad()</script>', '<a onclick="bad()">x</a>'):
            with self.subTest(body=body):
                self.page("index.html", body)
                with self.assertRaises(ValueError):
                    bundle_html.bundle(self.root)


if __name__ == "__main__":
    unittest.main()
