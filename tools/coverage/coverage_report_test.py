#!/usr/bin/env python3

import tempfile
import textwrap
import unittest
from pathlib import Path

import coverage_report


class CoverageReportTest(unittest.TestCase):
    def test_lcov_and_diff_summary(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = Path(tmpdir)
            source = workspace / "kv_cache_manager" / "manager" / "cache_manager.cc"
            source.parent.mkdir(parents=True)
            source.write_text("placeholder\n", encoding="utf-8")

            lcov = workspace / "coverage.dat"
            lcov.write_text(
                textwrap.dedent(
                    f"""\
                    TN:
                    SF:{source}
                    DA:10,1
                    DA:11,0
                    DA:12,3
                    end_of_record
                    """
                ),
                encoding="utf-8",
            )

            coverage = coverage_report.parse_lcov(
                lcov,
                workspace,
                ["kv_cache_manager/"],
            )
            self.assertEqual(set(coverage), {"kv_cache_manager/manager/cache_manager.cc"})
            self.assertEqual(
                coverage["kv_cache_manager/manager/cache_manager.cc"].lines,
                {10: 1, 11: 0, 12: 3},
            )

            diff = coverage_report.parse_unified_diff(
                textwrap.dedent(
                    """\
                    diff --git a/kv_cache_manager/manager/cache_manager.cc b/kv_cache_manager/manager/cache_manager.cc
                    --- a/kv_cache_manager/manager/cache_manager.cc
                    +++ b/kv_cache_manager/manager/cache_manager.cc
                    @@ -9,0 +10,3 @@
                    +line 10
                    +line 11
                    +line 12
                    diff --git a/docs/develop/README.md b/docs/develop/README.md
                    --- a/docs/develop/README.md
                    +++ b/docs/develop/README.md
                    @@ -1,0 +2,1 @@
                    +ignored
                    """
                ),
                ["kv_cache_manager/"],
            )
            self.assertEqual(
                diff,
                {"kv_cache_manager/manager/cache_manager.cc": {10, 11, 12}},
            )

            overall = coverage_report.summarize_coverage(coverage)
            self.assertEqual(overall["covered_lines"], 2)
            self.assertEqual(overall["coverable_lines"], 3)
            self.assertIsNone(overall["function_rate"])
            self.assertIsNone(overall["branch_rate"])

            diff_summary = coverage_report.summarize_diff_coverage(coverage, diff)
            self.assertEqual(diff_summary["covered_lines"], 2)
            self.assertEqual(diff_summary["coverable_lines"], 3)
            self.assertEqual(
                diff_summary["uncovered_lines"],
                {"kv_cache_manager/manager/cache_manager.cc": [11]},
            )
            comment = coverage_report.render_markdown(overall, diff_summary, "main", "HEAD")
            self.assertIn("| Overall | 66.67% (2 / 3) | N/A | N/A |", comment)
            self.assertIn("| Changed lines | 66.67% (2 / 3) | — | — |", comment)

    def test_empty_diff_rate_is_not_applicable(self):
        diff_summary = coverage_report.summarize_diff_coverage({}, {})
        self.assertIsNone(diff_summary["line_rate"])
        self.assertEqual(diff_summary["changed_lines"], 0)

    def test_diff_lcov_matches_summary_and_preserves_hit_counts(self):
        path = "src/master/common/example.cc"
        coverage = {
            path: coverage_report.FileCoverage(lines={4: 0, 7: 8, 9: 0, 10: 2}),
            "src/master/unchanged.cc": coverage_report.FileCoverage(lines={1: 1}),
        }
        changes = {path: {7, 8, 9}, "src/master/not_instrumented.cc": {1}}
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            trace = root / "diff.info"
            coverage_report.write_diff_lcov(trace, coverage, changes)
            filtered = coverage_report.parse_lcov(trace, root, [])

        self.assertEqual(set(filtered), {path})
        self.assertEqual(filtered[path].lines, {7: 8, 9: 0})
        summary = coverage_report.summarize_diff_coverage(coverage, changes)
        self.assertEqual(summary["changed_lines"], 4)
        self.assertEqual(summary["uncovered_lines"], {path: [9]})
        totals = coverage_report.summarize_coverage(filtered)
        for key in ("covered_lines", "coverable_lines", "line_rate"):
            self.assertEqual(totals[key], summary[key])

    def test_no_measured_changes_leave_an_empty_trace(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            trace = Path(tmpdir) / "diff.info"
            coverage = {"src/master/example.cc": coverage_report.FileCoverage(lines={1: 2})}
            for changes in ({}, {"src/master/example.cc": {2}}):
                coverage_report.write_diff_lcov(trace, coverage, changes)
                self.assertEqual(trace.read_bytes(), b"")

    def test_lcov_includes_master_and_client_sources(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = Path(tmpdir) / "workspace"
            master_source = "src/master/common/loop_thread.cc"
            client_source = "kv_cache_manager/client/src/internal/config/client_config.cc"
            execroot = Path(tmpdir) / "execroot" / "kv_cache_manager"
            lcov = Path(tmpdir) / "coverage.dat"
            lcov.write_text(
                f"SF:{execroot / master_source}\nDA:7,1\nend_of_record\n"
                f"SF:{client_source}\nDA:9,2\nend_of_record\n",
                encoding="utf-8",
            )

            coverage = coverage_report.parse_lcov(
                lcov, workspace, ["src/master/", "kv_cache_manager/"]
            )

        self.assertEqual(
            {path: file.lines for path, file in coverage.items()},
            {master_source: {7: 1}, client_source: {9: 2}},
        )

    def test_lcov_duplicate_source_records_are_accumulated(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = Path(tmpdir)
            lcov = workspace / "coverage.dat"
            lcov.write_text(
                textwrap.dedent(
                    """\
                    TN:
                    SF:kv_cache_manager/common/env_util.cc
                    FNDA:0,covered_later
                    FNDA:0,never_called
                    BRDA:7,0,0,-
                    BRDA:7,1,0,0
                    BRDA:7,1,0,-
                    DA:7,1
                    DA:8,0
                    end_of_record
                    SF:kv_cache_manager/common/env_util.cc
                    FNDA:2,covered_later
                    BRDA:7,0,0,2
                    BRDA:7,1,0,-4
                    BRDA:7,1,1,1
                    DA:7,2
                    DA:8,3
                    end_of_record
                    SF:external/dependency.cc
                    FNDA:1,excluded
                    BRDA:7,0,0,1
                    end_of_record
                    """
                ),
                encoding="utf-8",
            )

            coverage = coverage_report.parse_lcov(lcov, workspace, ["kv_cache_manager/"])

        self.assertEqual(coverage["kv_cache_manager/common/env_util.cc"].lines, {7: 3, 8: 3})
        overall = coverage_report.summarize_coverage(coverage)
        self.assertEqual(overall["covered_functions"], 1)
        self.assertEqual(overall["coverable_functions"], 2)
        self.assertEqual(overall["covered_branches"], 2)
        self.assertEqual(overall["coverable_branches"], 3)
        diff = coverage_report.summarize_diff_coverage(coverage, {})
        comment = coverage_report.render_markdown(overall, diff, "main", "HEAD")
        self.assertIn("| Overall | 100.00% (2 / 2) | 50.00% (1 / 2) | 66.67% (2 / 3) |", comment)

    def test_lcov_duplicate_lines_within_record_are_accumulated(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = Path(tmpdir)
            lcov = workspace / "coverage.dat"
            lcov.write_text(
                "SF:kv_cache_manager/common/env_util.cc\n"
                "DA:7,1\n"
                "DA:7,2\n"
                "DA:7,-3\n"
                "end_of_record\n",
                encoding="utf-8",
            )

            coverage = coverage_report.parse_lcov(lcov, workspace, ["kv_cache_manager/"])

        self.assertEqual(coverage["kv_cache_manager/common/env_util.cc"].lines, {7: 3})

    def test_lcov_negative_line_hits_are_clamped_to_zero(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = Path(tmpdir)
            lcov = workspace / "coverage.dat"
            lcov.write_text(
                textwrap.dedent(
                    """\
                    TN:
                    SF:kv_cache_manager/common/env_util.cc
                    DA:7,-7
                    end_of_record
                    """
                ),
                encoding="utf-8",
            )

            coverage = coverage_report.parse_lcov(lcov, workspace, ["kv_cache_manager/"])

        self.assertEqual(coverage["kv_cache_manager/common/env_util.cc"].lines, {7: 0})


if __name__ == "__main__":
    unittest.main()
