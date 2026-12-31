"""Summarize a Robot Framework output.xml: totals, pass rate, slowest tests and failures.

    python tools/results_summary.py results/output.xml

Writes summary.json next to output.xml for dashboards, and on GitHub Actions also a job
summary table (the GITHUB_STEP_SUMMARY file).
"""

from __future__ import annotations

import html
import json
import os
import re
import sys
from pathlib import Path

from robot.api import ExecutionResult, ResultVisitor


class _TestCollector(ResultVisitor):
    def __init__(self):
        self.tests = []

    def visit_test(self, test):
        self.tests.append(
            {
                "name": test.full_name,
                "status": test.status,
                "seconds": round(test.elapsed_time.total_seconds(), 2),
                "tags": sorted(str(tag) for tag in test.tags),
                "message": _clean_message(test.message),
            }
        )


def _clean_message(message: str, limit: int = 300) -> str:
    """Plain one-line text. Merged reruns store messages as HTML; keep only the newest message."""
    if message.startswith("*HTML*"):
        newest = re.search(r'class="new-message">New message:</span>\s*(.*?)<br>', message, re.S)
        message = newest.group(1) if newest else message[len("*HTML*"):]
        message = html.unescape(re.sub(r"<[^>]+>", " ", message))
    return " ".join(message.split())[:limit]


def summarize(output_xml, slowest=5, quiet=False) -> dict:
    output_xml = Path(output_xml)
    result = ExecutionResult(str(output_xml))
    collector = _TestCollector()
    result.visit(collector)
    tests = collector.tests
    passed, failed, skipped = (sum(t["status"] == status for t in tests) for status in ("PASS", "FAIL", "SKIP"))
    executed = passed + failed
    summary = {
        "suite": result.suite.name,
        "total": len(tests),
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "pass_rate": round(100 * passed / executed, 1) if executed else 0.0,
        "duration_seconds": round(result.suite.elapsed_time.total_seconds(), 1),
        "slowest": sorted(tests, key=lambda t: t["seconds"], reverse=True)[:slowest],
        "failures": [t for t in tests if t["status"] == "FAIL"],
    }
    (output_xml.parent / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if not quiet:
        _print(summary)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        _write_github_summary(summary, Path(os.environ["GITHUB_STEP_SUMMARY"]))
    return summary


def _print(summary):
    print("=" * 78)
    print(
        f"{summary['suite']}: {summary['total']} tests | {summary['passed']} passed | "
        f"{summary['failed']} failed | {summary['skipped']} skipped | "
        f"{summary['pass_rate']}% pass rate | {summary['duration_seconds']}s"
    )
    print("Slowest tests:")
    for test in summary["slowest"]:
        print(f"  {test['seconds']:7.2f}s  {test['name']}")
    if summary["failures"]:
        print("Failures:")
        for test in summary["failures"]:
            print(f"  {test['name']}\n      {test['message']}")
    print("=" * 78)


def _write_github_summary(summary, path):
    status = "passed" if not summary["failed"] else "failed"
    lines = [
        f"## {summary['suite']}: {status}",
        "",
        "| Total | Passed | Failed | Skipped | Pass rate | Duration |",
        "|---|---|---|---|---|---|",
        f"| {summary['total']} | {summary['passed']} | {summary['failed']} | {summary['skipped']} "
        f"| {summary['pass_rate']}% | {summary['duration_seconds']}s |",
        "",
    ]
    if summary["failures"]:
        lines += ["### Failures", "", "| Test | Message |", "|---|---|"]
        for test in summary["failures"]:
            message = test["message"].replace("|", "\\|")
            lines.append(f"| {test['name']} | {message} |")
        lines.append("")
    with path.open("a", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    summarize(sys.argv[1] if len(sys.argv) > 1 else "results/output.xml")
