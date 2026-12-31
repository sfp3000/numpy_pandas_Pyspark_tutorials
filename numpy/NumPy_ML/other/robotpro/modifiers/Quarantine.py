"""Pre-run modifier that skips quarantined tests (known, ticketed problems).

    robot --prerunmodifier "modifiers/Quarantine.py;config/quarantine.yaml" tests

A pre-run modifier changes the suite before it runs. Here, each test that matches an entry in
the quarantine file gets a setup that skips it with the reason and ticket, plus the tag
'quarantined', so it shows as SKIP instead of failing the build.
"""

from pathlib import Path

import yaml
from robot.api import SuiteVisitor
from robot.utils import Matcher


class Quarantine(SuiteVisitor):
    def __init__(self, path="config/quarantine.yaml"):
        content = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        self.entries = [
            (Matcher(entry["test"], caseless=True, spaceless=True), entry)
            for entry in content.get("quarantine") or []
        ]

    def start_suite(self, suite):
        if not self.entries:
            return
        for test in suite.tests:
            for matcher, entry in self.entries:
                if matcher.match(test.full_name):
                    reason = f"Quarantined ({entry.get('ticket', 'no ticket')}): {entry.get('reason', '')}"
                    test.setup.config(name="BuiltIn.Skip", args=(reason,))
                    test.tags.add("quarantined")
                    break

    def visit_test(self, test):
        """Tests are handled in start_suite, so there is no need to walk into them."""
