"""Command-line runner for the RobotPro test suites.

Examples:
    python run.py                                    every suite, QA environment
    python run.py ui                                 UI suites only (ui, api, or paths to suites)
    python run.py api -i smoke                       only tests tagged smoke
    python run.py ui --browser firefox --headless
    python run.py ui --remote http://localhost:4444  run the browser on Selenium Grid
    python run.py --env prod -i smoke                read-only smoke tests against production
    python run.py --parallel 4                       suites in parallel processes (pabot)
    python run.py --retries 1                        retry every failed test once (RetryFailed)
    python run.py --rerun-failed                     second pass over failures, results merged
    python run.py --dryrun                           check syntax and keyword names, run nothing

Results go to results/: report.html, log.html, output.xml, xunit.xml and summary.json.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

from robot import rebot_cli, run_cli

from tools.results_summary import summarize

ROOT = Path(__file__).resolve().parent
TESTS = ROOT / "tests"
SUITE_NAMES = ("ui", "api")
TRACKER_URL = "https://jira.example.com/browse"  # replace with your issue tracker

TAG_DOCS = {
    "smoke": "Fast checks of the most important paths. Run on every pull request.",
    "critical": "A failure here blocks a release.",
    "contract": "Checks the shape of API responses against JSON schemas.",
    "quarantined": "Known issue, skipped. See config/quarantine.yaml.",
    "slow": "Took longer than the slow-test threshold.",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("targets", nargs="*", help="ui, api or paths to suite files/folders (default: all)")
    parser.add_argument("--env", default=os.getenv("ROBOTPRO_ENV", "qa"), help="environment file (default: qa)")
    parser.add_argument("--browser", choices=("chrome", "firefox", "edge"))
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--remote", metavar="URL", help="Selenium Grid URL, e.g. http://localhost:4444")
    parser.add_argument("-i", "--include", action="append", default=[], metavar="TAG")
    parser.add_argument("-e", "--exclude", action="append", default=[], metavar="TAG")
    parser.add_argument("-t", "--test", action="append", default=[], metavar="NAME", help="test name, * allowed")
    parser.add_argument("--parallel", type=int, metavar="N", help="number of pabot processes")
    parser.add_argument("--retries", type=int, default=0, help="retries for every failed test (default 0)")
    parser.add_argument("--rerun-failed", action="store_true", help="rerun failures once and merge results")
    parser.add_argument("--slow-threshold", type=float, default=30, help="seconds before a test is tagged slow")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--dryrun", action="store_true")
    parser.add_argument("--open", action="store_true", help="open report.html when done")
    return parser.parse_args()


def robot_arguments(opts) -> list[str]:
    args = [
        "--name", "RobotPro",
        "--outputdir", str(opts.output_dir),
        "--xunit", "xunit.xml",
        "--loglevel", "DEBUG:INFO",
        "--consolewidth", "110",
        "--prerunmodifier", f"{ROOT / 'modifiers' / 'Quarantine.py'};{ROOT / 'config' / 'quarantine.yaml'}",
        "--listener", f"{ROOT / 'listeners' / 'SlowTestListener.py'};{opts.slow_threshold}",
        "--listener", f"RetryFailed:{opts.retries}",
        "--exclude", "wip",
        "--exclude", f"skip-env:{opts.env}",
        "--tagstatcombine", "uiANDsmoke:UI smoke",
        "--tagstatcombine", "apiANDsmoke:API smoke",
        "--tagstatexclude", "test:retry*",
        "--tagstatlink", f"SD-*:{TRACKER_URL}/SD-%1:Jira",
        "--tagstatlink", f"DJ-*:{TRACKER_URL}/DJ-%1:Jira",
    ]
    for tag, doc in TAG_DOCS.items():
        args += ["--tagdoc", f"{tag}:{doc}"]
    overrides = {"UI_BROWSER": opts.browser, "UI_HEADLESS": opts.headless or None, "UI_REMOTE_URL": opts.remote}
    for name, value in overrides.items():
        if value is not None:
            args += ["--variable", f"{name}:{value}"]
    for suite in (t for t in opts.targets if t in SUITE_NAMES):
        args += ["--suite", suite]
    for option, values in (("--include", opts.include), ("--exclude", opts.exclude), ("--test", opts.test)):
        for value in values:
            args += [option, value]
    if opts.dryrun:
        args.append("--dryrun")
    return args


def wait_for_grid(url: str, timeout: int = 90):
    status_url = url.rstrip("/").removesuffix("/wd/hub") + "/status"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(status_url, timeout=5) as response:
                if json.load(response).get("value", {}).get("ready"):
                    print(f"Selenium Grid is ready at {url}")
                    return
        except OSError:
            pass
        time.sleep(2)
    sys.exit(f"Selenium Grid at {url} was not ready within {timeout}s")


def main() -> int:
    opts = parse_args()
    os.environ["ROBOTPRO_ENV"] = opts.env
    if opts.remote and not opts.dryrun:
        wait_for_grid(opts.remote)
    for leftover in ("evidence", "pabot_results"):
        shutil.rmtree(opts.output_dir / leftover, ignore_errors=True)
    opts.output_dir.mkdir(parents=True, exist_ok=True)

    args = robot_arguments(opts)
    paths = [t for t in opts.targets if t not in SUITE_NAMES] or [str(TESTS)]
    if opts.parallel:
        # --command makes pabot's workers use this same Python. Otherwise they run whatever
        # `robot` comes first on PATH, which may be another install without the dependencies.
        command = [
            sys.executable, "-m", "pabot.pabot",
            "--processes", str(opts.parallel),
            "--command", sys.executable, "-m", "robot", "--end-command",
            *args, *paths,
        ]
        rc = subprocess.call(command, cwd=ROOT)
    else:
        rc = run_cli([*args, *paths], exit=False)

    output = opts.output_dir / "output.xml"
    if rc and opts.rerun_failed and not opts.dryrun and output.exists():
        print("\nRunning the failed tests once more...\n")
        rerun = ["--rerunfailed", str(output), "--output", "rerun.xml", "--log", "NONE", "--report", "NONE"]
        run_cli([*args, *rerun, "--xunit", "NONE", *paths], exit=False)
        # Merging keeps each test's latest result, so a pass on the rerun replaces the failure.
        rc = rebot_cli(
            ["--outputdir", str(opts.output_dir), "--output", "output.xml", "--xunit", "xunit.xml",
             "--merge", str(output), str(opts.output_dir / "rerun.xml")],
            exit=False,
        )

    if output.exists():
        summarize(output)
    if opts.open:
        webbrowser.open((opts.output_dir / "report.html").as_uri())
    return rc


if __name__ == "__main__":
    sys.exit(main())
