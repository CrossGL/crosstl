"""Scheduled workflows that keep failing on main.

Nobody is told when a nightly run fails, and a check that is always red checks nothing. A job that failed in each of
the last :data:`STREAK` scheduled runs of its workflow is a finding; one failure can be a flaky runner.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

from .. import text
from ..model import LABEL, MARKER, Finding, Scan, make_key

MILESTONE = "Production ready"
STREAK = 2
_FAILED = {"failure", "timed_out", "startup_failure"}
# The job that only sums up the others.
_SUMMARY = re.compile(r"\bresult$", re.IGNORECASE)
_SCHEDULE = re.compile(r"^  schedule:", re.MULTILINE)


def scheduled(folder: Path) -> list[Path]:
    """The workflow files with a schedule."""
    return [
        path
        for path in sorted(folder.glob("*.yml"))
        if _SCHEDULE.search(path.read_text(encoding="utf-8"))
    ]


def _title(path: Path) -> str:
    found = re.search(r"^name: (.+)$", path.read_text(encoding="utf-8"), re.MULTILINE)
    return found.group(1).strip("\"' ") if found else path.stem


def failures(jobs: list[dict]) -> dict[str, str]:
    """The failed jobs of a run and the first step that failed in each."""
    found = {}
    for job in jobs:
        if job["conclusion"] in _FAILED and not _SUMMARY.search(job["name"]):
            steps = [
                step["name"]
                for step in job.get("steps") or ()
                if step.get("conclusion") in _FAILED
            ]
            found[job["name"]] = steps[0] if steps else ""
    return found


def _finding(path: Path, job: str, step: str, repository: str) -> Finding:
    workflow = _title(path)
    key = make_key("run", path.stem, text.digest(job))
    history = (
        f"https://github.com/{repository}/actions/workflows/{path.name}"
        "?query=event%3Aschedule+branch%3Amain"
    )
    return Finding(
        key,
        text.short(f"{workflow}: the scheduled job {job} keeps failing on main"),
        text.body(
            [MARKER.format(key)],
            [
                [
                    f"The job {text.code(job)} of the [{workflow}]({history}) workflow failed in each of its last"
                    f" {STREAK} scheduled runs on `main`"
                    + (f", in the step {text.code(step)}." if step else "."),
                ],
                [
                    "### Where to look",
                    "",
                    f"- The [scheduled runs]({history}): open the newest and the job's log",
                    f"- The workflow: `.github/workflows/{path.name}`, whose first comment says what it checks",
                    "- `.github/TESTING.md` describes every workflow and how to run its checks locally",
                ],
                [
                    "### Done when",
                    "",
                    "The next scheduled run passes this job. Fix what it found; do not skip the check.",
                ],
            ],
            repository,
            "a scheduled run passes the job",
        ),
        (
            LABEL,
            "bug",
            "ci-failure",
            "area:ci",
            "priority:high",
            "effort:medium",
            "help wanted",
        ),
        parent="epic/quality",
        milestone=MILESTONE,
        weight=10,
    )


def scan(
    workflows: list[Path],
    runs: Callable[[str, int], list[dict]],
    jobs: Callable[[int], list[dict]],
    repository: str,
) -> list[Scan]:
    """``runs`` and ``jobs`` are the client's calls that list a workflow's scheduled runs and a run's jobs."""
    findings = []
    measured = []
    for path in workflows:
        finished = [r for r in runs(path.name, 10) if r["conclusion"] != "cancelled"]
        latest = finished[:STREAK]
        failing = [run["conclusion"] in _FAILED for run in latest]
        passed = bool(failing) and not failing[0]
        if not passed and (len(latest) < STREAK or not all(failing)):
            continue  # Too early to say either way.
        measured.append(f"{make_key('run', path.stem)}/")
        if passed:
            continue
        failed = [failures(jobs(run["id"])) for run in latest]
        for job in sorted(set.intersection(*(set(found) for found in failed))):
            findings.append(_finding(path, job, failed[0][job], repository))
    return [
        Scan(
            "scheduled runs",
            findings,
            tuple(measured),
            "The job passed in a scheduled run again, so the issue is closed.",
        )
    ]
