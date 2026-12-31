"""Coverage rows and matrix cells can arrive from different commits in one publication."""

from __future__ import annotations

import os
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import replace

from . import engine
from .client import GitHub, GitHubError, issue_from
from .model import Scan, items_of


def sections(report: dict, *, published: bool) -> Iterator[tuple[str, str]]:
    """Direct runs measure one commit. Published pairs require their own stamp and a later comparison."""
    revision = None if published else os.environ.get("GITHUB_SHA")
    matrix = report.get("matrix", None if published else report)
    for name, stamp in (("backends", report), ("pairs", matrix)):
        commit = stamp.get("commit") if isinstance(stamp, dict) else None
        if (
            isinstance(commit, str)
            and re.fullmatch("[0-9a-f]{40}", commit)
            and (not revision or commit == revision)
        ):
            yield name, commit


def _unrelated(path: str) -> bool:
    """Only changes known to leave the translator, probes, runtimes and CI setup unchanged."""
    return (
        path.startswith(
            (
                "docs/",
                "changelog.d/",
                "tools/tracker/",
                "tests/tracker/",
                "tests/test_",
                ".github/actions/track-issues/",
            )
        )
        or (
            path.startswith(".github/workflows/")
            and path != ".github/workflows/coverage.yml"
        )
        or ("/" not in path and path.endswith(".md"))
    )


def for_checkout(scans: list[Scan], github: GitHub, revision: str) -> list[Scan]:
    """The published rows and matrix may each predate the daily checkout by a different number of changes."""
    if not revision:
        return scans  # Explicit local replay of a report.
    current = []
    compared = {}
    for source in scans:
        if not source.findings and not source.owned:
            continue
        measured = source.commit
        if not all(
            isinstance(sha, str) and re.fullmatch("[0-9a-f]{40}", sha)
            for sha in (measured, revision)
        ):
            print(
                f"::warning::Skipping {source.name} without valid coverage revisions."
            )
            continue
        if measured == revision:
            current.append(source)
            continue
        if measured not in compared:
            try:
                paths = github.changed_paths(measured, revision)
                unchanged = paths is not None and all(map(_unrelated, paths))
                compared[measured] = unchanged, paths
                if not unchanged:
                    print(f"Checking coverage from {measured} for new issues only.")
            except (GitHubError, LookupError, ValueError, AttributeError, TypeError):
                print(
                    f"::warning::Could not verify coverage revision {measured}. Its issues remain pending."
                )
                compared[measured] = None
        if compared[measured] is None:
            continue
        unchanged, paths = compared[measured]
        if unchanged:
            current.append(source)
            continue
        # On an active branch the latest successful measurement may never coincide with the daily run.
        # Show new failures at their actual revision without replacing a newer report or undoing a fix.
        note = (
            f"Measured at [`{measured[:12]}`](https://github.com/{github.repository}/commit/{measured}). "
            "Later changes may affect this result. Reproduce it on `main` before starting a fix.\n\n"
        )
        historical = []
        for finding in source.findings:
            if finding.recheck_after and (
                paths is None
                or any(path.startswith(finding.recheck_after) for path in paths)
            ):
                if finding.independent is None:
                    continue
                finding = finding.independent
            historical.append(replace(finding, body=note + finding.body))
        current.append(replace(source, create_only=True, findings=historical))
    return current


def verified_results(data: dict, commit: str) -> frozenset[str]:
    """A new diagnosis, a shorter inventory or a compile alone cannot prove a runtime fix."""
    from tools.coverage.report import successful_executions, successful_links, timed_out

    results = {}
    for section, stamp in sections(data, published=True):
        if stamp != commit:
            continue
        for row in data.get(section, []):
            if section == "backends":
                prefix = f"{row['language']}/{row['direction']}"
            else:
                prefix = f"{row['source']}/{row['target']}"
            for feature in row.get("features", []):
                item = f"{prefix}/{feature['name']}"
                # A repeated identity cannot tell us which probe passed.
                if (
                    item in results
                    or feature.get("outcome") != "supported"
                    or timed_out(row, feature)
                ):
                    results[item] = set()
                else:
                    results[item] = {item}
            for kind, verdicts in (
                ("runtime", successful_executions),
                ("linked", successful_links),
            ):
                for feature, device in verdicts(row):
                    item = f"{prefix}/{feature['name']}"
                    if results.get(item):
                        results[item].add(f"{kind}/{device}/{item}")
    return frozenset(value for values in results.values() for value in values)


def close_fixed(
    scans: list[Scan],
    github: GitHub,
    commit: str,
    publication: str,
    *,
    passed: frozenset[str],
    apply: bool = False,
) -> int:
    """Retire only an unclaimed report confirmed fixed by this publication on main."""
    if not all(
        isinstance(sha, str) and re.fullmatch("[0-9a-f]{40}", sha)
        for sha in (commit, publication)
    ):
        return 0
    # A push may carry a matrix from an earlier run. A matrix run can likewise
    # carry newer rows. Neither belongs to this checkout.
    fresh = [
        replace(s, observed=passed if s.observed is None else s.observed & passed)
        for s in scans
        if s.commit == commit and not s.create_only
    ]
    if not fresh or not passed or not github.current_coverage(commit, publication):
        return 0
    issues = {i.number: i for i in github.open_issues() if i.key}
    counts = Counter(i.key for i in issues.values())
    # Leave filing, grouping, legacy reports and reopens to the daily tracker.
    actions, _ = engine.plan(fresh, issues.values(), new=0)
    fixed = 0
    for action in actions:
        if action.kind != "close" or action.reason != "completed":
            continue
        issue = issues[action.number]
        if counts[issue.key] != 1 or not issue.unclaimed or not items_of(issue.body):
            continue
        if not github.current_coverage(commit, publication):
            break
        current = issue_from(github.issue(issue.number))
        if current.id != issue.id or not engine._untouched(current, issue):
            continue
        print(action.describe())
        if apply:
            link = f"https://github.com/{github.repository}/commit/{commit}"
            github.apply(
                replace(
                    action,
                    comment=f"{action.comment} Measured at [{commit[:12]}]({link}).",
                )
            )
        fixed += 1
    return fixed
