"""Coverage rows and matrix cells can arrive from different commits in one publication."""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from dataclasses import replace

from .client import GitHub, GitHubError
from .model import Scan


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
