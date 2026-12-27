"""Collect measurements from completed main-branch workflows, including runs that failed their checks."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.coverage.github import GitHubError

from .client import GitHub


@dataclass(frozen=True)
class Source:
    name: str
    pattern: str
    results: str
    events: tuple[str, ...] = ("schedule", "workflow_dispatch")


SOURCES = (
    Source("corpus", "corpus-*", "results.jsonl"),
    Source("fuzz", "fuzz-findings", "summary.json"),
    # Conformance runs all three platforms on pushes to main as well as overnight.
    Source(
        "conformance",
        "conformance-ci-*",
        "translated/results.jsonl",
        ("push", "schedule", "workflow_dispatch"),
    ),
)


def newest(source: Source, github: GitHub, output: Path) -> None:
    """Use one run per workflow. A failed download can leave part of a run on disk."""
    workflow = f"{source.name}.yml"
    candidates = []
    for event in source.events:
        try:
            candidates.extend(github.completed_runs(workflow, event, 20))
        except GitHubError:
            print(f"::warning::Could not list {event} runs of {workflow}.")
    for run in sorted(candidates, key=lambda r: r["id"], reverse=True):
        if run["conclusion"] == "cancelled":
            continue
        with TemporaryDirectory(dir=output.parent) as stage:
            folder = Path(stage) / source.name
            if not github.download(run["id"], source.pattern, folder):
                continue
            if not any(
                p.is_file() and p.stat().st_size for p in folder.rglob(source.results)
            ):
                continue
            (folder / "commit.txt").write_text(run["head_sha"] + "\n", encoding="utf-8")
            folder.rename(output / source.name)
            print(f"{workflow} run {run['id']} at {run['head_sha']}")
            return
    print(
        f"::warning::No usable {source.results} found for {workflow}. Its issues are unchanged."
    )


if __name__ == "__main__":
    client = GitHub(os.environ["GITHUB_REPOSITORY"])
    for source in SOURCES:
        newest(source, client, Path(sys.argv[1]))
