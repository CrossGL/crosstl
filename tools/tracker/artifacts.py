"""Collect measurements from completed main-branch workflows, including runs that failed their checks."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.coverage.github import GitHubError

from . import coverage_bundle
from .client import GitHub


@dataclass(frozen=True)
class Source:
    name: str
    pattern: str
    results: tuple[str, ...]
    events: tuple[str, ...] = ("schedule", "workflow_dispatch")


SOURCES = (
    Source("corpus", "corpus-*", ("results.jsonl",)),
    Source("fuzz", "fuzz-findings", ("summary.json",)),
    Source(
        "demo",
        "open-source-porting-demo-reports-*",
        ("*-native.json",),
        ("push", "workflow_dispatch"),
    ),
    # Conformance runs all three platforms on pushes to main as well as overnight.
    Source(
        "conformance",
        "conformance-ci-*",
        ("translated/results.jsonl", "determinism.json", "translation-times.json"),
        ("push", "schedule", "workflow_dispatch"),
    ),
)


def _fresh(candidates: list[dict]) -> list[dict]:
    """A later rerun may complete the same revision. Never substitute another revision or an older leg."""
    if not candidates:
        return []
    latest = candidates[0]["head_sha"]
    current = (run for run in candidates if run["head_sha"] == latest)
    return [max(current, key=lambda r: (r.get("run_started_at") or "", r["id"]))]


def _warn_missing_profiles(source: Source, folder: Path, run: int) -> None:
    """Report missing native legs, while leaving every file in this run available for inspection."""
    if source.name not in ("corpus", "conformance"):
        return
    suite = Path("tests/conformance")
    results = ("translated/results.jsonl",)
    if source.name == "corpus":
        suite /= "corpus"
        # The upload includes toolchains.md from the parent of CORPUS_OUT, so GitHub keeps the corpus directory.
        results = ("corpus/results.jsonl", "results.jsonl")
    if any((folder / result).is_file() for result in results):
        return  # A flat, manually downloaded artifact does not identify its profile.
    missing = []
    for board in sorted((suite / "scoreboards").glob("ci-*.json")):
        leg = folder / f"{source.name}-{board.stem}"
        if not any(
            (leg / result).is_file() and (leg / result).stat().st_size
            for result in results
        ):
            missing.append(board.stem)
    if missing:
        profiles = ", ".join(missing)
        print(
            f"::warning::{source.name} run {run} has no measurements for {profiles}."
            " These profiles remain pending."
        )


def newest(source: Source, github: GitHub, output: Path) -> None:
    """Use one run per workflow. A failed download can leave part of a run on disk."""
    workflow = f"{source.name}.yml"
    candidates = []
    incomplete = False
    for event in source.events:
        try:
            candidates.extend(github.completed_runs(workflow, event, 20))
        except GitHubError:
            incomplete = True
            print(f"::warning::Could not list {event} runs of {workflow}.")
    candidates = sorted(
        (run for run in candidates if run["conclusion"] != "cancelled"),
        key=lambda r: r["id"],
        reverse=True,
    )
    # Older fuzz samples can be replayed. Recorded native outcomes cannot be verified from an old artifact.
    if source.name != "fuzz":
        candidates = [] if incomplete else _fresh(candidates)
    for run in candidates:
        with TemporaryDirectory(dir=output.parent) as stage:
            folder = Path(stage) / source.name
            if not github.download(run["id"], source.pattern, folder):
                continue
            if not any(
                p.is_file() and p.stat().st_size
                for path in source.results
                for p in folder.rglob(path)
            ):
                continue
            _warn_missing_profiles(source, folder, run["id"])
            (folder / "commit.txt").write_text(run["head_sha"] + "\n", encoding="utf-8")
            folder.rename(output / source.name)
            print(f"{workflow} run {run['id']} at {run['head_sha']}")
            return
    print(
        f"::warning::No usable {' or '.join(source.results)} found for {workflow}. Its issues are unchanged."
    )


def collect(output: Path, client: GitHub) -> None:
    coverage_bundle.collect(output)
    for source in SOURCES:
        newest(source, client, output)


if __name__ == "__main__":
    collect(Path(sys.argv[1]), GitHub(os.environ["GITHUB_REPOSITORY"]))
