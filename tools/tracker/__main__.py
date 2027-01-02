"""The ``python -m tools.tracker`` command line."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from tools.coverage.github import GitHubError

from . import (
    coverage_bundle,
    coverage_revisions,
    engine,
    organise,
    replay_coverage,
    roadmap,
    triage,
)
from .client import GitHub
from .model import Scan
from .sources import (
    conformance,
    corpus,
    coverage,
    demo,
    determinism,
    fixture_compilers,
    fixture_latency,
    fixture_support,
    fuzz,
    runs,
)


@contextmanager
def _read(name: str, allow_partial: bool):
    """A malformed artifact must not decide about its issues, or block unrelated sources in CI."""
    try:
        yield
    except (OSError, ValueError, LookupError, TypeError, AttributeError) as error:
        if not allow_partial:
            raise
        reason = " ".join(str(error).splitlines())[:240]
        print(
            f"::warning::Skipped {name} measurements ({type(error).__name__}): {reason}"
        )


def _corpus_records(paths: list[Path], allow_partial: bool) -> list[dict]:
    """Read complete profiles independently. The scheduled run has one writer for each target."""
    if not allow_partial:
        return corpus.read(paths)
    cells = {}
    conflicts = set()
    for path in paths:
        profile = path.parent.parent if path.parent.name == "corpus" else path.parent
        with _read(f"corpus profile {profile.name}", allow_partial):
            records = corpus.read([path])
            if not records:
                raise ValueError("No corpus results")
            for record in records:
                cell = record["cell"]
                if cells.setdefault(cell, record) != record:
                    conflicts.add(cell)
    if conflicts:
        print(f"::warning::Ignoring {len(conflicts)} conflicting corpus measurements.")
        for cell in conflicts:
            del cells[cell]
    return list(cells.values())


def _conformance(args: argparse.Namespace) -> list[Scan]:
    boards, records, commit = {}, {}, ""
    checks = []
    for board in sorted(conformance.SCOREBOARDS.glob("ci-*.json")):
        with _read(board.name, args.allow_partial):
            boards.update(conformance.read([board]))
    if args.conformance is True:
        return conformance.scan(boards, args.repository)
    if isinstance(args.conformance, Path):
        folder = args.conformance
        with _read("conformance artifacts", args.allow_partial):
            if not folder.is_dir():
                raise ValueError(f"Expected a conformance artifact folder: {folder}")
            if (folder / "commit.txt").is_file():
                commit = (folder / "commit.txt").read_text(encoding="utf-8").strip()
            fixture_reports = []
            for name, filename, source in (
                ("determinism", "determinism.json", determinism),
                ("fixture timings", "translation-times.json", fixture_latency),
            ):
                with _read(name, args.allow_partial):
                    reports = list(folder.rglob(filename))
                    if len(reports) > 1:
                        raise ValueError(f"Expected one {filename} report per run")
                    if reports:
                        checks += source.scan(reports[0], args.repository, commit)
                        fixture_reports.append(reports[0].parent)
            if len(fixture_reports) == 2:
                with _read("fixture support", args.allow_partial):
                    if fixture_reports[0] != fixture_reports[1]:
                        raise ValueError(
                            "The source hashes and translations must come from one artifact"
                        )
                    checks += fixture_support.scan(
                        fixture_reports[0], args.repository, commit
                    )
                if fixture_reports[0] == fixture_reports[1]:
                    with _read("fixture compilers", args.allow_partial):
                        checks += fixture_compilers.scan(
                            folder,
                            fixture_reports[0],
                            args.repository,
                            commit,
                            checkout=os.environ.get("GITHUB_SHA", ""),
                        )
            blocked = set() if args.allow_partial else None
            for path in sorted(folder.rglob("results.jsonl")):
                if path.parent.name not in ("translated", "reference"):
                    continue
                with _read(str(path.relative_to(folder)), args.allow_partial):
                    batch = conformance.results(path, blocked=blocked)
                    if overlap := records.keys() & batch.keys():
                        if blocked is None:
                            raise ValueError("Results from different runs overlap")
                        blocked.update(overlap)
                    records.update(batch)
            if blocked:
                print(
                    f"::warning::Ignoring {len(blocked)} duplicate or unverified conformance results,"
                    f" including {min(blocked)[:200]}."
                )
                # Keep the profile in scope for legacy reports and the generated case count.
                for identity in blocked:
                    records[identity] = {"outcome": "unavailable"}
    with _read("conformance results", args.allow_partial):
        checks += conformance.scan(
            boards, args.repository, records=records, commit=commit
        )
    return checks


def _scans(args: argparse.Namespace, github: GitHub) -> list[Scan]:
    found: list[Scan] = []
    if args.coverage:
        from tools.coverage import report

        with _read("coverage", args.allow_partial):
            partial = False
            if args.coverage_inputs:
                data, partial = coverage_bundle.load(
                    args.coverage,
                    args.coverage_inputs,
                    allow_partial=args.allow_partial,
                )
            else:
                data = report.load(args.coverage)
            revision = os.environ.get("GITHUB_SHA", "")
            replayed = None
            if args.matrix_replay:
                with _read("matrix replay", args.allow_partial):
                    replayed = replay_coverage.project(
                        data,
                        revision,
                        json.loads(args.matrix_replay.read_text(encoding="utf-8")),
                    )
            measurements = coverage.scan(
                data, args.repository, published=True, replayed=replayed
            )
            measurements = coverage_revisions.for_checkout(
                measurements, github, revision
            )
            if partial:
                measurements = coverage_bundle.independent(measurements)
            found += measurements
    if args.corpus:
        with _read("corpus", args.allow_partial):
            manifest = json.loads(corpus.MANIFEST.read_text(encoding="utf-8"))
            found += corpus.scan(
                _corpus_records(args.corpus, args.allow_partial),
                manifest,
                args.repository,
                args.corpus_commit,
            )
    if args.conformance:
        with _read("conformance", args.allow_partial):
            found += _conformance(args)
    if args.demo:
        with _read("native demo checks", args.allow_partial):
            found += demo.scan(args.demo, args.repository)
    if args.fuzz:
        with _read("fuzz", args.allow_partial):
            # The collector writes commit.txt beside the download. The campaign itself can be one level deeper.
            reports = list(args.fuzz.rglob("summary.json"))
            if len(reports) != 1:
                raise ValueError("Expected one fuzz campaign summary")
            revision = args.fuzz / "commit.txt"
            commit = (
                revision.read_text(encoding="utf-8").strip()
                if revision.is_file()
                else ""
            )
            scans = fuzz.scan(*fuzz.read(reports[0].parent), args.repository)
            found.extend(replace(scan, commit=commit) for scan in scans)
    if args.runs:
        for workflow in runs.scheduled(Path(".github/workflows")):
            try:
                found += runs.scan(
                    [workflow],
                    github.scheduled_runs,
                    github.jobs,
                    args.repository,
                    active=github.active_schedule,
                )
            except GitHubError as error:
                # Nothing else depends on these answers, and the next run asks again.
                print(f"::warning::{workflow.name} was not checked: {error}")
    return found


def _file(args: argparse.Namespace) -> int:
    github = GitHub(args.repository)
    scans = _scans(args, github)
    if args.show:
        return _show(scans, args.show)
    counts: Counter[str] = Counter()
    for scan in scans:
        counts[scan.name] += len(scan.findings)
    for name, count in counts.items():
        print(f"{name}: {count} findings")
    actions = engine.reconcile(scans, github, new=args.new, apply=args.apply)
    print(f"{len(actions)} changes{'' if args.apply else ' planned'}")
    return 0


def _coverage_fixes(args: argparse.Namespace) -> int:
    from tools.coverage import report

    data = report.load(args.coverage)
    scans = coverage.scan(data, args.repository, published=True)
    commit = os.environ.get("GITHUB_SHA", "")
    count = coverage_revisions.close_fixed(
        scans,
        GitHub(args.repository),
        commit,
        args.publication,
        passed=coverage_revisions.verified_results(data, commit),
        checks=coverage_revisions.verified_checks(data, commit),
        apply=args.apply,
    )
    print(f"{count} verified fixes{'' if args.apply else ' planned'}")
    return 0


def _show(scans: list[Scan], prefix: str) -> int:
    """Print the findings whose key starts with ``prefix``, as the issues they would be."""
    for scan in scans:
        for finding in scan.findings:
            if finding.key.startswith(prefix):
                print(f"# {finding.title}\n\nlabels: {', '.join(finding.labels)}")
                print(f"parent: {finding.parent}\nmilestone: {finding.milestone}\n")
                print(finding.body)
    return 0


def _organise(args: argparse.Namespace) -> int:
    changes = organise.organise(
        GitHub(args.repository), roadmap.load(), apply=args.apply
    )
    print(f"{changes} changes{'' if args.apply else ' planned'}")
    return 0


def _triage(args: argparse.Namespace) -> int:
    print(f"labels added: {triage.label(GitHub(args.repository), args.issue)}")
    return 0


def _claim(args: argparse.Namespace) -> int:
    # The comment comes through the environment, so no shell reads it.
    body = os.environ.get("COMMENT_BODY", "")
    github = GitHub(args.repository)
    print(triage.claim(github, args.issue, args.login, args.comment, body))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tools.tracker",
        description="Keep one GitHub issue open for each measured gap.",
    )
    parser.add_argument("--repository", default="CrossGL/crosstl")
    commands = parser.add_subparsers(required=True)

    file = commands.add_parser("file", help="file, update and close issues for gaps")
    file.add_argument("--coverage", type=Path, help="a merged coverage.json")
    file.add_argument(
        "--coverage-inputs", type=Path, help="the collecting run's coverage file hashes"
    )
    file.add_argument(
        "--matrix-replay",
        type=Path,
        help="changed shaders from the read-only collector",
    )
    file.add_argument(
        "--corpus", type=Path, nargs="+", help="results.jsonl files of corpus runs"
    )
    file.add_argument("--corpus-commit", default="", help="the commit they measured")
    file.add_argument(
        "--conformance",
        nargs="?",
        const=True,
        type=Path,
        metavar="DIR",
        help="read the committed scoreboards and optionally a directory of conformance artifacts",
    )
    file.add_argument(
        "--demo", type=Path, help="the collected open-source demo reports"
    )
    file.add_argument("--fuzz", type=Path, help="the output folder of a fuzz campaign")
    file.add_argument("--runs", action="store_true", help="check the scheduled runs")
    file.add_argument(
        "--allow-partial",
        action="store_true",
        help="warn and skip unreadable sources in a combined CI run",
    )
    file.add_argument("--new", type=int, default=engine.NEW_ISSUES, metavar="N")
    file.add_argument("--show", metavar="KEY", help="print findings instead")
    file.set_defaults(run=_file)

    fixes = commands.add_parser(
        "coverage-fixes", help="close unclaimed reports confirmed fixed on main"
    )
    fixes.add_argument("coverage", type=Path)
    fixes.add_argument(
        "--publication", required=True, help="the coverage branch commit"
    )
    fixes.set_defaults(run=_coverage_fixes)

    place = commands.add_parser("organise", help="apply .github/roadmap.yml")
    place.set_defaults(run=_organise)
    for command in (file, place, fixes):
        command.add_argument(
            "--apply", action="store_true", help="make the changes, not only print them"
        )

    label = commands.add_parser("triage", help="label a new issue from its form")
    label.set_defaults(run=_triage)
    claim = commands.add_parser(
        "claim", help="handle a comment that takes an issue or gives it back"
    )
    claim.add_argument("--login", required=True)
    claim.add_argument("--comment", type=int, required=True)
    claim.set_defaults(run=_claim)
    for command in (label, claim):
        command.add_argument("--issue", type=int, required=True)

    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
