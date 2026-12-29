"""Command line: ``python -m tools.coverage run [--backend B] [--direction input|output]``.

``merge`` combines the reports of runners that measured different backends, such as the Linux and macOS CI jobs, and
rebuilds the CrossGL IR row from all of them. ``publish`` writes what CI publishes to the ``coverage`` branch,
``issues`` reconciles the tracking and bug issues with a report, and ``compare`` shows how a pull request's report
differs from the published one. ``tools`` lists the reference tool of every language and whether it is installed, so
you can tell before a local run which rows it will report as untested.

``run --pairs REPORT`` measures the translation matrix (:mod:`.pairs`) instead of rows: the cells that the rows of
``REPORT``, a merged report, define, for each ``--backend`` as the target. CI adds ``--group-by-compiler`` to check
Metal to WebGL on the host that can compile both shaders. ``merge`` adds such reports' cells to the
rows. ``publish --previous`` keeps the previously published matrix when the report has none, and ``publish --matrix``
puts a report's matrix in place of the one another report holds, so that a nightly run that finishes after a push
published newer rows still publishes the matrix it measured. ``matrix-due REPORT`` prints ``due=true`` when the
matrix the published ``REPORT`` carries is old enough that a run should measure it again (:func:`.pairs.due`).
"""

from __future__ import annotations

import argparse
import datetime
import functools
import json
import re
import sys
from collections import Counter
from pathlib import Path

from . import (
    compare,
    execution,
    features,
    github,
    issues,
    linking,
    lowering,
    pairs,
    publish,
    report,
    runner,
    spirv_input,
    spirv_receipt,
    tint,
    upstream,
    validators,
)
from .model import DIRECTIONS, Result
from .upstream import UpstreamError

LANGUAGES = sorted(features.PARSERS)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools.coverage", description=__doc__
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="probe every feature and write coverage.json")
    run.add_argument(
        "--backend", action="append", choices=LANGUAGES, help="repeatable; default: all"
    )
    run.add_argument("--direction", choices=DIRECTIONS, help="default: both")
    run.add_argument(
        "--pairs",
        type=Path,
        metavar="REPORT",
        help="measure the translation matrix cells into each --backend instead of rows; REPORT, a merged report of "
        "every row, defines the cells",
    )
    run.add_argument(
        "--group-by-compiler",
        action="store_true",
        help="with --pairs, measure Metal to WebGL with the Metal job, which has both compilers",
    )
    run.add_argument(
        "--feature",
        action="append",
        help="measure only the feature with this upstream name; repeatable",
    )
    run.add_argument("--output", type=Path, default=Path("coverage.json"))
    run.add_argument(
        "--keep",
        type=Path,
        metavar="DIR",
        help="write each probe and CrossTL's translations of it to DIR/<language>-<direction>/<feature>/",
    )
    run.add_argument(
        "--jobs",
        type=int,
        default=0,
        help=f"limit workers (validation uses up to 8 by default, execution and linking use at most {execution.DEFAULT_WORKERS})",
    )
    run.add_argument(
        "--offline", action="store_true", help="use cached upstream sources only"
    )
    run.add_argument(
        "--execute",
        action="store_true",
        help="also run supported compute and graphics probes on available runtimes and compare them with the "
        "native probe, and link supported GLSL, GLSL ES and WebGL probes in an OpenGL or OpenGL ES context",
    )
    run.add_argument(
        "--runtimes",
        default="available",
        help="with --execute, use available (the default) or a comma-separated list of runtime ids "
        "such as opengles-llvmpipe, each of which must then be available",
    )
    run.add_argument(
        "--execution-only",
        action="store_true",
        help="with --execute, write a report that merge reads only for its execution verdicts, which it adds to the "
        "rows another report measures",
    )
    run.add_argument(
        "--strict",
        action="store_true",
        help="fail when a requested backend's validator is missing, instead of reporting its probes as untested, "
        "and with --execute when none of a language's executable probes runs",
    )
    merging = commands.add_parser(
        "merge",
        help="combine reports from several runners and rebuild the CrossGL IR row",
    )
    merging.add_argument("reports", nargs="+", type=Path)
    merging.add_argument("--output", type=Path, default=Path("coverage.json"))
    publishing = commands.add_parser(
        "publish",
        help="write coverage.json, its features/ files, coverage.svg, COVERAGE.md, history.csv and trend.svg for the "
        "coverage branch",
    )
    publishing.add_argument("report", type=Path)
    publishing.add_argument("--output-dir", type=Path, required=True)
    publishing.add_argument(
        "--history", type=Path, help="the previously published history.csv, if any"
    )
    carried = publishing.add_mutually_exclusive_group()
    carried.add_argument(
        "--previous",
        type=Path,
        help="the previously published coverage.json, if any, whose translation matrix a report without one keeps",
    )
    carried.add_argument(
        "--matrix",
        type=Path,
        help="a report whose translation matrix replaces the report's own, such as a nightly run's when a push "
        "published newer rows before it finished",
    )
    publishing.add_argument("--repository", default="CrossGL/crosstl")
    reconciling = commands.add_parser(
        "issues", help="reconcile the coverage tracking and bug issues with a report"
    )
    reconciling.add_argument("report", type=Path)
    reconciling.add_argument("--repository", default="CrossGL/crosstl")
    reconciling.add_argument(
        "--dry-run", action="store_true", help="print the plan and change nothing"
    )
    reconciling.add_argument(
        "--new-bugs",
        type=int,
        default=issues.NEW_BUGS,
        help=f"most bug issues to open in one run; default: {issues.NEW_BUGS}",
    )
    comparing = commands.add_parser(
        "compare",
        help="print, as Markdown, how a report differs from the published one",
    )
    comparing.add_argument(
        "published",
        type=Path,
        help="the coverage branch's coverage.json, with its features directory beside it",
    )
    comparing.add_argument("report", type=Path)
    comparing.add_argument(
        "--repository",
        help="owner/name; with --head, also name the pull requests between the published coverage and the main "
        "the report was measured on, read through gh api",
    )
    comparing.add_argument(
        "--head", help="the head commit of the pull request the report measured"
    )
    dueing = commands.add_parser(
        "matrix-due",
        help="print due=true when the published translation matrix is old enough to measure again, else due=false",
    )
    dueing.add_argument(
        "published", type=Path, help="the coverage branch's coverage.json"
    )
    dueing.add_argument(
        "--max-age-hours",
        type=float,
        default=pairs.MAX_AGE.total_seconds() / 3600,
        help="default: %(default)g",
    )
    commands.add_parser(
        "tools", help="list each language's reference tool and the version found"
    )
    commands.add_parser(
        "fetch", help="download every pinned upstream source that is not cached"
    )
    listing = commands.add_parser(
        "features", help="print the feature list of one language"
    )
    listing.add_argument("backend", choices=LANGUAGES)
    listing.add_argument("--offline", action="store_true")
    return parser


def _validator_gaps(languages: list[str]) -> list[str]:
    """Name the first missing tool in each validator chain, including secondary checks."""
    return [
        f"{language} ({tool})"
        for language in languages
        if (tool := validators.missing(language))
    ]


def _lowering_gaps(language: str) -> list[str]:
    """The tools a language's SPIR-V lowering needs that are not installed."""
    tools = (lowering.SPIRV_COMPILERS[language][0], "spirv-dis")
    return [tool for tool in tools if not validators.command(tool)]


def _feature_line(result: Result, execute: bool) -> str:
    """Show which checks returned a verdict on this probe when replaying a single feature."""
    route = f"to {result.into}" if result.into else result.direction
    line = f"{result.feature.language} {route} {result.feature.name} {result.outcome}"
    detail = result.detail
    if execute:
        checks = []
        if result.runtime:
            checks.append(f"runtime {result.runtime}")
            if result.reference:
                checks.append(f"{result.reference} reference")
        if result.linked:
            checks.append(f"link check {result.linked}")
        if result.outcome == "supported" and not result.runtime:
            checks.append("no readback" if result.linked else "compile only")
        if checks:
            line += f" [{', '.join(checks)}]"
        detail = detail or result.unrun
    return f"{line}: {detail}" if detail else line


def _validation_warnings(results: list[Result]) -> None:
    pending = Counter(
        (r.validation_timeout, r.feature.language, r.into or r.direction)
        for r in results
        if r.validation_timeout
    )
    for (tool, language, route), count in sorted(pending.items()):
        print(
            f"warning: {count} {language}/{route} checks timed out during {tool} validation",
            file=sys.stderr,
        )


def _runtime_workers(jobs: int) -> int:
    return (
        min(jobs, execution.DEFAULT_WORKERS) if jobs > 0 else execution.DEFAULT_WORKERS
    )


def _run_pairs(args: argparse.Namespace) -> int:
    """``run --pairs``: measure the cells of the translation matrix into each requested backend."""
    if args.direction:
        print("error: --pairs measures cells, which have no direction", file=sys.stderr)
        return 2
    try:
        rows = report.load(args.pairs)
    except (OSError, ValueError, KeyError) as error:
        print(f"error: cannot read {args.pairs}: {error}", file=sys.stderr)
        return 2
    targets = [t for t in args.backend or LANGUAGES if t in runner.OUTPUT_BACKENDS]
    hosts = pairs.COMPILER_HOSTS if args.group_by_compiler else {}
    checked = targets.copy()
    for (_, target), host in hosts.items():
        if host in targets and target not in checked:
            checked.append(target)
    missing = _validator_gaps(checked)
    if args.strict and missing:
        print("error: missing tools for " + "; ".join(missing), file=sys.stderr)
        return 2
    catalog = functools.cache(
        lambda language: features.load(language, offline=args.offline)
    )
    measured = pairs.plan(
        rows["backends"],
        targets,
        catalog,
        args.feature or (),
        hosts=hosts,
        versions=rows.get("validators"),
        staged=spirv_receipt.read(catalog) if "metal" in targets else {},
    )
    results = runner.run(measured.jobs, args.jobs or None, keep=args.keep)
    results += measured.results
    _validation_warnings(results)
    if args.execute:
        results, used = execution.run(
            results, args.runtimes, workers=_runtime_workers(args.jobs)
        )
        executed = sum(1 for r in results if r.runtime)
        print(f"executed {executed} translations on {', '.join(used) or 'no runtime'}")
        unlowered = execution.unlowered(results)
        if unlowered:
            print(
                f"compile-only here, a compiler that lowers an end to SPIR-V is missing: {', '.join(unlowered)}"
            )
        idle = execution.idle(results)
        if args.strict and idle:
            print(f"error: no executable {', '.join(idle)} probe ran", file=sys.stderr)
            return 2
    data = report.build(
        results, checked, [], execute=args.execute, cells=measured.cells
    )
    report.write(data, args.output)
    print(report.summary(data))
    if args.feature:
        for result in results:
            print(_feature_line(result, args.execute))
    print(f"wrote {args.output}")
    return 0


def _run(args: argparse.Namespace) -> int:
    if args.execution_only and not args.execute:
        print("error: --execution-only needs --execute", file=sys.stderr)
        return 2
    if args.pairs and args.execution_only:
        print("error: --execution-only measures rows, not --pairs", file=sys.stderr)
        return 2
    if args.pairs:
        return _run_pairs(args)
    if args.group_by_compiler:
        print("error: --group-by-compiler needs --pairs", file=sys.stderr)
        return 2
    languages = args.backend or LANGUAGES
    directions = [args.direction] if args.direction else list(DIRECTIONS)
    missing = _validator_gaps(languages) + [
        f"{language} lowering to SPIR-V ({', '.join(_lowering_gaps(language))})"
        for language in languages
        if language in lowering.SPIRV_COMPILERS and not lowering.can_lower(language)
        # An execution-only run judges no static verdict, so it needs no SPIR-V where it runs a language natively.
        and not (args.execution_only and language in execution.SUFFIXES)
    ]
    # Slang functions SPIR-V lacks compile for HLSL or CUDA, which DXC or nvcc then checks.
    if "slang" in languages:
        missing += [
            f"slang for {target} ({tool})"
            for target, tool in validators.SLANG_SOURCE_TARGETS.items()
            if not validators.command(tool)
        ]
    # HLSL features that need shader model 6.10 are checked by DXC's Shader Model 6.10 preview. An execution-only
    # run gives no static verdict, and the runtimes compile with the pinned DXC, so it does not need the preview.
    if (
        "hlsl" in languages
        and not args.execution_only
        and not validators.available("hlsl", validators.HLSL_PREVIEW)
    ):
        missing.append("hlsl for shader model 6.10 (dxc-preview)")
    # SPIR-V input probes are lowered from GLSL, and from HLSL or Slang for the constructs GLSL cannot spell.
    gaps = dict.fromkeys(
        gap
        for source in ("glsl", *spirv_input.FALLBACKS)
        for gap in _lowering_gaps(source)
    )
    if "spirv" in languages and "input" in directions and gaps:
        missing.append(f"spirv input ({', '.join(gaps)})")
    if args.strict and missing:
        print("error: missing tools for " + "; ".join(missing), file=sys.stderr)
        return 2
    jobs = []
    for language in languages:
        feature_list = features.load(language, offline=args.offline)
        if args.feature:
            feature_list = [f for f in feature_list if f.name in args.feature]
        for direction in directions:
            backends = (
                runner.INPUT_BACKENDS
                if direction == "input"
                else runner.OUTPUT_BACKENDS
            )
            if language not in backends:
                continue
            jobs += [(feature, direction, language) for feature in feature_list]
    results = runner.run(jobs, args.jobs or None, keep=args.keep)
    _validation_warnings(results)
    if args.execute:
        workers = _runtime_workers(args.jobs)
        results, used = execution.run(results, args.runtimes, workers=workers)
        executed = sum(1 for r in results if r.runtime)
        print(f"executed {executed} probes on {', '.join(used) or 'no runtime'}")
        idle = execution.idle(results, runtimes=args.runtimes)
        if args.strict and idle:
            print(f"error: no executable {', '.join(idle)} probe ran", file=sys.stderr)
            return 2
        # An execution-only report is read only for its runtimes' verdicts, so it links nothing.
        if not args.execution_only:
            results, contexts, unlinked = linking.run(results, workers=workers)
            linked = sum(1 for r in results if r.linked)
            print(f"linked {linked} probes in {', '.join(contexts) or 'no context'}")
            if args.strict and unlinked:
                print(
                    f"error: no OpenGL context to link the {', '.join(unlinked)} probes in",
                    file=sys.stderr,
                )
                return 2
    data = report.build(
        results,
        languages,
        directions,
        execute=args.execute,
        execution_only=args.execution_only,
    )
    report.write(data, args.output)
    print(report.summary(data))
    if args.feature:
        for result in results:
            print(_feature_line(result, args.execute))
    print(f"wrote {args.output}")
    if args.keep:
        print(f"kept the probes and their translations in {args.keep}")
    return 0


def _merge(args: argparse.Namespace) -> int:
    try:
        data = pairs.reconcile(
            report.merge([report.load(path) for path in args.reports])
        )
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    report.write(data, args.output)
    print(report.summary(data))
    print(f"wrote {args.output}")
    return 0


def _publish(args: argparse.Namespace) -> int:
    previous = ""
    if args.history and args.history.is_file():
        previous = args.history.read_text(encoding="utf-8")
    data = report.load(args.report)
    if args.matrix:
        measured = report.load(args.matrix)
        if not measured.get("pairs"):
            print(f"error: {args.matrix} has no translation matrix", file=sys.stderr)
            return 2
        rows = {k: v for k, v in data.items() if k not in ("pairs", "matrix")}
        data = pairs.reconcile(rows, measured)
    elif args.previous and args.previous.is_file():
        try:
            if data.get("pairs"):
                # A full new measurement can repair a damaged previous publication.
                data = pairs.reconcile(data)
            else:
                rows = {k: v for k, v in data.items() if k not in ("pairs", "matrix")}
                data = pairs.reconcile(rows, report.load(args.previous))
        except (OSError, ValueError, KeyError) as error:
            # Replacing the branch here would discard the previous matrix and its measurement history.
            print(f"error: cannot read {args.previous}: {error}", file=sys.stderr)
            return 2
    try:
        paths = publish.write_site(data, args.output_dir, previous, args.repository)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    for path in paths:
        print(f"wrote {path}")
    return 0


def _issues(args: argparse.Namespace) -> int:
    data = report.load(args.report)
    try:
        actions = issues.reconcile(
            data,
            github.GitHub(args.repository),
            new_bugs=args.new_bugs,
            dry_run=args.dry_run,
        )
    except github.GitHubError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"{len(actions)} issue changes" + (" planned" if args.dry_run else ""))
    return 0


def _how_to_install(tool: str) -> str:
    if tool == "metal":
        return "needs macOS with Xcode's Metal toolchain: xcodebuild -downloadComponent MetalToolchain"
    variable = "CROSSTL_COVERAGE_" + re.sub(r"\W", "_", tool).upper()
    if tool == "rust-gpu":
        return f"set {variable} to a built rust-gpu checkout, see tools/coverage/rustgpu.py"
    if tool == "tint":
        return f"put node on PATH and set {tint.VARIABLE} to the webgpu package, see tools/coverage/tint.py"
    return f"put {tool} on PATH or set {variable}"


def _tools() -> int:
    rows = [("language", "directions", "tool", "found")]
    for language in LANGUAGES:
        tool = validators.TOOLS[language]
        directions = ", ".join(
            direction
            for direction, backends in (
                ("output", runner.OUTPUT_BACKENDS),
                ("input", runner.INPUT_BACKENDS),
            )
            if language in backends
        )
        if validators.available(language):
            found = validators.version(tool) or "yes, no version reported"
        else:
            found = "no: " + _how_to_install(validators.missing(language) or tool)
        rows.append((language, directions, tool, found))
    widths = [max(len(row[column]) for row in rows) for column in range(3)]
    for row in rows:
        print(
            "  ".join(cell.ljust(width) for cell, width in zip(row, widths))
            + "  "
            + row[3]
        )
    lowerable = ", ".join(
        f"{language} {'yes' if lowering.can_lower(language) else 'no'}"
        for language in sorted(lowering.SPIRV_COMPILERS)
    )
    print(
        f"\nLowering to SPIR-V for the CrossGL IR row (also needs spirv-dis): {lowerable}"
    )
    print("CI uses the versions pinned in .github/workflows/coverage.yml.")
    return 0


def _matrix_due(args: argparse.Namespace) -> int:
    # Only the stamp and whether there are cells matter, so the feature files the report names are not read.
    published = json.loads(args.published.read_text(encoding="utf-8"))
    stamp = published.get("matrix") or {}
    now = datetime.datetime.now(datetime.UTC)
    due = pairs.due(published, now, datetime.timedelta(hours=args.max_age_hours))
    measured = stamp.get("date") or "never"
    print(
        f"The published translation matrix was measured {measured}; the limit is {args.max_age_hours:g} hours.",
        file=sys.stderr,
    )
    print(f"due={'true' if due else 'false'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "run":
            return _run(args)
        if args.command == "merge":
            return _merge(args)
        if args.command == "publish":
            return _publish(args)
        if args.command == "issues":
            return _issues(args)
        if args.command == "tools":
            return _tools()
        if args.command == "matrix-due":
            return _matrix_due(args)
        if args.command == "fetch":
            for name in upstream.SOURCES:
                upstream.fetch(name)
            print(f"{len(upstream.SOURCES)} upstream sources cached")
            return 0
        if args.command == "compare":
            published, current = (
                report.load(path) for path in (args.published, args.report)
            )
            lag = None
            if args.repository and args.head:
                lag = compare.baseline(
                    args.repository,
                    str(published.get("commit", "")),
                    str(current.get("commit", "")),
                    args.head,
                )
            print(compare.compare(published, current, baseline=lag), end="")
            return 0
        for feature in features.load(args.backend, offline=args.offline):
            print(f"{feature.group:<44} {feature.name}")
        return 0
    except UpstreamError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
