"""Check that translation output does not depend on ``PYTHONHASHSEED``.

The engineering criterion is that output is identical across hash seeds: emission must not depend on the
iteration order of sets or dicts keyed by strings, which changes with the seed, or on object addresses. This
check translates every shader source under ``ROOTS`` to every backend in ``backends``, once per seed, with each
seed in its own interpreter, and compares the results.

A result records the SHA-256 of the translated text or, when translation raises, the exception's type, category,
diagnostic code or raising site, and the SHA-256 of its message. A refusal has to be as stable as an output.
The same input must be refused with the same diagnostic under every seed. Discovery uses the source extensions
the translator registers, so a new fixture or demo is covered without editing this file. Paths are relative to
the repository root, and the workers run from it, so that diagnostics that quote a path are comparable.

The conformance workflow's "Hash-seed determinism" job runs this check. Pull requests
translate to CrossGL and the graphics targets under two seeds (the defaults); pushes to main, the nightly schedule
and manual runs translate to every backend under three::

    python -m tests.conformance.determinism --seeds 0,1,4242 --backends all

The command prints each difference and exits with status 1 when any result differs between seeds. With
``--report determinism.json`` it also records the results for the issue tracker, including repeatable crashes.
``--timings translation-times.json`` records translator CPU time per input, target and seed in the same run.
The ``workerImports`` list records CPU milliseconds spent loading the translator per seed and shard.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]

# Repository sources translated by the check. The integration demos under demos/integrations belong to the corpus
# suites that run them (MLX and ComputeSharp) and are left to those suites.
ROOTS = (
    "examples",
    "demos/readme",
    "demos/open-source-porting",
    "tests/conformance/cases",
    "tests/conformance/fuzz/seeds",
    "tests/fixtures",
)

# The targets of the pull-request test: CrossGL itself (the importers' output) and the graphics targets.
GRAPHICS_BACKENDS = ("cgl", "metal", "directx", "opengl", "vulkan")
DEFAULT_SEEDS = ("0", "1")

# A worker is given this long for its whole shard; a hang fails the check rather than the job's timeout.
WORKER_TIMEOUT_SECONDS = 1800


def source_extensions() -> frozenset[str]:
    """The file extensions the translator accepts as sources."""
    from crosstl.translator.source_registry import (
        SOURCE_REGISTRY,
        register_default_sources,
    )

    register_default_sources()
    return frozenset(SOURCE_REGISTRY.extensions())


def all_backends() -> tuple[str, ...]:
    """CrossGL and every registered code generator, in a stable order."""
    from crosstl.translator.codegen.registry import BACKEND_REGISTRY

    return ("cgl", *sorted(BACKEND_REGISTRY.names()))


def discover_inputs(
    roots: Sequence[str] = ROOTS, repository: Path = REPOSITORY
) -> list[str]:
    """Repository-relative POSIX paths of every source file under ``roots``, sorted."""
    extensions = source_extensions()
    found = set()
    for root in roots:
        base = repository / root
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if path.is_file() and path.suffix in extensions:
                found.add(path.relative_to(repository).as_posix())
    return sorted(found)


def translate_result(
    path: str, backend: str, translate: Callable[..., str] | None = None
) -> str:
    """One input's result for one backend, as a hash that is comparable across processes."""
    try:
        if translate is None:
            import crosstl

            translate = crosstl.translate
        text = translate(path, backend=backend)
    except Exception as error:  # every refusal and crash is part of the result
        from .fuzz import outcomes

        status = outcomes.classify(error)
        cause = (
            error.project_diagnostic_code
            if status == "refused"
            else outcomes.raising_site(error)
        )
        digest = hashlib.sha256(str(error).encode("utf-8", "replace")).hexdigest()
        return f"error {type(error).__name__} {digest} {status} {cause}"
    if not isinstance(text, str):
        text = repr(text)
    return "ok " + hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def run_worker(
    inputs: Sequence[str], backends: Sequence[str]
) -> tuple[int, dict[str, tuple[str, int]]]:
    """Measure loading the translator separately from the first shader assigned to this worker."""
    start = time.process_time_ns()
    import crosstl

    # The package loads the translator lazily on this lookup.
    translate = crosstl.translate
    import_ms = (time.process_time_ns() - start) // 1_000_000
    results = {}
    for path in inputs:
        for backend in backends:
            start = time.process_time_ns()
            result = translate_result(path, backend, translate)
            elapsed = (time.process_time_ns() - start) // 1_000_000
            results[f"{path}\t{backend}"] = result, elapsed
    return import_ms, results


def fixture_metadata(repository: Path, name: str) -> dict | None:
    """Identify checked-in inputs independently of the checkout location, including quoted local headers.

    Use the project scanner's directive parser. These translations have no additional include search paths.
    A missing, escaped or computed include cannot prove two runs had the same inputs.
    """
    from crosstl.project.source_closure_memo import (
        CLOSURE_BYTE_LIMIT,
        CLOSURE_FILE_LIMIT,
        UncacheableSource,
        _decoded,
        _include_operands,
    )

    root = repository.resolve()
    try:
        source = (root / name).resolve(strict=True)
        if not source.is_relative_to(root) or not source.is_file():
            return None
        content = source.read_bytes()
    except (OSError, RuntimeError, ValueError):
        return None
    result = {
        "bytes": len(content),
        "sourceSHA256": hashlib.sha256(content).hexdigest(),
    }
    pending = [(source, content)]
    seen = {source}
    headers = {}
    total = 0
    try:
        while pending:
            path, data = pending.pop()
            for delimiter, target in _include_operands(_decoded(data)):
                if delimiter != '"':
                    continue
                header = (path.parent / target).resolve(strict=True)
                if not header.is_relative_to(root) or not header.is_file():
                    raise UncacheableSource(
                        "Include outside the checkout or not a file"
                    )
                if header in seen:
                    continue
                seen.add(header)
                total += header.stat().st_size
                if len(headers) >= CLOSURE_FILE_LIMIT or total > CLOSURE_BYTE_LIMIT:
                    raise UncacheableSource("Include closure too large")
                data = header.read_bytes()
                headers[header.relative_to(root).as_posix()] = hashlib.sha256(
                    data
                ).hexdigest()
                pending.append((header, data))
    except (OSError, RuntimeError, ValueError, UncacheableSource):
        result["includesSHA256"] = None
    else:
        if headers:
            encoded = json.dumps(headers, sort_keys=True, separators=(",", ":")).encode(
                "ascii"
            )
            result["includesSHA256"] = hashlib.sha256(encoded).hexdigest()
    return result


def _timings(
    path: Path,
    repository: Path,
    seeds: Sequence[str],
    elapsed: dict[str, dict[str, int]],
    results: dict[str, dict[str, str]],
    imports: list[dict],
) -> None:
    """Keep the original input sizes with the complete timings. Never fill missing worker times with zero."""
    programs = {}
    for cell, times in sorted(elapsed.items()):
        if len(times) != len(seeds):
            continue
        # A quick crash or a changing outcome is not evidence of improved translation time.
        if (
            " crash " in results[seeds[0]][cell]
            or len({results[seed][cell] for seed in seeds}) != 1
        ):
            continue
        name, backend = cell.split("\t")
        if name not in programs:
            metadata = fixture_metadata(repository, name)
            if not metadata:
                continue
            programs[name] = {**metadata, "targets": {}}
        programs[name]["targets"][backend] = [times[seed] for seed in seeds]
    data = {"seeds": list(seeds), "programs": programs, "workerImports": imports}
    path.write_text(json.dumps(data, sort_keys=True) + "\n", encoding="utf-8")


def _worker_environment(seed: str) -> dict[str, str]:
    environment = os.environ.copy()
    environment.update(
        {
            "PYTHONHASHSEED": seed,
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
        }
    )
    environment.pop("PYTEST_XDIST_WORKER", None)
    return environment


def default_jobs(seed_count: int) -> int:
    """Worker processes per seed: share the CPUs, and use one each under pytest-xdist, which already does."""
    if os.environ.get("PYTEST_XDIST_WORKER"):
        return 1
    return max(1, (os.cpu_count() or 1) // max(1, seed_count))


def _run_shard(
    seed: str, inputs: Sequence[str], backends: Sequence[str], repository: Path
) -> tuple[int, dict[str, tuple[str, int]]]:
    # Each worker reads its whole request before starting. Sending the requests in a serial communicate() loop
    # would leave every worker but the first idle until the preceding shard finished.
    result = subprocess.run(
        [sys.executable, "-m", "tests.conformance.determinism", "--worker"],
        cwd=repository,
        env=_worker_environment(seed),
        input=json.dumps({"inputs": list(inputs), "backends": list(backends)}),
        text=True,
        capture_output=True,
        timeout=WORKER_TIMEOUT_SECONDS,
    )
    if result.returncode:
        tail = "\n".join(result.stderr.strip().splitlines()[-20:])
        raise ValueError(f"exit {result.returncode}\n{tail}")
    reply = json.loads(result.stdout)
    if not isinstance(reply, dict):
        raise ValueError("invalid worker reply")
    cells = reply.get("cells")
    import_ms = reply.get("importMs")
    expected = {f"{path}\t{backend}" for path in inputs for backend in backends}
    if (
        type(import_ms) is not int
        or import_ms < 0
        or not isinstance(cells, dict)
        or cells.keys() != expected
        or not all(
            isinstance(pair, list)
            and len(pair) == 2
            and isinstance(pair[0], str)
            and type(pair[1]) is int
            and pair[1] >= 0
            for pair in cells.values()
        )
    ):
        raise ValueError("invalid or incomplete worker results")
    return import_ms, {cell: (value, ms) for cell, (value, ms) in cells.items()}


def results_by_seed(
    inputs: Sequence[str],
    backends: Sequence[str],
    seeds: Sequence[str],
    jobs: int | None = None,
    repository: Path = REPOSITORY,
    report: Path | None = None,
    timings: Path | None = None,
) -> dict[str, dict[str, str]]:
    """Run ``jobs`` workers per seed, each over every ``jobs``-th input, and merge their results per seed."""
    jobs = min(jobs or default_jobs(len(seeds)), len(inputs))
    merged: dict[str, dict[str, str]] = {seed: {} for seed in seeds}
    elapsed: dict[str, dict[str, int]] = {}
    imports = []
    failures = []
    with ThreadPoolExecutor() as pool:
        workers = {
            (seed, shard): pool.submit(
                _run_shard, seed, inputs[shard::jobs], backends, repository
            )
            for seed in seeds
            for shard in range(jobs)
        }
        for (seed, shard), worker in workers.items():
            try:
                import_ms, cells = worker.result()
                imports.append({"seed": seed, "shard": shard, "cpuMs": import_ms})
                for cell, (value, ms) in cells.items():
                    merged[seed][cell] = value
                    if timings is not None:
                        elapsed.setdefault(cell, {})[seed] = ms
            except subprocess.TimeoutExpired:
                failures.append(f"seed {seed} shard {shard}: timed out")
            except (OSError, ValueError) as error:
                failures.append(f"seed {seed} shard {shard}: {error}")
    if report is not None:
        # Even a failed job can have usable observations. Do not invent results for missing shards.
        report.write_text(json.dumps(merged, sort_keys=True) + "\n", encoding="utf-8")
    if timings is not None:
        _timings(timings, repository, seeds, elapsed, merged, imports)
    if failures:
        raise RuntimeError("determinism workers failed:\n" + "\n".join(failures))
    return merged


def _describe(value: str) -> str:
    """Show differing diagnostic codes even when the message hashes are identical."""
    if value.startswith("error "):
        _, name, digest, status, cause = value.split(" ", 4)
        return f"{status} {name} {cause} {digest[:12]}"
    return value[:40]


def differences(by_seed: dict[str, dict[str, str]]) -> list[str]:
    """One line for every result that is not the same under every seed, and for every result a seed lacks."""
    seeds = list(by_seed)
    keys = sorted(set().union(*(set(results) for results in by_seed.values())))
    lines = []
    for key in keys:
        values = [by_seed[seed].get(key, "missing") for seed in seeds]
        if len(set(values)) > 1:
            path, backend = key.split("\t")
            detail = ", ".join(
                f"seed {seed}: {_describe(value)}" for seed, value in zip(seeds, values)
            )
            lines.append(f"{path} -> {backend}: {detail}")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--seeds",
        default=",".join(DEFAULT_SEEDS),
        help="comma-separated PYTHONHASHSEED values",
    )
    parser.add_argument(
        "--backends",
        default=",".join(GRAPHICS_BACKENDS),
        help="comma-separated backends, or 'all'",
    )
    parser.add_argument(
        "--jobs", type=int, default=None, help="worker processes per seed"
    )
    parser.add_argument(
        "--report", type=Path, help="write each seed's results to this JSON file"
    )
    parser.add_argument(
        "--timings",
        type=Path,
        help="write input sizes and separate CPU times for worker imports and shader translations",
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="repository-relative sources (default: every source under ROOTS)",
    )
    args = parser.parse_args(argv)
    if args.worker:
        request = json.loads(sys.stdin.read())
        # Anything the translator prints goes to stderr, so that stdout carries only the results.
        with contextlib.redirect_stdout(sys.stderr):
            import_ms, results = run_worker(request["inputs"], request["backends"])
        json.dump({"importMs": import_ms, "cells": results}, sys.stdout)
        return 0
    seeds = [seed for seed in args.seeds.split(",") if seed]
    if len(set(seeds)) != len(seeds) or len(seeds) < 2:
        parser.error("give at least two distinct seeds")
    if args.jobs is not None and args.jobs < 1:
        parser.error("give a positive number of jobs")
    backends = (
        all_backends()
        if args.backends == "all"
        else tuple(name for name in args.backends.split(",") if name)
    )
    if not backends:
        parser.error("give at least one backend")
    inputs = args.inputs or discover_inputs()
    if not inputs:
        parser.error("no shader inputs found")
    if args.timings and args.timings == args.report:
        parser.error("use separate paths for timings and translation results")
    by_seed = results_by_seed(
        inputs, backends, seeds, args.jobs, report=args.report, timings=args.timings
    )
    found = differences(by_seed)
    for line in found:
        print(line)
    print(
        f"{len(inputs)} inputs x {len(backends)} backends under seeds {', '.join(seeds)}: "
        f"{len(found)} results differ",
        file=sys.stderr,
    )
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
