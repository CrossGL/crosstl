"""Native checks of translated project outputs from the open-source porting workflow."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
from collections import defaultdict
from pathlib import Path

from .. import text
from ..model import LABEL, MARKER, Finding, Scan, items_marker, make_key
from .runs import MILESTONE

CASES = Path("demos/open-source-porting/cases")
# Each platform uploads the same report layout, including when a job stops at its first failed check.
PROFILES = {
    "ubuntu-latest/artifacts": ("ubuntu-latest", "project", ""),
    "linux-opengl": ("ubuntu-latest", "opengl", "glsl"),
    "linux-vulkan": ("ubuntu-latest", "vulkan", "spirv"),
    "windows-directx": ("windows-latest", "directx", "hlsl"),
    "macos-metal": ("macOS-latest", "metal", "metal"),
}


def _inputs() -> list[str]:
    """Compare git objects without following artifact-supplied paths or fetching an old checkout."""
    paths = (
        "crosstl",
        "demos/open-source-porting",
        ".github/workflows/demo.yml",
        "pyproject.toml",
    )
    ids = subprocess.run(
        ["git", "rev-parse", *(f"HEAD:{path}" for path in paths)],
        capture_output=True,
        text=True,
        check=False,
    )
    if ids.returncode or len(ids.stdout.splitlines()) != len(paths):
        raise ValueError("Could not identify the checked-out demo inputs")
    return ids.stdout.splitlines()


def _read(path: Path) -> str:
    if path.is_symlink() or path.stat().st_size > 1024 * 1024:
        raise ValueError("Invalid demo report")
    return path.read_text(encoding="utf-8")


def _references(folder: Path) -> dict[str, str]:
    """An xcrun availability result is never evidence that a Metal artifact compiled."""
    path = folder / "metal-references.tsv"
    if not path.is_file():
        return {}
    found = {}
    for line in _read(path).splitlines():
        status, _, shader = line.partition("\t")
        if not shader or shader in found or status not in ("checked", "rejected"):
            raise ValueError("Invalid Metal reference results")
        found[shader] = status
    return found


def _results(profile: Path, target: str, references: dict[str, str]):
    for report in sorted(profile.glob("*-native.json")):
        case = report.name.removesuffix("-native.json")
        if not re.fullmatch("[a-z0-9][a-z0-9-]{0,142}", case):
            raise ValueError("Invalid project demo case")
        for record in json.loads(_read(report)):
            path, status = record["path"], record["outcome"]
            detail = record.get("detail", "")
            if (
                record["target"] != target
                or not re.fullmatch(r"[\w./ +-]{1,512}", path)
                or ".." in path.split("/")
                or not isinstance(detail, str)
            ):
                raise ValueError("Invalid demo result")
            if target == "project":
                if (
                    path != "crosstl.toml"
                    or status not in ("checked", "rejected")
                    or bool(detail.strip()) != (status == "rejected")
                ):
                    raise ValueError("Invalid full project result")
            elif not path.startswith(f"crosstl-out/{target}/") or status not in (
                "checked",
                "available",
                "missing",
                "rejected",
            ):
                raise ValueError("Invalid native demo result")
            shader = CASES / case / path
            if not shader.is_file() or not shader.resolve().is_relative_to(
                CASES.resolve()
            ):
                continue
            if status == "available":
                if target != "metal" or shader.as_posix() not in references:
                    continue
                status = references[shader.as_posix()]
            yield case, path, status, detail


def _project_finding(failures: list[tuple], repository: str) -> Finding:
    key = make_key("demo", "project")
    case = failures[0][0]
    return Finding(
        key,
        "Resolve the open-source demo project check failures",
        text.body(
            [
                MARKER.format(key),
                items_marker(text.digest(c, p) for c, p, _, _ in failures),
            ],
            [
                [
                    "The full project check rebuilds all configured targets, parses the generated "
                    "CrossGL shaders and compares the outputs with the checked-in references.",
                ],
                text.bullets(
                    f"{text.code(c)} — {text.code(text.short(detail, 350))}"
                    for c, _, _, detail in failures
                ),
                [
                    "### Reproduce",
                    "",
                    text.fence(
                        f"python demos/open-source-porting/run_demo.py --check --case {case}"
                    ),
                    "",
                    "Inspect the generated output before updating any reference files.",
                ],
            ],
            repository,
            "each affected project passes the complete check",
        ),
        (LABEL, "bug", "area:codegen", "priority:high", "effort:medium"),
        parent="epic/projects",
        milestone=MILESTONE,
        weight=len(failures),
    )


def _finding(
    target: str, language: str, failures: list[tuple], repository: str
) -> Finding:
    failures.sort()
    if target == "project":
        return _project_finding(failures, repository)
    key = make_key("demo", target)
    case, path, _, detail = failures[0]
    command = (
        "python demos/open-source-porting/run_demo.py --check"
        f" --case {case} --target {target} --run-toolchains --require-toolchain-runs"
    )
    if target == "metal":
        command += f"\nxcrun -sdk macosx metal -c {shlex.quote(str(CASES / case / path))} -o check.air"
    rejected = any(status == "rejected" for _, _, status, _ in failures)
    return Finding(
        key,
        f"Check the native {text.name(language)} outputs of the open-source porting demos",
        text.body(
            [
                MARKER.format(key),
                items_marker(text.digest(c, p) for c, p, _, _ in failures),
            ],
            [
                [
                    f"The demo workflow found {text.count(len(failures), 'output')} without a successful "
                    "native check. A missing check can indicate a toolchain or test setup problem.",
                ],
                ["### Reproduce", "", text.fence(command)],
                *([[text.fence(detail)]] if detail else []),
                [
                    "### Affected outputs",
                    "",
                    *text.bullets(
                        (
                            f"{text.code(c)} — {text.code(p)} ({status})"
                            for c, p, status, _ in failures
                        ),
                        20,
                    ),
                ],
                [
                    "Reproduce the first case with the workflow's native tools. Check each translated file "
                    "and its entry points. Preserve the native checks when fixing the translation or its test.",
                    "",
                    f"[Demo runs on main](https://github.com/{repository}/actions/workflows/demo.yml?query=branch%3Amain)",
                ],
            ],
            repository,
            "each affected output passes its native check",
        ),
        (
            LABEL,
            "bug" if rejected else "enhancement",
            text.backend_label(language),
            "area:codegen" if rejected else "area:ci",
            "priority:high" if rejected else "priority:medium",
            "effort:medium",
        ),
        parent="epic/projects",
        milestone=MILESTONE,
        weight=len(failures),
    )


def scan(folder: Path, repository: str) -> list[Scan]:
    commit = _read(folder / "commit.txt").strip()
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("Expected the measured demo commit")
    revision = os.environ.get("GITHUB_SHA")
    expected = _inputs() if revision and revision != commit else None
    seen = set()
    passed = set()
    groups = defaultdict(list)
    for name, (runner, target, language) in PROFILES.items():
        profiles = list(folder.rglob(name))
        if len(profiles) > 1:
            raise ValueError(f"Overlapping demo results for {name}")
        if not profiles:
            continue
        profile = profiles[0]
        meta = profile.parent if target == "project" else profile.parent / runner
        if profile.is_symlink() or meta.is_symlink():
            raise ValueError("Invalid native demo directory")
        try:
            if expected is not None:
                measured = _read(meta / "native-inputs.txt").splitlines()
                if measured != expected:
                    print(f"::warning::Skipping outdated demo checks for {name}")
                    continue
            refs = _references(meta) if target == "metal" else {}
            records = list(_results(profile, target, refs))
        except (OSError, ValueError, LookupError, TypeError, AttributeError) as error:
            print(
                f"::warning::Skipping unreadable demo checks for {name}: {type(error).__name__}"
            )
            continue
        for case, path, status, detail in records:
            item = text.digest(case, path)
            if item in seen:
                raise ValueError("Overlapping demo output checks")
            seen.add(item)
            if status == "checked":
                passed.add(item)
            else:
                groups[target, language].append((case, path, status, detail))
    if not seen:
        return []
    return [
        Scan(
            "native demo checks",
            [
                _finding(*route, checks, repository)
                for route, checks in sorted(groups.items())
            ],
            ("demo/",),
            "Each affected project or output passed its check.",
            commit=commit,
            observed=frozenset(passed),
        )
    ]
