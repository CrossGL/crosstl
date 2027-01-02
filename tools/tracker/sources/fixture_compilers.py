"""Report compiler failures only for byte-identical, previously supported repository translations."""

from __future__ import annotations

import json
import re
from pathlib import Path

from tests.conformance import fixture_compilers as harness
from tests.conformance import opencl

from .. import fixtures, text
from ..model import LABEL, MARKER, Finding, Scan, items_marker

KEY = "fixture-compiler/opencl"


def _finding(failures, names, repository, commit):
    sections = [
        [
            "Clang 18 rejects OpenCL C 3.0 for SPIR64 after accepting a local-memory control. "
            "The native compiler accepted each original, and all three hash seeds produced the "
            "same bytes as the rejected shader. These are compiler checks only.",
        ],
        [
            "### Reproduce",
            "",
            f"At {text.code(commit)}, run the following from the repository root.",
            "",
            "```bash",
            'PYTHONHASHSEED=0 python -m tests.conformance.fixture_compilers "$(mktemp -d)/fixtures"',
            "```",
        ],
    ]
    for row in failures:
        source = row["source"]
        reference = (
            "DXC accepted CSMain at cs_6_6 with strict IEEE arithmetic and read back the signed DXIL."
            if harness.INPUTS[source] == "hlsl"
            else "glslangValidator accepted the compute shader and spirv-val verified it for OpenGL 4.5."
        )
        sections.append(
            [
                f"### {text.name(harness.INPUTS[source])} to OpenCL C",
                "",
                text.code(source),
                "",
                reference,
                "",
                f"- Input SHA-256 {text.code(row['sourceSHA256'])}",
                f"- Output SHA-256 {text.code(row['artifactSHA256'])}",
                "",
                text.fence(opencl.located_error(row["validation"][-1])),
            ]
        )
    return Finding(
        KEY,
        "Clang rejects OpenCL C generated for the SDK reduction",
        text.body(
            [
                MARKER.format(KEY),
                items_marker(names[row["source"]] for row in failures),
            ],
            sections,
            repository,
            "the unchanged inputs produce OpenCL C that compiles again",
        ),
        (
            LABEL,
            "bug",
            "conformance",
            text.backend_label("opencl"),
            "priority:medium",
            "effort:medium",
        ),
        parent="epic/quality",
        milestone="Production ready",
        direct_evidence=True,
        pending_names=tuple((item, source) for source, item in names.items()),
        weight=len(failures),
    )


def scan(
    folder: Path, deterministic: Path, repository: str, commit: str, *, checkout: str
) -> list[Scan]:
    report = folder / "conformance-ci-opencl" / "fixtures" / harness.REPORT
    if not report.is_file():
        return []  # Older runs have no compiler measurements.
    if (
        deterministic != folder / "conformance-ci-determinism"
        or list(folder.rglob(harness.REPORT)) != [report]
        or any(
            path.resolve() != path.absolute()
            for path in (
                report,
                deterministic / "determinism.json",
                deterministic / "translation-times.json",
            )
        )
        or not re.fullmatch("[0-9a-f]{40}", commit)
    ):
        raise ValueError(
            "Expected one fixture compiler report from the measured revision"
        )
    data = json.loads(report.read_text(encoding="utf-8"))
    checks = data["checks"]
    if (
        data["commit"] != commit
        or not isinstance(checks, list)
        or not all(isinstance(row, dict) for row in checks)
    ):
        raise ValueError("Invalid or unrelated fixture compiler report")

    known = fixtures.baseline(fixtures.BASELINE)
    measured = fixtures.measured(deterministic)
    failures, names, observed = [], {}, set()
    for source in harness.INPUTS:
        old, current = known.get(source), measured.get(source)
        if not old or "opencl" not in old["targets"]:
            continue
        names[source] = text.digest(source, *fixtures.identity(old), "opencl")
        rows = [row for row in checks if row.get("source") == source]
        if (
            len(rows) != 1
            or not current
            or fixtures.identity(current) != fixtures.identity(old)
        ):
            continue
        row = rows[0]
        if (
            row.get("sourceSHA256") != current["sourceSHA256"]
            or row.get("artifactSHA256") != current["outputs"].get("opencl")
            or not harness.verified(report.parent, source, row)
        ):
            continue
        observed.add(names[source])
        if row["outcome"] == "invalid":
            failures.append(row)
    # A partial run may expose a real rejection. Require both sides before declaring recovery.
    if not failures and len(observed) != len(harness.INPUTS):
        return []
    return [
        Scan(
            "fixture-compiler",
            [_finding(failures, names, repository, commit)] if failures else [],
            (KEY,),
            "Both unchanged SDK reductions now produce OpenCL C that compiles for SPIR64.",
            commit=commit,
            observed=frozenset(observed),
            create_only=bool(checkout and checkout != commit),
        )
    ]
