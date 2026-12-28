"""A stable typed refusal can be a regression when exactly the same repository shader used to translate."""

from __future__ import annotations

import shlex
from collections import defaultdict
from pathlib import Path

from .. import fixtures, text
from ..model import LABEL, MARKER, Finding, Scan, items_marker, make_key
from .determinism import language, source_language


def _finding(
    source: str, rows: list[tuple[str, str, str, str]], repository: str
) -> Finding:
    key = make_key("fixture-refusal", source)
    first, target, _, _ = rows[0]
    label = "CrossGL" if source == "crossgl" else text.name(source)
    outputs = {language(backend) for _, backend, _, _ in rows}
    labels = {source} | (outputs if len(outputs) == 1 else set())
    marker = items_marker(identity for _, _, _, identity in rows)
    if len(marker) > 20_000:
        marker = items_marker([f"source/{source}"])
    return Finding(
        key,
        f"Previously supported {label} repository shaders now return a typed refusal",
        text.body(
            [MARKER.format(key), marker],
            [
                [
                    f"The check found {text.count(len(rows), 'translation')} that previously emitted a shader for the "
                    "same input bytes and now returns the same typed diagnostic under every tested hash seed.",
                    "",
                    "Compare the earlier shader with the source before restoring that behavior. If the target cannot "
                    "express the program, document the limitation so a maintainer can mark it here.",
                ],
                [
                    "### Reproduce",
                    "",
                    "```bash",
                    f"python -m crosstl translate {shlex.quote(first)} --backend {target} --output -",
                    "```",
                ],
                [
                    "### Affected programs",
                    "",
                    *text.bullets(
                        (
                            f"{text.code(path)} to {text.code(backend)} with {text.code(code)}"
                            for path, backend, code, _ in rows
                        ),
                        30,
                    ),
                ],
                [
                    "### Done when",
                    "",
                    "The affected translations preserve the source behavior again. Add a test demonstrating the supported case.",
                ],
            ],
            repository,
            "the affected sources translate again under every tested seed",
        ),
        (
            LABEL,
            "bug",
            "regression",
            "conformance",
            *(text.backend_label(name) for name in sorted(labels)),
            "priority:medium",
            "effort:medium",
        ),
        parent="epic/quality",
        milestone="Production ready",
        weight=len(rows),
        direct_evidence=True,
    )


def scan(folder: Path, repository: str, commit: str = "") -> list[Scan]:
    known = fixtures.baseline(fixtures.BASELINE)
    measured = fixtures.measured(folder)
    groups = defaultdict(list)
    observed = set()
    sources = set()
    pending = set()
    for name, old in sorted(known.items()):
        source = source_language(name)
        sources.add(source)
        row = measured.get(name)
        if not row or fixtures.identity(old) != fixtures.identity(row):
            pending.add(source)
            continue
        for target in old["targets"]:
            if target not in row["states"]:
                pending.add(source)
                continue
            identity = text.digest(name, *fixtures.identity(row), target)
            code = row["states"][target]
            if code is None:
                observed.add(identity)
            else:
                pending.add(source)
                groups[source].append((name, target, code, identity))
    if not groups and not observed:
        return []
    # A large issue stands for the whole input language. Every previously supported cell must work again.
    observed.update(f"source/{source}" for source in sources - pending)
    return [
        Scan(
            "fixture-refusal",
            [
                _finding(source, rows, repository)
                for source, rows in sorted(groups.items())
            ],
            ("fixture-refusal/",),
            "The unchanged inputs translate again under all tested hash seeds.",
            commit=commit,
            observed=frozenset(observed),
        )
    ]
