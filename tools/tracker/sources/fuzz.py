"""Crashes the weekly fuzzing campaign found in the importers (``tests/conformance/fuzz``).

A campaign draws other programs every week, so a crash it does not meet again is not fixed. These issues are closed by
the pull request that fixes them.
"""

from __future__ import annotations

import json
from pathlib import Path

from .. import text
from ..model import LABEL, MARKER, Finding, Scan, items_marker, make_key

MILESTONE = "Production ready"
# The longest reproducer an issue shows; the shrinker keeps most far below it.
SHOWN = 4_000


def read(folder: Path) -> tuple[dict, dict[str, str]]:
    """The campaign's summary and the text of each new reproducer."""
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    inputs = {}
    for signature, name in (summary.get("new") or {}).items():
        path = folder / "findings" / Path(name).name
        inputs[signature] = path.read_text(encoding="utf-8") if path.is_file() else ""
    return summary, inputs


def _importer(summary: dict, signature: str) -> str:
    for name, found in (summary.get("importers") or {}).items():
        if signature in (found.get("newSignatures") or ()):
            return name
    return ""


def scan(summary: dict, inputs: dict[str, str], repository: str) -> list[Scan]:
    findings = []
    for signature, program in sorted(inputs.items()):
        importer = _importer(summary, signature)
        language = {"directx": "hlsl"}.get(importer, importer)
        known = language in text.IMPORTERS
        key = make_key("fuzz", text.digest(signature))
        subject = text.name(language) if known else importer or "An"
        findings.append(
            Finding(
                key,
                text.short(f"{subject} importer crashes: {signature}"),
                text.body(
                    [MARKER.format(key), items_marker([signature])],
                    [
                        [
                            "The weekly fuzzing campaign found a program that makes an importer fail without a typed"
                            " diagnostic. The program may be meaningless; the importer should then say so.",
                        ],
                        [text.fence(signature)],
                        [
                            "### Program",
                            "",
                            "```text",
                            program[:SHOWN].replace("```", "'''").rstrip()
                            or "The reproducer was not uploaded.",
                            "```",
                        ],
                        [
                            "### Reproduce",
                            "",
                            "Save the program to a file and run `python -m crosstl translate <file> --backend cgl"
                            " --output -`, or fuzz the importer again:",
                            "",
                            "```bash",
                            f"python -m tests.conformance.fuzz --importers {importer or 'all'} --seconds 300"
                            f" --seed {int(summary.get('seed') or 0)} --output fuzz-out",
                            "```",
                        ],
                        [
                            "### Where to look",
                            "",
                            *text.paths(importers=[language] if known else ()),
                            "- Earlier fixes: `tests/test_backend/test_importer_fuzz_findings.py`",
                        ],
                        [
                            "### Done when",
                            "",
                            "The program translates or raises a typed diagnostic, and"
                            " `tests/test_backend/test_importer_fuzz_findings.py` holds it.",
                        ],
                    ],
                    repository,
                    "a pull request that fixes it is merged",
                ),
                (
                    LABEL,
                    "bug",
                    "fuzz",
                    *((text.backend_label(language),) if known else ()),
                    "direction:input",
                    "area:frontend",
                    "priority:high",
                    "effort:small",
                    "help wanted",
                    "good first issue",
                ),
                parent="epic/quality",
                milestone=MILESTONE,
            )
        )
    return [Scan("fuzz", findings)]
