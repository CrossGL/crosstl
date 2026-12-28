"""Crashes the weekly fuzzing campaign found in the importers, CrossGL translator and preprocessor (``tests/conformance/fuzz``).

A campaign draws other programs every week, so a crash it does not meet again is not fixed. These issues are closed by
the pull request that fixes them.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .. import text
from ..model import LABEL, MARKER, Finding, Scan, items_marker, make_key

MILESTONE = "Production ready"
# The longest reproducer an issue shows; the shrinker keeps most far below it.
SHOWN = 12_000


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


# Fuzz signatures use public CLI names. The tracker uses coverage language names for labels and paths.
_LANGUAGES = {"opengl": "glsl", "vulkan": "spirv", "directx": "hlsl", "cgl": "crossgl"}


def _language(route: str) -> str:
    return _LANGUAGES.get(route, route)


def _backend(signature: str, importer: str) -> str:
    """A signature is importer[->backend]|status[|detail]. Older importer-only entries imply cgl."""
    source, _, backend = signature.partition("|")[0].partition("->")
    if source == importer and _language(backend) in text.GENERATORS:
        return backend
    return "cgl"


def _reproduce(summary: dict, signature: str, importer: str, backend: str) -> list[str]:
    """Only known routes and a file suffix from the artifact can appear in a shell command."""
    language = _language(importer)
    known = language in text.IMPORTERS or importer in ("cgl", "preprocessor")
    lines = ["### Reproduce", ""]
    if known and importer != "preprocessor":
        name = (summary.get("new") or {}).get(signature, "")
        suffix = Path(name).suffix
        if re.fullmatch(r"\.[a-zA-Z0-9]+", suffix):
            lines += [
                f"Save the reproducer as `input{suffix}` and run the failing translation.",
                "",
                "```bash",
                f"python -m crosstl translate input{suffix} --source-backend {importer} --backend {backend} --output -",
                "```",
                "",
            ]
    route = f" --backends {backend}" if backend != "cgl" else ""
    return [
        *lines,
        "To repeat the campaign with the same seed, run",
        "",
        "```bash",
        f"python -m tests.conformance.fuzz --importers {importer if known else 'all'}"
        f" --seconds 300 --seed {int(summary.get('seed') or 0)}{route} --output fuzz-out",
        "```",
    ]


def scan(summary: dict, inputs: dict[str, str], repository: str) -> list[Scan]:
    findings = []
    for signature, program in sorted(inputs.items()):
        importer = _importer(summary, signature)
        backend = _backend(signature, importer)
        source, target = _language(importer), _language(backend)
        inputs_known = source in text.IMPORTERS
        outputs_known = target in text.GENERATORS
        key = make_key("fuzz", text.digest(signature))
        subject = f"{text.name(source)} importer" if inputs_known else "CrossTL"
        labels = [text.backend_label(source)] if inputs_known else []
        where = text.paths(importers=[source] if inputs_known else ())
        if importer == "preprocessor":
            subject = "Preprocessor"
            where.append("- Preprocessor in `crosstl/translator/preprocessor`")
        if importer == "cgl":
            subject = "CrossGL translator"
            labels.append("backend:crossgl")
            where.append("- CrossGL language and type checks in `crosstl/translator`")
        if outputs_known:
            subject += f" targeting {text.name(target)}"
            labels.append(text.backend_label(target))
            where += text.paths(generators=[target])
        filename = Path((summary.get("new") or {}).get(signature, "")).name
        note = []
        if filename:
            prefix = "Only the beginning is shown. " if len(program) > SHOWN else ""
            note = [
                "",
                f"{prefix}The full input is {text.code('findings/' + filename)} in the `fuzz-findings` artifact.",
            ]
        findings.append(
            Finding(
                key,
                text.short(f"{subject} crashes: {signature}"),
                text.body(
                    [MARKER.format(key), items_marker([signature])],
                    [
                        [
                            "The weekly fuzzing campaign found an input that makes CrossTL fail without a typed"
                            " diagnostic. Invalid inputs should produce an actionable error.",
                        ],
                        [text.fence(signature)],
                        [
                            "### Program",
                            "",
                            "```text",
                            program[:SHOWN].replace("```", "'''").rstrip()
                            or "The reproducer was not uploaded.",
                            "```",
                            *note,
                        ],
                        _reproduce(summary, signature, importer, backend),
                        [
                            "### Where to look",
                            "",
                            *where,
                            "- Earlier fixes in `tests/test_backend/test_importer_fuzz_findings.py`",
                        ],
                        [
                            "### Done when",
                            "",
                            "The input is accepted or raises a typed diagnostic and a regression test covers the failure.",
                        ],
                    ],
                    repository,
                    "a pull request that fixes it is merged",
                ),
                (
                    LABEL,
                    "bug",
                    "fuzz",
                    *dict.fromkeys(labels),
                    "direction:output" if outputs_known else "direction:input",
                    "area:codegen" if outputs_known else "area:frontend",
                    "priority:high",
                    "effort:small",
                    "help wanted",
                    "good first issue",
                ),
                parent="epic/quality",
                milestone=MILESTONE,
                # A worker timeout has no translator exception or raising site.
                direct_evidence=bool(
                    program.strip()
                    and re.fullmatch(
                        r"[a-z0-9]+(?:->[a-z0-9]+)?[|]crash[|]\w+[|]crosstl/[\w./-]+\.py:[\w<>]+",
                        signature,
                    )
                ),
            )
        )
    return [Scan("fuzz", findings)]
