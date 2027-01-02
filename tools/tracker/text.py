"""Wording and code pointers shared by the issue bodies."""

from __future__ import annotations

import builtins
import hashlib
import re
from collections.abc import Iterable

from tools.coverage import chart

TITLE_LIMIT = 120
BODY_LIMIT = 60_000
DETAIL_LIMIT = 1_500
# How many affected features or programs one issue lists.
LISTED = 60

# Where each language is read (its importer and tests) and written (its generator and tests). A test checks that
# every path exists.
IMPORTERS = {
    "cuda": ("crosstl/backend/CUDA", "tests/test_backend/test_CUDA"),
    "gles": ("crosstl/backend/GLSL", "tests/test_backend/test_GLSL"),
    "glsl": ("crosstl/backend/GLSL", "tests/test_backend/test_GLSL"),
    "hip": ("crosstl/backend/HIP", "tests/test_backend/test_HIP"),
    "hlsl": ("crosstl/backend/DirectX", "tests/test_backend/test_directx"),
    "metal": ("crosstl/backend/Metal", "tests/test_backend/test_metal"),
    "mojo": ("crosstl/backend/Mojo", "tests/test_backend/test_mojo"),
    "opencl": ("crosstl/backend/OpenCL", "tests/test_backend/test_OpenCL"),
    "rust": ("crosstl/backend/Rust", "tests/test_backend/test_rust"),
    "slang": ("crosstl/backend/slang", "tests/test_backend/test_slang"),
    "spirv": ("crosstl/backend/SPIRV", "tests/test_backend/test_SPIRV"),
    "webgl": ("crosstl/backend/GLSL", "tests/test_backend/test_GLSL"),
    "wgsl": ("crosstl/backend/WGSL", "tests/test_backend/test_WGSL"),
}
_CODEGEN = "crosstl/translator/codegen"
GENERATORS = {
    "cuda": f"{_CODEGEN}/cuda_codegen.py",
    "gles": f"{_CODEGEN}/GLSL_codegen.py",
    "glsl": f"{_CODEGEN}/GLSL_codegen.py",
    "hip": f"{_CODEGEN}/hip_codegen.py",
    "hlsl": f"{_CODEGEN}/directx_codegen.py",
    "metal": f"{_CODEGEN}/metal_codegen.py",
    "mojo": f"{_CODEGEN}/mojo_codegen.py",
    "opencl": f"{_CODEGEN}/opencl_codegen.py",
    "rust": f"{_CODEGEN}/rust_codegen.py",
    "slang": f"{_CODEGEN}/slang_codegen.py",
    "spirv": f"{_CODEGEN}/SPIRV_codegen.py",
    "webgl": f"{_CODEGEN}/webgl_codegen.py",
    "wgsl": f"{_CODEGEN}/wgsl_codegen.py",
}
GENERATOR_TESTS = "tests/test_translator/test_codegen"
# .github/labels.yml has one label for each backend; GLSL ES is written by the GLSL generator.
BACKEND_LABELS = {"gles": "backend:glsl", "essl": "backend:webgl"}
NAMES = {"essl": "GLSL ES 3.00"}


def name(language: str) -> str:
    return NAMES.get(language) or chart.name(language)


def backend_label(language: str) -> str:
    return BACKEND_LABELS.get(language, f"backend:{language}")


def digest(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:12]


def short(text: str, limit: int = TITLE_LIMIT) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[: limit - 1]
    # End on a whole word where that does not lose much.
    space = cut.rfind(" ")
    return (cut[:space] if space > limit * 0.7 else cut).rstrip(" ,;:([") + "…"


def fence(text: str) -> str:
    text = text.strip()
    if len(text) > DETAIL_LIMIT:
        text = text[: DETAIL_LIMIT - 1].rstrip() + "…"
    return "```text\n" + text.replace("```", "'''") + "\n```"


def code(text: str) -> str:
    """``text`` as inline code. A diagnostic can hold an ``@name``, which outside code would notify that user."""
    return "`" + " ".join(text.split()).replace("`", "'") + "`"


def names(values: Iterable[str]) -> str:
    """``a``, ``a and b`` or ``a, b and c``."""
    values = list(values)
    if len(values) < 2:
        return "".join(values)
    return f"{', '.join(values[:-1])} and {values[-1]}"


def count(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"


def bullets(lines: Iterable[str], limit: int = LISTED) -> list[str]:
    lines = list(lines)
    shown = [f"- {line}" for line in lines[:limit]]
    if len(lines) > limit:
        shown.append(f"- and {len(lines) - limit} more")
    return shown


def paths(importers: Iterable[str] = (), generators: Iterable[str] = ()) -> list[str]:
    """Where to look, as list items."""
    found = []
    for language in importers:
        source, tests = IMPORTERS[language]
        found.append(f"{name(language)} importer: `{source}`, tests in `{tests}`")
    for language in generators:
        found.append(
            f"{name(language)} generator: `{GENERATORS[language]}`, tests in `{GENERATOR_TESTS}`"
        )
    return [f"- {line}" for line in dict.fromkeys(found)]


# The start of a CrossTL diagnostic, ``project.translate.x: ErrorClass: ``, and its end, ``(target x) [code]``.
_HEAD = re.compile(
    r"^(?:after the round trip: )?(?:[a-z][\w-]*(?:\.[\w-]+)+: )?(?:\w+(?:Error|Refused|Refusal|Exception): )?"
)
# A checker's position and severity: ``probe.mojo:15:42: error: ``, ``ERROR: 0:12: `` or ``error[E0277]: ``.
_PLACE = re.compile(
    r"^(?:ERROR:\s*)?(?:\S*\bprobe\.\w+[(:])?[\d:,)]*\s*(?:(?:fatal )?error(?:\[\w+\])?:\s*)?",
    re.IGNORECASE,
)
_REPEATED = re.compile(r"^[a-z][\w-]*(?:\.[\w-]+)+: ")
_CODE = re.compile(r"\s*\[[a-z][\w-]*(?:\.[\w-]+)+\]\s*$")
_TARGET = re.compile(r"\s*\(target [\w-]+\)")
_CONSTRUCTS = re.compile(
    r"\bcannot (?:lower|represent) (?:\d+|N) (?:[A-Z]\w+ )?constructs?: "
)
DIAGNOSTIC_CODE = re.compile(r"\b[a-z][a-z_-]*(?:\.[a-z][\w-]*)+\b")


def message(text: str) -> str:
    """A diagnostic's own words: without its code, exception class and target, and the first of the constructs it
    lists."""
    text = (text or "").strip()
    line = text.splitlines()[0] if text else ""
    line = _REPEATED.sub("", _HEAD.sub("", line, count=1), count=1)
    line = _TARGET.sub("", _CODE.sub("", line)).strip()
    found = _CONSTRUCTS.search(line)
    if found:
        line = line[found.end() :].split("; ")[0]
    return _PLACE.sub("", line, count=1).strip()


_QUOTED = re.compile(r"(?<!\w)'[^']*'(?!\w)|`[^`]*`|(?<!\w)\"[^\"]*\"(?!\w)")
_CALLED = re.compile(r"\b\w*[_\d]\w*(?=\()")
_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)*(?!\w)")
# ``the unsized resource array textures``: a name of the program that the diagnostic does not quote.
_BARE = re.compile(
    r"\b(resource array|indexed in|variable|struct|for member|constructor)"
    r" (?!of\b|to\b|is\b|has\b|in\b|and\b|that\b|with\b|requires\b)([A-Za-z_]\w*)"
)


def pattern(line: str) -> str:
    """:func:`message` with the names and numbers of one program taken out, so programs that fail alike share it."""
    line = _QUOTED.sub("<name>", line)
    line = _CALLED.sub("<name>", line)
    line = _BARE.sub(lambda m: f"{m.group(1)} <name>", line)
    return _NUMBER.sub("N", line)


def exception_name(detail: str) -> str:
    """Recognise the single line runner.translate records for a built-in exception."""
    if len(detail.splitlines()) != 1:
        return ""
    name = detail.partition(": ")[0]
    kind = getattr(builtins, name, None)
    return name if isinstance(kind, type) and issubclass(kind, Exception) else ""


def refusal_code(text: str) -> str:
    """The last part of a typed diagnostic's code, or ``untyped``."""
    found = DIAGNOSTIC_CODE.search((text or "").splitlines()[0] if text else "")
    return found.group(0).split(".", 1)[1].replace("translate.", "") if found else ""


FOOTER = (
    "Comment `/take` to have this issue assigned to you, and `/drop` to give it back. "
    "[CONTRIBUTING.md](https://github.com/{repository}/blob/main/CONTRIBUTING.md) covers setup and tests; "
    "questions are welcome here or in [Discussions](https://github.com/{repository}/discussions).\n\n"
    "_This issue is kept up to date by the [Issue tracker workflow]"
    "(https://github.com/{repository}/actions/workflows/issue-tracker.yml), which closes it once {done}. "
    "Edits to the description are overwritten; comments, assignees, priority and effort are not._"
)


def body(
    markers: list[str], sections: list[list[str]], repository: str, done: str
) -> str:
    """An issue body: hidden markers, then sections separated by blank lines, then how to claim it."""
    footer = FOOTER.format(repository=repository, done=done)
    room = BODY_LIMIT - len(footer) - sum(len(m) + 1 for m in markers)
    parts = []
    for section in sections:
        block = "\n".join(section)
        if len(block) > room:
            block = block[:room].rsplit("\n", 1)[0]
        parts.append(block)
        room -= len(block) + 2
    return "\n".join(markers) + "\n" + "\n\n".join([*parts, footer]) + "\n"
