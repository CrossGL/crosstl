"""Catch generated libraries that compile but cannot run the probe's entry point.

Coverage always translates a shader, including when it imports one to CrossGL and back. A general-purpose
translator may also produce a library, so these checks belong to the probes, not to the translation API.
"""

from __future__ import annotations

import re

MISSING = "CrossTL dropped the probe's entry point"
EMPTY_IMPORT = "CrossTL returned an empty CrossGL import"

# Ignore comments and string literals even when they quote a complete kernel. A declaration ending in a
# semicolon is not a definition. These are the qualifiers CrossTL emits, including OpenCL's two spellings.
_IGNORED = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"', re.S)
_GLOBAL = re.compile(r"\b__global__\b[^;{}]*\{")
_KERNEL = re.compile(r"\b(?:__)?kernel\b[^;{}]*\{")
_COMPUTE = {"cuda": _GLOBAL, "hip": _GLOBAL, "opencl": _KERNEL}
_MAIN = re.compile(r"\bvoid\s+main\s*\(\s*(?:void)?\s*\)\s*\{")


def _wgsl_entry(source: str, stage: str) -> bool:
    """Match a stage attribute outside WGSL's nestable block comments."""
    depth = 0
    line_comment = attribute = False
    for match in re.finditer(r"/\*|\*/|//|[\r\n]|@|\w+", source):
        token = match[0]
        if line_comment:
            line_comment = token not in ("\n", "\r")
        elif token == "/*":
            depth += 1
        elif token == "*/":
            depth -= 1
        elif depth == 0 and token not in ("\n", "\r"):
            if token == "//":
                line_comment = True
            elif attribute and token == stage:
                return True
            else:
                attribute = token == "@"
    return False


def empty_import(source: str) -> bool:
    """An empty import can itself translate back to a valid, empty library."""
    return not _IGNORED.sub(" ", source).strip()


def missing(language: str, stage: str, source: str) -> str:
    """A diagnostic for an accepted translation with no code or no entry for the probe's stage."""
    if language == "spirv":
        code = re.sub(r";[^\n]*", "", source)
    elif language == "mojo":
        code = re.sub(r"#[^\n]*", "", source)
    else:
        code = _IGNORED.sub(" ", source)
    if not code.strip():
        return f"{MISSING}\nThe translation contains no code."
    if language == "wgsl" and not _wgsl_entry(source, stage):
        return f"{MISSING}\nThe WGSL module has no @{stage} entry point."
    if language in {"glsl", "gles", "webgl"} and not _MAIN.search(code):
        return f"{MISSING}\nThe translation does not define void main()."
    if (
        stage == "compute"
        and language in _COMPUTE
        and not _COMPUTE[language].search(code)
    ):
        return f"{MISSING}\nThe translation defines no compute kernel."
    return ""
