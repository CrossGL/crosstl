"""Catch generated libraries that compile but cannot run the probe's entry point.

Coverage always translates a shader, including when it imports one to CrossGL and back. A general-purpose
translator may also produce a library, so these checks belong to the probes, not to the translation API.
"""

from __future__ import annotations

import re

from . import constructs, kernel_outputs, validators

MISSING = "CrossTL dropped the probe's entry point"
EMPTY_IMPORT = "CrossTL returned an empty CrossGL import"
OUTPUT = "CrossTL no longer writes the probe's expected output"

# Ignore comments and string literals even when they quote a complete kernel. A declaration ending in a
# semicolon is not a definition. These are the qualifiers CrossTL emits, including OpenCL's two spellings.
_COMMENTS = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_IGNORED = re.compile(_COMMENTS.pattern + r'|"(?:\\.|[^"\\])*"', re.S)
_GLOBAL = re.compile(r"\b__global__\b[^;{}]*\{")
_KERNEL = re.compile(r"\b(?:__)?kernel\b[^;{}]*\{")
_COMPUTE = {"cuda": _GLOBAL, "hip": _GLOBAL, "opencl": _KERNEL}
_MAIN = re.compile(r"\bvoid\s+main\s*\(\s*(?:void)?\s*\)\s*\{")
_MOJO_FUNCTION = re.compile(r"^(?:def|fn)\s+\w+", re.M)
_MOJO_EMPTY = re.compile(
    r"^(?:def|fn) +\w+\([^\n]*\) *(?:-> *None *)?:\s*\n[ \t]+(?:pass|return)\s*\Z", re.M
)
_SLANG = re.compile(r'\[\s*shader\s*\(\s*"(\w+)"\s*\)\s*\]')
_SLANG_NAMES = {kind: stage for stage, kind in validators.SLANG_STAGES.items()}
_SLANG_NAMES["pixel"] = "fragment"
_RUST = re.compile(r"#\s*\[\s*(?:spirv_std::)?spirv\s*\(\s*(\w+)")
_SPIRV = re.compile(r"^\s*OpEntryPoint\s+(\w+)", re.M)


def _wgsl_entry(source: str, stage: str) -> bool:
    """Match a stage attribute outside WGSL's nestable block comments."""
    depth = 0
    line_comment = attribute = False
    # Only consume the first slash of a possible line comment. Within a block the second slash can
    # start a nested comment, as in "/* //* inner */ outer */".
    for match in re.finditer(r"/\*|\*/|/|[\r\n]|@|\w+", source):
        token = match[0]
        if line_comment:
            line_comment = token not in ("\n", "\r")
        elif token == "/*":
            depth += 1
        elif token == "*/":
            depth -= 1
        elif depth == 0 and token not in ("\n", "\r"):
            if token == "/" and source.startswith("//", match.start()):
                line_comment = True
            elif attribute and token == stage:
                return True
            else:
                attribute = token == "@"
    return False


def _stages(language: str, code: str) -> set[str]:
    """Recognised entry stages of a module that can compile for a different stage than the one requested.

    A Slang module may rely on the stage passed to slangc, and rust-gpu also uses spirv attributes for
    built-ins and resources. Only an explicit shader stage can prove the wrong stage was emitted.
    """
    if language == "spirv":
        return {constructs.stage_name(model) for model in _SPIRV.findall(code)}
    if language == "slang":
        return {_SLANG_NAMES.get(kind, kind) for kind in _SLANG.findall(code)}
    if language == "rust":
        names = {
            kind.removesuffix("_ext").removesuffix("_nv").replace("_", "-")
            for kind in _RUST.findall(code)
        }
        return names.intersection(validators.GLSL_STAGES)
    return set()


def empty_import(source: str) -> bool:
    """An empty import can itself translate back to a valid, empty library."""
    return not _IGNORED.sub(" ", source).strip()


def _empty_entry(language: str, code: str) -> bool:
    """Require one unambiguous function. A call to a helper can perform the write on its own."""
    if language == "mojo":
        # An undecorated top-level function with no companions or other statements.
        return bool(
            _MOJO_EMPTY.search(code)
            and "@" not in code
            and len(_MOJO_FUNCTION.findall(code)) == 1
        )
    pattern = _MAIN if language in {"glsl", "gles"} else _COMPUTE.get(language)
    return bool(
        pattern
        and (entry := pattern.search(code))
        and re.match(r"\s*(?:return\s*;\s*)?\}", code[entry.end() :])
        and not pattern.search(code, entry.end())
    )


def missing(language: str, stage: str, source: str, *, probe: str = "") -> str:
    """A diagnostic for missing code, a lost shader entry or a missing output write."""
    if language == "spirv":
        code = re.sub(r";[^\n]*", "", source)
    elif language == "mojo":
        code = re.sub(r"#[^\n]*", "", source)
    elif language == "slang":
        # Slang spells a stage as a string in [shader("...")].
        code = _COMMENTS.sub(" ", source)
    else:
        code = _IGNORED.sub(" ", source)
    if not code.strip():
        return f"{MISSING}\nThe translation contains no code."
    if language == "wgsl" and not _wgsl_entry(source, stage):
        return f"{MISSING}\nThe WGSL module has no @{stage} entry point."
    if language in {"glsl", "gles", "webgl"} and not _MAIN.search(code):
        return f"{MISSING}\nThe translation does not define void main()."
    # The Mojo compiler accepts a module of imports or types alone. GPU kernels are top-level functions.
    if language == "mojo" and not _MOJO_FUNCTION.search(code):
        return f"{MISSING}\nThe Mojo module defines no top-level function."
    stages = _stages(language, code)
    if stages and stage not in stages:
        return f"{MISSING}\nExpected {stage}. The module declares {', '.join(sorted(stages))}."
    if (
        stage == "compute"
        and language in _COMPUTE
        and not _COMPUTE[language].search(code)
    ):
        return f"{MISSING}\nThe translation defines no compute kernel."
    if stage != "compute" or not probe:
        return ""
    empty = _empty_entry(language, code)
    if not empty and not kernel_outputs.candidate(language, code):
        return ""
    original = _IGNORED.sub(" ", probe)
    if not empty and re.search(r"^\s*#(?:if\w*|else|elif|define)\b", original, re.M):
        return ""
    if language == "mojo":
        original = re.sub(r"#[^\n]*", "", original)
    if re.search(r"\boutp\[i\]\s*=(?!=)", original):
        if empty:
            return f"{OUTPUT}\nThe compute entry is empty."
        if kernel_outputs.dropped(language, code, original):
            return f"{OUTPUT}\nThe compute entry only initializes local values."
    return ""
