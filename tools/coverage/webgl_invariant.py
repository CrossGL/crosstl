"""Verify the position guarantee in the ANGLE module or the translated GL vertex tree."""

import re
import struct
import subprocess

from . import validators


def _member(assembly: str) -> bool | None:
    """Match the position member in ANGLE's live vertex output block."""
    entries = re.findall(
        r'^\s*OpEntryPoint Vertex %\d+ "main" (.+)$', assembly, re.MULTILINE
    )
    positions = re.findall(
        r"^\s*OpMemberDecorate (%\d+) (\d+) BuiltIn Position\s*$",
        assembly,
        re.MULTILINE,
    )
    if len(entries) != 1 or len(positions) != 1 or "OpDecorationGroup" in assembly:
        return None
    block, member = positions[0]
    pointers = re.findall(
        rf"^\s*(%\d+) = OpTypePointer Output {block}\b", assembly, re.MULTILINE
    )
    if len(pointers) != 1:
        return None
    outputs = re.findall(
        rf"^\s*(%\d+) = OpVariable {pointers[0]} Output\b", assembly, re.MULTILINE
    )
    if len(outputs) != 1 or outputs[0] not in entries[0].split():
        return None
    return bool(
        re.search(
            rf"^\s*OpMemberDecorate {block} {member} Invariant\s*$",
            assembly,
            re.MULTILINE,
        )
    )


def position(text: str | None) -> bool | None:
    """None means the compiled module or its position binding was unavailable."""
    if not isinstance(text, str):
        return None
    magic = "0x07230203,"
    start = text.find(magic)
    disassembler = validators.command("spirv-dis")
    if start < 0 or not disassembler:
        return None
    # WEBGL_debug_shaders on the Vulkan renderer reports comma-separated
    # hex words. Preserve that binary exactly, including its header.
    tokens = text[start:].strip().removesuffix(",").split(",")
    if not all(re.fullmatch(r"0x[0-9a-fA-F]{8}", token.strip()) for token in tokens):
        return None
    binary = struct.pack(f"<{len(tokens)}I", *(int(t, 16) for t in tokens))
    try:
        proc = subprocess.run(
            [*disassembler, "--raw-id", "-"],
            input=binary,
            capture_output=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode:
        return None
    return _member(proc.stdout.decode("utf-8", errors="replace"))


def profiles(row):
    """The browser must consume the original ESSL 300 shader, with no profile changes on Mesa."""
    from .webgl_pair_draw import _version

    return (
        row.into in ("gles", "glsl")
        and len(row.sources) == 2
        and all(isinstance(s, str) for s in row.sources)
        and row.sources[0].startswith("#version 300 es\n")
        and row.sources[1].startswith(_version(row.into == "gles", row.feature.name))
    )


def translated_position(row) -> bool | None:
    """Check the exact GL source submitted to Mesa after receiving complete transform feedback."""
    from . import gles_qualifiers

    if not profiles(row):
        return None
    source = row.sources[1]
    # A driver-specific macro or pragma could give glslang a different program.
    if any(
        "#" in line and not re.fullmatch(r"\s*#\s*(?:if\s+[01]|else|endif)\s*", line)
        for line in source.splitlines()[1:]
    ):
        return None
    try:
        tree = gles_qualifiers.intermediate_tree(source, "vert")
    except RuntimeError:
        return None
    # Only the assignment to the Position builtin in this straight-line entry
    # establishes the guarantee. Ignore qualifiers on other outputs or in helpers.
    body, end, interface = tree.partition("\n0:?   Linker Objects\n")
    if not end or "'position'" not in interface or tree.count("Shader version:") != 1:
        return None
    functions = re.split(r"(?m)^\d+:\d+  Function Definition: ", body)
    mains = [f for f in functions[1:] if f.startswith("main( ( global void)\n")]
    if len(mains) != 1:
        return None
    if row.into == "gles":
        field = "'gl_Position'"
        precision = "highp "
    else:
        field = "gl_Position: direct index for structure"
        precision = ""
    vector = precision + "4-component vector of float"
    positions = re.findall(
        rf"(?m)^\d+:\d+      move second child to first child \( temp {vector}\)\n"
        rf"\d+:\d+        {field} \( (invariant )?gl_Position {vector} Position\)$",
        mains[0],
    )
    return bool(positions[0]) if len(positions) == 1 else None
