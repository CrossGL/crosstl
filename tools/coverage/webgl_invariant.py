"""Verify the position guarantee in the ANGLE module or the GL vertex tree."""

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


def translated_position(row) -> bool | None:
    """Check the exact GL source submitted to Mesa after receiving complete transform feedback."""
    from .webgl_pair_draw import profiles

    return _mesa_position(row.sources[1]) if profiles(row) else None


def native_position(row) -> bool | None:
    """The original ES 3.20 shader uses the highp member of gl_PerVertex."""
    from . import webgl_from_gles

    return _mesa_position(row.sources[0]) if webgl_from_gles.accepts(row) else None


def _mesa_position(source: str) -> bool | None:
    from . import gles_qualifiers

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
    # ES 3.00 has a standalone output. ES 3.20 uses a block like
    # desktop GL, but preserves the highp precision qualifier.
    field = (
        "'gl_Position'"
        if source.startswith("#version 300 es\n")
        else "gl_Position: direct index for structure"
    )
    precision = (
        "highp "
        if source.startswith(("#version 300 es\n", "#version 320 es\n"))
        else ""
    )
    vector = precision + "4-component vector of float"
    positions = re.findall(
        rf"(?m)^\d+:\d+      move second child to first child \( temp {vector}\)\n"
        rf"\d+:\d+        {field} \( (invariant )?gl_Position {vector} Position\)$",
        mains[0],
    )
    return bool(positions[0]) if len(positions) == 1 else None
