"""Verify the position decoration in the vertex program actually compiled by ANGLE."""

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
