"""Observe pre-projection geometry positions without changing any shader operation."""

from __future__ import annotations

import struct
from dataclasses import replace

from . import validators


def _instruction(opcode, *operands):
    count = 1 + len(operands)
    return struct.pack(f"<{count}I", (count << 16) | opcode, *operands)


def _decorate(data, entry, output, block, extra=""):
    """Add feedback declarations to an already validated geometry binary.

    The IDs come from its checked, numeric disassembly. Insert only at
    instruction boundaries, leaving the header, IDs and code byte-for-byte
    intact. A standalone Position has its own offset. For gl_PerVertex only
    member zero participates in capture. A second stream adds three binding declarations.
    """
    if len(data) < 20 or len(data) % 4 or data[:4] != b"\x03\x02#\x07":
        raise ValueError("Expected little-endian SPIR-V")
    entry_id, position = int(entry[1:]), int(output[1:])
    mode = annotations = None
    i = 20
    while i < len(data):
        opcode, count = struct.unpack_from("<HH", data, i)
        if not count or i + 4 * count > len(data):
            raise ValueError("Invalid SPIR-V instruction length")
        if opcode == 16 and mode is None:  # OpExecutionMode
            mode = i
        if opcode in (71, 72) and annotations is None:  # OpDecorate or OpMemberDecorate
            annotations = i
        i += 4 * count
    if mode is None or annotations is None or mode >= annotations:
        raise ValueError("Expected geometry modes followed by annotations")
    offset = (
        _instruction(72, int(block[1:]), 0, 35, 0)  # OpMemberDecorate Offset
        if block
        else _instruction(71, position, 35, 0)  # OpDecorate Offset
    )
    binding = b""
    if extra:
        stream = int(extra[1:])
        binding = (
            _instruction(71, stream, 36, 1)  # XfbBuffer
            + _instruction(71, stream, 37, 16)  # XfbStride
            + _instruction(71, stream, 35, 0)  # Offset
        )
    return b"".join(
        (
            data[:20],
            _instruction(17, 53),  # OpCapability TransformFeedback
            data[20:mode],
            _instruction(16, entry_id, 11),  # OpExecutionMode Xfb
            data[mode:annotations],
            binding,
            _instruction(71, position, 36, 0),  # OpDecorate XfbBuffer
            _instruction(71, position, 37, 16),  # OpDecorate XfbStride
            offset,
            data[annotations:],
        )
    )


def capture(module):
    """Validate the capture copy for the same Vulkan target as the original."""
    label = "Stream" if len(module.position) == 5 else "Strip"
    command = validators.command("spirv-val")
    if not command or not module.position:
        return None, f"{label} capture needs spirv-val and a checked position output"
    entry, output, block, *extra, environment = module.position
    path = module.binary.with_suffix(".feedback.spv")
    try:
        data = _decorate(module.binary.read_bytes(), entry, output, block, *extra)
    except ValueError as error:
        return None, str(error)
    path.write_bytes(data)
    verdict = validators.run(
        [*command, "--target-env", environment, path], str(path.parent)
    )
    if not verdict.accepted:
        return None, f"{label} capture validation failed: " + verdict.log
    return replace(module, binary=path), ""
