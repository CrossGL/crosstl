"""Padding for the structures of kernel buffers whose declared alignment moves their members or their end.

``struct __align__(16) Node { float3 lo; float hi; float w; }`` takes 32 bytes in CUDA, HIP and OpenCL C, twelve of
which hold nothing. CrossGL has no alignment of a structure, and without those bytes every element after the first would
be read from the wrong place. :func:`pad_aligned_records` writes them as members, ``u32 cgl_padding_0``, so that the
layouts of :mod:`.buffer_layout_import` compare the structure like any other.

Padding after the last member keeps the meaning of ``Node{lo, hi}``, whose missing members are zero. Padding between
members does not, so it is written only in a program without lists of values and calls that construct the structure;
elsewhere the buffer stays refused. So does one whose gap is not a number of whole words.
"""

from __future__ import annotations

import re

__all__ = ["pad_aligned_records"]

_WORD = 4
# A brace with something behind it on its line: a list of values, not the start of a block.
_VALUE_LIST = re.compile(r"\{[ \t]*[^\s}]")


def pad_aligned_records(planner, elements, members, output):
    """Insert the padding that the structures in ``elements``, CrossGL type texts, need, in ``planner`` and ``output``.

    ``members`` holds ``(structure name, member type, output index)`` of each member line, in order.
    """
    lines = {}
    for name, _member_type, index in members:
        lines.setdefault(name, []).append(index)
    aligned = {}
    for text in elements:
        for name in reversed(planner.structure_names(text)):
            if name in aligned:
                continue
            aligned[name] = planner.declares_alignment(name) or any(
                aligned.get(inner) for inner in planner.structure_names(name)[1:]
            )
            if aligned[name]:
                _pad(planner, name, lines.get(name, []), output)


def _pad(planner, name, lines, output):
    struct = planner.structs[name]
    if struct.union or struct.unmodelled or len(lines) != len(struct.members):
        return
    gaps = planner.alignment_gaps(name)
    if not gaps or any(gap % _WORD for gap in gaps.values()):
        return
    if any(index < len(lines) for index in gaps) and _constructs(output, name):
        return
    taken = {member[1] for member in struct.members}
    padded, count = [], 0
    for index in range(len(lines) + 1):
        declared = []
        words = gaps.get(index, 0) // _WORD
        for text in ["u32"] * words if words < _WORD else [f"array<u32, {words}>"]:
            while f"cgl_padding_{count}" in taken:
                count += 1
            declared.append((text, f"cgl_padding_{count}"))
            count += 1
        padded += declared
        if index < len(lines):
            padded.append(struct.members[index])
        if not declared:
            continue
        line = lines[min(index, len(lines) - 1)]
        text = output[line]
        indent = text[: len(text) - len(text.lstrip())]
        rows = [f"{indent}{kind} {member};" for kind, member in declared]
        # The other lines keep their numbers, by which the importer marks them later.
        output[line] = "\n".join([*rows, text] if index < len(lines) else [text, *rows])
    struct.members = tuple(padded)


def _constructs(output, name):
    call = re.compile(rf"\b{re.escape(name)}\s*\(")
    return any(_VALUE_LIST.search(line) or call.search(line) for line in output)
