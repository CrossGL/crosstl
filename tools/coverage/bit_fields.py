"""Independent word checks for the generated bit-field compute probes."""

from __future__ import annotations

from .model import Param, Signature, Type

GLES = {"bitfieldExtract": "extract", "bitfieldInsert": "insert"}
_PROBES = {
    ("glsl", "integer-functions"): GLES,
    ("gles", "integer-functions"): GLES,
    ("slang", "core"): GLES,
    ("wgsl", "builtin functions"): {"extractBits": "extract", "insertBits": "insert"},
    ("spirv", "core-bit"): {
        "OpBitFieldInsert": "insert",
        "OpBitFieldSExtract": "extract",
        "OpBitFieldUExtract": "extract",
    },
}
NAMES = frozenset(name for group in _PROBES.values() for name in group)
_VALUES = (
    0x80000000,
    0x7FFFFFFF,
    0x89ABCDEF,
    0x01234567,
    0xFEDCBA98,
    0x55555555,
    0xAAAAAAAA,
    0xFFFFFFFF,
    0,
)


def accepts(feature):
    """Check the operand order and which operand the probe supplies as a constant."""
    operation = _PROBES.get((feature.language, feature.group), {}).get(feature.name)
    if not operation:
        return False
    crossgl = "bitfieldInsert" if operation == "insert" else "bitfieldExtract"
    scalar = "uint" if feature.name == "OpBitFieldUExtract" else "int"
    value = Type(scalar, () if feature.language == "slang" else (3,))
    operands = (Param(value),) * (2 if operation == "insert" else 1)
    if feature.language in ("slang", "wgsl"):
        field = (Param(Type("uint")),) * 2
    else:
        field = (Param(Type("int"), "const"), Param(Type("int")))
    return (
        feature.category == "function"
        and feature.stage == "compute"
        and feature.crossgl == crossgl
        and feature.spelling == (crossgl if feature.language == "spirv" else "")
        and not (feature.counterpart or feature.target or feature.extension)
        and feature.signature == Signature(value, operands + field)
    )


def prepare(feature, names, data, threads, words, unwritten):
    if not accepts(feature):
        return None
    return _seed(
        names,
        data,
        threads,
        words,
        unwritten,
        insert=feature.crossgl == "bitfieldInsert",
        dynamic=feature.language in ("slang", "wgsl"),
        unsigned=feature.name == "OpBitFieldUExtract",
        width=1 if feature.language == "slang" else 3,
    )


def es_words(name, inputs, threads, unwritten):
    return _seed(
        ("iin",),
        (inputs,),
        threads,
        4,
        unwritten,
        insert=GLES[name] == "insert",
        dynamic=False,
        unsigned=False,
        width=3,
    )


def _seed(names, data, threads, words, unwritten, *, insert, dynamic, unsigned, width):
    import numpy as np

    # The builder reads consecutive words for operands of the same type.
    # A constant offset consumes no word. Counts share the data buffer in
    # signed GLSL and SPIR-V, so only its leading data words can be arbitrary.
    span = width * (2 if insert else 1)
    if dynamic:
        lengths = (threads + span - 1, threads + 1)
    elif unsigned:
        lengths = (threads, threads + span - 1)
    else:
        lengths = (threads + span,)
    if names != ("iin", "uin")[: len(lengths)] or len(data) != len(names):
        return None
    for array, size, dtype in zip(data, lengths, (np.int32, np.uint32)):
        if array.dtype != dtype or array.ndim != 1 or len(array) < size:
            return None

    values = data[1 if unsigned else 0].view(np.uint32)[: threads + span - 1]
    values[:] = np.resize(np.array(_VALUES, np.uint32), len(values))
    if dynamic:
        # Each count is also the next invocation's offset. Adjacent words
        # must sum to at most 32. Only the last count can safely reach 32.
        offsets = data[1][: threads + 1]
        offsets[:] = np.resize(
            [31, 1, 0, 16, 16, 0, 1, 31, 0, 0, 8, 24, 0], len(offsets)
        )
        offsets[-2:] = (0, 32)
        counts = offsets[1:]
    else:
        start = 0 if unsigned else span
        counts = data[0][start : start + threads]
        counts[:] = np.resize([32, 31, 1, 0, 2, 5, 7, 8, 16, 24], threads)

    expected = np.full(threads * words, unwritten, np.uint32)
    stride = 4 if width == 3 else 1
    for i in range(threads):
        offset = int(offsets[i]) if dynamic else 0
        count = int(counts[i])
        mask = (1 << count) - 1
        for lane in range(width):
            base = int(values[i + lane])
            if insert:
                field = int(values[i + lane + width]) & mask
                result = (base & ~(mask << offset)) | (field << offset)
            else:
                result = (base >> offset) & mask
                if not unsigned and count and result & (1 << (count - 1)):
                    result -= 1 << count
            expected[i * stride + lane] = result & 0xFFFFFFFF
    return expected
