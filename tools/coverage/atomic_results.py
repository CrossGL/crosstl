"""Observe the original word separately from the result of an atomic update."""

from __future__ import annotations

from .model import VOID, Param, Signature, Type

_SPIRV = {
    "OpAtomicAnd": ("atomicAnd", "uint"),
    "OpAtomicCompareExchange": ("atomicCompSwap", "uint"),
    "OpAtomicExchange": ("atomicExchange", "uint"),
    "OpAtomicIAdd": ("atomicAdd", "uint"),
    "OpAtomicOr": ("atomicOr", "uint"),
    "OpAtomicSMax": ("atomicMax", "int"),
    "OpAtomicSMin": ("atomicMin", "int"),
    "OpAtomicUMax": ("atomicMax", "uint"),
    "OpAtomicUMin": ("atomicMin", "uint"),
    "OpAtomicXor": ("atomicXor", "uint"),
}
_OVERLOADS = {
    ("hlsl", "InterlockedCompareExchange"): "uint",
    ("hlsl", "InterlockedCompareExchangeFloatBitwise"): "float",
    ("hlsl", "InterlockedExchange"): "float",
    ("slang", "InterlockedCompareExchange"): "int",
}
_UPDATES = {
    "atomicAdd",
    "atomicAnd",
    "atomicExchange",
    "atomicMax",
    "atomicMin",
    "atomicOr",
    "atomicXor",
}
UNSIGNED = _UPDATES | {"atomicCompSwap"}
_RETURNED = {
    "glsl": ("atomic-memory-functions", "uint", UNSIGNED),
    "gles": ("atomic-memory-functions", "uint", UNSIGNED),
    "wgsl": ("atomics", "int", _UPDATES | {"atomicLoad", "atomicSub"}),
}


def _returned_signature(name, scalar):
    word = Type(scalar)
    inputs = {"atomicCompSwap": 2, "atomicLoad": 0}.get(name, 1)
    return Signature(word, (Param(word, "inout"),) + (Param(word),) * inputs)


def accepts(feature, *, building=False):
    if (
        feature.category != "function"
        or feature.stage != "compute"
        or feature.counterpart
        or feature.extension
        or feature.target
    ):
        return False
    # The input generator changes the language of the core instruction to
    # GLSL only while building the module that glslang will compile.
    if feature.language == "spirv" or (
        building and feature.language == "glsl" and feature.group == "core-atomic"
    ):
        operation = _SPIRV.get(feature.name)
        return (
            operation is not None
            and feature.group == "core-atomic"
            and feature.spelling == feature.crossgl == operation[0]
            and feature.signature == _returned_signature(*operation)
        )
    if feature.name != feature.crossgl or feature.spelling:
        return False
    if feature.language in _RETURNED:
        group, scalar, names = _RETURNED[feature.language]
        return (
            feature.group == group
            and feature.name in names
            and feature.signature == _returned_signature(feature.name, scalar)
        )
    scalar = _OVERLOADS.get((feature.language, feature.name))
    if not scalar or feature.group != (
        "intrinsics" if feature.language == "hlsl" else "hlsl"
    ):
        return False
    word = Type(scalar)
    inputs = 1 if feature.name == "InterlockedExchange" else 2
    return feature.signature == Signature(
        VOID,
        (Param(word, "inout"),) + (Param(word),) * inputs + (Param(word, "out"),),
    )


def stores(dialect, arguments, signature, call, baseline, *, source):
    """Keep the old word distinct from an untouched slot without changing the atomic."""
    from .execution import THREADS

    word = signature.params[0].type
    slot = f"outp[i + {THREADS}u]"
    if signature.result != VOID:
        # Only WGSL's signed overloads require atomic stores. CrossGL spells
        # the same operation without taking the address of its first argument.
        if baseline:
            call = arguments[1] if len(arguments) > 1 else "0"
        address = "&" if dialect.language == "wgsl" else ""
        return word, [
            dialect.declare(word, "original", call),
            (
                f"atomicStore({address}{slot}, ~original);"
                if source == "wgsl"
                else f"{slot} = ~original;"
            ),
        ]
    # Every original value is the fill word. Negation toggles the sign of
    # that finite float. Complementing an integer also distinguishes a lost store.
    op = "-" if word.scalar == "float" else "~"
    original = arguments[1] if baseline else arguments[-1]
    return word, [
        dialect.keep(True) if baseline else dialect.statement(call),
        f"{slot} = {op}{original};",
    ]


def seed(old, unwritten):
    """Seed distinct destinations so a constant return or a wrong lane cannot pass."""
    import numpy as np

    old[:] = np.arange(len(old), dtype=np.uint32)
    old[1::2] = ~old[1::2]
    # Match the first comparison operand while keeping distinct later destinations.
    old[0] = unwritten


def _word_buffers(name, dtype, inputs, threads, words, unwritten):
    import numpy as np

    initial = np.full(threads * words, unwritten, dtype=np.uint32)
    old = initial[:threads]
    seed(old, unwritten)
    expected = initial.copy()
    expected[threads : 2 * threads] = ~old
    operand = inputs[:threads]
    if name == "atomicCompSwap":
        expected[:threads] = np.where(old == operand, inputs[1 : threads + 1], old)
    elif name == "atomicExchange":
        expected[:threads] = operand
    elif name in ("atomicMin", "atomicMax"):
        compare = np.minimum if name == "atomicMin" else np.maximum
        expected[:threads] = compare(old.view(dtype), operand.view(dtype)).view(
            np.uint32
        )
    elif name != "atomicLoad":
        op = {
            "atomicAdd": np.add,
            "atomicSub": np.subtract,
            "atomicAnd": np.bitwise_and,
            "atomicOr": np.bitwise_or,
            "atomicXor": np.bitwise_xor,
        }[name]
        expected[:threads] = op(old, operand)
    return initial, expected


def prepare(feature, names, data, threads, words, unwritten):
    """Initial contents (None for the default fill), then the required output words."""
    import numpy as np

    scalar = feature.signature.params[0].type.scalar
    if feature.name == "atomicLoad":
        # A call without operands still declares the generic unused float binding.
        scalar = "float"
    buffer, dtype = {
        "uint": ("uin", np.uint32),
        "int": ("iin", np.int32),
        "float": ("fin", np.float32),
    }[scalar]
    if (
        names != (buffer,)
        or len(data) != 1
        or data[0].dtype != dtype
        or data[0].ndim != 1
        or len(data[0]) < threads + 1
    ):
        return None, None
    inputs = data[0].view(np.uint32)
    if feature.signature.result != VOID:
        return _word_buffers(feature.crossgl, dtype, inputs, threads, words, unwritten)
    expected = np.full(threads * words, unwritten, dtype=np.uint32)
    if feature.name == "InterlockedExchange":
        expected[:threads] = inputs[:threads]
    else:
        expected[:threads] = np.where(
            inputs[:threads] == unwritten, inputs[1 : threads + 1], unwritten
        )
    mask = 0x80000000 if scalar == "float" else 0xFFFFFFFF
    expected[threads : 2 * threads] = unwritten ^ mask
    return None, expected


def check_native(expected, output, threads, kind="interlocked"):
    import numpy as np

    if output.shape != expected.shape or output.dtype != expected.dtype:
        return False, {"reason": f"incomplete native {kind} readback"}
    wrong = np.flatnonzero(expected != output)
    if not len(wrong):
        return True, {}
    i = int(wrong[0])
    role = ("updated word", "original word", "guard")[min(i // threads, 2)]
    return False, {
        "reason": (
            f"native {kind} {role} at {i} is {int(output[i]):#010x}, "
            f"expected {int(expected[i]):#010x}"
        )
    }
