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
_RUST = {
    "atomic_and": ("atomicAnd", "uint"),
    "atomic_compare_exchange": ("atomicCompSwap", "uint"),
    "atomic_exchange": ("atomicExchange", "uint"),
    "atomic_i_add": ("atomicAdd", "uint"),
    "atomic_i_sub": ("atomicSub", "uint"),
    "atomic_or": ("atomicOr", "uint"),
    "atomic_s_max": ("atomicMax", "int"),
    "atomic_s_min": ("atomicMin", "int"),
    "atomic_u_max": ("atomicMax", "uint"),
    "atomic_u_min": ("atomicMin", "uint"),
    "atomic_xor": ("atomicXor", "uint"),
}
_RUST_EXPRESSIONS = {
    "atomicCompSwap": "atomicCompSwap({0}, {2}, {1})",
    "atomicSub": "atomicAdd({0}, -{1})",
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
    if feature.language == "rust":
        operation = _RUST.get(feature.name)
        if not operation or feature.group != "arch":
            return False
        name, scalar = operation
        semantics = ", { Semantics::NONE.bits() }" * (
            2 if name == "atomicCompSwap" else 1
        )
        spelling = (
            f"unsafe {feature.name}::<_, "
            + "{ Scope::Subgroup as u32 }"
            + semantics
            + ">"
        )
        return (
            feature.spelling == spelling
            and feature.crossgl == _RUST_EXPRESSIONS.get(name, name)
            and feature.signature == _returned_signature(name, scalar)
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
        if dialect.language == "rust":
            stores = [dialect.declare(word, "original", call)]
            if baseline:
                # Retain both slice bounds checks. Otherwise rust-gpu credits
                # their index arithmetic and comparison to the atomic operation.
                stores.append(f"outp[i] = {arguments[-1]};")
            stores.append(f"outp[i + {THREADS}] = !original;")
            return word, stores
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


def _word_buffers(feature, dtype, inputs, threads, words, unwritten):
    import numpy as np

    initial = np.full(threads * words, unwritten, dtype=np.uint32)
    name = _RUST[feature.name][0] if feature.language == "rust" else feature.crossgl
    value_first = feature.name == "atomic_compare_exchange"
    old = initial[:threads]
    seed(old, unwritten)
    if value_first:
        # Rust passes the desired value first. Move the matching fill word
        # to a lane whose *second* operand is the fill word instead.
        old[:] = np.roll(old, -1)
    expected = initial.copy()
    expected[threads : 2 * threads] = ~old
    operand = inputs[:threads]
    if name == "atomicCompSwap":
        compare, desired = operand, inputs[1 : threads + 1]
        if value_first:
            compare, desired = desired, compare
        expected[:threads] = np.where(old == compare, desired, old)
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
        return _word_buffers(feature, dtype, inputs, threads, words, unwritten)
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
