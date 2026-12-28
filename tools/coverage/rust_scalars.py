"""Matched storage layouts for Rust scalar and vector operations."""

from __future__ import annotations

from .dialect import Dialect
from .model import VOID, Feature, Param, Signature, Type

_FLOAT = Type("float")
_WORD = Type("uint")
_UNARY_ATOMICS = frozenset({"atomic_i_increment", "atomic_i_decrement", "atomic_load"})
_UNARY_SIGNATURE = Signature(_WORD, (Param(_WORD, "inout"),))


def _constant(dialect: Dialect, name: str, baseline: bool) -> str:
    """Keep the input live without doing arithmetic on the constant.

    XOR with the input bits is reversible, including for negative zero and
    infinities. Keep the same bit casts and XOR in the semantic baseline.
    """
    buffers = [(dialect.type(_FLOAT), "fin"), (dialect.type(_WORD), "outp")]
    value = "1.0" if baseline else dialect.call(name, [])
    bits = "{}.to_bits()" if dialect.language == "rust" else "floatBitsToUint({})"
    mask = dialect.read("fin", 0)
    body = [
        dialect.declare(_FLOAT, "r", value),
        dialect.store(f"{bits.format('r')} ^ {bits.format(mask)}"),
    ]
    return dialect.kernel(buffers, body)


def _atomic(dialect: Dialect, name: str, baseline: bool) -> str:
    """Observe the return separately from the updated word, without competing writers."""
    buffers = [(dialect.type(_WORD), "uin"), (dialect.type(_WORD), "outp")]
    index = "i * 2" if dialect.language == "rust" else "i * 2u"
    cell = f"outp[{index}]"
    old = cell if baseline else dialect.call(name, [dialect.out_argument(cell)])
    body = [
        f"{cell} = {dialect.read('uin', 0)};",
        dialect.declare(_WORD, "old", old),
        f"outp[{index} + 1] = old;",
    ]
    return dialect.kernel(buffers, body)


_SIN_COS = {
    "Float::sin_cos": (_FLOAT, "(f32, f32)"),
    "Vec3::sin_cos": (Type("float", (3,)), "(Vec3, Vec3)"),
}


def _sin_cos(
    feature: Feature, dialect: Dialect, name: str, baseline: bool
) -> tuple[str, tuple[str, ...]] | None:
    """Write sine and cosine consecutively, with no vec3 storage padding."""
    kind, returned = _SIN_COS[feature.name]
    if feature.signature != Signature(
        Type.other(returned), (Param(kind),)
    ) or feature.counterpart != Signature(
        VOID, (Param(kind), Param(kind, "out"), Param(kind, "out"))
    ):
        return None
    width = kind.shape[0] if kind.shape else 1
    parts = [dialect.read("fin", offset) for offset in range(width)]
    value = dialect.construct(kind, parts) if kind.shape else parts[0]
    body = [dialect.declare(kind, "a0", value)]
    rust = dialect.language == "rust"
    if rust:
        pair = "(a0, a0)" if baseline else dialect.call(name, ["a0"])
        body.append(f"let (a1, a2) = {pair};")
    else:
        body += [
            dialect.declare(kind, local, "a0" if baseline else "")
            for local in ("a1", "a2")
        ]
        if not baseline:
            body.append(dialect.statement(dialect.call(name, ["a0", "a1", "a2"])))
    suffix = "" if rust else "u"
    components = (".x", ".y", ".z") if kind.shape else ("",)
    values = [
        variable + component for variable in ("a1", "a2") for component in components
    ]
    for offset, value in enumerate(values):
        body.append(f"outp[i * {len(values)}{suffix} + {offset}{suffix}] = {value};")
    buffers = [(dialect.type(_FLOAT), key) for key in ("fin", "outp")]
    reads = ("float",) * width + (f"-> {kind!r}",) * 2
    return dialect.kernel(buffers, body), reads


def _elect(dialect: Dialect, name: str, baseline: bool) -> str:
    """Keep inactive invocations untouched and the same mask in the baseline."""
    from . import execution, lanes

    integer = Type("int")
    buffers = [(dialect.type(integer), key) for key in ("iin", "outp")]
    value = "word == 0" if baseline else dialect.call(name, [])
    body = [
        dialect.declare(integer, "word", dialect.read("iin", 0)),
        dialect.declare(Type("bool"), "elected", value),
        dialect.store(f"word ^ ({dialect.to_int('elected')})"),
    ]
    return dialect.kernel(
        buffers, dialect.active(body, lanes.SKIPPED), lanes=execution.THREADS
    )


def kernel(
    feature: Feature, dialect: Dialect, name: str, baseline: bool
) -> tuple[str, tuple[str, ...]] | None:
    if dialect.language not in ("rust", "crossgl"):
        return None
    if feature.name in _SIN_COS:
        return _sin_cos(feature, dialect, name, baseline)
    if feature.counterpart:
        return None
    if feature.name == "subgroup_elect" and feature.signature == Signature(
        Type("bool"), ()
    ):
        return _elect(dialect, name, baseline), ("int", f"-> {Type('int')!r}")
    if feature.name.startswith("Float::") and feature.signature == Signature(
        _FLOAT, ()
    ):
        return _constant(dialect, name, baseline), ("float", f"-> {_WORD!r}")
    if feature.name in _UNARY_ATOMICS and feature.signature == _UNARY_SIGNATURE:
        reads = ("uint", f"-> atomic {_WORD!r}", f"-> {_WORD!r}")
        return _atomic(dialect, name, baseline), reads
    return None
