"""Scalar rust-gpu operations with no independent storage input argument."""

from __future__ import annotations

from .dialect import Dialect
from .model import Feature, Signature, Type

_FLOAT = Type("float")
_WORD = Type("uint")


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


def kernel(
    feature: Feature, dialect: Dialect, name: str, baseline: bool
) -> tuple[str, tuple[str, ...]] | None:
    if feature.counterpart or dialect.language not in ("rust", "crossgl"):
        return None
    if feature.name.startswith("Float::") and feature.signature == Signature(
        _FLOAT, ()
    ):
        return _constant(dialect, name, baseline), ("float", f"-> {_WORD!r}")
    return None
