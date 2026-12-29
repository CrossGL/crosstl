"""Keep both outputs of floating-point functions and check the native values."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .model import VOID, Param, Signature, Type

if TYPE_CHECKING:
    import numpy as np

_PAIR = Type("float", (2,))
_SINCOS = Signature(VOID, (Param(_PAIR), Param(_PAIR, "out"), Param(_PAIR, "out")))
_TRIPLE = Type("float", (3,))
_PARTS = {
    name: Signature(_TRIPLE, (Param(_TRIPLE), Param(Type(kind, (3,)), "out")))
    for name, kind in (("modf", "float"), ("frexp", "int"))
}
GLES = frozenset(_PARTS)


@dataclass(frozen=True)
class _Reference:
    name: str
    vectors: np.ndarray
    dxil_mantissas: bool = False


def accepts(feature, *, building=False):
    if (
        feature.category != "function"
        or feature.stage != "compute"
        or feature.target
        or feature.extension
    ):
        return False
    name = feature.crossgl
    if (feature.language, feature.group) in {("hlsl", "intrinsics"), ("slang", "hlsl")}:
        if name not in ("frexp", "modf", "sincos"):
            return False
        other = (
            Type("int", (2,))
            if name == "frexp" and feature.language == "slang"
            else _PAIR
        )
        signature = (
            _SINCOS
            if name == "sincos"
            else Signature(_PAIR, (Param(_PAIR), Param(other, "out")))
        )
        return (
            feature.name == name
            and not (feature.spelling or feature.counterpart)
            and feature.signature == signature
        )
    if name not in _PARTS:
        return False
    if feature.language == "wgsl":
        return (
            feature.name == name
            and feature.group == "builtin functions"
            and not feature.spelling
            and feature.counterpart == _PARTS[name]
            and feature.signature == Signature(
                Type.other(f"__{name}_result_vec3_f32"), (Param(_TRIPLE),)
            )
        )
    if feature.signature != _PARTS[name] or feature.counterpart:
        return False
    if feature.group == "glsl-std-450" and feature.name == name.capitalize():
        # The pointer-form SPIR-V input starts as a GLSL probe of the same spelling.
        return (feature.language == "spirv" and not feature.spelling) or (
            building and feature.language == "glsl" and feature.spelling == name
        )
    return (
        feature.language in ("glsl", "gles")
        and feature.group == "common-functions"
        and feature.name == name
        and not feature.spelling
    )


def stores(dialect, arguments, signature, call, baseline):
    """Keep both results in the same order as the host reference."""
    kind = signature.params[0].type
    if baseline:
        lines = []
        first = second = arguments[0]
    elif signature == _SINCOS:
        lines = [dialect.statement(call)]
        first, second = arguments[1:]
    elif dialect.language == "wgsl":
        lines = [f"let pair = {call};"]
        first = "pair.fract"
        second = (
            dialect.cast(_TRIPLE, "pair.exp")
            if signature.result.opaque.startswith("__frexp_")
            else "pair.whole"
        )
    else:
        lines = [dialect.declare(kind, "r", call)]
        first, second = "r", arguments[1]
        if signature.params[1].type.scalar == "int":
            second = dialect.cast(kind, second)
    if kind == _PAIR:
        output = Type("float", (4,))
        lines.append(dialect.store(dialect.construct(output, [first, second])))
        return output, lines
    return _TRIPLE, [
        *lines,
        f"outp[2u * i] = {first};",
        f"outp[2u * i + 1u] = {second};",
    ]


def parts(name, source, threads):
    """Keep each triple of fractions next to its exponents or whole numbers."""
    import numpy as np

    if (
        name not in _PARTS
        or source.dtype != np.float32
        or source.ndim != 1
        or len(source) < threads + 2
    ):
        return None
    values = np.column_stack([source[j : j + threads] for j in range(3)])
    first, second = np.frexp(values) if name == "frexp" else np.modf(values)
    return _Reference(name, np.stack((first, second), axis=1).reshape(-1, 3))


def prepare(result, runtime, names, data, threads):
    if (
        not accepts(result.feature)
        or result.reference
        or names != ("fin",)
        or len(data) != 1
        or runtime not in ("vulkan-lavapipe", "d3d12-warp", "opengl-llvmpipe")
        or (
            runtime == "d3d12-warp"
            and (result.feature.language != "hlsl" or result.into)
        )
        or (
            runtime == "opengl-llvmpipe"
            and (result.feature.language != "glsl" or result.into)
        )
    ):
        return None
    import numpy as np

    source = data[0]
    name = result.feature.crossgl
    if result.feature.signature.params[0].type == _TRIPLE:
        return parts(name, source, threads)
    if source.dtype != np.float32 or source.ndim != 1 or len(source) < threads + 1:
        return None
    # Compute in double precision from the exact float32 words sent to the shader.
    values = np.column_stack((source[:threads], source[1 : threads + 1])).astype(
        np.float64
    )
    if name == "sincos":
        pair = np.sin(values), np.cos(values)
    elif name == "modf":
        pair = np.modf(values)
    else:
        pair = np.frexp(values)
    return _Reference(
        name,
        np.column_stack(pair),
        dxil_mantissas=runtime == "d3d12-warp" and name == "frexp",
    )


def check_native(expected, actual, count, unwritten, tolerance=0.0):
    import numpy as np

    name, terms = expected.name, expected.vectors
    rows, width = terms.shape
    used = rows * 4
    if actual.dtype != np.uint32 or actual.shape != (count,) or used > count:
        return False, {"reason": f"incomplete native {name} readback"}
    # On these finite normal inputs decomposition is exact. Signed zeros compare equal.
    if name != "sincos":
        tolerance = 0.0
    words = actual[:used].reshape(rows, 4)
    values = words[:, :width]
    floats = values.view(np.float32)
    # DXC's DXIL lowering can clear the sign of every mantissa. Its exponent
    # lanes must still have their original signs. A mixture of modes is invalid.
    if expected.dxil_mantissas and np.all(floats[:, :2] >= 0):
        terms = terms.copy()
        terms[:, :2] = np.abs(terms[:, :2])
    wrong = (
        (values == unwritten)
        | ~np.isfinite(floats)
        | ~np.isfinite(terms)
        | (np.abs(floats - terms) > tolerance)
    )
    if wrong.any():
        row, lane = divmod(int(np.argmax(wrong)), width)
        return False, {
            "reason": (
                f"native {name} wrote {int(values[row,lane]):#010x} at word {4*row+lane}, "
                f"expected {float(terms[row,lane]):.9g} within {tolerance:.3g}"
            )
        }
    if np.any(words[:, width:] != unwritten) or np.any(actual[used:] != unwritten):
        return False, {"reason": f"native {name} changed the output guard"}
    return True, {}
