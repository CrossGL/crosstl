"""Keep both outputs of floating-point functions and check the native values."""

from __future__ import annotations

from .model import VOID, Param, Signature, Type

_PAIR = Type("float", (2,))
_SINCOS = Signature(VOID, (Param(_PAIR), Param(_PAIR, "out"), Param(_PAIR, "out")))


def accepts(feature):
    return (
        feature.name == "sincos"
        and (feature.language, feature.group)
        in {("hlsl", "intrinsics"), ("slang", "hlsl")}
        and feature.category == "function"
        and feature.stage == "compute"
        and feature.crossgl == "sincos"
        and not (
            feature.spelling
            or feature.counterpart
            or feature.target
            or feature.extension
        )
        and feature.signature == _SINCOS
    )


def stores(dialect, arguments, signature, call, baseline):
    """The four lanes contain sine.xy followed by cosine.xy."""
    kind = Type("float", (4,))
    pair = [arguments[0], arguments[0]] if baseline else arguments[1:]
    lines = [] if baseline else [dialect.statement(call)]
    lines.append(dialect.store(dialect.construct(kind, pair)))
    return kind, lines


def prepare(result, runtime, names, data, threads):
    if (
        not accepts(result.feature)
        or result.reference
        or names != ("fin",)
        or len(data) != 1
        or runtime not in ("vulkan-lavapipe", "d3d12-warp")
        or (
            runtime == "d3d12-warp"
            and (result.feature.language != "hlsl" or result.into)
        )
    ):
        return None
    import numpy as np

    source = data[0]
    if source.dtype != np.float32 or source.ndim != 1 or len(source) < threads + 1:
        return None
    # Compute in double precision from the exact float32 words sent to the shader.
    angles = np.column_stack((source[:threads], source[1 : threads + 1])).astype(
        np.float64
    )
    return np.column_stack((np.sin(angles), np.cos(angles))).ravel()


def check_native(expected, actual, count, unwritten, tolerance):
    import numpy as np

    if actual.dtype != np.uint32 or actual.shape != (count,) or len(expected) > count:
        return False, {"reason": "incomplete native sincos readback"}
    values = actual[: len(expected)]
    floats = values.view(np.float32)
    wrong = (
        (values == unwritten)
        | ~np.isfinite(floats)
        | ~np.isfinite(expected)
        | (np.abs(floats - expected) > tolerance)
    )
    if wrong.any():
        i = int(np.argmax(wrong))
        return False, {
            "reason": (
                f"native sincos wrote {int(values[i]):#010x} at word {i}, "
                f"expected {float(expected[i]):.9g} within {tolerance:.3g}"
            )
        }
    if np.any(actual[len(expected) :] != unwritten):
        return False, {"reason": "native sincos changed the output guard"}
    return True, {}
