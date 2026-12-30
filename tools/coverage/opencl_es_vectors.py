"""The vector overloads in ES compute probes translated to OpenCL C."""

from __future__ import annotations

import re

from . import gles_opencl_functions as scalar

_CASTS = {
    "intBitsToFloat": "as_float",
    "uintBitsToFloat": "as_float",
    "floatBitsToInt": "as_int",
    "floatBitsToUint": "as_uint",
}
FUNCTIONS = (
    _CASTS.keys()
    | scalar.POWERS
    | {
        "ceil",
        "floor",
        "fract",
        "roundEven",
        "trunc",
        "step",
        "smoothstep",
        "distance",
        "cross",
        "sqrt",
        "inversesqrt",
    }
)


def accepts(feature):
    return feature.name in FUNCTIONS and scalar.es_vector(feature)


def matches(feature, partner):
    if not (accepts(feature) and scalar.accepts(partner)):
        return False
    # The matrix groups all bit transfers under OpBitcast. The source fixes the ABI.
    if feature.name in _CASTS:
        return partner.name in _CASTS.values()
    return feature.name == partner.crossgl


def layout(name):
    arg = {"intBitsToFloat": "iin", "uintBitsToFloat": "uin"}.get(name, "fin")
    result = {
        "distance": "float",
        "floatBitsToInt": "ivec3",
        "floatBitsToUint": "uvec3",
    }.get(name, "vec3")
    return arg, result


def kernel_types(name):
    arg, result = layout(name)
    return (
        {"iin": "int", "uin": "uint", "fin": "float"}[arg],
        {"vec3": "float3", "uvec3": "uint3", "ivec3": "int3", "float": "float"}[result],
    )


# Neighboring work-items share input reads. Only the vector constructor can
# touch those slots. Output stores must use the unmodified invocation index.
_ES_COMPONENT = r"(?:fin|iin|uin)\[i \+ [0-5]u\]"
_CL_COMPONENT = r"b0\[\(i \+ [0-5]u\)\]"
_ES_READ = re.compile(
    r"^    ([iu]?vec3) a[01] = \1\(" + ", ".join([_ES_COMPONENT] * 3) + r"\);$",
    re.MULTILINE,
)
_CL_READ = re.compile(
    r"^    ((?:float|u?int)3) a[01] = \(\(\1\)\("
    + ", ".join([_CL_COMPONENT] * 3)
    + r"\)\);$",
    re.MULTILINE,
)


def _step_read(kernel):
    # The third operand of smoothstep is the next three adjacent reads.
    if kernel:
        params = ", ".join(f"b0[(i + {i}u)]" for i in (6, 7, 8))
        return f"    float3 a2 = ((float3)({params}));"
    params = ", ".join(f"fin[i + {i}u]" for i in (6, 7, 8))
    return f"    vec3 a2 = vec3({params});"


def smoothstep_bounded(body):
    return bounded(body.replace(_step_read(False), ""))


def bounded(body):
    rest = re.sub(r"\boutp\[i\]\s*=(?!=)", "", _ES_READ.sub("", body))
    return not re.search(r"\b(?:fin|iin|uin|outp|i)\b|#", rest)


def safe_prefix(name, prefix):
    # ES fract returns x - floor(x), unlike OpenCL fract with a pointer
    # argument. Only the private, expression-only float3 helper is eligible.
    return name == "fract" and bool(
        re.fullmatch(
            r"float3 cgl_fract_float3\(float3 x\) \{\n"
            r"    return (?:x|floor|ceil|trunc|fabs|[ 0-9.()+-])+;\n\}\n\n",
            prefix,
        )
    )


def kernel_bounded(body, name):
    if name not in FUNCTIONS:
        return False
    if name == "smoothstep":
        body = body.replace(_step_read(True), "")
    rest = re.sub(r"\bb1\[i\]\s*=(?!=)", "", _CL_READ.sub("", body))
    return not re.search(
        r"\b(?:b[0-9]+|i|get_\w+|atomic_\w+|barrier)\b|#|/\*|//|\\", rest
    )


def samples(name):
    import numpy as np

    from . import execution, opencl_compute

    n = execution.THREADS
    operation = _CASTS.get(name, "rint" if name == "roundEven" else name)
    lanes = np.arange(n)[:, None] + np.arange(3)
    if name == "cross":
        values, result = scalar.cross_samples(3)
    elif name == "smoothstep":
        (values,), result = scalar.smoothstep_samples(3)
    elif name in scalar.POWERS:
        values, answers = scalar.power_samples(name, 3)
        result = answers[lanes]
    elif name == "fract":
        values, fraction, _ = scalar.fractional_parts()
        result = fraction[lanes]
    elif name in {"sqrt", "inversesqrt"}:
        values, answers = scalar.root_samples(
            "rsqrt" if name == "inversesqrt" else "sqrt"
        )
        result = answers[lanes]
    else:
        (values,), _ = scalar.samples(operation)
        result = _result(name, values, lanes)
    stride = 1 if name == "distance" else 4
    initial = np.full(
        n * stride + opencl_compute._GUARD_WORDS, execution._UNWRITTEN, np.uint32
    )
    return [values], initial, result.view(np.uint32).ravel()


def _result(name, values, lanes):
    import numpy as np

    if name == "distance":
        # Slide a length-three window over these exact component differences.
        # Its length is always 0, 3, 4, 5, 12 or 13, avoiding rounding ambiguity.
        values[:3] = [1.25, -2.5, 0.125]
        steps = [3, 4, 0, 0, 0, 5, 12, 0, 0, 0]
        delta = np.resize(steps + [-d for d in steps], values.size)
        for i in range(values.size - 3):
            values[i + 3] = values[i] + delta[i]
        result = np.sqrt(np.sum((values[lanes] - values[lanes + 3]) ** 2, axis=1))
    elif name == "step":
        values[:6] = [1, -1, 0, 1, -1, 0]
        result = (values[lanes + 3] >= values[lanes]).astype(np.float32)
    elif name in _CASTS:
        if name == "uintBitsToFloat":
            values = values.view(np.uint32)
        result = values.view(np.uint32)[lanes]
    else:
        rounding = {
            "ceil": np.ceil,
            "floor": np.floor,
            "roundEven": np.rint,
            "trunc": np.trunc,
        }
        result = rounding[name](values[lanes])
    return result


def components(name, words):
    if name == "distance":
        return words
    # std430 and OpenCL both give vec3 arrays a four-word stride, with
    # no defined value for the fourth word. Check the full tail separately.
    return words.reshape(-1, 4)[:, :3].ravel()
