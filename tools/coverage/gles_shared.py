"""Race-free, observable two-invocation GLSL ES workgroup exchanges."""

from __future__ import annotations

import re
from functools import lru_cache

# Host result as a function of the other invocation's input. The loop accumulates
# (x+k)*(k+1) for k = 0, 1, 2. All other combinations are exact in binary32.
_EXPECTED = {
    "shared-memory": (1, 0),
    "shared-memory-in-helper": (2, 1),
    "barrier-in-loop": (6, 8),
    "shared-vector-array": (19, -22),
    "shared-struct-array": (5, 5),
    "shared-2d-array": (9, 12),
}
PROBES = set(_EXPECTED)
MISMATCH = "The results differ from the other lane's shared values."


def accepts(feature):
    return (
        feature.name in PROBES
        and feature.language == "gles"
        and feature.stage == "compute"
        and feature.category == "compute"
        and not (
            feature.target
            or feature.signature
            or feature.counterpart
            or feature.extension
            or feature.spelling
        )
    )


# Two lanes own disjoint locations and read each other's values after a barrier.
# A second barrier guards the loop's next write.
_HELPER = """void stash(uint lane, float x) {
    tile[lane] = x * 2.0 + 1.0;
}"""

_LOOP = """float total = 0.0;
for (int k = 0; k < 3; k++) {
    tile[lane] = x + float(k);
    barrier();
    total += tile[other] * float(k + 1);
    barrier();
}
outp[i] = total;"""


def _body(name):
    prefix = [
        "uint lane = gl_LocalInvocationID.x;",
        "uint other = lane ^ 1u;",
        "float x = float(iin[i]);",
    ]
    write, read = ["tile[lane] = x;"], ["outp[i] = tile[other];"]
    prelude = []
    shared = ["shared float tile[2];"]
    if name == "shared-memory-in-helper":
        shared += _HELPER.splitlines()
        write = ["stash(lane, x);"]
    elif name == "barrier-in-loop":
        return prelude, shared, prefix + _LOOP.splitlines()
    elif name == "shared-vector-array":
        shared = ["shared vec4 tile[2];"]
        write = ["tile[lane] = vec4(x, x + 1.0, x * 2.0, x - 3.0);"]
        read = [
            "vec4 v = tile[other];",
            "outp[i] = v.x + v.y * 2.0 + v.z * 4.0 + v.w * 8.0;",
        ]
    elif name == "shared-struct-array":
        prelude = ["struct Pair { float a; float b; };"]
        shared = ["shared Pair tile[2];"]
        write = ["tile[lane] = Pair(x, x + 5.0);"]
        read = ["Pair v = tile[other];", "outp[i] = v.a * 4.0 + v.b;"]
    elif name == "shared-2d-array":
        shared = ["shared float tile[2][3];"]
        write = [
            "tile[lane][0] = x;",
            "tile[lane][1] = x * 2.0;",
            "tile[lane][2] = x + 3.0;",
        ]
        read = [
            "outp[i] = tile[other][0] + tile[other][1] * 2.0 + tile[other][2] * 4.0;"
        ]
    return prelude, shared, prefix + write + ["barrier();"] + read


def source(name, dialect):
    prelude, shared, lines = _body(name)
    return dialect.kernel(
        [("int", "iin"), ("float", "outp")],
        lines,
        lanes=2,
        prelude=prelude,
        declarations=shared,
    )


def _schedule(text):
    """Compare the complete template before dispatch, including every shared access
    and barrier. Allow the two emitted block styles, grouping, float constants and
    a wrong (but still in-bounds) source lane. The readback decides their values.
    """
    text = re.sub(r"^#version 3[12]0 es\n", "", text)
    text = re.sub(r"^// Compute Shader$", "", text, flags=re.M)
    text = "".join(text.split())
    for declaration in (
        "precisionhighpfloat;",
        "precisionhighpint;",
        "layout(local_size_x=2,local_size_y=1,local_size_z=1)in;",
    ):
        if text.count(declaration) != 1:
            return None
        text = text.replace(declaration, "")
    for slot, kind, name in ((0, "int", "iin"), (1, "float", "outp")):
        block = rf"layout\(std430,binding={slot}\)buffer(?:B{slot}|{name}Buffer)\{{{kind}{name}\[\];\}}(b{slot})?;"
        match = re.search(block, text)
        if not match:
            return None
        text = text.replace(match[0], "", 1)
        if match[1]:
            text = text.replace(f"{match[1]}.{name}", name)
    return _body_schedule(text)


def _body_schedule(text):
    text = text.replace("voidstash(uintlane,floatx);", "", 1)
    text = re.sub(r"\d+\.\d+", "F", text)
    text = text.replace("(", "").replace(")", "")
    # Reading one's own initialized element is safe but should fail comparison.
    # Leave writes intact. Each lane must own its storage until the barrier.
    text = re.sub(r"tile\[lane\](?!(?:\[\d\])?=)", "tile[other]", text)
    # A one-element result shift reaches the allocated guard without aliasing.
    return text.replace("lane^0u", "lane^1u").replace("outp[i+1u]", "outp[i]")


@lru_cache(maxsize=len(PROBES))
def _expected_schedule(name):
    # Validate the expected entry directly from its lane operations. The
    # execution harness must not pull in the probe template registry.
    prelude, shared, lines = _body(name)
    entry = ["void main() {", "uint i = gl_GlobalInvocationID.x;", *lines, "}"]
    text = "".join([*prelude, *shared, *entry])
    return _body_schedule("".join(text.split()))


def safe(text, name):
    schedule = _schedule(text)
    return schedule is not None and schedule == _expected_schedule(name)


def _difference(context, text, name):
    """Compare all lanes in each workgroup and verify input and output guards."""
    import numpy as np

    from . import execution, gles_compute

    n = execution.THREADS
    scale, bias = _EXPECTED[name]
    shader = context.compute_shader(text)
    try:
        initial = np.full(n + execution.WORDS, execution._UNWRITTEN, dtype=np.uint32)
        values = np.arange(n + execution.SPAN, dtype=np.int32) - 31
        for data in (values, 7 - 3 * values):
            expected = (data[np.arange(n) ^ 1] * scale + bias).astype(np.float32)
            found, touched = gles_compute._dispatch(
                context,
                shader,
                [data.tobytes()],
                initial.tobytes(),
                None,
                groups=n // 2,
            )
            if touched or found[expected.nbytes :] != initial[n:].tobytes():
                return execution._BROKEN["memory-corruption"]
            if found[: expected.nbytes] != expected.tobytes():
                return f"{execution.DIVERGED}\n{MISMATCH}"
    finally:
        shader.release()
    return ""


def compare(sources, names, feature):
    """Use the worker's current ES context only for known, synchronized exchanges."""
    import moderngl

    if tuple(names) != ("iin",) or not all(safe(text, feature) for text in sources):
        return {"unrun": "the translation needs a different dispatch or resources"}
    native, translated = sources
    role = "its native probe"
    try:
        context = moderngl.get_context()
        if detail := _difference(context, native, feature):
            return {"unrun": f"native shared probe failed the host check: {detail}"}
        role = "the translation"
        detail = _difference(context, translated, feature)
        return {"wrong": detail} if detail else {"matched": True}
    except (RuntimeError, ValueError, moderngl.Error) as error:
        return {"unrun": f"{role} did not run (harness-error)\n{str(error)[:400]}"}
