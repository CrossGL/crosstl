"""Race-free, observable GLSL ES workgroup exchanges."""

from __future__ import annotations

import re
from dataclasses import replace
from functools import lru_cache

from .model import VOID, Feature, Signature

BARRIER = Feature(
    "gles",
    "function",
    "barrier",
    Signature(VOID, ()),
    group="shader-invocation-control-functions",
    crossgl="barrier",
)
DESKTOP_BARRIER = replace(BARRIER, language="glsl")
NO_BARRIER = "its native probe lacks workgroup synchronization before the shared read"
WORD_MISMATCH = "The results differ from the published workgroup word."

# Host result as a function of the other invocation's input. The loop accumulates
# (x+k)*(k+1) for k = 0, 1, 2. All other combinations are exact in binary32.
EXCHANGE = {
    "shared-memory": (1, 0),
    "shared-memory-in-helper": (2, 1),
    "barrier-in-loop": (6, 8),
    "shared-vector-array": (19, -22),
    "shared-struct-array": (5, 5),
    "shared-2d-array": (9, 12),
}
PROBES = set(EXCHANGE)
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


def body(name):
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
    prelude, shared, lines = body(name)
    return dialect.kernel(
        [("int", "iin"), ("float", "outp")],
        lines,
        lanes=2,
        prelude=prelude,
        declarations=shared,
    )


def _layout(text, lanes, blocks, *, desktop=False):
    """Verify the workgroup and storage blocks and remove the two emitted block styles."""
    version = (
        r"^#version (?:4[35]0 core|460)\n" if desktop else r"^#version 3[12]0 es\n"
    )
    text = re.sub(version, "", text)
    text = re.sub(r"^// Compute Shader$", "", text, flags=re.M)
    text = "".join(text.split())
    precision = () if desktop else ("precisionhighpfloat;", "precisionhighpint;")
    for declaration in (
        *precision,
        f"layout(local_size_x={lanes},local_size_y=1,local_size_z=1)in;",
    ):
        if text.count(declaration) != 1:
            return None
        text = text.replace(declaration, "")
    for slot, kind, name in blocks:
        block = rf"layout\(std430,binding={slot}\)buffer(?:B{slot}|{name}Buffer)\{{{kind}{name}\[\];\}}(b{slot})?;"
        match = re.search(block, text)
        if not match:
            return None
        text = text.replace(match[0], "", 1)
        if match[1]:
            text = text.replace(f"{match[1]}.{name}", name)
    return text


def barrier_schedule(text, *, desktop=False):
    """True for a synchronized exchange, False for a proven unguarded read, None otherwise.

    Require one publisher in bounds, unconditional synchronization and only
    private stores. A different publisher or tag, an omitted store or a
    one-word shift into the guard is safe for the readback to distinguish.
    """
    if not text.startswith("#version "):
        return None
    body = _layout(text, 64, ((0, "uint", "uin"), (1, "uint", "outp")), desktop=desktop)
    if body is None:
        return None
    match = re.fullmatch(
        r"shareduinttile;voidmain\(\)\{uinti=gl_GlobalInvocationID\.x;"
        r"uintvalue=(?:uin\[i\+0u\]\+i\*16u|\(uin\[\(i\+0u\)\]\+\(i\*16u\)\));"
        r"if\(\(?i==(?:[0-9]|[1-5][0-9]|6[0-3])u\)?\)\{tile=\(?value\^[0-9]u\)?;\}"
        r"(?P<fence>(?:barrier|memoryBarrier(?:Shared)?)\(\);)?"
        r"(?P<store>outp\[i(?:\+1u)?\]=\(?(?:tile\^value|tile|value|[0-9]u)\)?;)?"
        r"(?:uin\[i\]=0u;)?\}",
        body,
    )
    if not match:
        return None
    if match["fence"] == "barrier();":
        return True
    if "tile" in (match["store"] or ""):
        return False
    return None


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
    prelude, shared, lines = body(name)
    entry = ["void main() {", "uint i = gl_GlobalInvocationID.x;", *lines, "}"]
    text = "".join([*prelude, *shared, *entry])
    return _body_schedule("".join(text.split()))


def safe(text, name):
    body = _layout(text, 2, ((0, "int", "iin"), (1, "float", "outp")))
    return body is not None and _body_schedule(body) == _expected_schedule(name)


def _cases(name):
    """Keep the same inputs for each program and check both against the host."""
    import numpy as np

    from . import execution, workgroup_barrier

    n = execution.THREADS
    if name == "barrier":
        alternate = np.arange(n + execution.SPAN, dtype=np.uint32) % 13
        for data in (execution.inputs("uin"), alternate):
            expected, *_ = workgroup_barrier.reference(
                name, ("uin",), [data], n, 1, execution._UNWRITTEN
            )
            yield data, expected, 1, WORD_MISMATCH
        return
    scale, bias = EXCHANGE[name]
    values = np.arange(n + execution.SPAN, dtype=np.int32) - 31
    for data in (values, 7 - 3 * values):
        expected = (data[np.arange(n) ^ 1] * scale + bias).astype(np.float32)
        yield data, expected, n // 2, MISMATCH


def _difference(context, text, name):
    """Compare all lanes in each workgroup and verify input and output guards."""
    import numpy as np

    from . import execution, gles_compute

    n = execution.THREADS
    shader = context.compute_shader(text)
    try:
        initial = np.full(n + execution.WORDS, execution._UNWRITTEN, dtype=np.uint32)
        for data, expected, groups, mismatch in _cases(name):
            found, touched = gles_compute._dispatch(
                context,
                shader,
                [data.tobytes()],
                initial.tobytes(),
                None,
                groups=groups,
            )
            if touched or found[expected.nbytes :] != initial[n:].tobytes():
                return execution._BROKEN["memory-corruption"]
            if found[: expected.nbytes] != expected.tobytes():
                return f"{execution.DIVERGED}\n{mismatch}"
    finally:
        shader.release()
    return ""


def compare(sources, names, feature):
    """Use the worker's current ES context only for known, synchronized exchanges."""
    import moderngl

    native, translated = sources
    unavailable = {"unrun": "the translation needs a different dispatch or resources"}
    if feature == "barrier":
        from . import execution

        if tuple(names) != ("uin",) or execution.THREADS != 64:
            return unavailable
        synchronized = barrier_schedule(native)
        if synchronized is None:
            return unavailable
        if not synchronized:
            return {"unrun": NO_BARRIER}
    elif tuple(names) != ("iin",) or not all(safe(text, feature) for text in sources):
        return unavailable
    role = "its native probe"
    try:
        context = moderngl.get_context()
        if detail := _difference(context, native, feature):
            return {"unrun": f"native shared probe failed the host check: {detail}"}
        if feature == "barrier":
            synchronized = barrier_schedule(translated)
            if synchronized is None:
                return unavailable
            if not synchronized:
                return {"native_verified": True, "withheld": execution.LOST_BARRIER}
        role = "the translation"
        detail = _difference(context, translated, feature)
        return {"wrong": detail} if detail else {"matched": True}
    except (RuntimeError, ValueError, moderngl.Error) as error:
        return {"unrun": f"{role} did not run (harness-error)\n{str(error)[:400]}"}
