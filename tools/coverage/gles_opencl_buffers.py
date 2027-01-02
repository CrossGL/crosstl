"""Read the same complete storage records on OpenGL ES and OpenCL C."""

from __future__ import annotations

import re
from typing import NamedTuple

from . import gles_opencl_calls as calls
from . import gles_opencl_triples as triples
from .model import DirectCompute

MISMATCH = "native OpenCL storage-buffer result differs from the expected output"

# The raw and translated OpenCL records have identical, fully defined strides.
# Keep float3 padding and the existing direct integer comparisons separate.
DIRECT = {
    "read-only-buffer",
    "vector-buffer",
    "struct-buffer",
    "struct-buffer-copy",
    "nested-struct-buffer",
    "struct-array-buffer",
}


class Layout(NamedTuple):
    group: str
    inputs: tuple[str, ...]
    output: str
    words: int


# The word count describes the defined words of the OpenCL source.
# A three-component vector requires separate storage and comparison sizes.
LAYOUTS = {
    **{
        name: Layout("OpTypeStruct Decoration.Offset", ("fin",), output, 4)
        for name, output in triples.NAMES.items()
    },
    "integer-buffer": Layout("OpIMul", ("iin",), "int", 1),
    "unsigned-buffer": Layout("OpShiftRightLogical", ("iin",), "uint", 1),
    "read-only-buffer": Layout("Decoration.NonWritable", ("fin",), "float", 1),
    "vector-buffer": Layout("OpTypeVector Decoration.ArrayStride", ("fin",), "vec4", 4),
    "struct-buffer": Layout("OpTypeStruct Decoration.Offset", ("fin",), "Pair", 2),
    "struct-buffer-copy": Layout(
        "OpTypeStruct OpCompositeExtract", ("fin",), "Pair", 2
    ),
    "nested-struct-buffer": Layout(
        "OpTypeStruct Decoration.Offset", ("fin",), "Frame", 3
    ),
    "struct-array-buffer": Layout(
        "OpTypeArray Decoration.ArrayStride", ("fin", "iin"), "Bins", 4
    ),
}
GROUPS = {
    name: "StorageClass.StorageBuffer " + layout.group
    for name, layout in LAYOUTS.items()
}


def samples(name, *, from_es=False):
    """Expected final records, including writes based on an earlier field."""
    import numpy as np

    lane = np.arange(64, dtype=np.int32)
    n = lane - 31
    x = (((lane * 29) % 127 - 63) * 0.125).astype(np.float32)
    if name in triples.NAMES:
        return [x], triples.expected(x, name, from_es)
    if name == "integer-buffer":
        # Keep 3*n - 7, its product by five and the final sum in int32.
        n[:2] = (-134217725, 134217730)
        result = (16 * n.astype(np.int64) - 35).astype(np.int32)
        return [n], result.view(np.uint32)
    if name == "unsigned-buffer":
        n[:4] = (-2147483648, 2147483647, -1431655765, 1431655765)
        result = ((3 * n.astype(np.int64) - 5) & 0xFFFFFFFF) >> 1
        return [n], result.astype(np.uint32)
    if name == "read-only-buffer":
        x[:4] = (0.0, -0.0, np.finfo(np.float32).tiny, -np.finfo(np.float32).max)
        return [x], x.view(np.uint32)
    if name == "vector-buffer":
        columns = (x, 2 * x + 0.25, np.ones_like(x), x)
    elif name == "struct-buffer":
        columns = (x, 2 * x + 1)
    elif name == "struct-buffer-copy":
        half = x * 0.5
        columns = (half, half * (half + 1) + 0.25)
    elif name == "nested-struct-buffer":
        columns = (3 * x - 1, 3 * x, 4 * x)
    elif name == "struct-array-buffer":
        # Odd k doubles v[1] by adding it to itself. Even k adds v[2] to v[0].
        j = (n + 1).astype(np.float32)
        values = np.column_stack(
            (np.where(n & 1, x, x + j), np.where(n & 1, 4 * x, 2 * x), j)
        ).view(np.uint32)
        return [x, n], np.column_stack((values, (n + 1).view(np.uint32))).ravel()
    else:
        raise ValueError(name)
    return [x], np.column_stack(columns).view(np.uint32).ravel()


_FIELDS = {
    "Pair": "float a; float b;",
    "Frame": "Pair p; float w;",
    "Bins": "float v[3]; int n;",
}


def _declarations(output, *, cl=False, native=False):
    if output in triples.NAMES.values():
        yield from triples.declarations(output, cl=cl, native=native)
        return
    types = (
        ("Pair", "Frame")
        if output == "Frame"
        else ((output,) if output in _FIELDS else ())
    )
    for name in types:
        if cl:
            tag = "" if native else f" {name}"
            yield f"typedef struct{tag} {{ {_FIELDS[name]} }} {name};"
        else:
            yield f"struct {name} {{ {_FIELDS[name]} }};"


def _bounded(body, inputs, out, output):
    # Each invocation can only access its own input and output record.
    # A uniformly shifted output still fits in the eight-word guard.
    body = " ".join(body.split())
    if output == "Bins":
        for expression in (f"{inputs[1]}[i] & 1", f"({inputs[1]}[i] & 1)"):
            prefix = f"int k = {expression}; "
            if body.startswith(prefix):
                body = body[len(prefix) :]
                break
        else:
            return False
        for index in (
            "0",
            "1",
            "2",
            "k",
            "2 - k",
            "(2 - k)",
            "as_int((2u - as_uint(k)))",
        ):
            body = body.replace(f".v[{index}]", ".v")
    for param in inputs:
        body = re.sub(rf"\b{param}\[i\]", "r", body)
    offset = "i + 1u" if f"{out}[i + 1u]" in body else "i"
    body = re.sub(rf"\b{out}\[{re.escape(offset)}\]", "r", body)
    # Reject other addresses, pointer declarations, extra indices, changes
    # to k or i and calls outside the constructors and bit casts below.
    if re.search(r"[^\w. ;(),=+*>-]|\b(?:Pair|float[34]?|int|uint)\s*\*", body):
        return False
    allowed = {
        "r",
        "Pair",
        "p",
        "q",
        "a",
        "b",
        "v",
        "w",
        "x",
        "y",
        "z",
        "n",
        "as_int",
        "as_uint",
        "float",
        "uint",
        "vec4",
        "float4",
    }
    if output in triples.NAMES.values():
        allowed.update(
            {
                "vec3",
                "float3",
                "cgl_pack_float3",
                "floatBitsToUint",
                "uintBitsToFloat",
                "pad0",
                "pad1",
                "pad2",
                "pad3",
            }
        )
    return set(re.findall(r"\b[A-Za-z_]\w*", body)) <= allowed


def _type(key):
    return "int" if key == "iin" else "float"


def kernel(source, name, *, native, direction=""):
    """The original or translated OpenCL signature and all indexed operands."""
    _, inputs, output, _ = LAYOUTS[name]
    args = (
        (*inputs, "outp")
        if native or direction
        else tuple(f"b{i}" for i in range(len(inputs) + 1))
    )
    params = []
    for key, arg in zip(inputs, args):
        kind = _type(key)
        if name == "read-only-buffer":
            params.append(
                f"__global const {kind}* "
                + ("restrict " if native or direction == "input" else "")
                + arg
            )
        else:
            params.append(f"__global {kind}* {arg}")
    kind = "float4" if output == "vec4" else output
    params.append(f"__global {kind}* {args[-1]}")
    entry = "probe" if native or direction == "input" else "compute_main"
    signature = f"__kernel __attribute__((reqd_work_group_size(1, 1, 1))) void {entry}({', '.join(params)}) {{"
    if not native:
        source = source.removeprefix("// Generated by CrossTL: OpenCL C 3.0\n")
    index = "get_global_id(0)" if native else "((uint)(get_global_id(0)))"
    head, found, body = source.partition(f"uint i = {index};")
    expected = " ".join((*_declarations(output, cl=True, native=native), signature))
    return bool(
        found
        and " ".join(head.split()) == expected
        and _bounded(body.strip().removesuffix("}"), args[:-1], args[-1], output)
    )


def checked(name, group):
    return isinstance(name, str) and name in DIRECT and group == GROUPS[name]


def accepts(row, _kernel_pattern):
    """Both direct translations retain the parameter names of the original."""
    f = row.feature
    if not checked(f.name, f.group) or not calls.direct_profile(row, "resource"):
        return False
    native, translated = row.sources
    return (
        row.direct == DirectCompute(f, native)
        and isinstance(native, str)
        and isinstance(translated, str)
        and kernel(native, f.name, native=True)
        and kernel(translated, f.name, native=False, direction=row.direction)
    )


def prepare(name):
    return samples(name)


def location(name, index):
    lane, word = divmod(index, LAYOUTS[name].words)
    return f" Work-item {lane}, record word {word}."


_BLOCK = re.compile(
    r"layout\(std430, binding = (\d+)\) ((?:restrict )?(?:readonly )?)buffer \w+ \{ (\w+) (\w+)\[\]; \};"
)


def es(source, name, *, native):
    """Return None for unknown layouts, False for known blocks at the wrong bindings."""
    _, inputs, output, _ = LAYOUTS[name]
    head, found, body = source.partition(
        "void main() {\n    uint i = gl_GlobalInvocationID.x;"
    )
    raw = not native and name in triples.NAMES
    if raw:
        body = triples.bounded_outputs(body)
    if (
        not found
        or body is None
        or not _bounded(body.strip().removesuffix("}"), inputs, "outp", output)
    ):
        return None
    blocks = _BLOCK.findall(head)
    head = _BLOCK.sub("", head).replace("// Compute Shader\n", "")
    precision = ("precision highp float;", "precision highp int;")
    declarations = tuple(_declarations(output, native=native))
    declarations = (
        (*declarations, *precision) if native else (*precision, *declarations)
    )
    if raw:
        declarations = (*declarations, triples.store_helper())
        output = "uint"
    version = "#version 320 es" if native else "#version 310 es"
    size = "layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;"
    if " ".join(head.split()) != " ".join((version, *declarations, size)):
        return None
    qualifier = ""
    if name == "read-only-buffer":
        qualifier = "readonly " if native else "restrict readonly "
    expected = [(str(i), qualifier, _type(key), key) for i, key in enumerate(inputs)]
    expected.append((str(len(inputs)), "", output, "outp"))
    if sorted(block[1:] for block in blocks) != sorted(block[1:] for block in expected):
        return None
    return sorted(blocks) == expected
