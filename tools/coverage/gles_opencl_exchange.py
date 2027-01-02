"""Generate two-invocation shared-memory companions for ES, CrossGL and OpenCL C."""

from . import gles_shared


def companion(name, dialect):
    """Each lane writes its own tile element and waits before reading the other."""
    if dialect.language in ("gles", "crossgl"):
        return gles_shared.source(name, dialect)

    from .templates.statements import c_text

    prelude, shared, lines = gles_shared.body(name)
    if prelude:
        prelude = ["typedef struct { float a; float b; } Pair;"]
    # OpenCL C declares its local array inside the kernel and passes it to helpers.
    declarations = [shared[0].replace("shared ", "__local ").replace("vec4", "float4")]
    if name == "shared-memory-in-helper":
        declarations.append(
            "void stash(__local float* tile, uint lane, float x) { tile[lane] = x * 2.0f + 1.0f; }"
        )
    body = c_text("\n".join(lines), "uint")
    body = (
        body.replace("gl_LocalInvocationID.x", "get_local_id(0)")
        .replace("stash(lane, x)", "stash(tile, lane, x)")
        .replace("barrier()", "barrier(CLK_LOCAL_MEM_FENCE)")
        .replace("vec4(", "(float4)(")
        .replace("vec4 ", "float4 ")
        .replace("Pair(x, x + 5.0f)", "(Pair){x, x + 5.0f}")
    )
    return dialect.kernel(
        [("int", "iin"), ("float", "outp")],
        body.splitlines(),
        lanes=2,
        prelude=prelude,
        declarations=declarations,
    )
