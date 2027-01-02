"""Capture the same four vertex inputs before rasterization in ES and Vulkan."""

import re

from . import gles_feedback, vulkan_vertices

STAGE = "vertex"
PROBES = vulkan_vertices.PROBES
GROUPS = {
    "vertex": "ExecutionModel.Vertex",
    "invariant-position": "Decoration.Invariant",
    "point-size": "BuiltIn.PointSize",
    "clip-distance": "BuiltIn.ClipDistance Capability.ClipDistance",
    "cull-distance": "BuiltIn.CullDistance Capability.CullDistance",
}


def expected(name):
    """Transform feedback interleaves the active varyings, then four guard words."""
    import numpy as np

    pixels = vulkan_vertices.expected(name).reshape(4, 4, 4)
    active = pixels[1]
    if name in vulkan_vertices.EXTRA:
        active = np.column_stack((active, pixels[2, :, 0]))
    guard = np.full(4, gles_feedback._GUARD, "<f4").view("<u4")
    return np.concatenate((active.ravel(), guard))


def shape(source, name):
    if name not in GROUPS:
        return False
    code = re.sub(r"//[^\n]*|/\*.*?\*/", " ", source, flags=re.S)
    if not gles_feedback._shape(code, name):
        return False
    header, _, body = code.partition("void main() {")
    if not body or not body.strip().endswith("}"):
        return False
    # The ES input may declare the distance output alone. An imported
    # SPIR-V block also names the inactive per-vertex builtins.
    declarations = [
        code.splitlines()[0],
        "precision highp float;",
        "precision highp int;",
        "layout(location = 0) in vec4 position;",
    ]
    allowed = {""}
    if name == "invariant-position":
        # An omitted qualifier still has a safe layout. Check the compiler's
        # tree for the guarantee after obtaining the complete readback.
        allowed.add("invariant gl_Position;")
    if name in ("clip-distance", "cull-distance"):
        declarations.append("#extension GL_EXT_clip_cull_distance : require")
        allowed.add(f"out float {gles_feedback._EXTRA[name].removesuffix('[0]')}[1];")
        allowed.add(
            "out gl_PerVertex { vec4 gl_Position; float gl_PointSize; "
            "float gl_ClipDistance[1]; float gl_CullDistance[1]; };"
        )
    for declaration in declarations:
        if header.count(declaration) != 1:
            return False
        header = header.replace(declaration, "")
    if " ".join(header.split()) not in allowed:
        return False

    statements = body.strip()[:-1].strip().removesuffix("return;").strip()
    # WGSL initializes both fields before assigning the computed values.
    if name == "clip-distance" and statements.startswith("gl_Position = vec4(0.0);"):
        initialized = statements.removeprefix("gl_Position = vec4(0.0);").strip()
        if initialized.startswith("gl_ClipDistance = float[1](0.0);"):
            statements = initialized.removeprefix(
                "gl_ClipDistance = float[1](0.0);"
            ).strip()
    # Require unconditional writes to each captured output and only
    # constant, in-bounds accesses to the position attribute.
    writes = statements.removesuffix(";").split(";")
    outputs = ["gl_Position"]
    if name in vulkan_vertices.EXTRA:
        outputs.append(gles_feedback._EXTRA[name])
    if len(writes) != len(outputs):
        return False
    for assignment, target in zip(writes, outputs):
        lhs, _, rhs = assignment.strip().partition(" = ")
        if lhs != target or not rhs:
            return False
        expr = re.sub(r"\bposition\b(?:\[[0-3]\]|\.[xyzw])?|\bvec4\b", "", rhs)
        if not re.fullmatch(r"[0-9 .(),*+\-]*", expr):
            return False
    return True


def read(driver, source, name):
    return gles_feedback._read(
        driver,
        source,
        name,
        expected(name).size,
        positions=vulkan_vertices.POSITIONS,
        instances=1,
    )
