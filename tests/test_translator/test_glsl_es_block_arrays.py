"""GLSL ES indexes an array of blocks with constants only, so its output selects a run-time element with comparisons."""

import json
import os
import re
import subprocess
import sys

import pytest

import crosstl
from crosstl.translator.semantics.glsl_es_block_arrays import BlockArrayIndexError
from tests.conformance import runtimes
from tools.coverage import validators

FRAGMENT = """#version 450
#extension GL_EXT_nonuniform_qualifier : enable
struct L { vec3 p; float w[2]; };
layout(std140, binding = 0) uniform U { layout(row_major) mat4x3 m; L l[3]; float f; } u[3];
layout(location = 0) flat in ivec2 i;
layout(location = 0) out vec4 c;
void main() {
    c = vec4(u[nonuniformEXT(uint(i.x))].m * vec4(1), 1) + u[i.x].l[i.y + 1].w[1] + u[2].f;
    L t = u[i.y].l[2];
    if (u[int(u[i.y].f) % 3].f > 0.5) c.xyz += t.p * u[i.x].m[1].y;
}
"""
HLSL = """
struct Camera { float4x4 view; float4 tint[2]; };
ConstantBuffer<Camera> cameras[2] : register(b0);
float4 main(nointerpolation int i : TEXCOORD0) : SV_Target {
    return mul(cameras[i].view, cameras[NonUniformResourceIndex(i)].tint[i]);
}
"""
COMPUTE = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer B { uint n; float d[]; } b[3];
layout(std430, binding = 3) buffer F { vec4 f[]; } g[2];
layout(std430, binding = 5) buffer O { uint o[]; };
void add(inout float x) { x += 1.5; }
void main() {
    uint k = gl_WorkGroupID.x;
    uint i = o[8u + k];
    atomicAdd(b[i].n, 2u + k);
    b[(k + 1u) % 3u].d[k] = float(k) + 0.5;
    if (k == 1u) b[i].d[9]++;
    g[k & 1u].f[k].y = b[i].d[8u + k];
    for (uint j = 0u; j < min(b[i].d[16], 3.0); j++) g[k & 1u].f[k].x += float(j);
    if (k == 5u) add(b[i].d[17]);
    o[k] = uint(b[i].d.length() * 100 + g[i % 2u].f.length()) + uint(b[i].d[16] * 2.0) + uint(g[1].f[8].x);
}
"""
# Dispatches the source and the GLSL ES output on the same buffers and prints both results.
RUN = """
import json, moderngl, struct, sys
context = moderngl.create_standalone_context(require=430, backend="egl")
results = []
for source in json.load(sys.stdin):
    program = context.compute_shader(source)
    buffers = [context.buffer(struct.pack("I20f", 5 * n, *(n + x for x in range(20)))) for n in range(3)]
    buffers += [context.buffer(struct.pack("36f", *range(36))) for _ in range(2)]
    buffers += [context.buffer(struct.pack("16I", *([0] * 8), 0, 1, 2, 0, 1, 2, 0, 1))]
    for binding, buffer in enumerate(buffers):
        buffer.bind_to_storage_buffer(binding)
    program.run(8)
    context.memory_barrier()
    results.append([buffer.read().hex() for buffer in buffers])
print(json.dumps(results))
"""


def translate(tmp_path, source, name="shader.frag", backend="webgl"):
    path = tmp_path / name
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def accepted(generated, target, stage="fragment"):
    if validators.available(target):
        verdict = validators.validate(target, generated, stage)
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize("backend", ["webgl", "gles"])
@pytest.mark.parametrize(
    ("name", "source"), [("shader.frag", FRAGMENT), ("shader.hlsl", HLSL)]
)
def test_every_index_is_a_constant(tmp_path, backend, name, source):
    generated = translate(tmp_path, source, name, backend)
    indices = re.findall(r"\b(?:u|cameras)\[([^\]]*)\]\.", generated)
    assert indices and all(index.isdigit() for index in indices)
    assert "nonuniform" not in generated
    accepted(generated, "webgl" if backend == "webgl" else "glsl")


def test_equal_reads_share_a_function(tmp_path):
    generated = translate(
        tmp_path,
        "#version 450\nuniform U { vec4 v[4]; } u[2];\nlayout(location = 0) flat in int i;\n"
        "layout(location = 0) out vec4 c;\nvoid main() { c = u[i].v[1] * u[1 - i].v[i] + u[1].v[2]; }\n",
    )
    assert len(re.findall(r"^vec4 cgl_element_u\w*\(.*\{$", generated, re.M)) == 1
    assert "u[1].v[2]" in generated


def test_desktop_output_keeps_an_index_that_is_not_marked(tmp_path):
    generated = translate(tmp_path, FRAGMENT, backend="opengl")
    # The one with nonuniformEXT is chosen with a loop: see test_opengl_nonuniform_blocks.py.
    assert generated.count("cgl_element_u(") == 3
    assert "u[candidate].m" in generated
    assert "u[i.x].l[(i.y + 1)].w[1]" in generated


@pytest.mark.parametrize(
    ("declaration", "body", "reason"),
    [
        (
            "layout(binding = 0) uniform U { float f; } u[];",
            "o[0] = uint(u[1].f);",
            "size",
        ),
        (
            "layout(binding = 0) buffer B { uint n; } b[2];",
            "if (atomicAdd(b[o[1]].n, 1u) > 0u) o[0] = 1u;",
            "written there",
        ),
        (
            "layout(binding = 0) buffer B { uint n[4]; uint d[]; } b[2];",
            "uint x = 1u; for (b[x].n[1] = 0u; x < 2u; x++) o[0] = x;",
            "written there",
        ),
    ],
)
def test_what_needs_the_index_itself_is_refused(tmp_path, declaration, body, reason):
    source = (
        "#version 450\n#extension GL_EXT_nonuniform_qualifier : enable\nlayout(local_size_x = 1) in;\n"
        f"{declaration}\nlayout(binding = 5) buffer O {{ uint o[]; }};\nvoid main() {{ {body} }}\n"
    )
    with pytest.raises(BlockArrayIndexError, match=reason):
        translate(tmp_path, source, "shader.comp", "gles")


STORAGE_ARRAY = """#version 460
#extension GL_EXT_nonuniform_qualifier : require
layout(binding = 0) readonly buffer Table { uint data[]; } tables[];
layout(location = 0) flat in uint which;
layout(location = 0) out vec4 color;
void main() { color = vec4(tables[nonuniformEXT(which)].data[0]); }
"""


@pytest.mark.parametrize("target", ["webgl", "essl", "gles"])
def test_unsized_storage_array_needs_a_different_binding(tmp_path, target):
    with pytest.raises(BlockArrayIndexError) as exc:
        translate(tmp_path, STORAGE_ARRAY, backend=target)
    reason = exc.value.reason
    assert "'tables'" in reason and "storage" in reason and "Vulkan" in reason
    assert "ray queries" not in reason
    if target == "gles":
        assert "explicit size" in reason and "WebGL" not in reason
        sized = STORAGE_ARRAY.replace("tables[]", "tables[3]")
        code = translate(tmp_path, sized, backend=target)
        assert "tables[2].data[" in code
        accepted(code, "glsl")
    else:
        assert "WebGL 2" in reason and "one read-only buffer" in reason
        packed = STORAGE_ARRAY.replace("tables[]", "tables").replace(
            "tables[nonuniformEXT(which)].data[0]", "tables.data[which * 3u]"
        )
        code = translate(tmp_path, packed, backend=target)
        assert "usampler2D tables" in code and "texelFetch(" in code
        accepted(code, "webgl")


def test_webgl_ray_query_still_needs_a_different_target_when_the_index_is_constant(
    tmp_path,
):
    source = """#version 460
#extension GL_EXT_ray_query : require
#extension GL_EXT_nonuniform_qualifier : require
layout(binding = 0) readonly buffer Table { uint data[]; } tables[];
layout(binding = 1) uniform accelerationStructureEXT scene;
layout(location = 0) out vec4 color;
void main() {
    rayQueryEXT query;
    rayQueryInitializeEXT(query, scene, 0u, 255u, vec3(0), 0.0, vec3(0, 0, 1), 1.0);
    while (rayQueryProceedEXT(query)) {}
    color = vec4(0);
    if (rayQueryGetIntersectionTypeEXT(query, true) != gl_RayQueryCommittedIntersectionNoneEXT) {
        uint index = rayQueryGetIntersectionInstanceCustomIndexEXT(query, true);
        color = vec4(tables[0].data[index]);
    }
}
"""
    with pytest.raises(BlockArrayIndexError) as exc:
        translate(tmp_path, source)
    assert "'tables'" in exc.value.reason
    assert "ray queries" in exc.value.reason and "Vulkan" in exc.value.reason
    assert exc.value.target == "webgl"
    assert exc.value.code == "project.translate.opengl-es-block-array-index-unsupported"
    # A target with runtime descriptor arrays keeps the query and the block.
    glsl = translate(tmp_path, source, backend="opengl")
    assert "rayQueryInitializeEXT" in glsl
    assert "tables[]" in glsl
    accepted(glsl, "glsl")


def test_a_statement_that_uses_the_value_of_a_write_is_repeated(tmp_path):
    generated = translate(
        tmp_path,
        "#version 450\nlayout(local_size_x = 1) in;\nlayout(binding = 0) buffer B { uint n; } b[2];\n"
        "layout(binding = 5) buffer O { uint o[]; };\n"
        "void main() { uint old = atomicAdd(b[o[1]].n, 1u); o[0] = old + atomicMax(b[o[1]].n, 4u); }\n",
        "shader.comp",
        "gles",
    )
    for element in (0, 1):
        assert f"old = atomicAdd(b[{element}]" in generated
        assert f"atomicMax(b[{element}]" in generated


def test_storage_blocks_are_read_and_written_as_in_the_source(tmp_path):
    generated = translate(tmp_path, COMPUTE, "shader.comp", "gles")
    indices = re.findall(r"\b[bg]\[([^\]]*)\]\.", generated)
    assert all(index.isdigit() for index in indices)
    provision = runtimes.provision("opengl-llvmpipe")
    if not provision.available or provision.container:
        pytest.skip(provision.reason or "needs a host OpenGL")
    run = subprocess.run(
        [sys.executable, "-c", RUN],
        input=json.dumps([COMPUTE, generated]),
        capture_output=True,
        text=True,
        env={**os.environ, "EGL_PLATFORM": "surfaceless"},
    )
    assert run.returncode == 0, run.stderr
    source, output = json.loads(run.stdout)
    assert source == output
