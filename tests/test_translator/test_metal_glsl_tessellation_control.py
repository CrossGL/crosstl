"""GLSL-form tessellation control stages become Metal compute kernels.

The kernel runs one threadgroup per patch and one thread per invocation, so the values it leaves in the buffers of the
output points, the patch data and the factors are what the GLSL stage gives the tessellator. They are compared with a
model of the stage, by translating the Metal text to SPIR-V and running that.
"""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.metal_tessellation_control import (
    MetalTessellationControlError,
)
from tests.kernel_value_helpers import run_code
from tests.test_translator.test_metal_tessellation_control import (
    compile_metal as assert_metal_compiles,
)

PATCHES = 3

CONTROL = """#version 450
layout(vertices = 3) out;
layout(location = 0) in VS { vec3 n; vec2 uv; } vin[];
layout(location = 0) out TC { vec3 n; vec2 uv; } vout[];
layout(location = 2) in float weight[];
layout(location = 5) patch out vec4 extra;
layout(location = 6) patch out PD { float a; vec2 b; } pd;
layout(set = 0, binding = 0) uniform Params { float bias; };

float edge(int a, int b) { return dot(gl_out[a].gl_Position - gl_out[b].gl_Position, vec4(1.0)); }

float inside() {
    if (gl_PrimitiveID == 1) return bias;
    return bias + float(gl_PatchVerticesIn);
}

void main() {
    int next = (gl_InvocationID + 1) % gl_PatchVerticesIn;
    gl_out[gl_InvocationID].gl_Position = gl_in[next].gl_Position * weight[gl_InvocationID];
    vout[gl_InvocationID].n = vin[gl_InvocationID].n + float(gl_PrimitiveID);
    vout[gl_InvocationID].uv = vin[next].uv;
    if (gl_InvocationID == 2) { extra = vec4(weight[0], weight[1], weight[2], 9.0); pd.a = 0.5; }
    barrier();
    gl_TessLevelOuter[gl_InvocationID] = edge(gl_InvocationID, (gl_InvocationID + 1) % 3);
    if (gl_InvocationID != 0) return;
    gl_TessLevelInner[0] = inside();
    pd.b = vout[1].uv + vout[2].uv;
}
"""


def metal_of(tmp_path, source, name="control.tesc"):
    path = tmp_path / name
    path.write_text(source)
    return crosstl.translate(str(path), backend="metal", format_output=False)


def values(tmp_path, metal, buffers, threads):
    """The contents of ``buffers`` after ``PATCHES`` threadgroups of ``threads`` threads of the kernel in ``metal``."""
    path = tmp_path / "kernel.metal"
    path.write_text(metal)
    code = crosstl.translate(str(path), backend="vulkan", format_output=False)
    # The host chooses a Metal kernel's threadgroup size: a specialization constant in SPIR-V.
    size = re.search(r"OpDecorate (%\w+) BuiltIn WorkgroupSize", code).group(1)
    width = re.search(rf"{size} = OpSpecConstantComposite %\w+ (%\w+)", code).group(1)
    code, count = re.subn(
        rf"({width} = OpSpecConstant %\w+) 1\n", rf"\1 {threads}\n", code
    )
    assert count == 1, code
    return run_code(tmp_path, None, code, buffers, PATCHES)


def spirv_text(tmp_path, source):
    """``source`` as glslang compiles it, in assembly, whose variables belong to the stage."""
    if not (shutil.which("glslangValidator") and shutil.which("spirv-dis")):
        pytest.skip("needs glslangValidator and spirv-dis")
    path, binary = tmp_path / "source.tesc", tmp_path / "source.spv"
    path.write_text(source)
    subprocess.run(
        ["glslangValidator", "-V", str(path), "-o", str(binary)],
        check=True,
        capture_output=True,
    )
    return subprocess.run(
        ["spirv-dis", str(binary)], check=True, capture_output=True, text=True
    ).stdout


def control_model(points_in, bias):
    """The input points of each patch and what CONTROL writes for it."""
    inputs, outputs, data, factors = [], [], [], []
    for patch in range(PATCHES):
        points = [
            {
                "n": [patch + 0.5 * i, 2.0 - i, 0.25 * i],
                "uv": [i + 1.0, patch - 0.5 * i],
                "weight": 1.0 + 0.5 * i + patch,
                "position": [i + 1.0, patch * 2.0, -float(i), 1.0],
            }
            for i in range(points_in)
        ]
        inputs += points
        written = []
        for i in range(3):
            follower = points[(i + 1) % points_in]
            written.append(
                {
                    "n": [value + patch for value in points[i]["n"]],
                    "uv": follower["uv"],
                    "position": [
                        value * points[i]["weight"] for value in follower["position"]
                    ],
                }
            )
        outputs += written
        data.append(
            [points[i]["weight"] for i in range(3)]
            + [9.0, 0.5]
            + [a + b for a, b in zip(written[1]["uv"], written[2]["uv"])]
        )
        sums = [sum(point["position"]) for point in written]
        factors.append(
            [sums[i] - sums[(i + 1) % 3] for i in range(3)]
            + [bias if patch == 1 else bias + points_in]
        )
    return inputs, outputs, data, factors


@pytest.mark.parametrize("points_in", [3, 5])
@pytest.mark.parametrize("language", ["glsl", "crossgl", "spirv"])
def test_control_stage_runs_one_threadgroup_per_patch(tmp_path, language, points_in):
    source, name = CONTROL, "control.tesc"
    if language == "crossgl":
        path = tmp_path / "source.tesc"
        path.write_text(CONTROL)
        source, name = crosstl.translate(str(path), backend="cgl"), "control.cgl"
    elif language == "spirv":
        source, name = spirv_text(tmp_path, CONTROL), "control.spvasm"
    metal = metal_of(tmp_path, source, name)
    assert re.search(r"kernel\s+void", metal) and "gl_InvocationID" not in metal
    # The host sets how many points an input patch has, three as the output's unless it does.
    metal, count = re.subn(r": uint\(3u?\);", f": uint({points_in});", metal)
    assert count == 1, metal
    bias = 0.25
    points, written, data, factors = control_model(points_in, bias)
    pad = [0.0]
    buffers = {
        "params": ("f", [bias, 0.0, 0.0, 0.0]),
        "main_input_points": (
            "f",
            [
                value
                for point in points
                for value in (
                    point["n"]
                    + pad
                    + point["uv"]
                    + pad * 2
                    + [point["weight"]]
                    + pad * 3
                    + point["position"]
                )
            ],
        ),
        "main_output_points": ("f", [0.0] * len(written) * 12),
        "main_patch_data": ("f", [0.0] * PATCHES * 8),
        "main_tessellation_factors": ("f", [0.0] * PATCHES * 4),
    }
    order = {
        name: int(index)
        for name, index in re.findall(r"(\w+) \[\[buffer\((\d+)\)\]\]", metal)
    }
    assert set(order) == set(buffers)
    names = sorted(order, key=order.get)
    got = dict(
        zip(names, values(tmp_path, metal, [buffers[name] for name in names], 3))
    )
    records = got["main_output_points"]
    assert [
        {
            "n": records[i : i + 3],
            "uv": records[i + 4 : i + 6],
            "position": records[i + 8 : i + 12],
        }
        for i in range(0, len(records), 12)
    ] == written
    records = got["main_patch_data"]
    assert [
        records[i : i + 5] + records[i + 6 : i + 8] for i in range(0, len(records), 8)
    ] == data
    records = got["main_tessellation_factors"]
    assert [records[i : i + 4] for i in range(0, len(records), 4)] == factors


ARRAYS = """#version 450
layout(vertices = 4) out;
layout(location = 0) in float weights[][3];
layout(location = 0) out float scaled[][3];
layout(location = 3) out mat3 basis[];
layout(location = 7) patch out vec4 colours[2];
layout(location = 9) patch out Bend { vec2 bends[2]; float reach; };
void grow(out float first, inout vec4 position) { first = 2.0; position += 1.0; }
void main() {
    for (int k = 0; k < 3; k++) scaled[gl_InvocationID][k] = weights[gl_InvocationID][k] * float(scaled.length());
    basis[gl_InvocationID][1] = vec3(gl_in.length());
    gl_out[gl_InvocationID].gl_Position = gl_in[0].gl_Position;
    grow(scaled[gl_InvocationID][1], gl_out[gl_InvocationID].gl_Position);
    colours[gl_InvocationID & 1] = vec4(1.0);
    bends[1] = vec2(3.0);
    reach = bends[1].x;
    gl_TessLevelOuter[0] = gl_TessLevelOuter[1] = gl_TessLevelOuter[2] = gl_TessLevelOuter[3] = 3.0;
    gl_TessLevelInner[0] = gl_TessLevelInner[1] = 5.0;
}
"""


def test_arrays_matrices_and_blocks_without_a_name(tmp_path):
    metal = metal_of(tmp_path, ARRAYS)
    flat = " ".join(metal.split())
    assert (
        "struct main_OutputPoint { float scaled[3]; float3x3 basis; float4 gl_Position; };"
        in flat
    )
    assert (
        "struct main_PatchData { float4 colours[2]; float2 bends[2]; float reach; };"
        in flat
    )
    # A patch has four points here, and an unsized input array GLSL's 32.
    assert "float(4)" in metal and "float3(32)" in metal
    assert "MTLQuadTessellationFactorsHalf" in metal
    assert_metal_compiles(tmp_path, metal)


def control(body, vertices=3, declarations=""):
    return (
        f"#version 450\nlayout(vertices = {vertices}) out;\n"
        "layout(location = 0) in vec4 inPosition[];\nlayout(location = 0) out vec4 outPosition[];\n"
        f"{declarations}void main() {{\n"
        "    outPosition[gl_InvocationID] = inPosition[gl_InvocationID];\n"
        f"    {body}\n}}\n"
    )


LEVELS = "".join(
    f"gl_TessLevel{name}[{index}] = 2.0; "
    for name, count in (("Outer", 4), ("Inner", 2))
    for index in range(count)
)


@pytest.mark.parametrize(
    ("vertices", "body", "patch"),
    [
        (4, LEVELS, "Quad"),
        # Three points make a triangle, whose stage may set all of GLSL's levels.
        (3, LEVELS, "Triangle"),
        (16, "gl_TessLevelOuter[2] = 1.0; gl_TessLevelInner[0] = 1.0;", "Triangle"),
        (4, "gl_TessLevelOuter[gl_InvocationID] = 1.0;", "Quad"),
    ],
)
def test_the_levels_name_the_domain_without_an_evaluation_stage(
    tmp_path, vertices, body, patch
):
    metal = metal_of(tmp_path, control(body, vertices))
    assert f"MTL{patch}TessellationFactorsHalf" in metal


def test_hlsl_names_the_same_domain(tmp_path):
    path = tmp_path / "control.tesc"
    path.write_text(control(LEVELS))
    assert '[domain("tri")]' in crosstl.translate(str(path), backend="directx")


BOTH = """
shader main {
    in vec4 inPosition @location(0)[];
    out vec4 cage @location(0)[4];
    patch out vec4 extra @location(1);
    patch in vec4 extra @location(1);
    in vec4 point @location(0)[];
    out vec4 colour @location(0);
    tessellation_control {
        layout(vertices = 4) out;
        float level(int i) { return cage[i].x + extra.y; }
        void main() {
            cage[gl_InvocationID] = inPosition[gl_InvocationID] * 2.0;
            extra = vec4(1.0);
            barrier();
            for (int i = 0; i < 4; i++) { gl_TessLevelOuter[i] = level(i); }
            gl_TessLevelInner[0] = 1.0;
            gl_TessLevelInner[1] = 1.0;
        }
    }
    tessellation_evaluation {
        layout(quads, equal_spacing, ccw) in;
        void main() {
            gl_Position = point[0] * gl_TessCoord.x + point[gl_PatchVerticesIn - 1] * gl_TessCoord.y;
            colour = extra;
        }
    }
}
"""


def test_both_stages_become_a_kernel_and_a_patch_function(tmp_path):
    metal = metal_of(tmp_path, BOTH, "patch.cgl")
    # The evaluation stage declares the domain, which a loop over the levels doesn't tell.
    assert "MTLQuadTessellationFactorsHalf" in metal
    assert "[[patch(quad, 4)]]" in metal
    vertex = metal[metal.index("[[patch(quad, 4)]]") :]
    assert "main_output_points" not in vertex and "[[buffer(" not in vertex
    assert_metal_compiles(tmp_path, metal)


@pytest.mark.parametrize(
    ("source", "phrase"),
    [
        (
            control("gl_TessLevelOuter[0] = gl_TessLevelOuter[1] = 1.0;"),
            "not the 'isoline' domain",
        ),
        (
            control("for (int i = 0; i < 4; i++) gl_TessLevelOuter[i] = 1.0;"),
            "to name the domain",
        ),
        (
            control("vec4 all[] = outPosition; " + LEVELS),
            "other than by element",
        ),
        (
            control(
                "gl_out[gl_InvocationID].gl_ClipDistance[0] = 1.0; " + LEVELS,
                declarations="out gl_PerVertex { float gl_ClipDistance[1]; } gl_out[];\n",
            ),
            "gl_out[].gl_ClipDistance",
        ),
    ],
    ids=["isolines", "unknown-domain", "whole-array", "clip-distance"],
)
def test_forms_without_a_kernel_are_refused(tmp_path, source, phrase):
    with pytest.raises(MetalTessellationControlError) as raised:
        metal_of(tmp_path, source)
    assert phrase in str(raised.value)
