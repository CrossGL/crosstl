"""Vulkan's built-in values, clocks and module requirements in HLSL, which DXC names with attributes.

See :mod:`crosstl.backend.DirectX.inline_spirv_builtins` and
:mod:`crosstl.translator.semantics.module_requirements`.
"""

import pytest

import crosstl
from crosstl.backend.DirectX.DirectxCrossGLCodeGen import DirectXImportRefused
from crosstl.translator.codegen.lowering_refusals import LoweringRefused
from crosstl.translator.semantics.module_requirements import (
    ExecutionModeUnsupportedError,
)
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

GROUPS = """
[[vk::ext_builtin_input(24)]] static const uint3 gl_NumWorkGroups;
[[vk::ext_builtin_input(/* NumWorkgroups */ 24)]] static const uint3 again;
namespace host { [[vk::ext_builtin_input(29)]] static const int lane; }
RWStructuredBuffer<int> o : register(u0);
uint total(uint again) { return again * gl_NumWorkGroups.x; }
[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    // A signed lane less 3 is negative, so halving it needs the sign.
    int half_lane = (host::lane - 3) / 2;
    { int3 again = 7; o[id.x] = again.y; }
    o[id.x] += (int) total(10) + (int) gl_NumWorkGroups.x + 100 * half_lane;
}
"""


def assert_valid(language, code, stage):
    if validators.available(language):
        verdict = validators.validate(language, code, stage)
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_kernel_reads_the_built_in_values(tmp_path, target):
    buffers = [("i", [0] * 12)]
    if target == "directx":
        # Direct3D has no such value: the host uploads the number of groups.
        buffers.append(("I", [3, 1, 1, 0]))
    values = kernel_values(tmp_path, GROUPS, target, buffers, 3, ".hlsl")
    assert values[0] == [7 + 30 + 3 + 100 * half for half in (-1, -1, 0, 0)] * 3


TRIANGLE = """
struct Hit { float2 bary; };
struct Payload { float3 colour; };
[[vk::ext_extension("SPV_KHR_ray_tracing_position_fetch")]]
[[vk::ext_capability(5336)]]
[[vk::ext_builtin_input(5335)]]
const static float3 corners[3];
[shader("closesthit")]
void main(inout Payload p, in Hit hit) { p.colour = corners[0] + corners[2] * hit.bary.x; }
"""


@pytest.mark.parametrize(
    ("target", "corner"),
    [
        ("directx", "TriangleObjectPositions().p2"),
        ("opengl", "gl_HitTriangleVertexPositionsEXT[2]"),
    ],
)
def test_a_hit_shader_reads_the_corners_of_its_triangle(tmp_path, target, corner):
    path = tmp_path / "hit.hlsl"
    path.write_text(TRIANGLE)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert corner in code
    assert "corners" not in code


def test_a_vertex_shader_writes_its_point_size(tmp_path):
    path = tmp_path / "points.hlsl"
    path.write_text(
        "[[vk::ext_builtin_output(1)]] static float size;\n"
        "[[vk::ext_builtin_input(4426)]] static const uint draw;\n"
        '[shader("vertex")] float4 main(float4 p : POSITION) : SV_Position '
        "{ size = draw / 2 + 1; return p; }\n"
    )
    code = crosstl.translate(str(path), backend="opengl", format_output=False)
    assert "gl_PointSize = " in code
    assert "uint(gl_DrawID" in code
    assert_valid("glsl", code, "vertex")


NAMED = """
struct V { float4 p : SV_Position; [[vk::builtin("PointSize")]] float size : A; };
V main([[vk::builtin("BaseInstance")]] int first : A, [[vk::builtin("DrawIndex")]] uint draw : B) {
    V v;
    v.p = float4(first, draw, 0, 1);
    v.size = 2;
    return v;
}
"""


@pytest.mark.parametrize("target", ["opengl", "vulkan"])
def test_a_vertex_shader_reads_the_named_built_ins(tmp_path, target):
    path = tmp_path / "named.hlsl"
    path.write_text(NAMED)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    language = {"opengl": "glsl", "vulkan": "spirv"}[target]
    assert_valid(language, code, "vertex")
    for name in ("gl_BaseInstance", "gl_DrawID", "gl_PointSize"):
        assert name in code


@pytest.mark.parametrize("target", ["directx", "metal"])
def test_a_named_built_in_is_no_user_input(tmp_path, target):
    """Direct3D and Metal have no number of the draw; the parameter used to become an attribute of the vertex."""
    path = tmp_path / "named.hlsl"
    path.write_text(NAMED)
    with pytest.raises(LoweringRefused, match="gl_DrawID"):
        crosstl.translate(str(path), backend=target)


@pytest.mark.parametrize(
    ("scope", "clock"),
    [("vk::SubgroupScope", "clockARB()"), ("1", "clockRealtimeEXT()")],
)
def test_a_kernel_reads_a_clock(tmp_path, scope, clock):
    path = tmp_path / "clock.hlsl"
    path.write_text(
        "RWStructuredBuffer<uint64_t> o;\n[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) "
        f"{{ o[id.x] = vk::ReadClock({scope}); }}\n"
    )
    code = crosstl.translate(str(path), backend="opengl", format_output=False)
    assert clock in code
    assert_valid("glsl", code, "compute")


def test_an_execution_mode_is_refused_outside_vulkan(tmp_path):
    path = tmp_path / "mode.hlsl"
    path.write_text(
        "[numthreads(1, 1, 1)] void main() { vk::ext_execution_mode(4462, 32); }\n"
    )
    with pytest.raises(ExecutionModeUnsupportedError, match="execution mode"):
        crosstl.translate(str(path), backend="metal")


REQUIREMENTS = """
RWStructuredBuffer<uint> o : register(u0);
[[vk::ext_capability(61)]] uint twice(uint x) { return x * 2; }
[[vk::ext_capability(61)]]
[[vk::ext_extension("SPV_KHR_storage_buffer_storage_class")]]
[numthreads(2, 1, 1)] void main(uint3 id : SV_DispatchThreadID) { o[id.x] = twice(id.x + 1); }
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_functions_with_module_requirements(tmp_path, target):
    values = kernel_values(tmp_path, REQUIREMENTS, target, [("I", [0, 0])], 1, ".hlsl")
    assert values[0] == [2, 4]


@pytest.mark.parametrize(
    ("declaration", "message"),
    [
        (
            "[[vk::ext_builtin_input(5253)]] static const uint x;",
            "no built-in for this number",
        ),
        (
            "[[vk::ext_builtin_input(24)]] static const float3 x;",
            "gl_NumWorkGroups is 'uint3'",
        ),
        ("[[vk::ext_builtin_output(9)]] static uint x;", "gl_Layer is 'int'"),
        ("[[vk::ext_storage_class(1)]] static float x;", "ext_storage_class"),
        (
            'struct S { [[vk::builtin("ViewportMaskNV")]] int x : A; };',
            "ViewportMaskNV",
        ),
        ("uint64_t x() { return vk::ReadClock(vk::WorkgroupScope); }", "ReadClock"),
    ],
)
def test_other_inline_variables_are_refused(tmp_path, declaration, message):
    path = tmp_path / "refused.hlsl"
    path.write_text(f"{declaration}\n[numthreads(1, 1, 1)] void main() {{ }}\n")
    with pytest.raises(DirectXImportRefused, match=message):
        crosstl.translate(str(path), backend="cgl")
