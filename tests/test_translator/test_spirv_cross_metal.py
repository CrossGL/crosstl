"""Forms that SPIRV-Cross writes in Metal, and some that other targets refused or wrote wrongly because of them."""

import pytest

import crosstl
from tools.coverage import validators

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
LANGUAGES = {
    "directx": "hlsl",
    "opengl": "glsl",
    "vulkan": "spirv",
    "wgsl": "wgsl",
    "slang": "slang",
}
SELECTED = """
template <typename F> struct SpvHalfTypeSelector;
template <> struct SpvHalfTypeSelector<float> { public: using H = half; };
template<uint N> struct SpvHalfTypeSelector<vec<float, N>> { using H = vec<half, N>; };
template <typename F> struct Wider { typedef F Same; };
template<typename F, typename H = typename SpvHalfTypeSelector<F>::H>
[[clang::optnone]] F spvQuantizeToF16(F fval) { H hval = H(fval); return F(hval); }
template<typename F, typename S = typename Wider<F>::Same> F twice(F v) { return S(v) * S(2); }
kernel void main0(device packed_float3* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    float3 v = o[i];
    o[i] = spvQuantizeToF16(v) + spvQuantizeToF16(v.x) + twice(v);
}
"""


def translated(tmp_path, source, target, stage="compute", suffix=".metal"):
    """The translation of ``source``, which the target's own compiler accepts where there is one."""
    path = tmp_path / f"program{suffix}"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    language = LANGUAGES[target]
    if validators.available(language):
        verdict = validators.validate(language, code, stage)
        assert verdict.accepted, verdict.log
    return code


@pytest.mark.parametrize("target", LANGUAGES)
def test_a_default_type_is_a_member_of_any_name(tmp_path, target):
    assert "SpvHalfTypeSelector" not in translated(tmp_path, HEADER + SELECTED, target)


@pytest.mark.parametrize("target", LANGUAGES)
def test_a_name_of_a_glsl_built_in_is_the_programs_own(tmp_path, target):
    source = HEADER + """
constant uint3 gl_WorkGroupSize [[maybe_unused]] = uint3(8u, 4u, 1u);
uint lanes(uint4 ballot, uint gl_SubgroupSize) { return popcount(ballot.x) + gl_SubgroupSize; }
kernel void main0(device uint* o [[buffer(0)]], uint gl_LocalInvocationIndex [[thread_index_in_threadgroup]]) {
    o[gl_LocalInvocationIndex] = lanes(uint4(gl_LocalInvocationIndex), 3u) + gl_WorkGroupSize.y;
}
"""

    code = translated(tmp_path, source, target)

    assert "SubgroupSize" not in code.replace("glSubgroupSize", "")
    if (
        target != "vulkan"
    ):  # It names the constant of the group size that the host sets so.
        assert "WorkGroupSize" not in code.replace("glWorkGroupSize", "")


def test_a_stencil_member_keeps_its_type_in_glsl(tmp_path):
    source = HEADER + """
struct main0_out { float4 color [[color(0)]]; uint gl_FragStencilRefARB [[stencil]]; };
fragment main0_out main0(float4 at [[position]]) {
    main0_out out = {};
    out.color = at;
    out.gl_FragStencilRefARB = uint(at.x);
    return out;
}
"""

    assert "gl_FragStencilRefARB = int(" in translated(
        tmp_path, source, "opengl", "fragment"
    )


@pytest.mark.parametrize("start", ["= {}", "; o.at = float4(1); VOut p = o; o = p"])
def test_glsl_declares_an_output_structure_that_is_used_whole(tmp_path, start):
    source = HEADER + """
struct VOut { float4 at [[position]]; };
vertex VOut main0(uint i [[vertex_id]]) { VOut o START; o.at.x += float(i); return o; }
""".replace("START", start)

    assert "struct VOut" in translated(tmp_path, source, "opengl", "vertex")


@pytest.mark.parametrize("target", LANGUAGES)
def test_a_structure_may_have_the_name_of_a_buffer_type(tmp_path, target):
    source = HEADER + """
struct RWStructuredBuffer { uint _member0[1]; };
struct RWStructuredBuffer_1 { float2 _member0[1]; };
kernel void main0(device RWStructuredBuffer& a [[buffer(0)]], device RWStructuredBuffer_1& b [[buffer(1)]]) {
    b._member0[0u] = float2(a._member0[0u]);
}
"""

    translated(tmp_path, source, target)


@pytest.mark.parametrize("given", ["intersection_params()", "0xFFu, params"])
@pytest.mark.parametrize("target", LANGUAGES)
def test_a_ray_query_starts_with_default_parameters(tmp_path, target, given):
    source = HEADER + """
using namespace metal::raytracing;
kernel void main0(instance_acceleration_structure scene [[buffer(0)]], device float* o [[buffer(1)]]) {
    intersection_params params;
    params.assume_geometry_type(geometry_type::triangle);
    intersection_query<instancing, triangle_data> query;
    query.reset(ray(float3(0), float3(0, 0, 1), 0.0, 1.0), scene, GIVEN);
    while (query.next()) {}
    o[0] = query.get_committed_distance();
}
""".replace("GIVEN", given)

    translated(tmp_path, source, target)


INTERPOLANTS = HEADER + """
struct In {
    interpolant<float2, interpolation::perspective> uv [[user(locn0)]];
    interpolant<float, interpolation::no_perspective> depth [[user(locn1)]];
};
fragment float4 main0(In in [[stage_in]], uint s [[sample_id]]) {
    auto a = in.uv.interpolate_at_sample(s) + in.uv.interpolate_at_offset(float2(0.75, 0.25));
    return float4(a, in.depth.interpolate_at_centroid(), in.depth.interpolate_at_center());
}
"""


@pytest.mark.parametrize(
    "target, wanted",
    [
        (
            "directx",
            [
                "EvaluateAttributeAtSample(",
                "EvaluateAttributeCentroid(",
                "EvaluateAttributeSnapped(",
                "noperspective",
            ],
        ),
        (
            "opengl",
            [
                "interpolateAtSample(",
                "interpolateAtCentroid(",
                "interpolateAtOffset(",
                "- 0.5",
                "noperspective",
            ],
        ),
        (
            "vulkan",
            [
                "InterpolateAtSample",
                "InterpolateAtCentroid",
                "InterpolateAtOffset",
                "NoPerspective",
            ],
        ),
    ],
)
def test_an_interpolant_is_an_input_that_is_interpolated_again(
    tmp_path, target, wanted
):
    code = translated(tmp_path, INTERPOLANTS, target, "fragment")

    assert [name for name in wanted if name not in code] == []


def test_an_interpolant_has_no_value_without_its_methods(tmp_path):
    source = INTERPOLANTS.replace("in.depth.interpolate_at_center()", "in.depth")

    with pytest.raises(ValueError, match="uses an interpolant in another way"):
        translated(tmp_path, source, "opengl", "fragment")


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl"])
def test_a_table_of_tables_is_a_constant_of_the_program(tmp_path, target):
    source = """
shader main {
  constant float[2][3] table = float[2][3](float[3](1.0, 2.0, 3.0), float[3](4.0, 5.0, 6.0));
  float at(in constant float[2][3] src, int i) { return src[i][1]; }
  float in_row(in constant float[3] src, int i) { return src[i]; }
  compute {
    layout(local_size_x = 1) in;
    void main(RWStructuredBuffer<float> o @buffer(0), uvec3 g @gl_GlobalInvocationID) {
      o[0] = at(table, int(g.x)) + in_row(table[1], 2);
    }
  }
}
"""

    translated(tmp_path, source, target, suffix=".cgl")
