"""Derivatives and implicit samples of a compute stage whose thread group forms quads (Shader Model 6.6).

``t.Sample(s, uv)`` in such an HLSL kernel picks its mip level from the quad, but every target read level 0. Metal,
WGSL and rust-gpu have no derivatives outside fragment functions, so the quad's values are exchanged there.
"""

import pytest

import crosstl
from crosstl.project.directx_toolchain import dxc_profile_for_source
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

LANGUAGES = {
    "directx": "hlsl",
    "opengl": "glsl",
    "vulkan": "spirv",
    "wgsl": "wgsl",
    "slang": "slang",
    "metal": "metal",
}
WITHOUT_DERIVATIVES = ("metal", "wgsl", "rust")

DERIVATIVES = """RWStructuredBuffer<float> O : register(u0);
float slope(float v) { return ddx(v) * 10 + ddy_coarse(v); }
[numthreads(SIZE)] void main(uint3 p : SV_DispatchThreadID, uint i : SV_GroupIndex) {
    float v = p.x * p.x + 100 * p.y * p.y + p.x * p.y * 7;
    float plane = SLOPE;
    O[i] = ddx_fine(v);
    O[COUNT + i] = ddy_fine(v);
    O[COUNT * 2 + i] = QuadReadAcrossDiagonal(v) + QuadReadLaneAt(v, 2) * 3;
    O[COUNT * 3 + i] = slope(plane) * 100 + fwidth(plane);
}
"""

SAMPLES = """Texture2D<float4> t : register(t0); Texture2DArray<float4> a : register(t1);
SamplerState s : register(s0); SamplerComparisonState c : register(s1);
Texture2D<float> depth : register(t2); RWStructuredBuffer<float4> O : register(u0);
[numthreads(4, 4, 1)] void main(uint3 p : SV_DispatchThreadID) {
    float2 uv = float2(p.xy) * 0.3;
    O[p.x] = t.Sample(s, uv) + t.SampleBias(s, uv, 1) + a.Sample(s, float3(uv, 2));
}
"""

# A bias has no meaning at a fixed level.
WITHOUT_QUADS = SAMPLES.replace("(4, 4, 1)", "(3, 3, 1)").replace(
    " + t.SampleBias(s, uv, 1)", ""
)

SHARED = """shader Shared {
    texture2D t; sampler s;
    RWStructuredBuffer<vec4> O @ register(u7);
    struct Input { vec2 uv @ TEXCOORD0; };
    vec4 read(vec2 uv) { return texture(t, s, uv) + vec4(dFdx(uv), dFdy(uv)); }
    fragment { vec4 main(Input i) @ gl_FragColor { return read(i.uv); } }
    compute {
        layout(derivative_group_quadsKHR) in;
        @ numthreads(4, 4, 1)
        void main(uvec3 p @ gl_GlobalInvocationID) { O[p.x] = read(vec2(p.xy) * 0.3); }
    }
}
"""


def _translate(tmp_path, source, target, suffix=".hlsl"):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def _derivatives(size, slope):
    count = 1
    for extent in size:
        count *= extent
    return (
        DERIVATIVES.replace("SIZE", ", ".join(map(str, size)))
        .replace("SLOPE", slope)
        .replace("COUNT", str(count))
    )


def _expected(size, lanes, slope):
    """What the kernel leaves, where ``lanes(x, y)`` are the four positions of the quad and the invocation's lane."""

    def value(position):
        x, y = position
        return x * x + 100 * y * y + 7 * x * y

    rows = ([], [], [], [])
    for y in range(size[1]):
        for x in range(size[0]):
            quad, lane = lanes(x, y)
            values = [value(position) for position in quad]
            rows[0].append(values[lane | 1] - values[lane & 2])
            rows[1].append(values[lane | 2] - values[lane & 1])
            rows[2].append(values[lane ^ 3] + values[2] * 3)
            rows[3].append(slope)
    return [float(number) for row in rows for number in row]


def _two_by_two(x, y):
    left, top = x & ~1, y & ~1
    quad = [(left, top), (left + 1, top), (left, top + 1), (left + 1, top + 1)]
    return quad, (x & 1) + 2 * (y & 1)


def _consecutive(x, y):
    first = x & ~3
    return [(first + lane, y) for lane in range(4)], x & 3


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize(
    "size, lanes, slope, found_slope",
    [
        # d/dx is 3 and d/dy is 5 in a 2x2 quad.
        ((8, 4, 1), _two_by_two, "p.x * 3.0 + p.y * 5.0", 35 * 100 + 8),
        # Lanes 0 and 1 lie side by side, lanes 0 and 2 on top of each other: 3 and 6.
        ((12, 1, 1), _consecutive, "p.x * 3.0", 36 * 100 + 9),
    ],
)
def test_derivatives_and_quad_reads_use_the_thread_groups_quads(
    tmp_path, size, lanes, slope, found_slope, target
):
    expected = _expected(size, lanes, found_slope)

    found = kernel_values(
        tmp_path,
        _derivatives(size, slope),
        target,
        [("f", [0.0] * len(expected))],
        1,
        suffix=".hlsl",
    )

    assert found[0] == expected


@pytest.mark.parametrize("target", [*LANGUAGES, "rust"])
def test_an_implicit_sample_keeps_its_mip_level(tmp_path, target):
    code = _translate(tmp_path, SAMPLES, target)

    if target in {"directx", "slang"}:
        assert "SampleLevel" not in code
        assert code.count(".Sample(") == 2
    if target == "metal":
        assert code.count("gradient2d(") == 3
        assert "level(" not in code
    if target == "wgsl":
        assert code.count("textureSampleGrad(") == 3
        assert "textureSampleLevel" not in code
    language = LANGUAGES.get(target)
    if language and validators.available(language):
        verdict = validators.validate(language, code)
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize("target", ["directx", "slang", "metal", "wgsl"])
def test_a_thread_group_without_quads_samples_level_0(tmp_path, target):
    source = WITHOUT_QUADS

    code = _translate(tmp_path, source, target)

    assert "gradient2d" not in code
    assert "Grad" not in code
    assert ".Sample(" not in code


@pytest.mark.parametrize("target", LANGUAGES)
def test_a_function_shared_with_a_fragment_stage_keeps_its_derivatives(
    tmp_path, target
):
    code = _translate(tmp_path, SHARED, target, suffix=".cgl")

    if target == "metal":
        assert "dfdx(" in code
        assert "gradient2d(" in code
    if target == "wgsl":
        assert "dpdx(" in code
        assert "textureSampleGrad(" in code
        assert "textureSample(" in code
    language = LANGUAGES[target]
    if validators.available(language):
        for stage in ("fragment", "compute"):
            verdict = validators.validate(language, code, stage)
            assert verdict.accepted, verdict.log


@pytest.mark.parametrize("target", ["directx", "slang"])
def test_quads_that_the_thread_group_cannot_form_are_refused(tmp_path, target):
    source = SHARED.replace("quadsKHR", "linearKHR")

    with pytest.raises(ValueError, match="4x4x1 forms 2x2 quads"):
        _translate(tmp_path, source, target, suffix=".cgl")


@pytest.mark.parametrize("target", [*LANGUAGES, "rust"])
def test_derivatives_without_quads_are_refused(tmp_path, target):
    with pytest.raises(ValueError):
        _translate(tmp_path, _derivatives((3, 1, 1), "p.x"), target)


@pytest.mark.parametrize("target", WITHOUT_DERIVATIVES)
def test_a_level_query_is_refused_where_only_fragments_have_it(tmp_path, target):
    source = SAMPLES.replace(
        "t.SampleBias(s, uv, 1)", "t.CalculateLevelOfDetail(s, uv)"
    )

    with pytest.raises(ValueError, match="textureQueryLod"):
        _translate(tmp_path, source, target)


def test_the_shader_model_of_derivatives_depends_on_the_stage(tmp_path):
    kernel = _translate(tmp_path, SAMPLES, "directx")
    without_quads = _translate(tmp_path, WITHOUT_QUADS, "directx")

    assert dxc_profile_for_source("cs_6_0", kernel) == "cs_6_6"
    assert dxc_profile_for_source("cs_6_0", without_quads) == "cs_6_0"
    pixel = "float4 main(float2 uv : TEXCOORD) : SV_Target { return ddx(uv).xyxy; }"
    assert dxc_profile_for_source("ps_6_0", pixel) == "ps_6_0"
