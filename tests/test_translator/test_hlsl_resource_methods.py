"""HLSL's raw gathers, Shader Model 6.8 barriers, loads with an offset and two-argument ``frexp``/``modf``.

``GatherRaw`` and ``Barrier`` were unknown functions in every target but HLSL. ``Load`` of a texture with unsigned
coordinates and an offset was invalid GLSL and WGSL, and WGSL gave the second value of ``frexp`` the wrong type.
"""

import pytest

import crosstl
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

RAW_GATHERS = """Texture2D<{small}> t : register(t1); Texture2D<uint> c[2] : register(t2);
SamplerState s; RWStructuredBuffer<uint> O : register(u7);
[numthreads(4, 4, 1)] void main(uint3 p : SV_DispatchThreadID) {{
    uint4 y = c[1].GatherRaw(s, float2(p.yz));
    y += t.GatherRaw(s, float2(p.xy)) + t.GatherRaw(s, float2(p.xy), int2(1, 2));
    O[0] = y.x + y.w;
}}
"""

BARRIERS = """RWStructuredBuffer<float> O : register(u0);
globallycoherent RWStructuredBuffer<float> Q : register(u1);
groupshared float g[4];
[numthreads(4, 1, 1)] void main(uint i : SV_GroupIndex) {
    g[i] = i;
    Barrier(GROUP_SHARED_MEMORY, GROUP_SYNC | GROUP_SCOPE);
    O[i] = g[3 - i];
    Barrier(UAV_MEMORY, DEVICE_SCOPE);
    Q[i] = O[i];
    Barrier(ALL_MEMORY, GROUP_SCOPE | GROUP_SYNC);
}
"""

OFFSET_LOADS = """Texture2D t : register(t0); Texture2DArray<uint4> a : register(t1);
Texture1D<float> o : register(t2); Texture3D v : register(t3); RWStructuredBuffer<float> O : register(u7);
[numthreads(4, 4, 1)] void main(uint3 p : SV_DispatchThreadID) {
    float4 x = t.Load(int3(p.xy, 0), int2(1, 2)) + a.Load(int4(p, 0), int2(-1, 2));
    x += o.Load(int2(p.x, 0), 3) + v.Load(int4(p, 0), int3(1, 2, -1));
    x += t.Load(uint3(p.xy, p.z), int2(1, 1)) + a.Load(uint4(p, 0));
    O[0] = x.x;
}
"""

SPLITS = """RWStructuredBuffer<float> O : register(u0);
[numthreads(4, 1, 1)] void main(uint i : SV_GroupIndex) {
    float2 v = float2(i * 3 + 0.75, -5.5 * i - 1);
    float2 exponent; float whole; float power;
    float2 fraction = frexp(v, exponent);
    O[i] = fraction.x + exponent.y * 10;
    O[4 + i] = modf(v.y, whole) + whole * 100;
    O[8 + i] = frexp(v.x, power) * exp2(power);
}
"""


def _translated(tmp_path, source, target):
    path = tmp_path / "shader.hlsl"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    language = LANGUAGES[target]
    if validators.available(language):
        verdict = validators.validate(language, code)
        assert verdict.accepted, verdict.log
    return code


@pytest.mark.parametrize("target", LANGUAGES)
@pytest.mark.parametrize("small", ["uint", "uint16_t"])
def test_a_raw_gather_reads_unsigned_texels(tmp_path, small, target):
    code = _translated(tmp_path, RAW_GATHERS.format(small=small), target)

    assert (code.count("GatherRaw") == 3) is (target == "directx")


def test_a_raw_gather_of_64_bit_texels_is_refused_outside_hlsl(tmp_path):
    source = RAW_GATHERS.replace("uint4 y", "uint64_t4 y").replace(
        "Texture2D<uint>", "Texture2D<uint64_t>"
    )
    path = tmp_path / "shader.hlsl"
    path.write_text(source.format(small="uint64_t"), encoding="utf-8")

    with pytest.raises(ValueError, match="GatherRaw"):
        crosstl.translate(str(path), backend="metal", format_output=False)


@pytest.mark.parametrize("target", LANGUAGES)
def test_a_barrier_of_shader_model_6_8_keeps_its_memory_and_scope(tmp_path, target):
    code = _translated(tmp_path, BARRIERS, target)

    if target == "directx":
        assert "GroupMemoryBarrierWithGroupSync()" in code
        assert "DeviceMemoryBarrier()" in code
        assert "AllMemoryBarrierWithGroupSync()" in code
    if target == "metal":
        assert code.count("threadgroup_barrier(") >= 2


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_barrier_of_shader_model_6_8_waits_for_the_group(tmp_path, target):
    buffers = [("f", [0.0] * 4), ("f", [0.0] * 4)]
    found = kernel_values(tmp_path, BARRIERS, target, buffers, 1, suffix=".hlsl")

    assert found[1] == [3.0, 2.0, 1.0, 0.0]


def test_barrier_flags_that_are_not_constant_stay_a_call(tmp_path):
    source = BARRIERS.replace("DEVICE_SCOPE", "DEVICE_SCOPE | i")
    path = tmp_path / "shader.hlsl"
    path.write_text(source, encoding="utf-8")

    with pytest.raises(ValueError, match="barrier flag UAV_MEMORY"):
        crosstl.translate(str(path), backend="metal", format_output=False)


def test_a_function_named_barrier_is_the_programs_own(tmp_path):
    source = """RWStructuredBuffer<int> O;
int Barrier(int a, int b) { return a * b; }
[numthreads(1, 1, 1)] void main(uint i : SV_GroupIndex) { O[i] = Barrier(2, 1); }
"""

    assert "MemoryBarrier" not in _translated(tmp_path, source, "directx")


@pytest.mark.parametrize("target", LANGUAGES)
def test_loads_take_unsigned_coordinates_and_an_offset(tmp_path, target):
    code = _translated(tmp_path, OFFSET_LOADS, target)
    if target == "metal":
        # Metal adds no signed vector to an unsigned one.
        assert "t.read(uint2((p.xy + uint2(int2(1, 2)))), uint(0))" in code


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_frexp_and_modf_write_their_second_value(tmp_path, target):
    found = kernel_values(
        tmp_path, SPLITS, target, [("f", [0.0] * 12)], 1, suffix=".hlsl"
    )

    # The exponents of -1, -6.5, -12 and -17.5 are 1, 3, 4 and 5.
    assert found[0] == pytest.approx(
        [10.75, 30.9375, 40.84375, 50.609375]
        + [-100.0, -600.5, -1200.0, -1700.5]
        + [0.75, 3.75, 6.75, 9.75]
    )
