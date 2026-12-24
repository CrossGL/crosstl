"""Functions only Slang's core module declares, read from Slang and written back, and HLSL functions Slang lacks."""

import pytest

import crosstl
from tests.test_translator.test_memory_views import TARGETS, _results
from tests.test_translator.test_slang_builtin_spellings import compile_slang

HIT = """
struct Payload { float4 color; };
RWStructuredBuffer<float> o;
RWStructuredBuffer<int> ids;
RaytracingAccelerationStructure scene;
[shader("closesthit")]
void main(inout Payload p, in BuiltInTriangleIntersectionAttributes a) {
    ids[0] = GetClusterID();
    o[1] = GetSpherePositionAndRadius().w;
    o[2] = GetLssPositionsAndRadii()[1].x;
    float2x4 ends = GetLssPositionsAndRadii();
    o[3] = ends[0].w;
    o[4] = IsLssHit() ? 1 : 0;
    o[5] = IsSphereHit() ? 1 : 0;
    o[6] = RayCurrentTime();
    o[7] = HitTriangleVertexPosition(1).x;
    o[8] = ObjectToWorld3x4()[2].x;
    RayDesc ray;
    ray.Origin = float3(0, 0, 0);
    ray.Direction = float3(0, 0, 1);
    ray.TMin = 0;
    ray.TMax = 1;
    TraceMotionRay(scene, 0, 255, 0, 0, 0, ray, 0.5, p);
}
"""


def _translate(tmp_path, source, suffix, target="slang"):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def test_hit_functions_come_back(tmp_path):
    code = _translate(tmp_path, HIT, ".slang")
    # Row 1 of the matrix is the second end point, element [1][0] its x.
    for text in (
        "ids[0] = int(uint(GetClusterID()));",
        "(GetLssPositionsAndRadii())[1][0]",
        "ends[0][3]",
        "HitTriangleVertexPosition(1).x",
        "[2][0]",
        "TraceMotionRay(scene, 0, 255, 0, 0, 0, ray, 0.5, p);",
    ):
        assert text in code
    compile_slang(tmp_path, code, stage="closesthit")


def test_an_intersection_reports_an_optix_hit(tmp_path):
    source = """
    RWStructuredBuffer<uint> o;
    [shader("intersection")]
    void main() { o[0] = ReportHitOptix(0.5, 3u) ? 1 : 0; }
    """
    code = _translate(tmp_path, source, ".slang")
    assert "ReportHitOptix(0.5, 3u)" in code
    compile_slang(tmp_path, code, stage="intersection")


# Slang's own conversion, float16_t(x), is right too, but Mesa removes the pair of conversions and the rounding with it.
@pytest.mark.parametrize("target", [name for name in TARGETS if name != "slang"])
def test_the_conversion_to_half_rounds(tmp_path, target):
    source = """
    RWStructuredBuffer<uint> o;
    [shader("compute")] [numthreads(1, 1, 1)]
    void main(uint3 i : SV_DispatchThreadID) {
        o[1] = asuint(float(f32tof16_(asfloat(o[0]))));
        float2 v = float2(f32tof16_(float2(asfloat(o[0]), 70000.0)));
        o[2] = asuint(v.x);
    }
    """
    (words,) = _results(tmp_path, target, source, ".slang", [[0x3F801FFF, 0, 0]])
    assert words[1:] == [0x3F802000, 0x3F802000]


def test_debug_breaks_of_hlsl_and_slang_are_one(tmp_path):
    source = """
    RWStructuredBuffer<uint> o;
    [shader("compute")] [numthreads(1, 1, 1)] void main() { %s(); o[0] = 1; }
    """
    assert "debugBreak();" in _translate(tmp_path, source % "debugBreak", ".slang")
    assert "debugBreak();" in _translate(tmp_path, source % "DebugBreak", ".hlsl")


def test_hlsl_functions_that_slang_lacks_are_renamed_or_refused(tmp_path):
    source = """
    struct Payload { float4 color; };
    RWStructuredBuffer<uint> o;
    [shader("closesthit")]
    void main(inout Payload p, in BuiltInTriangleIntersectionAttributes a) { o[0] = %s; }
    """
    code = _translate(tmp_path, source % "ClusterID()", ".hlsl")
    assert "uint(GetClusterID())" in code
    compile_slang(tmp_path, code, stage="closesthit")
    with pytest.raises(Exception, match="noise"):
        _translate(tmp_path, source % "noise(p.color.x)", ".hlsl")
