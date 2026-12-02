"""Slang input: ``IsHelperLane()`` and an indexed sample result.

slangc accepts ``IsHelperLane()`` in fragment entry points only (E36107 in a compute entry point), and the importer
reads it as CrossGL's ``gl_HelperInvocation``, as the HLSL importer does for a pixel shader. The Slang generator
writes the component ``textureLod(...)[0]`` of a sample assigned to a ``float`` without taking the ``float`` for the
type of the ``float4`` sample.
"""

import shutil
import subprocess

import crosstl

HELPER = """[shader("fragment")]
float4 main(float2 uv : TEXCOORD0) : SV_Target {
    return float4(uv, IsHelperLane() ? 1.0 : 0.0, 1.0);
}
"""

USER_HELPER = """bool IsHelperLane() { return true; }
[shader("fragment")]
float4 main(float2 uv : TEXCOORD0) : SV_Target {
    return float4(uv, IsHelperLane() ? 1.0 : 0.0, 1.0);
}
"""

INDEXED_SAMPLE = """shader main {
    texture2D tex @set(0) @binding(0);
    sampler smp @set(0) @binding(1);
    RWStructuredBuffer<float> outp @set(0) @binding(2);
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {
            float a = textureLod(tex, smp, vec2(0.25, 0.5), 0.0)[0];
            outp[0] = a + textureLod(tex, smp, vec2(0.5, 0.5), 0.0)[1];
        }
    }
}
"""


def translate(tmp_path, source, suffix, backend):
    path = tmp_path / f"probe{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend)


def slangc(tmp_path, source, stage):
    compiler = shutil.which("slangc")
    if compiler is None:
        return
    path = tmp_path / "round_trip.slang"
    path.write_text(source, encoding="utf-8")
    result = subprocess.run(
        [compiler, str(path), "-target", "spirv", "-entry", "main", "-stage", stage]
        + ["-o", str(tmp_path / "round_trip.spv")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_is_helper_lane_imports_as_the_helper_invocation_value(tmp_path):
    crossgl = translate(tmp_path, HELPER, ".slang", "cgl")

    assert "(gl_HelperInvocation ? 1.0 : 0.0)" in crossgl
    assert "IsHelperLane" not in crossgl


def test_imported_helper_lane_reaches_glsl_and_slang(tmp_path):
    glsl = translate(tmp_path, HELPER, ".slang", "opengl")
    slang = translate(tmp_path, HELPER, ".slang", "slang")

    assert "gl_HelperInvocation" in glsl
    assert "IsHelperLane()" in slang
    slangc(tmp_path, slang, "fragment")


def test_a_user_function_named_is_helper_lane_is_kept(tmp_path):
    crossgl = translate(tmp_path, USER_HELPER, ".slang", "cgl")

    assert "IsHelperLane()" in crossgl
    assert "gl_HelperInvocation" not in crossgl


def test_an_indexed_sample_assigned_to_a_float_is_written(tmp_path):
    slang = translate(tmp_path, INDEXED_SAMPLE, ".cgl", "slang")

    assert ".SampleLevel(smp, float2(0.25, 0.5), 0.0)[0]" in slang
    assert ".SampleLevel(smp, float2(0.5, 0.5), 0.0)[1]" in slang
    slangc(tmp_path, slang, "compute")
