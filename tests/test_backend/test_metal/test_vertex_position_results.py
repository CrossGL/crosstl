"""Metal import marks the float4 result of a vertex function as the vertex position.

A vertex function, post-tessellation vertex functions included, that returns ``float4`` returns the vertex
position, and the ``[[position]]`` attribute cannot be written on it (MSL 4.1 section 5.2.3.3). The importer wrote
such a function with no result semantic, so SPIR-V wrote the position to an output at location 0, HLSL wrote a
domain shader without ``SV_Position`` and GLSL had no position to key a tessellation evaluation stage on.
"""

import shutil
import subprocess
import textwrap

import pytest

import crosstl

VERTEX = textwrap.dedent("""
    #include <metal_stdlib>
    using namespace metal;

    vertex float4 probe(uint vid [[vertex_id]], const device float4* positions [[buffer(0)]]) {
        return positions[vid];
    }
    """)

ALIASED_VERTEX = textwrap.dedent("""
    #include <metal_stdlib>
    using namespace metal;

    using Position = float4;

    vertex Position probe(uint vid [[vertex_id]], const device float4* positions [[buffer(0)]]) {
        return positions[vid];
    }
    """)

POST_TESSELLATION = textwrap.dedent("""
    #include <metal_stdlib>
    using namespace metal;

    struct ControlPoint {
        float4 position [[attribute(0)]];
    };

    struct Patch {
        patch_control_point<ControlPoint> control_points;
    };

    [[patch(quad, 4)]]
    vertex float4 probe(Patch patch [[stage_in]], float2 coord [[position_in_patch]]) {
        float4 a = mix(patch.control_points[0].position, patch.control_points[1].position, coord.x);
        float4 b = mix(patch.control_points[3].position, patch.control_points[2].position, coord.x);
        return mix(a, b, coord.y);
    }
    """)

STRUCT_VERTEX = textwrap.dedent("""
    #include <metal_stdlib>
    using namespace metal;

    struct VertexOut {
        float4 position [[position]];
        float4 color;
    };

    vertex VertexOut probe(uint vid [[vertex_id]], const device float4* positions [[buffer(0)]]) {
        VertexOut out;
        out.position = positions[vid];
        out.color = positions[vid].zyxw;
        return out;
    }
    """)

OTHER_FLOAT4_RESULTS = textwrap.dedent("""
    #include <metal_stdlib>
    using namespace metal;

    float4 shade(float4 value) {
        return value * 0.5;
    }

    fragment float4 probe(float4 position [[position]]) {
        return shade(position);
    }
    """)


def _translate(tmp_path, source, backend):
    path = tmp_path / "probe.metal"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(
        str(path), backend=backend, format_output=False, source_backend="metal"
    )


def _signature(crossgl, name):
    return next(line for line in crossgl.splitlines() if f" {name}(" in line)


@pytest.mark.parametrize(
    "source", [VERTEX, ALIASED_VERTEX], ids=["float4", "alias-of-float4"]
)
def test_vertex_float4_result_imports_as_the_position(tmp_path, source):
    crossgl = _translate(tmp_path, source, "cgl")

    assert _signature(crossgl, "probe").endswith("@gl_Position {")


def test_post_tessellation_float4_result_imports_as_the_position(tmp_path):
    crossgl = _translate(tmp_path, POST_TESSELLATION, "cgl")

    assert "tessellation_evaluation {" in crossgl
    assert _signature(crossgl, "probe").endswith("@gl_Position {")


def test_struct_result_keeps_its_member_position(tmp_path):
    crossgl = _translate(tmp_path, STRUCT_VERTEX, "cgl")

    assert "@gl_Position {" not in crossgl
    assert "vec4 position @gl_Position;" in crossgl


def test_helper_and_fragment_float4_results_are_not_positions(tmp_path):
    crossgl = _translate(tmp_path, OTHER_FLOAT4_RESULTS, "cgl")

    assert "@gl_Position" not in crossgl
    assert _signature(crossgl, "probe").endswith("@gl_FragCoord) {")


@pytest.mark.parametrize(
    "source", [VERTEX, POST_TESSELLATION], ids=["vertex", "post-tessellation"]
)
def test_spirv_writes_the_position_builtin(tmp_path, source):
    spirv = _translate(tmp_path, source, "vulkan")

    assert "BuiltIn Position" in spirv
    assert "_output_probe" not in spirv
    assembler, validator = shutil.which("spirv-as"), shutil.which("spirv-val")
    if assembler is None or validator is None:
        pytest.skip("spirv-as and spirv-val are not installed")
    (tmp_path / "probe.spvasm").write_text(spirv, encoding="utf-8")
    binary = tmp_path / "probe.spv"
    subprocess.run(
        [assembler, "--target-env", "vulkan1.1", "probe.spvasm", "-o", str(binary)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    result = subprocess.run(
        [validator, "--target-env", "vulkan1.1", str(binary)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_hlsl_domain_shader_returns_sv_position(tmp_path):
    hlsl = _translate(tmp_path, POST_TESSELLATION, "directx")

    assert '[shader("domain")]' in hlsl
    assert "SV_POSITION" in hlsl.upper()
    dxc = shutil.which("dxc")
    if dxc is None:
        pytest.skip("dxc is not installed")
    (tmp_path / "probe.hlsl").write_text(hlsl, encoding="utf-8")
    result = subprocess.run(
        [dxc, "-T", "ds_6_0", "-E", "DSMain", str(tmp_path / "probe.hlsl")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "source", [VERTEX, POST_TESSELLATION], ids=["vertex", "post-tessellation"]
)
def test_metal_round_trip_compiles(tmp_path, source):
    metal = _translate(tmp_path, source, "metal")

    assert "vertex float4 " in metal
    if shutil.which("xcrun") is None:
        pytest.skip("the Metal compiler is not installed")
    (tmp_path / "round_trip.metal").write_text(metal, encoding="utf-8")
    result = subprocess.run(
        [
            "xcrun",
            "-sdk",
            "macosx",
            "metal",
            "-c",
            str(tmp_path / "round_trip.metal"),
            "-o",
            str(tmp_path / "round_trip.air"),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0 and "unable to find utility" in result.stderr:
        pytest.skip("the Metal compiler is not installed")
    assert result.returncode == 0, result.stderr
