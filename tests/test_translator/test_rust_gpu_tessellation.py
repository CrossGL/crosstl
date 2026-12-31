"""Tessellation stages in the rust-gpu output (:mod:`crosstl.translator.codegen.rust_gpu_tessellation`).

CrossGL's GLSL form of a tessellation stage (stage layouts, module-scope per-vertex arrays, the ``gl_TessLevel*``
built-ins) becomes one ``#[spirv(tessellation_control(...))]`` or ``#[spirv(tessellation_evaluation(...))]`` entry
point whose parameters are the interface; the HLSL form (hull and domain entry points, patch-constant function,
``InputPatch`` and ``OutputPatch``) is first rewritten into the GLSL form. Each crate compiles with rust-gpu for
Vulkan 1.1, as the coverage harness compiles Rust probes, when rust-gpu is available.
"""

from __future__ import annotations

import re
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.rust_refusals import RustLoweringRefused
from crosstl.translator.semantics import TessellationPatchUnsupportedError
from tools.coverage import rustgpu, validators

from .test_codegen.test_rust_codegen import generate_code, parse_code, tokenize_code


def _rust(source):
    return generate_code(parse_code(tokenize_code(source)))


def _assert_compiles(code, tmp_path, levels=()):
    """Link ``code`` as a rust-gpu shader crate, which validates the SPIR-V module rust-gpu writes."""
    command = rustgpu.command(rustgpu.TARGET)
    if not command:
        pytest.skip(
            "rust-gpu is not built; set CROSSTL_COVERAGE_RUST_GPU to a built checkout"
        )
    (tmp_path / "generated.rs").write_text(code, encoding="utf-8")
    result = subprocess.run(
        [*command, "generated.rs", "--out-dir", str(tmp_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr + "\n\n" + code
    # Older rust-gpu validators predate VUID 10880. Check the actual interface
    # variables, including both copies in a combined control/evaluation crate.
    module = str(tmp_path / "generated.spv")
    validate = validators.command("spirv-val")
    if validate:
        subprocess.run([*validate, "--target-env", "vulkan1.1", module], check=True)
    disassemble = validators.command("spirv-dis")
    if disassemble:
        assembly = subprocess.check_output(
            [*disassemble, "--raw-id", module], text=True
        )
        builtins = re.findall(
            r"OpDecorate (%\d+) BuiltIn TessLevel(Inner|Outer)", assembly
        )
        assert sorted(kind for _, kind in builtins) == sorted(levels)
        for variable, _ in builtins:
            assert f"OpDecorate {variable} Patch" in assembly
            assert any(
                variable in line.split()
                for line in assembly.splitlines()
                if "OpEntryPoint" in line
            )

        return assembly


def _input_length(assembly, stage, decoration):
    """Follow the entry input through its pointer and array to the SPIR-V length."""
    declarations = dict(re.findall(r"(%\d+) = (.*)", assembly))
    slots = re.search(rf'^\s*OpEntryPoint {stage} %\d+ "[^"]+" (.*)$', assembly, re.M)[
        1
    ]
    (slot,) = (
        key
        for key in slots.split()
        if f"OpDecorate {key} {decoration}\n" in assembly
        and declarations[key].endswith(" Input")
    )
    pointer = declarations[slot].split()[1]
    op, direction, array = declarations[pointer].split()
    assert (op, direction) == ("OpTypePointer", "Input")
    op, _, size = declarations[array].split()
    assert op == "OpTypeArray"
    op, _, value = declarations[size].split()
    assert op == "OpConstant"
    return int(value)


def _parameter(code, attribute, name, rust_type):
    pattern = (
        rf"#\[spirv\({re.escape(attribute)}\)\]\s*{name}\s*:\s*{re.escape(rust_type)}"
    )
    return re.search(pattern, code) is not None


_HLSL_PIPELINE = """
shader Pipeline {
    struct ControlPoint { vec3 position @ POSITION; };
    struct PatchConstants {
        float edges[3] @ SV_TessFactor;
        float inside @ SV_InsideTessFactor;
    };
    struct DomainOut { vec4 position @ SV_Position; };
    tessellation_control {
        PatchConstants constants(InputPatch<ControlPoint, 3> patch) {
            PatchConstants c;
            c.edges[0] = 2.0;
            c.edges[1] = 2.0;
            c.edges[2] = 2.0;
            c.inside = 3.0;
            return c;
        }
        ControlPoint main(InputPatch<ControlPoint, 3> patch, uint id @ SV_OutputControlPointID)
            @domain(tri) @partitioning(fractional_odd) @outputtopology(triangle_cw)
            @outputcontrolpoints(3) @patchconstantfunc(constants) {
            ControlPoint o;
            o.position = patch[id].position;
            return o;
        }
    }
    tessellation_evaluation {
        DomainOut main(PatchConstants c, OutputPatch<ControlPoint, 3> patch, vec3 bary @ SV_DomainLocation)
            @domain(tri) {
            DomainOut o;
            o.position = vec4(patch[0].position * bary.x + patch[1].position * bary.y
                + patch[2].position * bary.z, 1.0);
            return o;
        }
    }
}
"""


def test_hlsl_hull_and_domain_stages_become_rust_gpu_entry_points(tmp_path):
    code = _rust(_HLSL_PIPELINE)
    assert (
        "#[spirv(tessellation_control(output_vertices = 3, triangles, spacing_fraction_odd, vertex_order_cw))]"
        in code
    ), code
    # The domain stage states only its domain; it takes the hull's spacing and vertex order.
    assert (
        "#[spirv(tessellation_evaluation(triangles, spacing_fraction_odd, vertex_order_cw))]"
        in code
    ), code
    # A typed patch has a declared element count, including when passed by value.
    assert _parameter(code, "location = 0", "tc_in_position", "[Vec3; 3]"), code
    assert _parameter(code, "location = 0", "tc_out_position", "&mut [Vec3; 3]"), code
    assert _parameter(code, "location = 0", "te_in_position", "[Vec3; 3]"), code
    assert _parameter(code, "invocation_id", "gl_InvocationID", "i32"), code
    # The control stage writes the levels; the evaluation stage reads its own copies of them.
    assert _parameter(code, "tess_level_outer", "gl_TessLevelOuter", "&mut [f32; 4]")
    assert _parameter(code, "tess_level_inner", "gl_TessLevelInner", "&mut [f32; 2]")
    assert "let gl_TessLevelOuterIn = unsafe {" in code
    assert '"OpDecorate %var BuiltIn TessLevelOuter"' in code
    assert '"OpDecorate %var Patch"' in code
    for output in ("gl_TessLevelInner", "gl_TessLevelOuter"):
        assert f'"OpDecorate {{level}} Patch", level = in(reg) {output}' in code
    assert _parameter(code, "tess_coord", "gl_TessCoord", "Vec3"), code
    assert _parameter(code, "position", "gl_Position", "&mut Vec4"), code
    assert "gl_TessLevelOuter[2] = hs_patch.edges[2];" in code, code
    assert "gl_TessLevelInner[0] = hs_patch.inside;" in code, code
    assert "ds_patch.edges[1] = gl_TessLevelOuterIn[1];" in code, code
    assert "(*gl_Position) = ds_vertex.position;" in code, code
    assert "InputPatch" not in code and "OutputPatch" not in code
    assembly = _assert_compiles(code, tmp_path, ("Outer", "Inner", "Outer", "Inner"))
    if assembly:
        for stage in ("TessellationControl", "TessellationEvaluation"):
            assert _input_length(assembly, stage, "Location 0") == 3


@pytest.mark.parametrize("width", [4, 32])
def test_hlsl_hull_keeps_distinct_input_width_through_crossgl(width, tmp_path):
    source = tmp_path / "hull.hlsl"
    source.write_text(
        f"""
        struct ControlPoint {{ float4 position : POSITION; }};
        struct Factors {{ float edges[3] : SV_TessFactor; float inside : SV_InsideTessFactor; }};
        Factors constants(InputPatch<ControlPoint, {width}> patch) {{
            Factors p;
            p.edges[0] = 1; p.edges[1] = 1; p.edges[2] = 1; p.inside = 1;
            return p;
        }}
        [domain("tri")] [partitioning("integer")] [outputtopology("triangle_cw")]
        [outputcontrolpoints(3)] [patchconstantfunc("constants")]
        ControlPoint main(InputPatch<ControlPoint, {width}> patch, uint id : SV_OutputControlPointID) {{
            ControlPoint p;
            p.position = patch[{width-1} - id].position * 2.0;
            return p;
        }}
        """,
        encoding="utf-8",
    )
    saved = source.with_suffix(".cgl")
    saved.write_text(
        crosstl.translate(str(source), backend="cgl", format_output=False),
        encoding="utf-8",
    )
    code = crosstl.translate(str(source), backend="rust", format_output=False)
    assert code == crosstl.translate(str(saved), backend="rust", format_output=False)
    assert _parameter(code, "location = 0", "tc_in_position", f"[Vec4; {width}]")
    assert _parameter(code, "location = 0", "tc_out_position", "&mut [Vec4; 3]")
    assert f"tc_in_position[({width - 1} - id) as usize]" in code
    assembly = _assert_compiles(code, tmp_path, ("Outer", "Inner"))
    if assembly:
        assert _input_length(assembly, "TessellationControl", "Location 0") == width


def test_linked_patch_builtins_use_each_stages_own_input_length(tmp_path):
    source = _HLSL_PIPELINE.replace(
        "InputPatch<ControlPoint, 3>", "InputPatch<ControlPoint, 4>"
    )
    source = source.replace("vec3 position @ POSITION", "vec4 position @ SV_Position")
    source = source.replace("o.position = vec4(", "o.position = (").replace(
        " + patch[2].position * bary.z, 1.0", " + patch[2].position * bary.z"
    )
    code = _rust(source)
    assert re.findall(r"#\[spirv\(position\)\] \w+: \[Vec4; (\d+)\]", code) == [
        "4",
        "3",
    ]
    assembly = _assert_compiles(code, tmp_path, ("Outer", "Inner", "Outer", "Inner"))
    if assembly:
        assert _input_length(assembly, "TessellationControl", "BuiltIn Position") == 4
        assert (
            _input_length(assembly, "TessellationEvaluation", "BuiltIn Position") == 3
        )


def test_hull_and_patch_constants_must_agree_on_input_width():
    mismatch = _HLSL_PIPELINE.replace(
        "InputPatch<ControlPoint, 3>", "InputPatch<ControlPoint, 4>", 1
    )
    with pytest.raises(
        TessellationPatchUnsupportedError, match="different input patch sizes"
    ):
        _rust(mismatch)


def test_glsl_control_stage_writes_levels_and_synchronizes(tmp_path):
    code = _rust("""
        shader Probe {
            in vec4 inPosition[] @location(0);
            out vec4 outPosition[4] @location(0);
            tessellation_control {
                layout(vertices = 4) out;
                void main() {
                    outPosition[gl_InvocationID] = inPosition[gl_InvocationID];
                    if (gl_InvocationID == 0) {
                        gl_TessLevelOuter[0] = 4.0;
                        gl_TessLevelOuter[3] = 4.0;
                        gl_TessLevelInner[1] = 2.0;
                    }
                    barrier();
                }
            }
        }
        """)
    assert "#[spirv(tessellation_control(output_vertices = 4))]" in code, code
    assert _parameter(code, "location = 0", "inPosition", "[Vec4; 32]"), code
    assert _parameter(code, "location = 0", "outPosition", "&mut [Vec4; 4]"), code
    assert (
        "outPosition[gl_InvocationID as usize] = inPosition[gl_InvocationID as usize];"
        in code
    ), code
    # glslang's barrier() in a control stage: Workgroup execution scope, Invocation memory scope, no semantics.
    assert (
        "control_barrier::<{ spirv_std::memory::Scope::Workgroup as u32 }, "
        "{ spirv_std::memory::Scope::Invocation as u32 }, "
        "{ spirv_std::memory::Semantics::NONE.bits() }>()" in code
    ), code
    _assert_compiles(code, tmp_path, ("Outer", "Inner"))


def test_glsl_evaluation_stage_layout_and_built_ins(tmp_path):
    code = _rust("""
        shader Probe {
            in vec4 cp[] @location(0);
            tessellation_evaluation {
                layout(quads, fractional_even_spacing, cw, point_mode) in;
                void main() {
                    vec2 uv = gl_TessCoord.xy;
                    gl_Position = mix(mix(cp[0], cp[1], uv.x), mix(cp[3], cp[2], uv.x), uv.y);
                    gl_PointSize = gl_TessLevelOuter[0] + float(gl_PrimitiveID + gl_PatchVerticesIn);
                }
            }
        }
        """)
    assert (
        "#[spirv(tessellation_evaluation(quads, spacing_fraction_even, vertex_order_cw, point_mode))]"
        in code
    ), code
    assert _parameter(code, "location = 0", "cp", "[Vec4; 32]"), code
    assert _parameter(code, "patch_vertices", "gl_PatchVerticesIn", "i32"), code
    assert _parameter(code, "primitive_id", "gl_PrimitiveID", "i32"), code
    assert _parameter(code, "point_size", "gl_PointSize", "&mut f32"), code
    assert "let gl_TessLevelOuter = unsafe { let mut levels = [0.0f32; 4];" in code
    assert '"OpDecorate %var BuiltIn TessLevelOuter"' in code
    assert '"OpDecorate %var Patch"' in code
    assert '"%value = OpLoad _ %var", "OpStore {ptr} %value"' in code
    assert "tess_level_outer" not in code
    _assert_compiles(code, tmp_path, ("Outer",))


def test_glsl_evaluation_stage_takes_glsl_defaults(tmp_path):
    code = _rust("""
        shader Probe {
            in vec4 cp[] @location(0);
            tessellation_evaluation {
                layout(isolines) in;
                void main() {
                    gl_Position = cp[0] * gl_TessCoord.x;
                }
            }
        }
        """)
    # Equal spacing is GLSL's default; isolines have no vertex order.
    assert "#[spirv(tessellation_evaluation(isolines, spacing_equal))]" in code, code
    _assert_compiles(code, tmp_path)


@pytest.mark.parametrize(
    "source, reason",
    [
        pytest.param(
            """shader P { patch out vec4 shared; out vec4 o[3] @location(0);
            tessellation_control { layout(vertices = 3) out;
                void main() { o[gl_InvocationID] = vec4(1.0); shared = vec4(2.0); } } }""",
            "'shared' is a per-patch value; rust-gpu has no Patch decoration",
            id="patch-output",
        ),
        pytest.param(
            """shader P { in vec4 cp[] @location(0);
            tessellation_evaluation { void main() @domain(tri) @partitioning(pow2) { gl_Position = cp[0]; } } }""",
            "partitioning 'pow2' has no SPIR-V spacing",
            id="pow2-partitioning",
        ),
        pytest.param(
            """shader P { struct HSInput { vec3 position; };
            tessellation_control { void main(InputPatch<HSInput, 3> patch)
                @domain(tri) @partitioning(centered) @outputcontrolpoints(3) { } } }""",
            "partitioning 'centered' has no SPIR-V spacing",
            id="unknown-partitioning",
        ),
        pytest.param(
            """shader P { out vec4 o[] @location(0);
            tessellation_control { void main() { o[gl_InvocationID] = vec4(1.0); } } }""",
            "states its output patch size",
            id="no-output-vertex-count",
        ),
        pytest.param(
            """shader P { struct HSInput { vec3 position; };
            tessellation_control { void main(InputPatch<HSInput, 3> patch)
                @domain(tri) @partitioning(fractional_odd) { } } }""",
            "states its output patch size",
            id="hull-without-output-control-points",
        ),
        pytest.param(
            """shader P { noperspective in vec4 cp[] @location(0);
            tessellation_evaluation { layout(triangles) in; void main() { gl_Position = cp[0]; } } }""",
            "'cp' is noperspective",
            id="noperspective",
        ),
        pytest.param(
            """shader P { in vec4 cp @location(0);
            tessellation_evaluation { layout(triangles) in; void main() { gl_Position = cp; } } }""",
            "'cp' is not an array of one value per control point",
            id="per-vertex-value-not-an-array",
        ),
        pytest.param(
            """shader P { struct HSInput { vec3 position; };
            tessellation_control { void main(InputPatch<HSInput> patch)
                @domain(tri) @partitioning(fractional_odd) @outputcontrolpoints(3) { } } }""",
            "'InputPatch<HSInput>' is a patch object",
            id="patch-without-a-size",
        ),
        pytest.param(
            """shader P { struct HSOutput { vec3 position; };
            tessellation_evaluation { void main(OutputPatch<HSOutput, 3> patch) { } } }""",
            "tessellation entry point 'main' takes parameters or returns a value",
            id="domain-without-result",
        ),
    ],
)
def test_tessellation_values_rust_gpu_cannot_declare_are_refused(source, reason):
    with pytest.raises(RustLoweringRefused, match=re.escape(reason)):
        _rust(source)
