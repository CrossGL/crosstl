"""Stage-level interface variables become entry-point structures for MSL and HLSL.

The SPIR-V importer declares each vertex or fragment input and output as a stage-level variable of a ``void
main()``. MSL and HLSL entry points take their inputs and return their outputs as structures; the Metal emitter
used to declare the variables as uninitialized locals, and HLSL left fragment ones undeclared.
"""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator import ast as A
from crosstl.translator import parse
from crosstl.translator.semantics import stage_interface_structs
from crosstl.translator.semantics.stage_interface_structs import (
    StageInterfaceUnsupportedError,
    gather_stage_interface_variables,
)

VERTEX_CGL = """
shader main {
    vertex {
        int gl_VertexID @input @gl_VertexID;
        vec3 outColor @output @location(0);
        vec3 inPos @input @location(0);
        int outId @output @location(1) @flat;
        int gl_InstanceID @input @gl_InstanceID;
        vec4 gl_Position @output @gl_Position;
        float gl_PointSize @output @gl_PointSize;
        void main() {
            outColor = shade(inPos);
            outId = gl_InstanceID;
            place(inPos);
            return;
        }
    }
    vec3 shade(vec3 p) {
        return p * float(gl_VertexID);
    }
    void place(vec3 p) {
        gl_Position = vec4(p, 1.0);
    }
}
"""

FRAGMENT_CGL = """
shader main {
    fragment {
        vec4 outFragColor @output @location(0);
        vec3 inColor @input @location(0);
        vec4 gl_FragCoord @input @gl_FragCoord;
        int inId @input @location(1) @flat;
        vec4 outSecond @output @location(1);
        void main() {
            outFragColor = vec4(inColor * gl_FragCoord.x, float(inId));
            if (inId > 3) {
                return;
            }
            outSecond = vec4(1.0);
        }
    }
}
"""

MRT_HLSL = """
struct PSOut { float4 a : SV_Target0; float4 b : SV_Target1; };
struct PSIn { float4 pos : SV_Position; float3 c : TEXCOORD0; };
PSOut main(PSIn i) { PSOut o; o.a = float4(i.c, 1.0); o.b = i.pos; return o; }
"""


def _run(command):
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def _translate(tmp_path, source, backend, suffix=".cgl"):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _validate_metal(tmp_path, code):
    if shutil.which("xcrun") is None:
        return
    found = subprocess.run(
        ["xcrun", "-sdk", "macosx", "--find", "metal"], capture_output=True
    )
    if found.returncode != 0:
        return
    source = tmp_path / "out.metal"
    source.write_text(code)
    _run(
        ["xcrun", "-sdk", "macosx", "metal", "-c", str(source)]
        + ["-o", str(tmp_path / "out.air")]
    )


def _validate_hlsl(tmp_path, code, profile, entry):
    compiler = shutil.which("dxc")
    if compiler is None:
        return
    source = tmp_path / "out.hlsl"
    source.write_text(code)
    _run([compiler, "-T", profile, "-E", entry, str(source)])


def _validate_slang(tmp_path, code, profile="fragment", entry="main"):
    compiler = shutil.which("slangc")
    if compiler is None:
        return
    source = tmp_path / "out.slang"
    source.write_text(code)
    # Without -o, slangc writes the SPIR-V binary to stdout.
    command = [compiler, str(source), "-target", "spirv", "-entry", entry]
    command += ["-stage", profile, "-o", str(tmp_path / "out.spv")]
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
    )
    combined = result.stdout + result.stderr
    assert "E39019" not in combined
    assert "E30011" not in combined
    assert result.returncode == 0, combined


def _struct(program, name):
    return next(struct for struct in program.structs if struct.name == name)


def _attributes(member):
    return [attribute.name for attribute in member.attributes]


def test_vertex_interface_becomes_entry_structures_and_helper_parameters():
    program = parse(VERTEX_CGL)

    assert gather_stage_interface_variables(program, "metal") == 1

    stage = next(iter(program.stages.values()))
    assert stage.local_variables == []
    inputs = _struct(program, "VertexInput")
    outputs = _struct(program, "VertexOutput")
    assert [member.name for member in inputs.members] == ["inPos"]
    # Unused gl_PerVertex members are dropped; used built-in outputs stay members, named as the HLSL and MSL
    # vertex contracts name them.
    assert [member.name for member in outputs.members] == [
        "outColor",
        "outId",
        "position",
    ]
    assert _attributes(outputs.members[1]) == ["location", "flat"]
    assert _attributes(outputs.members[2]) == ["gl_Position"]
    entry = stage.entry_point
    assert [(p.name, p.param_type.name, _attributes(p)) for p in entry.parameters] == [
        ("input", "VertexInput", []),
        ("cgl_VertexID_bits", "uint", ["gl_VertexID"]),
        ("cgl_InstanceID_bits", "uint", ["gl_InstanceID"]),
    ]
    conversions = entry.body.statements[:2]
    assert [(s.name, s.initial_value.arguments[0].name) for s in conversions] == [
        ("cgl_VertexID", "cgl_VertexID_bits"),
        ("cgl_InstanceID", "cgl_InstanceID_bits"),
    ]
    assert entry.return_type.name == "VertexOutput"
    returns = [s for s in entry.body.statements if isinstance(s, A.ReturnNode)]
    assert [r.value.name for r in returns] == ["output"]
    helpers = {function.name: function for function in program.functions}
    assert [p.name for p in helpers["shade"].parameters] == ["p", "cgl_VertexID"]
    assert [(p.name, p.qualifiers) for p in helpers["place"].parameters] == [
        ("p", []),
        ("output", ["inout"]),
    ]


@pytest.mark.parametrize(
    "body",
    [
        "float helper(float x) { return x + 1.0; }",
        "compute { void main() { uint i = 1u; } }",
        "vertex { void main() { float x = 2.0; } }",
        "fragment { float scale; void main() { scale = 3.0; } }",
    ],
)
def test_no_interface_skips_the_program_name_scan(monkeypatch, body):
    program = parse("shader main {" + body + "}")

    def unexpected_scan(program):
        pytest.fail("there are no interface names to allocate")

    monkeypatch.setattr(stage_interface_structs, "_declared_names", unexpected_scan)
    assert gather_stage_interface_variables(program, "metal") == 0


def test_two_interfaces_share_a_scan_and_respect_existing_names(monkeypatch):
    program = parse("""
        shader main {
            struct VertexInput { float x; }
            float FragmentOutput(float x) { return x; }
            vertex {
                vec4 pos @input @location(0);
                vec4 gl_Position @output @gl_Position;
                void main() { gl_Position = pos; }
            }
            fragment {
                vec4 colour @output @location(0);
                void main() { colour = vec4(1.0); }
            }
        }
        """)
    scans = []
    original = stage_interface_structs._declared_names

    def count_scan(program):
        scans.append(program)
        return original(program)

    monkeypatch.setattr(stage_interface_structs, "_declared_names", count_scan)
    assert gather_stage_interface_variables(program, "metal") == 2
    assert scans == [program]
    names = [struct.name for struct in program.structs]
    assert "VertexInput1" in names
    assert "FragmentOutput1" in names


@pytest.mark.parametrize("target", ["opengl", "vulkan", "webgl"])
def test_targets_with_stage_variables_keep_them(target):
    program = parse(VERTEX_CGL)

    assert gather_stage_interface_variables(program, target) == 0
    assert len(next(iter(program.stages.values())).local_variables) == 7


def test_metal_vertex_stage_reads_inputs_and_returns_outputs(tmp_path):
    code = _translate(tmp_path, VERTEX_CGL, "metal")

    assert re.search(
        r"vertex VertexOutput vertex_main\(VertexInput input \[\[stage_in\]\],\s*"
        r"uint cgl_VertexID_bits \[\[vertex_id\]\],\s*"
        r"uint _crossglInstanceIndex \[\[instance_id\]\],\s*"
        r"uint _crossglBaseInstance \[\[base_instance\]\]\)",
        code,
    )
    assert "int cgl_VertexID = int(cgl_VertexID_bits);" in code
    assert re.search(
        r"uint cgl_InstanceID_bits =\s*uint\(_crossglInstanceIndex - _crossglBaseInstance\);",
        code,
    )
    assert "__attribute__((unused)) float3 inPos" not in code
    assert re.search(r"output\.outColor = shade\(input\.inPos, cgl_VertexID\);", code)
    assert re.search(r"place\(input\.inPos, output\);", code)
    assert "return output;" in code
    _validate_metal(tmp_path, code)


def test_hlsl_vertex_stage_reads_inputs_and_returns_outputs(tmp_path):
    code = _translate(tmp_path, VERTEX_CGL, "directx")

    assert re.search(
        r"VertexOutput VSMain\(VertexInput input, uint cgl_VertexID_bits : SV_VertexID, "
        r"uint cgl_InstanceID_bits : SV_InstanceID\)",
        code,
    )
    _validate_hlsl(tmp_path, code, "vs_6_0", "VSMain")


def test_fragment_outputs_become_colour_attachments(tmp_path):
    metal = _translate(tmp_path, FRAGMENT_CGL, "metal")
    hlsl = _translate(tmp_path, FRAGMENT_CGL, "directx")

    assert re.search(r"float4 outFragColor \[\[color\(0\)\]\];", metal)
    assert re.search(r"float4 outSecond \[\[color\(1\)\]\];", metal)
    assert re.search(r"float4 \w+ \[\[position\]\]", metal)
    assert metal.count("return output;") == 2
    assert re.search(r"float4 outFragColor\s*: SV_TARGET0;", hlsl, re.I)
    assert re.search(r"float4 outSecond\s*: SV_TARGET1;", hlsl, re.I)
    _validate_metal(tmp_path, metal)
    _validate_hlsl(tmp_path, hlsl, "ps_6_0", "PSMain")


def test_metal_hlsl_render_targets_are_colour_attachments(tmp_path):
    code = _translate(tmp_path, MRT_HLSL, "metal", suffix=".hlsl")

    assert "float4 a [[color(0)]];" in code
    assert "float4 b [[color(1)]];" in code
    _validate_metal(tmp_path, code)


@pytest.mark.parametrize("target", ["metal", "directx", "slang"])
def test_entry_points_with_their_own_interface_are_refused(target):
    source = VERTEX_CGL.replace("void main() {", "void main(int extra @ TexCoord5) {")

    with pytest.raises(StageInterfaceUnsupportedError) as raised:
        gather_stage_interface_variables(parse(source), target)
    assert raised.value.reason_code == "mixed-entry-interface"


@pytest.mark.parametrize("target", ["metal", "directx", "slang"])
def test_helpers_declaring_an_interface_name_are_refused(target):
    source = VERTEX_CGL.replace(
        "return p * float(gl_VertexID);",
        "float inPos = 1.0;\n        return p * inPos;",
    )

    with pytest.raises(StageInterfaceUnsupportedError) as raised:
        gather_stage_interface_variables(parse(source), target)
    assert raised.value.reason_code == "shadowed-interface-variable"


SPIRV_PERVERTEX_CGL = """
shader main {
    @glsl_interface_block(out)
    @glsl_interface_block_name(gl_PerVertex)
    struct gl_PerVertex {
        float4 gl_Position;
        float gl_PointSize @mediump;
        float gl_ClipDistance[8];
        float gl_CullDistance[8];
    }
    vertex {
        float4 _ua_position @input @location(0);
        float4 ua_color @input @location(1);
        float4 gl_Position @output @gl_Position;
        float gl_PointSize @output @gl_PointSize @mediump;
        void main() {
            gl_Position = _ua_position + ua_color;
            return;
        }
    }
}
"""


@pytest.mark.parametrize("target", ["metal", "directx", "slang"])
def test_spirv_pervertex_block_is_dropped_and_member_names_are_plain(tmp_path, target):
    program = parse(SPIRV_PERVERTEX_CGL)

    assert gather_stage_interface_variables(program, target) == 1

    assert [struct.name for struct in program.structs] == [
        "VertexInput",
        "VertexOutput",
    ]
    # The leading underscore goes unless it would make two members collide.
    assert [m.name for m in _struct(program, "VertexInput").members] == [
        "ua_position",
        "ua_color",
    ]
    assert [m.name for m in _struct(program, "VertexOutput").members] == ["position"]


def test_hlsl_spirv_pervertex_block_emits_no_precision_semantic(tmp_path):
    code = _translate(tmp_path, SPIRV_PERVERTEX_CGL, "directx")

    assert "gl_PerVertex" not in code
    assert "mediump" not in code
    assert "PSIZE" not in code
    assert "float4 position: SV_POSITION;" in code
    assert "output.position = (input.ua_position + input.ua_color);" in code
    _validate_hlsl(tmp_path, code, "vs_6_0", "VSMain")


@pytest.mark.parametrize("spelling", ["gl_PointSize", "builtin(point_size)"])
def test_hlsl_keeps_a_point_size_passed_by_reference_to_a_helper(tmp_path, spelling):
    source = (
        VERTEX_CGL.replace("@gl_PointSize", f"@{spelling}")
        .replace(
            "    void place(",
            "    void setSize(inout float value, float size) { value = size; }\n    void place(",
        )
        .replace(
            "gl_Position = vec4(p, 1.0);",
            "gl_Position = vec4(p, 1.0); setSize(gl_PointSize, p.x);",
        )
    )
    code = _translate(tmp_path, source, "directx")

    assert "float pointSize: PSIZE;" in code
    assert "setSize(output.pointSize, p.x);" in code
    _validate_hlsl(tmp_path, code, "vs_6_0", "VSMain")


@pytest.mark.parametrize("semantic", ["PSIZE", "CUSTOM_SIZE"])
def test_hlsl_keeps_explicit_varyings_even_when_not_written(tmp_path, semantic):
    source = SPIRV_PERVERTEX_CGL.replace(
        "float gl_PointSize @output @gl_PointSize @mediump;",
        f"float size @output @{semantic};",
    )
    code = _translate(tmp_path, source, "directx")
    assert f"float size: {semantic};" in code


REPRO_FRAGMENT_OUT_VAR = """
shader main {
    fragment {
        in vec2 uv @ TEXCOORD0;
        out vec4 color @ gl_FragColor;
        void main() {
            color = vec4(uv, 0.0, 1.0);
        }
    }
}
"""

REPRO_FRAGMENT_MIXED = """
shader main {
    fragment {
        in vec2 uv @ TEXCOORD0;
        vec4 main() @ gl_FragColor {
            return vec4(uv, 0.0, 1.0);
        }
    }
}
"""

HELPER_INVOCATION_FRAGMENT = """
shader main {
    fragment {
        in bool helper @ gl_HelperInvocation;
        out vec4 color @ gl_FragColor;
        void main() {
            color = helper ? vec4(1.0) : vec4(0.0);
        }
    }
}
"""


def test_slang_fragment_repro_variant_with_out_variable(tmp_path):
    code = _translate(tmp_path, REPRO_FRAGMENT_OUT_VAR, "slang")

    assert "struct FragmentInput" in code
    assert re.search(r"float2\s+uv\s*:\s*TEXCOORD0;", code)
    assert "struct FragmentOutput" in code
    assert re.search(r"float4\s+color\s*:\s*SV_Target;", code)
    assert '[shader("fragment")]' in code
    assert re.search(r"FragmentOutput\s+main\s*\(\s*FragmentInput\s+input\s*\)", code)
    assert re.search(
        r"output\.color\s*=\s*float4\s*\(\s*input\.uv,\s*0\.0,\s*1\.0\s*\);", code
    )
    assert "return output;" in code

    # Assert no top-level uniform-style globals are emitted
    assert not re.search(r"^\s*float2\s+uv\s*;", code, re.MULTILINE)
    assert not re.search(r"^\s*float4\s+color\s*;", code, re.MULTILINE)
    _validate_slang(tmp_path, code, profile="fragment", entry="main")


def test_slang_fragment_repro_variant_mixed_interface_refused(tmp_path):
    with pytest.raises(StageInterfaceUnsupportedError) as raised:
        _translate(tmp_path, REPRO_FRAGMENT_MIXED, "slang")
    assert raised.value.reason_code == "mixed-entry-interface"


def test_slang_fragment_stage_helper_invocation_builtin(tmp_path):
    code = _translate(tmp_path, HELPER_INVOCATION_FRAGMENT, "slang")

    assert "struct FragmentOutput" in code
    assert re.search(r"float4\s+color\s*:\s*SV_Target;", code)
    assert '[shader("fragment")]' in code
    assert "IsHelperLane()" in code
    assert "FragmentInput" not in code
    assert not re.search(r"^\s*bool\s+helper\s*;", code, re.MULTILINE)
    assert "gl_HelperInvocation" not in code
    _validate_slang(tmp_path, code, profile="fragment", entry="main")


def test_slang_vertex_stage_reads_inputs_and_returns_outputs(tmp_path):
    code = _translate(tmp_path, VERTEX_CGL, "slang")

    assert "struct VertexInput" in code
    assert re.search(r"float3\s+inPos\s*:\s*TEXCOORD0;", code)
    assert "struct VertexOutput" in code
    assert re.search(r"float3\s+outColor\s*:\s*TEXCOORD0;", code)
    assert re.search(r"nointerpolation\s+int\s+outId\s*:\s*TEXCOORD1;", code)
    assert re.search(r"float4\s+position\s*:\s*SV_Position;", code)
    assert re.search(
        r"float3\s+shade\s*\(\s*float3\s+p,\s*int\s+cgl_VertexID\s*\)", code
    )
    assert "return p * float(crosstl_vertex_index(cgl_VertexID));" in code
    assert re.search(
        r"void\s+place\s*\(\s*float3\s+p,\s*inout\s+VertexOutput\s+output\s*\)", code
    )
    assert '[shader("vertex")]' in code
    assert re.search(
        r"VertexOutput\s+main\s*\(\s*VertexInput\s+input,\s*"
        r"uint\s+cgl_VertexID_bits\s*:\s*SV_VertexID,\s*"
        r"uint\s+cgl_InstanceID_bits\s*:\s*SV_InstanceID\s*\)",
        code,
    )
    assert "int cgl_VertexID = int(cgl_VertexID_bits);" in code
    assert "int cgl_InstanceID = int(cgl_InstanceID_bits);" in code
    assert re.search(
        r"output\.outColor\s*=\s*shade\s*\(\s*input\.inPos,\s*cgl_VertexID\s*\);", code
    )
    assert re.search(r"place\s*\(\s*input\.inPos,\s*output\s*\);", code)
    assert "return output;" in code

    # No stage-scope globals
    assert not re.search(r"^\s*float3\s+inPos\s*;", code, re.MULTILINE)
    assert not re.search(r"^\s*float3\s+outColor\s*;", code, re.MULTILINE)
    _validate_slang(tmp_path, code, profile="vertex", entry="main")


def test_slang_fragment_output_location_attribute_mapped_to_sv_target(tmp_path):
    source = """
shader main {
    fragment {
        out vec4 color @location(1);
        void main() {
            color = vec4(1.0, 0.0, 0.0, 1.0);
        }
    }
}
"""
    code = _translate(tmp_path, source, "slang")
    assert "struct FragmentOutput" in code
    assert re.search(r"float4\s+color\s*:\s*SV_Target1;", code)
    _validate_slang(tmp_path, code, profile="fragment", entry="main")


def test_slang_entry_parameter_location_attribute_mapped_to_texcoord(tmp_path):
    source = """
shader main {
    vertex {
        void main(vec2 uv @location(2)) {
            gl_Position = vec4(uv, 0.0, 1.0);
        }
    }
}
"""
    code = _translate(tmp_path, source, "slang")
    assert re.search(r"float2\s+uv\s*:\s*TEXCOORD2", code)
    _validate_slang(tmp_path, code, profile="vertex", entry="main")


def test_slang_stage_interface_location_index_reuse_between_input_and_output(tmp_path):
    source = """
shader main {
    vertex {
        in vec3 pos @location(0);
        out vec3 color @location(0);
        void main() {
            color = pos;
            gl_Position = vec4(pos, 1.0);
        }
    }
}
"""
    code = _translate(tmp_path, source, "slang")
    assert "struct VertexInput" in code
    assert re.search(r"float3\s+pos\s*:\s*TEXCOORD0;", code)
    assert "struct VertexOutput" in code
    assert re.search(r"float3\s+color\s*:\s*TEXCOORD0;", code)
    _validate_slang(tmp_path, code, profile="vertex", entry="main")


def test_slang_struct_with_fragment_output_name_prefix_non_output_uses_texcoord(
    tmp_path,
):
    source = """
struct FragmentOutputConfig {
    @location(1) float factor;
};

shader main {
    vertex {
        void main(FragmentOutputConfig config) {
            gl_Position = vec4(config.factor, 0.0, 0.0, 1.0);
        }
    }
}
"""
    code = _translate(tmp_path, source, "slang")
    assert "struct FragmentOutputConfig" in code
    assert re.search(r"float\s+factor\s*:\s*TEXCOORD1;", code)
    assert "SV_Target" not in code
    _validate_slang(tmp_path, code, profile="vertex", entry="main")


def test_slang_fragment_entry_param_struct_with_fragment_output_name_uses_texcoord(
    tmp_path,
):
    source = """
struct FragmentOutputConfig {
    @location(1) float factor;
};

shader main {
    fragment {
        void main(FragmentOutputConfig config) {
            float x = config.factor;
        }
    }
}
"""
    code = _translate(tmp_path, source, "slang")
    assert "struct FragmentOutputConfig" in code
    assert re.search(r"float\s+factor\s*:\s*TEXCOORD1;", code)
    assert "SV_Target" not in code
    _validate_slang(tmp_path, code, profile="fragment", entry="main")


@pytest.mark.parametrize("target", ["wgsl", "metal", "directx", "slang"])
def test_a_helper_reads_a_built_in_beside_the_stage_inputs(tmp_path, target):
    """The built-in parameter added for the helper was refused as an entry point that "takes parameters"."""
    path = tmp_path / "shader.cgl"
    path.write_text("""
shader Column {
    fragment {
        in vec2 uv;
        out vec4 color;
        float column() { return gl_FragCoord.x; }
        void main() { color = vec4(uv, column(), 1.0); }
    }
}
""")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "input.uv" in code and re.search(r"column\(\w*FragCoord\w*\)", code), code
