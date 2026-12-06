"""WGSL entry-point IO always carries a binding and a legal interpolation.

WGSL section 12.3.1 requires every entry-point parameter and return value to
carry ``@builtin`` or ``@location``; section 12.3.1.4 requires integer user
vertex outputs and fragment inputs to be ``@interpolate(flat)``. System-value
semantics without a WGSL built-in value are refused instead of being demoted
to user locations.
"""

import re
import shutil
import subprocess

import pytest

from crosstl.translator.codegen.wgsl_codegen import WGSLCodeGen
from crosstl.translator.codegen.wgsl_stage_io import (
    WGSLStageIOUnsupportedError,
    is_integer_io_type,
    with_interpolation,
)
from crosstl.translator.diagnostics import TranslationDiagnostic
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser


def generate_wgsl(source):
    ast = Parser(Lexer(source).get_tokens()).parse()
    return WGSLCodeGen().generate(ast)


def validate_with_naga(tmp_path, code):
    naga = shutil.which("naga")
    if naga is None:
        pytest.skip("naga is not installed")
    path = tmp_path / "shader.wgsl"
    path.write_text(code, encoding="utf-8")
    result = subprocess.run(
        [naga, str(path)], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stdout + result.stderr


def entry_signature(code, stage):
    match = re.search(rf"fn {stage}_main\((.*?)\)(?: ->| \{{)", code)
    assert match, code
    return match.group(1)


def struct_body(code, name):
    match = re.search(rf"struct {name} \{{\n(.*?)\n\}};", code, re.S)
    assert match, code
    return match.group(1)


VERTEX_PARAMETERS = """
shader S {
    vertex {
        vec4 main(vec3 position @ POSITION, vec4 weights @ BLENDWEIGHT, vec2 uv)
            @ gl_Position {
            return vec4(position + weights.xyz + vec3(uv, 0.0), 1.0);
        }
    }
}
"""

FRAGMENT_PARAMETERS = """
shader S {
    fragment {
        vec4 main(vec4 color, vec2 uv @ TEXCOORD0, float fade @ BLENDWEIGHT)
            @ gl_FragColor {
            return color + vec4(uv, fade, 1.0);
        }
    }
}
"""


def test_unbound_vertex_parameters_take_free_locations(tmp_path):
    code = generate_wgsl(VERTEX_PARAMETERS)
    assert entry_signature(code, "vertex") == (
        "@location(0) position: vec3<f32>, @location(1) weights: vec4<f32>, "
        "@location(2) uv: vec2<f32>"
    )
    validate_with_naga(tmp_path, code)


def test_unbound_fragment_parameters_skip_semantic_locations(tmp_path):
    code = generate_wgsl(FRAGMENT_PARAMETERS)
    # TEXCOORD0 keeps its fixed location 5; the unbound parameters fill 0 and 1.
    assert entry_signature(code, "fragment") == (
        "@location(0) color: vec4<f32>, @location(5) uv: vec2<f32>, "
        "@location(1) fade: f32"
    )
    validate_with_naga(tmp_path, code)


def test_parameters_avoid_locations_of_interface_struct_members(tmp_path):
    code = generate_wgsl("""
shader S {
    struct VSIn {
        vec3 position;
        vec2 uv @ TEXCOORD1;
    }
    vertex {
        vec4 main(VSIn input, vec4 tint) @ gl_Position {
            return vec4(input.position, input.uv.x) + tint;
        }
    }
}
""")
    assert "@location(0) position: vec3<f32>" in struct_body(code, "VSIn")
    assert "@location(6) uv: vec2<f32>" in struct_body(code, "VSIn")
    assert (
        entry_signature(code, "vertex") == "input: VSIn, @location(1) tint: vec4<f32>"
    )
    validate_with_naga(tmp_path, code)


def test_resource_and_builtin_parameters_take_no_location(tmp_path):
    code = generate_wgsl("""
shader S {
    fragment {
        uniform sampler2D tex;
        vec4 main(vec2 uv, vec4 frag @ gl_FragCoord, bool front @ gl_FrontFacing,
                  uint sample @ SV_SampleIndex) @ gl_FragColor {
            return texture(tex, uv) + vec4(frag.x, float(sample), 0.0, 1.0);
        }
    }
}
""")
    assert entry_signature(code, "fragment") == (
        "@location(0) uv: vec2<f32>, @builtin(position) frag: vec4<f32>, "
        "@builtin(front_facing) front: bool, "
        "@builtin(sample_index) sample: u32"
    )
    validate_with_naga(tmp_path, code)


@pytest.mark.parametrize(
    "semantic, builtin",
    [
        ("gl_VertexIndex", "vertex_index"),
        ("gl_VertexID", "vertex_index"),
        ("SV_VertexID", "vertex_index"),
        ("gl_InstanceIndex", "instance_index"),
        ("gl_InstanceID", "instance_index"),
        ("SV_InstanceID", "instance_index"),
    ],
)
def test_vertex_system_semantics_map_to_builtins(tmp_path, semantic, builtin):
    code = generate_wgsl(f"""
shader S {{
    vertex {{
        vec4 main(vec3 position, uint index @ {semantic}) @ gl_Position {{
            return vec4(position, float(index));
        }}
    }}
}}
""")
    assert entry_signature(code, "vertex") == (
        f"@location(0) position: vec3<f32>, @builtin({builtin}) index: u32"
    )
    validate_with_naga(tmp_path, code)


def test_fragment_depth_and_sample_mask_outputs_map_to_builtins(tmp_path):
    code = generate_wgsl("""
shader S {
    struct FOut {
        vec4 color @ SV_Target0;
        float depth @ gl_FragDepth;
        uint mask @ SV_Coverage;
    }
    fragment {
        FOut main(vec4 color, uint coverage @ gl_SampleMaskIn) {
            FOut o;
            o.color = color;
            o.depth = 0.5;
            o.mask = coverage;
            return o;
        }
    }
}
""")
    body = struct_body(code, "FOut")
    assert "@location(0) color: vec4<f32>" in body
    assert "@builtin(frag_depth) depth: f32" in body
    assert "@builtin(sample_mask) mask: u32" in body
    assert "@builtin(sample_mask) coverage: u32" in entry_signature(code, "fragment")
    validate_with_naga(tmp_path, code)


def test_integer_varyings_are_flat(tmp_path):
    code = generate_wgsl("""
shader S {
    struct VSOut {
        vec4 position @ gl_Position;
        int id;
        uvec2 cell @ TEXCOORD3;
        vec2 uv;
    }
    vertex {
        VSOut main(vec3 p @ POSITION, int id @ TEXCOORD1) {
            VSOut o;
            o.position = vec4(p, 1.0);
            o.id = id;
            o.cell = uvec2(1u, 2u);
            o.uv = p.xy;
            return o;
        }
    }
    fragment {
        vec4 main(VSOut input) @ gl_FragColor {
            return vec4(float(input.id), float(input.cell.x), input.uv);
        }
    }
}
""")
    body = struct_body(code, "VSOut")
    assert "@location(0) @interpolate(flat) id: i32" in body
    assert "@location(8) @interpolate(flat) cell: vec2<u32>" in body
    assert "@location(1) uv: vec2<f32>" in body
    assert "@location(6) @interpolate(flat) id: i32" in entry_signature(code, "vertex")
    validate_with_naga(tmp_path, code)


def test_integer_array_varying_fields_are_flat(tmp_path):
    code = generate_wgsl("""
shader S {
    struct VSOut {
        vec4 position @ gl_Position;
        int ids[2];
    }
    vertex {
        VSOut main(vec3 p) {
            VSOut o;
            o.position = vec4(p, 1.0);
            o.ids[0] = 1;
            o.ids[1] = 2;
            return o;
        }
    }
    fragment {
        vec4 main(VSOut input) @ gl_FragColor {
            return vec4(float(input.ids[0] + input.ids[1]));
        }
    }
}
""")
    body = struct_body(code, "VSOut")
    flat_fields = re.findall(r"@location\((\d)\) @interpolate\(flat\) \w+: i32", body)
    assert flat_fields == ["0", "1"], body
    validate_with_naga(tmp_path, code)


def test_explicit_interpolation_is_kept(tmp_path):
    code = generate_wgsl("""
shader S {
    fragment {
        vec4 main(int id @ location(4) @ interpolate(flat), uvec2 cell @ interpolate(flat, either))
            @ gl_FragColor {
            return vec4(float(id), float(cell.x), 0.0, 1.0);
        }
    }
}
""")
    assert entry_signature(code, "fragment") == (
        "@location(4) @interpolate(flat) id: i32, "
        "@location(0) @interpolate(flat, either) cell: vec2<u32>"
    )
    validate_with_naga(tmp_path, code)


def test_unmapped_system_semantic_parameter_is_refused():
    # WGSL has no cull distances (WGSL section 13.3.1.1).
    with pytest.raises(WGSLStageIOUnsupportedError, match="SV_CullDistance0"):
        generate_wgsl("""
shader S {
    fragment {
        vec4 main(vec4 color, float cull @ SV_CullDistance0) @ gl_FragColor {
            return color;
        }
    }
}
""")


def test_unmapped_system_semantic_member_is_refused():
    with pytest.raises(WGSLStageIOUnsupportedError, match="VSOut.cull"):
        generate_wgsl("""
shader S {
    struct VSOut {
        vec4 position @ gl_Position;
        float cull @ SV_CullDistance0;
    }
    vertex {
        VSOut main(vec3 p) {
            VSOut o;
            o.position = vec4(p, 1.0);
            o.cull = p.x;
            return o;
        }
    }
}
""")


@pytest.mark.parametrize("param_type", ["mat4", "vec4 rows[2]"])
def test_matrix_and_array_parameters_are_refused(param_type):
    declaration = (
        f"{param_type.split()[0]} {param_type.split()[1]}"
        if " " in param_type
        else f"{param_type} value"
    )
    with pytest.raises(WGSLStageIOUnsupportedError, match="stage interface struct"):
        generate_wgsl(f"""
shader S {{
    vertex {{
        vec4 main(vec3 p, {declaration}) @ gl_Position {{
            return vec4(p, 1.0);
        }}
    }}
}}
""")


def test_compute_parameters_are_untouched():
    code = generate_wgsl("""
shader S {
    compute {
        layout(std430, binding = 0) buffer Data { float values[]; } data;
        layout(local_size_x = 1) in;
        void main(uvec3 id @ gl_GlobalInvocationID) {
            data.values[id.x] = 1.0;
        }
    }
}
""")
    assert "@builtin(global_invocation_id) id: vec3<u32>" in code
    assert "@location" not in code


@pytest.mark.parametrize(
    "type_name, expected",
    [
        ("i32", True),
        ("u32", True),
        ("vec3<i32>", True),
        ("vec4<u32>", True),
        ("f32", False),
        ("vec2<f32>", False),
        ("bool", False),
        ("mat2x2<f32>", False),
    ],
)
def test_integer_io_type_detection(type_name, expected):
    assert is_integer_io_type(type_name) is expected


def test_flat_interpolation_needs_a_location():
    assert with_interpolation("", "i32") == ""
    assert with_interpolation("", "vec2<f32>", ("flat", None)) == ""
    assert with_interpolation("@builtin(sample_index)", "u32") == (
        "@builtin(sample_index)"
    )
    assert with_interpolation("@location(1)", "i32") == (
        "@location(1) @interpolate(flat)"
    )


def test_float_interpolation_qualifiers_become_interpolate(tmp_path):
    code = generate_wgsl("""
shader Probe {
    struct FragmentInput {
        vec2 a @ flat;
        vec2 b @ noperspective;
        vec2 c @ centroid;
        vec2 d @ sample;
        vec2 e @ noperspective @ centroid;
        vec2 f @ noperspective @ sample;
        vec2 g @ smooth;
    }
    fragment {
        vec4 main(FragmentInput input) @ gl_FragColor {
            return vec4(input.a + input.b + input.e + input.f, input.c + input.d + input.g);
        }
    }
}
""")
    assert struct_body(code, "FragmentInput").splitlines() == [
        "    @location(0) @interpolate(flat) a: vec2<f32>,",
        "    @location(1) @interpolate(linear) b: vec2<f32>,",
        "    @location(2) @interpolate(perspective, centroid) c: vec2<f32>,",
        "    @location(3) @interpolate(perspective, sample) d: vec2<f32>,",
        "    @location(4) @interpolate(linear, centroid) e: vec2<f32>,",
        "    @location(5) @interpolate(linear, sample) f: vec2<f32>,",
        "    @location(6) g: vec2<f32>,",
    ]
    validate_with_naga(tmp_path, code)


def test_hlsl_interpolation_modifiers_on_parameters_become_interpolate(tmp_path):
    code = generate_wgsl("""
shader Probe {
    fragment {
        vec4 main(
            vec2 a @ nointerpolation,
            vec2 b @ linear_noperspective,
            vec2 c @ linear_centroid,
            vec2 d @ linear_sample,
            vec2 e @ linear_noperspective_centroid,
            vec2 f @ linear
        ) @ gl_FragColor {
            return vec4(a + b + c, d + e + f);
        }
    }
}
""")
    assert entry_signature(code, "fragment") == (
        "@location(0) @interpolate(flat) a: vec2<f32>, "
        "@location(1) @interpolate(linear) b: vec2<f32>, "
        "@location(2) @interpolate(perspective, centroid) c: vec2<f32>, "
        "@location(3) @interpolate(perspective, sample) d: vec2<f32>, "
        "@location(4) @interpolate(linear, centroid) e: vec2<f32>, "
        "@location(5) f: vec2<f32>"
    )
    validate_with_naga(tmp_path, code)


def test_flat_with_centroid_or_sample_is_flat(tmp_path):
    # GLSL 4.60 section 4.5: flat with centroid or sample means flat, and WGSL's
    # flat interpolation takes only the first or either sampling.
    code = generate_wgsl("""
shader Probe {
    struct FragmentInput {
        vec2 a @ flat @ centroid;
        vec2 b @ flat @ sample;
        uint c @ flat @ centroid;
        int d @ sample;
    }
    fragment {
        vec4 main(FragmentInput input) @ gl_FragColor {
            return vec4(input.a + input.b, float(input.c), float(input.d));
        }
    }
}
""")
    assert struct_body(code, "FragmentInput").splitlines() == [
        "    @location(0) @interpolate(flat) a: vec2<f32>,",
        "    @location(1) @interpolate(flat) b: vec2<f32>,",
        "    @location(2) @interpolate(flat) c: u32,",
        "    @location(3) @interpolate(flat) d: i32,",
    ]
    validate_with_naga(tmp_path, code)


@pytest.mark.parametrize("qualifier", ["noperspective", "smooth"])
def test_interpolated_integer_io_is_refused(qualifier):
    with pytest.raises(
        WGSLStageIOUnsupportedError,
        match=rf"integer member FragmentInput.cell with {qualifier}",
    ):
        generate_wgsl(f"""
shader Probe {{
    struct FragmentInput {{
        ivec2 cell @ {qualifier};
    }}
    fragment {{
        vec4 main(FragmentInput input) @ gl_FragColor {{
            return vec4(vec2(input.cell), 0.0, 1.0);
        }}
    }}
}}
""")


def test_interpolation_qualifiers_on_matrix_and_array_members(tmp_path):
    code = generate_wgsl("""
shader Probe {
    struct FragmentInput {
        mat2 m @ flat;
        vec2 rows[2] @ noperspective @ centroid;
    }
    fragment {
        vec4 main(FragmentInput input) @ gl_FragColor {
            return vec4(input.m[0] + input.rows[1], input.m[1]);
        }
    }
}
""")
    assert struct_body(code, "FragmentInput").splitlines() == [
        "    @location(0) @interpolate(flat) m_0: vec2<f32>,",
        "    @location(1) @interpolate(flat) m_1: vec2<f32>,",
        "    @location(2) @interpolate(linear, centroid) rows_0: vec2<f32>,",
        "    @location(3) @interpolate(linear, centroid) rows_1: vec2<f32>,",
    ]
    validate_with_naga(tmp_path, code)


def test_interpolation_qualifier_outside_stage_io_is_dropped(tmp_path):
    # @interpolate needs a @location (WGSL section 12.9).
    code = generate_wgsl("""
shader Probe {
    struct Helper {
        vec2 a @ flat;
    }
    fragment {
        vec4 main(vec2 uv) @ gl_FragColor {
            Helper h;
            h.a = uv;
            return vec4(h.a, 0.0, 1.0);
        }
    }
}
""")
    assert struct_body(code, "Helper") == "    a: vec2<f32>,"
    validate_with_naga(tmp_path, code)


def test_vertex_output_takes_the_interpolation_of_its_fragment_input(tmp_path):
    # WebGPU refuses a pipeline whose vertex output and fragment input at one
    # location interpolate differently; the fragment input's qualifiers decide.
    code = generate_wgsl("""
shader Probe {
    struct VSOut {
        vec4 position @ gl_Position;
        vec2 uv @ TEXCOORD0 @ flat;
        vec2 st @ TEXCOORD1;
        vec2 extra @ TEXCOORD2 @ noperspective;
    }
    struct PSIn {
        vec2 uv @ TEXCOORD0;
        vec2 st @ TEXCOORD1 @ noperspective @ sample;
    }
    vertex {
        VSOut main(vec3 p @ POSITION) {
            VSOut o;
            o.position = vec4(p, 1.0);
            o.uv = p.xy;
            o.st = p.yz;
            o.extra = p.xz;
            return o;
        }
    }
    fragment {
        vec4 main(PSIn input, vec2 tail @ TEXCOORD2 @ centroid) @ gl_FragColor {
            return vec4(input.uv + tail, input.st);
        }
    }
}
""")
    assert struct_body(code, "VSOut").splitlines() == [
        "    @builtin(position) position: vec4<f32>,",
        "    @location(5) uv: vec2<f32>,",
        "    @location(6) @interpolate(linear, sample) st: vec2<f32>,",
        "    @location(7) @interpolate(perspective, centroid) extra: vec2<f32>,",
    ]
    assert struct_body(code, "PSIn").splitlines() == [
        "    @location(5) uv: vec2<f32>,",
        "    @location(6) @interpolate(linear, sample) st: vec2<f32>,",
    ]
    assert "@location(7) @interpolate(perspective, centroid) tail: vec2<f32>" in (
        entry_signature(code, "fragment")
    )
    validate_with_naga(tmp_path, code)


HELPER_INVOCATION_SOURCE = """
shader Helper {
    struct FragmentInput {
        vec4 position @ gl_FragCoord;
    };
    fragment {
        float shade(float x) {
            return gl_HelperInvocation ? 0.0 : x;
        }
        vec4 main(FragmentInput i) @ gl_FragColor {
            float a = gl_HelperInvocation ? 1.0 : 0.0;
            return vec4(shade(i.position.x), a, 0.0, 1.0);
        }
    }
}
"""


def test_helper_invocation_is_refused_naming_the_built_in():
    with pytest.raises(
        TranslationDiagnostic, match="no built-in value for gl_HelperInvocation"
    ) as excinfo:
        generate_wgsl(HELPER_INVOCATION_SOURCE)
    assert excinfo.value.code == "project.translate.wgsl-helper-invocation-unsupported"
    assert excinfo.value.target == "wgsl"
