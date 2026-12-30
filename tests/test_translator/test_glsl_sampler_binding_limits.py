"""OpenGL combined texture image unit limits for sampler bindings in GLSL output.

GLSL 4.60 section 4.4.6 and section 7.3 require every explicitly bound combined sampler and every element of a
fixed-size sampler array (``binding`` through ``binding + N - 1``) to be strictly less than
``gl_MaxCombinedTextureImageUnits`` (80 in desktop GLSL and glslang's default resource limits; 48 in GLSL ES 3.10).
See :mod:`crosstl.translator.codegen.glsl_sampler_limits`.
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.glsl_sampler_limits import (
    _is_vulkan_only_glsl,
    evaluate_glsl_constant_int,
)
from crosstl.translator.refusals import OpenGLRefusal

GLSLANG = shutil.which("glslang") or shutil.which("glslangValidator")


def _translate(tmp_path, source, *, name="shader.frag", backend="opengl"):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _assert_glslang_accepts(tmp_path, code, stage="frag", vulkan=False):
    if GLSLANG is None:
        return
    path = tmp_path / f"out.{stage}"
    path.write_text(code, encoding="utf-8")
    cmd = [GLSLANG]
    if vulkan:
        cmd.extend(["-V", "--target-env", "vulkan1.2", "-o", str(tmp_path / "out.spv")])
    cmd.extend(["-S", stage, str(path)])
    result = subprocess.run(
        cmd, capture_output=True, text=True, timeout=60, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _frag_sampler_array(binding_layout, count, *, extra_decls="", index="idx"):
    return f"""#version 460
layout(location = 0) in vec2 uv;
layout(location = 1) flat in uint idx;
layout(location = 0) out vec4 color;
{extra_decls}
{binding_layout} uniform sampler2D textures[{count}];
void main() {{
    color = texture(textures[{index}], uv);
}}
"""


def test_oversized_sampler_array_is_refused_in_opengl_glsl(tmp_path):
    source = _frag_sampler_array("layout(binding = 1, set = 0)", 225)
    with pytest.raises(OpenGLRefusal) as raised:
        _translate(tmp_path, source)

    error = raised.value
    assert error.code == "project.translate.opengl-refused"
    assert error.project_diagnostic_code == "project.translate.opengl-refused"
    assert error.target == "opengl"
    message = str(error)
    assert "textures" in message
    assert "gl_MaxCombinedTextureImageUnits" in message
    assert "80" in message


@pytest.mark.parametrize(
    ("binding", "count"),
    [
        (0, 80),
        (1, 79),
    ],
    ids=["binding-0-count-80", "binding-1-count-79"],
)
def test_sampler_array_within_combined_unit_limit_is_accepted(tmp_path, binding, count):
    source = _frag_sampler_array(f"layout(binding = {binding}, set = 0)", count)
    code = _translate(tmp_path, source)

    assert f"layout(binding = {binding}) uniform sampler2D textures[{count}];" in code
    _assert_glslang_accepts(tmp_path, code)


@pytest.mark.parametrize(
    ("binding", "count"),
    [
        (1, 80),
        (0, 81),
    ],
    ids=["binding-1-count-80", "binding-0-count-81"],
)
def test_sampler_array_past_combined_unit_limit_is_refused(tmp_path, binding, count):
    source = _frag_sampler_array(f"layout(binding = {binding}, set = 0)", count)
    with pytest.raises(OpenGLRefusal, match=r"gl_MaxCombinedTextureImageUnits"):
        _translate(tmp_path, source)


def test_scalar_sampler_binding_boundary(tmp_path):
    ok_source = """#version 460
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
layout(binding = 79) uniform sampler2D tex;
void main() {
    color = texture(tex, uv);
}
"""
    code = _translate(tmp_path, ok_source)
    assert "layout(binding = 79) uniform sampler2D tex;" in code
    _assert_glslang_accepts(tmp_path, code)

    bad_source = ok_source.replace("binding = 79", "binding = 80")
    with pytest.raises(OpenGLRefusal, match=r"gl_MaxCombinedTextureImageUnits"):
        _translate(tmp_path, bad_source)


def test_auto_assigned_sampler_array_overflow_is_refused(tmp_path):
    fits = """#version 460
layout(location = 0) in vec2 uv;
layout(location = 1) flat in uint idx;
layout(location = 0) out vec4 color;
layout(binding = 0) uniform sampler2D first[40];
uniform sampler2D second[40];
void main() {
    color = texture(first[idx], uv) + texture(second[idx], uv);
}
"""
    code = _translate(tmp_path, fits)
    assert "layout(binding = 40) uniform sampler2D second[40];" in code
    _assert_glslang_accepts(tmp_path, code)

    overflows = fits.replace("second[40]", "second[41]")
    with pytest.raises(OpenGLRefusal, match=r"second.*gl_MaxCombinedTextureImageUnits"):
        _translate(tmp_path, overflows)


def test_const_sized_sampler_array_overflow_is_refused(tmp_path):
    source = """#version 460
layout(location = 0) in vec2 uv;
layout(location = 1) flat in uint idx;
layout(location = 0) out vec4 color;
const int N = 81;
layout(binding = 0) uniform sampler2D textures[N];
void main() {
    color = texture(textures[idx], uv);
}
"""
    with pytest.raises(
        OpenGLRefusal, match=r"textures.*gl_MaxCombinedTextureImageUnits"
    ):
        _translate(tmp_path, source)


def test_multidimensional_sampler_array_counts_total_units(tmp_path):
    fits = """#version 460
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
layout(binding = 0) uniform sampler2D textures[8][10];
void main() {
    color = texture(textures[0][0], uv);
}
"""
    code = _translate(tmp_path, fits)
    assert "layout(binding = 0) uniform sampler2D textures[8][10];" in code
    _assert_glslang_accepts(tmp_path, code)

    overflows = fits.replace("binding = 0", "binding = 1")
    with pytest.raises(
        OpenGLRefusal, match=r"textures.*80 units.*gl_MaxCombinedTextureImageUnits"
    ):
        _translate(tmp_path, overflows)


def test_nonzero_descriptor_set_high_binding_relocates_under_limit(tmp_path):
    source = """#version 460
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
layout(set = 0, binding = 0) uniform sampler2D base;
layout(set = 1, binding = 100) uniform sampler2D detail;
void main() {
    color = texture(base, uv) + texture(detail, uv);
}
"""
    code = _translate(tmp_path, source)
    assert "layout(binding = 0) uniform sampler2D base;" in code
    assert "layout(CROSSGL_BINDING(1, 100, 1)) uniform sampler2D detail;" in code
    _assert_glslang_accepts(tmp_path, code)


def test_nonzero_descriptor_set_oversized_array_is_still_refused(tmp_path):
    source = _frag_sampler_array("layout(set = 1, binding = 1)", 225)
    with pytest.raises(
        OpenGLRefusal, match=r"textures.*gl_MaxCombinedTextureImageUnits"
    ):
        _translate(tmp_path, source)


def test_separate_texture_array_and_sampler_overflow_is_refused(tmp_path):
    source = """#version 460
layout(location = 0) in vec2 uv;
layout(location = 1) flat in uint idx;
layout(location = 0) out vec4 color;
layout(set = 0, binding = 1) uniform texture2D textures[80];
layout(set = 0, binding = 2) uniform sampler samp;
void main() {
    color = texture(sampler2D(textures[idx], samp), uv);
}
"""
    with pytest.raises(OpenGLRefusal, match=r"gl_MaxCombinedTextureImageUnits"):
        _translate(tmp_path, source)


def test_glsl_es_310_and_320_enforce_combined_unit_limits(tmp_path):
    es310_base = """shader main {
    sampler2D textures[COUNT] @binding(BINDING);
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer vec4* outp;
        void main(uvec3 id @gl_GlobalInvocationID) {
            outp[id.x] = textureLod(textures[0], vec2(0.5), 0.0);
        }
    }
}
"""
    ok_310 = _translate(
        tmp_path,
        es310_base.replace("COUNT", "48").replace("BINDING", "0"),
        name="es310_ok.cgl",
        backend="gles",
    )
    assert "#version 310 es" in ok_310
    assert "layout(binding = 0) uniform sampler2D textures[48];" in ok_310
    _assert_glslang_accepts(tmp_path, ok_310, stage="comp")

    with pytest.raises(OpenGLRefusal, match=r"gl_MaxCombinedTextureImageUnits.*48"):
        _translate(
            tmp_path,
            es310_base.replace("COUNT", "48").replace("BINDING", "1"),
            name="es310_bad.cgl",
            backend="gles",
        )

    es320_base = es310_base.replace("textures[0]", "textures[id.y]")
    ok_320 = _translate(
        tmp_path,
        es320_base.replace("COUNT", "80").replace("BINDING", "0"),
        name="es320_ok.cgl",
        backend="gles",
    )
    assert "#version 320 es" in ok_320
    assert "layout(binding = 0) uniform sampler2D textures[80];" in ok_320
    _assert_glslang_accepts(tmp_path, ok_320, stage="comp")

    with pytest.raises(OpenGLRefusal, match=r"gl_MaxCombinedTextureImageUnits.*80"):
        _translate(
            tmp_path,
            es320_base.replace("COUNT", "80").replace("BINDING", "1"),
            name="es320_bad.cgl",
            backend="gles",
        )


def test_vulkan_only_glsl_shader_allows_large_sampler_array(tmp_path):
    source = """#version 460
#extension GL_EXT_buffer_reference : require
layout(buffer_reference, std430) readonly buffer Indices { uint value; };
layout(std430, binding = 0) buffer Out { vec4 values[]; };
layout(set = 0, binding = 1) uniform sampler2D textures[225];
layout(push_constant) uniform Push { Indices ptr; } pc;
layout(local_size_x = 1) in;
void main() {
    values[0] = textureLod(textures[pc.ptr.value], vec2(0.5), 0.0);
}
"""
    code = _translate(tmp_path, source, name="vk_only.comp")
    assert "uniform sampler2D textures[225];" in code
    _assert_glslang_accepts(tmp_path, code, stage="comp", vulkan=True)


def test_sampler_named_perprimitiveext_is_still_checked(tmp_path):
    base = """#version 460
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
layout(set = 0, binding = 0) uniform sampler2D perprimitiveEXT[COUNT];
void main() {
    color = texture(perprimitiveEXT[0], uv);
}
"""
    ok_code = _translate(tmp_path, base.replace("COUNT", "80"))
    assert "layout(binding = 0) uniform sampler2D perprimitiveEXT[80];" in ok_code
    _assert_glslang_accepts(tmp_path, ok_code)

    with pytest.raises(
        OpenGLRefusal, match=r"perprimitiveEXT.*gl_MaxCombinedTextureImageUnits"
    ):
        _translate(tmp_path, base.replace("COUNT", "81"))


def test_local_and_struct_identifiers_named_perprimitiveext_are_still_checked(tmp_path):
    local_base = """#version 460
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
layout(set = 0, binding = 0) uniform sampler2D tex[COUNT];
void main() {
    int perprimitiveEXT = 0;
    color = texture(tex[perprimitiveEXT], uv);
}
"""
    ok_local = _translate(tmp_path, local_base.replace("COUNT", "80"))
    assert "layout(binding = 0) uniform sampler2D tex[80];" in ok_local
    _assert_glslang_accepts(tmp_path, ok_local)

    with pytest.raises(OpenGLRefusal, match=r"tex.*gl_MaxCombinedTextureImageUnits"):
        _translate(tmp_path, local_base.replace("COUNT", "81"))

    struct_base = """#version 460
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
struct S { int perprimitiveEXT; };
layout(set = 0, binding = 0) uniform sampler2D tex[COUNT];
void main() {
    S s;
    s.perprimitiveEXT = 0;
    color = texture(tex[s.perprimitiveEXT], uv);
}
"""
    ok_struct = _translate(tmp_path, struct_base.replace("COUNT", "80"))
    assert "layout(binding = 0) uniform sampler2D tex[80];" in ok_struct
    _assert_glslang_accepts(tmp_path, ok_struct)

    with pytest.raises(OpenGLRefusal, match=r"tex.*gl_MaxCombinedTextureImageUnits"):
        _translate(tmp_path, struct_base.replace("COUNT", "81"))


def test_commented_vulkan_extension_does_not_exempt_sampler_limit(tmp_path):
    source = """#version 460
// #extension GL_EXT_ray_query : require
/*
#extension GL_EXT_mesh_shader : enable
*/
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
layout(set = 0, binding = 0) uniform sampler2D tex[81];
void main() {
    color = texture(tex[0], uv);
}
"""
    with pytest.raises(OpenGLRefusal, match=r"tex.*gl_MaxCombinedTextureImageUnits"):
        _translate(tmp_path, source)

    class _DummyCodegen:
        RAY_STAGE_NAMES = frozenset({"raygen"})
        MESH_STAGE_NAMES = frozenset({"mesh", "task"})

        @staticmethod
        def glsl_stage_names(_ast, _target_stage):
            return {"fragment"}

    class _DummyAST:
        def __init__(self):
            self.global_variables = ()
            self.stages = {}
            self.structs = ()

    codegen = _DummyCodegen()
    ast = _DummyAST()
    assert not _is_vulkan_only_glsl(
        codegen,
        ast,
        "fragment",
        "#version 460\n// #extension GL_EXT_ray_query : require\n"
        "/*\n#extension GL_EXT_mesh_shader : enable\n*/\n"
        "#extension GL_EXT_ray_tracing : disable\n"
        "int GL_EXT_buffer_reference = 0;\n"
        "uniform sampler2D perprimitiveEXT[81];\n",
    )
    assert _is_vulkan_only_glsl(
        codegen,
        ast,
        "fragment",
        "#version 460\n#extension GL_EXT_ray_query : require\n",
    )


def test_real_perprimitiveext_fragment_input_remains_vulkan_only(tmp_path):
    source = """#version 460
layout(location = 0) in vec2 uv;
layout(location = 1) perprimitiveEXT flat in uint colour;
layout(location = 0) out vec4 color;
layout(set = 0, binding = 0) uniform sampler2D tex[81];
void main() {
    color = texture(tex[colour], uv);
}
"""
    code = _translate(tmp_path, source, name="perprim.frag")
    assert "uniform sampler2D tex[81];" in code
    _assert_glslang_accepts(tmp_path, code, stage="frag", vulkan=True)


def test_float_cast_constant_expression_sampler_array_limit(tmp_path):
    base = """#version 460
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
const int COUNT = int(VALUE);
layout(set = 0, binding = 0) uniform sampler2D tex[COUNT];
void main() {
    color = texture(tex[0], uv);
}
"""
    ok_code = _translate(tmp_path, base.replace("VALUE", "80.0"))
    assert "layout(binding = 0) uniform sampler2D tex[COUNT];" in ok_code
    _assert_glslang_accepts(tmp_path, ok_code)

    with pytest.raises(
        OpenGLRefusal, match=r"tex.*81 units.*gl_MaxCombinedTextureImageUnits"
    ):
        _translate(tmp_path, base.replace("VALUE", "81.0"))


def test_floor_constant_expression_sampler_array_limit(tmp_path):
    base = """#version 460
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
const int COUNT = int(floor(VALUE));
layout(set = 0, binding = 0) uniform sampler2D tex[COUNT];
void main() {
    color = texture(tex[0], uv);
}
"""
    ok_code = _translate(tmp_path, base.replace("VALUE", "80.5"))
    assert "layout(binding = 0) uniform sampler2D tex[COUNT];" in ok_code
    _assert_glslang_accepts(tmp_path, ok_code)

    with pytest.raises(
        OpenGLRefusal, match=r"tex.*81 units.*gl_MaxCombinedTextureImageUnits"
    ):
        _translate(tmp_path, base.replace("VALUE", "81.5"))


@pytest.mark.parametrize(
    ("ok_decls", "bad_decls", "extent"),
    [
        ("const uint COUNT = uint(80.0);", "const uint COUNT = uint(81.0);", "COUNT"),
        (
            "const int COUNT = int(ceil(79.1));",
            "const int COUNT = int(ceil(80.1));",
            "COUNT",
        ),
        (
            "const int COUNT = int(trunc(80.9));",
            "const int COUNT = int(trunc(81.9));",
            "COUNT",
        ),
        (
            "const int COUNT = int(round(80.4));",
            "const int COUNT = int(round(80.6));",
            "COUNT",
        ),
        (
            "const float F = 40.0;\nconst int COUNT = int(F * 2.0);",
            "const float F = 40.5;\nconst int COUNT = int(F * 2.0);",
            "COUNT",
        ),
        (
            "const int COUNT = (1 << 6) + (16 & 31);",
            "const int COUNT = (1 << 6) + (17 & 31);",
            "COUNT",
        ),
        ("const int COUNT = -(-80);", "const int COUNT = -(-81);", "COUNT"),
        ("", "", "int(80.0)"),
    ],
    ids=[
        "uint-float-cast",
        "ceil",
        "trunc",
        "round",
        "const-float-mul",
        "shift-bitand",
        "unary-minus",
        "inline-int-cast",
    ],
)
def test_constant_expression_builtins_and_operators_sampler_array_limit(
    tmp_path, ok_decls, bad_decls, extent
):
    template = """#version 460
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
{decls}
layout(set = 0, binding = 0) uniform sampler2D tex[{extent}];
void main() {{
    color = texture(tex[0], uv);
}}
"""
    ok_code = _translate(tmp_path, template.format(decls=ok_decls, extent=extent))
    assert "layout(binding = 0) uniform sampler2D tex[" in ok_code
    _assert_glslang_accepts(tmp_path, ok_code)

    bad_extent = "int(81.0)" if extent == "int(80.0)" else extent
    with pytest.raises(
        OpenGLRefusal, match=r"tex.*81 units.*gl_MaxCombinedTextureImageUnits"
    ):
        _translate(tmp_path, template.format(decls=bad_decls, extent=bad_extent))


def test_constant_expression_sampler_array_advances_auto_binding(tmp_path):
    fits = """#version 460
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
const int COUNT = int(40.0);
layout(binding = 0) uniform sampler2D first[COUNT];
uniform sampler2D second[40];
void main() {
    color = texture(first[0], uv) + texture(second[0], uv);
}
"""
    code = _translate(tmp_path, fits)
    assert "layout(binding = 40) uniform sampler2D second[40];" in code
    _assert_glslang_accepts(tmp_path, code)

    overflows = fits.replace("second[40]", "second[41]")
    with pytest.raises(OpenGLRefusal, match=r"second.*gl_MaxCombinedTextureImageUnits"):
        _translate(tmp_path, overflows)


def test_unresolved_sampler_array_extent_is_refused_not_treated_as_scalar(tmp_path):
    unresolved = """#version 460
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
layout(set = 0, binding = 0) uniform sampler2D tex[UNKNOWN_COUNT];
void main() {
    color = texture(tex[0], uv);
}
"""
    with pytest.raises(
        OpenGLRefusal, match=r"tex.*gl_MaxCombinedTextureImageUnits.*UNKNOWN_COUNT"
    ):
        _translate(tmp_path, unresolved)

    multidim_unresolved = """#version 460
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
layout(set = 0, binding = 0) uniform sampler2D tex[2][UNKNOWN_COUNT];
void main() {
    color = texture(tex[0][0], uv);
}
"""
    with pytest.raises(
        OpenGLRefusal, match=r"tex.*gl_MaxCombinedTextureImageUnits.*UNKNOWN_COUNT"
    ):
        _translate(tmp_path, multidim_unresolved)

    non_positive = """#version 460
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
const int COUNT = int(0.0);
layout(set = 0, binding = 0) uniform sampler2D tex[COUNT];
void main() {
    color = texture(tex[0], uv);
}
"""
    with pytest.raises(
        OpenGLRefusal, match=r"tex.*gl_MaxCombinedTextureImageUnits.*COUNT"
    ):
        _translate(tmp_path, non_positive)

    assert evaluate_glsl_constant_int("int(81.0)") == 81
    assert evaluate_glsl_constant_int("int(floor(81.5))") == 81
    assert evaluate_glsl_constant_int("2.5 + 1") is None

    unsized_dynamic = """#version 460
#extension GL_EXT_nonuniform_qualifier : require
layout(location = 0) in vec2 uv;
layout(location = 1) flat in uint idx;
layout(location = 0) out vec4 color;
layout(set = 0, binding = 0) uniform sampler2D tex[];
void main() {
    color = texture(tex[nonuniformEXT(idx)], uv);
}
"""
    unsized_code = _translate(tmp_path, unsized_dynamic)
    assert "uniform sampler2D tex[gl_MaxTextureImageUnits];" in unsized_code
    _assert_glslang_accepts(tmp_path, unsized_code)


@pytest.mark.parametrize(
    ("expr", "control_expr"),
    [
        ("(0xffffffffu + 1u == 0u) ? 81 : 80", "(0xffffffffu + 1u == 1u) ? 81 : 80"),
        ("(~0u == 0xffffffffu) ? 81 : 80", "(~0u == 0u) ? 81 : 80"),
        ("(0u - 1u == 0xffffffffu) ? 81 : 80", "(0u - 1u == 0u) ? 81 : 80"),
        ("(0x80000000u * 2u == 0u) ? 81 : 80", "(0x80000000u * 2u == 1u) ? 81 : 80"),
        ("(-1u == 0xffffffffu) ? 81 : 80", "(-1u == 1u) ? 81 : 80"),
        (
            "(0x7fffffff + 1 == -2147483648) ? 81 : 80",
            "(0x7fffffff + 1 == 0) ? 81 : 80",
        ),
    ],
    ids=[
        "uint-add-wrap",
        "uint-bitnot-wrap",
        "uint-sub-wrap",
        "uint-mul-wrap",
        "uint-neg-wrap",
        "int-add-wrap",
    ],
)
def test_unsigned_and_signed_32bit_wrap_constant_expression_sampler_array_limit(
    tmp_path, expr, control_expr
):
    template = """#version 460
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
const int COUNT = {expr};
layout(set = 0, binding = 0) uniform sampler2D tex[COUNT];
void main() {{
    color = texture(tex[0], uv);
}}
"""
    ok_code = _translate(tmp_path, template.format(expr=control_expr))
    assert "layout(binding = 0) uniform sampler2D tex[COUNT];" in ok_code
    _assert_glslang_accepts(tmp_path, ok_code)

    with pytest.raises(
        OpenGLRefusal, match=r"tex.*81 units.*gl_MaxCombinedTextureImageUnits"
    ):
        _translate(tmp_path, template.format(expr=expr))

    assert evaluate_glsl_constant_int("0xffffffffu + 1u") == 0


def test_round_vs_roundeven_tie_constant_expression_sampler_array_limit(tmp_path):
    template = """#version 460
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
const int COUNT = {expr};
layout(set = 0, binding = 0) uniform sampler2D tex[COUNT];
void main() {{
    color = texture(tex[0], uv);
}}
"""
    with pytest.raises(
        OpenGLRefusal, match=r"tex.*81 units.*gl_MaxCombinedTextureImageUnits"
    ):
        _translate(tmp_path, template.format(expr="int(round(80.5))"))

    round_79_5 = _translate(tmp_path, template.format(expr="int(round(79.5))"))
    assert "layout(binding = 0) uniform sampler2D tex[COUNT];" in round_79_5
    _assert_glslang_accepts(tmp_path, round_79_5)

    round_even_80_5 = _translate(tmp_path, template.format(expr="int(roundEven(80.5))"))
    assert "layout(binding = 0) uniform sampler2D tex[COUNT];" in round_even_80_5
    _assert_glslang_accepts(tmp_path, round_even_80_5)

    with pytest.raises(
        OpenGLRefusal, match=r"tex.*82 units.*gl_MaxCombinedTextureImageUnits"
    ):
        _translate(tmp_path, template.format(expr="int(roundEven(81.5))"))

    assert evaluate_glsl_constant_int("int(round(-80.5))") == -81
    assert evaluate_glsl_constant_int("int(roundEven(-80.5))") == -80


@pytest.mark.parametrize(
    ("expr", "control_expr"),
    [
        (
            "((true ? -1 : 0u) > 0) ? 81 : 80",
            "80 + int((true ? -1 : 0u) < 0)",
        ),
        (
            "((true ? -1 : (0u / 0u)) > 0) ? 81 : 80",
            "80 + int((true ? -1 : (0u / 0u)) < 0)",
        ),
        (
            "((false ? (0u / 0u) : -1) > 0) ? 81 : 80",
            "80 + int((false ? (0u / 0u) : -1) < 0)",
        ),
        (
            "((true ? 1 : 2.0) / 2 == 0.5) ? 81 : 80",
            "80 + int((true ? 1 : 2.0) / 2 == 0.0)",
        ),
        (
            "((true ? 1 : 2.0lf) / 2 == 0.5) ? 81 : 80",
            "80 + int((true ? 1 : 2.0lf) / 2 == 0.0)",
        ),
    ],
    ids=[
        "signed-unsigned-ternary",
        "dead-unsigned-div-zero-false-arm",
        "dead-unsigned-div-zero-true-arm",
        "int-float-ternary-promotion",
        "int-double-ternary-promotion",
    ],
)
def test_ternary_common_type_conversion_sampler_array_limit(
    tmp_path, expr, control_expr
):
    template = """#version 460
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
const int COUNT = {expr};
layout(set = 0, binding = 0) uniform sampler2D tex[COUNT];
void main() {{
    color = texture(tex[0], uv);
}}
"""
    ok_code = _translate(tmp_path, template.format(expr=control_expr))
    assert "layout(binding = 0) uniform sampler2D tex[COUNT];" in ok_code
    _assert_glslang_accepts(tmp_path, ok_code)

    with pytest.raises(
        OpenGLRefusal, match=r"tex.*81 units.*gl_MaxCombinedTextureImageUnits"
    ):
        _translate(tmp_path, template.format(expr=expr))


def test_ternary_text_constant_common_type_and_dead_branch_non_eval():
    assert evaluate_glsl_constant_int("81 if ((-1 if true else 0u) > 0) else 80") == 81
    assert evaluate_glsl_constant_int("80 + int((-1 if true else 0u) < 0)") == 80
    assert (
        evaluate_glsl_constant_int("81 if ((-1 if true else (0u / 0u)) > 0) else 80")
        == 81
    )
    assert evaluate_glsl_constant_int("(0u / 0u) if false else -1") == 0xFFFFFFFF
    assert (
        evaluate_glsl_constant_int("81 if (((1 if true else 2.0) / 2) == 0.5) else 80")
        == 81
    )
    assert (
        evaluate_glsl_constant_int("80 + int(((1 if true else 2.0) / 2) == 0.0)") == 80
    )
    assert evaluate_glsl_constant_int("-1 if true else unknown_sym") is None


@pytest.mark.parametrize(
    ("refused_expr", "accepted_expr"),
    [
        (
            "80 + int((true ? 1 : sign(0u)) / 2 == 0.5)",
            "80 + int((true ? 1 : sign(0u)) / 2 == 0.0)",
        ),
        (
            "80 + int(sign(1u) / 2 == 0.5)",
            "80 + int(sign(1u) / 2 == 0.0)",
        ),
        (
            "80 + int((true ? 1 : sign(-1)) / 2 == 0)",
            "80 + int((true ? 1 : sign(-1)) / 2 == 0.5)",
        ),
        (
            "80 + int((true ? 1 : abs(-1)) / 2 == 0)",
            "80 + int((true ? 1 : abs(-1)) / 2 == 0.5)",
        ),
    ],
    ids=[
        "ternary-sign-uint",
        "direct-sign-uint",
        "ternary-sign-int-control",
        "ternary-abs-int-control",
    ],
)
def test_abs_and_sign_glsl_overload_resolution_sampler_array_limit(
    tmp_path, refused_expr, accepted_expr
):
    template = """#version 460
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
const int COUNT = {expr};
layout(set = 0, binding = 0) uniform sampler2D tex[COUNT];
void main() {{
    color = texture(tex[0], uv);
}}
"""
    ok_code = _translate(tmp_path, template.format(expr=accepted_expr))
    assert "layout(binding = 0) uniform sampler2D tex[COUNT];" in ok_code
    _assert_glslang_accepts(tmp_path, ok_code)

    with pytest.raises(
        OpenGLRefusal, match=r"tex.*81 units.*gl_MaxCombinedTextureImageUnits"
    ):
        _translate(tmp_path, template.format(expr=refused_expr))


def test_builtin_overload_edges_u64_mix_and_float_only():
    from crosstl.translator import ast as crossgl_ast
    from crosstl.translator.codegen.glsl_sampler_limits import (
        _eval_builtin_call,
        _infer_builtin_call_type,
        _Int32,
        _Uint32,
        _Uint64,
    )

    # Note: CrossTL's shared semantic pass fold_constant_calls currently folds
    # abs(0u)/abs(1u) to uint literals before GLSL_codegen runs, so verify
    # glsl_sampler_limits directly on unfolded AST nodes as well as text form.
    def _uint_call_expr(func_name, uint_val, cmp_val, *, ternary):
        call = crossgl_ast.FunctionCallNode(
            crossgl_ast.IdentifierNode(func_name),
            [crossgl_ast.LiteralNode(uint_val, crossgl_ast.PrimitiveType("uint"))],
        )
        operand = (
            crossgl_ast.TernaryOpNode(
                crossgl_ast.LiteralNode(True, crossgl_ast.PrimitiveType("bool")),
                crossgl_ast.LiteralNode(1, crossgl_ast.PrimitiveType("int")),
                call,
            )
            if ternary
            else call
        )
        return crossgl_ast.BinaryOpNode(
            crossgl_ast.LiteralNode(80, crossgl_ast.PrimitiveType("int")),
            "+",
            crossgl_ast.FunctionCallNode(
                crossgl_ast.IdentifierNode("int"),
                [
                    crossgl_ast.BinaryOpNode(
                        crossgl_ast.BinaryOpNode(
                            operand,
                            "/",
                            crossgl_ast.LiteralNode(
                                2, crossgl_ast.PrimitiveType("int")
                            ),
                        ),
                        "==",
                        crossgl_ast.LiteralNode(
                            cmp_val, crossgl_ast.PrimitiveType("float")
                        ),
                    )
                ],
            ),
        )

    assert (
        evaluate_glsl_constant_int(_uint_call_expr("abs", 0, 0.5, ternary=True)) == 81
    )
    assert (
        evaluate_glsl_constant_int(_uint_call_expr("abs", 0, 0.0, ternary=True)) == 80
    )
    assert (
        evaluate_glsl_constant_int(_uint_call_expr("abs", 1, 0.5, ternary=False)) == 81
    )
    assert (
        evaluate_glsl_constant_int(_uint_call_expr("abs", 1, 0.0, ternary=False)) == 80
    )
    assert (
        evaluate_glsl_constant_int("80 + int(((1 if true else abs(0u)) / 2) == 0.5)")
        == 81
    )
    assert (
        evaluate_glsl_constant_int("80 + int(((1 if true else abs(0u)) / 2) == 0.0)")
        == 80
    )
    assert evaluate_glsl_constant_int("80 + int((abs(1u) / 2) == 0.5)") == 81
    assert evaluate_glsl_constant_int("80 + int((abs(1u) / 2) == 0.0)") == 80

    assert _infer_builtin_call_type("abs", ["u32"]) == "float"
    assert _infer_builtin_call_type("sign", ["u32"]) == "float"
    assert _infer_builtin_call_type("abs", ["u64"]) == "double"
    assert _infer_builtin_call_type("sign", ["u64"]) == "double"
    assert _infer_builtin_call_type("abs", ["i32"]) == "i32"
    assert _infer_builtin_call_type("sign", ["i64"]) == "i64"
    assert _infer_builtin_call_type("abs", ["double"]) == "double"

    big_u64 = (1 << 53) + 1
    abs_u64_0 = _eval_builtin_call("abs", [_Uint64(0)])
    abs_u64_big = _eval_builtin_call("abs", [_Uint64(big_u64)])
    sign_u64_0 = _eval_builtin_call("sign", [_Uint64(0)])
    sign_u64_1 = _eval_builtin_call("sign", [_Uint64(1)])
    sign_u64_big = _eval_builtin_call("sign", [_Uint64(big_u64)])
    assert type(abs_u64_0) is float and abs_u64_0 == 0.0
    assert type(abs_u64_big) is float and abs_u64_big == float(big_u64)
    assert type(sign_u64_0) is float and sign_u64_0 == 0.0
    assert type(sign_u64_1) is float and sign_u64_1 == 1.0
    assert type(sign_u64_big) is float and sign_u64_big == 1.0

    abs_u = _eval_builtin_call("abs", [_Uint32(0)])
    sign_u = _eval_builtin_call("sign", [_Uint32(1)])
    assert type(abs_u) is float and abs_u == 0.0
    assert type(sign_u) is float and sign_u == 1.0
    sign_u0 = _eval_builtin_call("sign", [_Uint32(0)])
    assert type(sign_u0) is float and sign_u0 == 0.0

    mixed_false = _eval_builtin_call("mix", [_Int32(-1), _Uint32(0), False])
    assert isinstance(mixed_false, _Uint32) and mixed_false == 0xFFFFFFFF
    mixed_true = _eval_builtin_call("mix", [_Int32(-1), _Uint32(0), True])
    assert isinstance(mixed_true, _Uint32) and mixed_true == 0

    for fn in (
        "exp",
        "exp2",
        "log",
        "log2",
        "sin",
        "cos",
        "tan",
        "radians",
        "degrees",
    ):
        assert _infer_builtin_call_type(fn, ["float"]) == "float"
        assert _infer_builtin_call_type(fn, ["i32"]) == "float"
        assert _infer_builtin_call_type(fn, ["u32"]) == "float"
        assert _infer_builtin_call_type(fn, ["double"]) is None
        assert _infer_builtin_call_type(fn, ["i64"]) is None
        assert _infer_builtin_call_type(fn, ["u64"]) is None
        assert _infer_builtin_call_type(fn, ["bool"]) is None

    assert _infer_builtin_call_type("pow", ["float", "u32"]) == "float"
    assert _infer_builtin_call_type("pow", ["i32", "float"]) == "float"
    assert _infer_builtin_call_type("pow", ["double", "float"]) is None
    assert _infer_builtin_call_type("pow", ["float", "i64"]) is None
    assert _infer_builtin_call_type("pow", ["u64", "u32"]) is None
    assert _infer_builtin_call_type("pow", ["bool", "float"]) is None


def test_uint64_sign_double_overload_sampler_array_limit(tmp_path):
    template = """#version 460
#extension GL_ARB_gpu_shader_int64 : require
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
const int COUNT = {expr};
layout(set = 0, binding = 0) uniform sampler2D tex[COUNT];
void main() {{
    color = texture(tex[0], uv);
}}
"""
    for accepted_expr in (
        "80 + int(sign(uint64_t(0u)) / 2 == 0.5)",
        "80 + int(sign(uint64_t(1u)) / 2 == 0.0)",
        "80 + int((true ? 1 : sign(uint64_t(0u))) / 2 == 0.0)",
    ):
        ok_code = _translate(tmp_path, template.format(expr=accepted_expr))
        assert "layout(binding = 0) uniform sampler2D tex[COUNT];" in ok_code
        _assert_glslang_accepts(tmp_path, ok_code)

    for refused_expr in (
        "80 + int(sign(uint64_t(1u)) / 2 == 0.5)",
        "80 + int((true ? 1 : sign(uint64_t(0u))) / 2 == 0.5)",
    ):
        with pytest.raises(
            OpenGLRefusal, match=r"tex.*81 units.*gl_MaxCombinedTextureImageUnits"
        ):
            _translate(tmp_path, template.format(expr=refused_expr))


def test_mixed_float_int_comparison_uses_common_double_type(tmp_path):
    template = """#version 460
#extension GL_ARB_gpu_shader_int64 : require
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
const int COUNT = {expr};
layout(set = 0, binding = 0) uniform sampler2D tex[COUNT];
void main() {{
    color = texture(tex[0], uv);
}}
"""
    for accepted_expr in (
        "80 + int((sign(uint64_t(1u)) + 9007199254740992ul) < 9007199254740993ul)",
        "80 + int((sign(uint64_t(1u)) + 9007199254740992ul) < double(9007199254740993ul))",
    ):
        ok_code = _translate(tmp_path, template.format(expr=accepted_expr))
        assert "layout(binding = 0) uniform sampler2D tex[COUNT];" in ok_code
        _assert_glslang_accepts(tmp_path, ok_code)

    for refused_expr in (
        "80 + int(!((sign(uint64_t(1u)) + 9007199254740992ul) < 9007199254740993ul))",
        "80 + int((sign(uint64_t(1u)) + 9007199254740992ul) >= 9007199254740993ul)",
        "80 + int((sign(uint64_t(1u)) + 9007199254740992ul) >= double(9007199254740993ul))",
        "80 + int(9007199254740992ul < 9007199254740993ul)",
    ):
        with pytest.raises(
            OpenGLRefusal, match=r"tex.*81 units.*gl_MaxCombinedTextureImageUnits"
        ):
            _translate(tmp_path, template.format(expr=refused_expr))

    # Exercise ==/!= directly because the CrossGL importer rejects untyped uint64_t equality;
    # string-mode constant evaluation uses uint64_t(...) constructors rather than ul suffixes.
    assert (
        evaluate_glsl_constant_int(
            "80 + int((sign(uint64_t(1u)) + uint64_t(9007199254740992)) == uint64_t(9007199254740993))"
        )
        == 81
    )
    assert (
        evaluate_glsl_constant_int(
            "80 + int((sign(uint64_t(1u)) + uint64_t(9007199254740992)) != uint64_t(9007199254740993))"
        )
        == 80
    )
    assert (
        evaluate_glsl_constant_int(
            "80 + int(uint64_t(9007199254740992) == uint64_t(9007199254740993))"
        )
        == 80
    )
    assert (
        evaluate_glsl_constant_int(
            "80 + int(uint64_t(9007199254740992) != uint64_t(9007199254740993))"
        )
        == 81
    )
