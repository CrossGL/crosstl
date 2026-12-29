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
