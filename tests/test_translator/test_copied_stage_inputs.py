"""Helper functions that read a stage input which the entry point holds in a local variable.

An entry point takes a structure without nested ones, matrices or arrays where the target needs that, and copies it
into the declared structure. Its helpers read that structure by name, so they receive the copy.
"""

import pickle
import re
import struct

import pytest

import crosstl
from crosstl.translator.codegen.directx_codegen import HLSLCodeGen
from crosstl.translator.codegen.slang_codegen import SlangCodeGen
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from crosstl.translator.semantics.builtin_input_reads import bind_raw_entry_inputs
from tests.conformance import native, vulkan_draw
from tests.conformance.test_vulkan_draw import _module
from tests.stage_link_helpers import _spirv
from tests.test_translator.test_memory_pointers import _vulkan_runtime
from tools.coverage import validators

BLOCK = """
#version 450
layout(location = 0) in Terrain { vec2 uv; mat2 turn; vec3 position; float weight[2]; } vertex_in;
layout(location = 8) in flat int extra;
layout(location = 0) out vec4 color;
float height(int i) { return vertex_in.position.y * vertex_in.weight[i]; }
float shade(float x) { return x + height(1) + vertex_in.turn[1].x; }
float shade(int x) { return float(x + extra); }
float unused(vec3 vertex_in) { return vertex_in.x; }
void main() { color = vec4(shade(2.0), shade(3), unused(vec3(1)), vertex_in.uv.x); }
"""
CLIPPED = """
#version 450
in float gl_ClipDistance[2];
layout(location = 0) in Terrain { vec2 uv; } vertex_in;
layout(location = 0) out vec4 color;
float cut() { return gl_ClipDistance[1] + vertex_in.uv.y; }
void main() { color = vec4(cut()); }
"""
NESTED = """
shader main {
    struct Surface { vec2 uv @ TEXCOORD0; mat2 turn @ TEXCOORD1; };
    struct FragmentInput { Surface surface; vec3 position @ TEXCOORD4; };
    fragment {
        vec3 shade() { return input.position + vec3(input.surface.uv, input.surface.turn[1].x); }
        vec4 main(FragmentInput input) @ gl_FragColor { return vec4(shade(), 1.0); }
    }
}
"""
SOURCES = {"block.frag": BLOCK, "clipped.frag": CLIPPED, "nested.cgl": NESTED}
LANGUAGES = {
    "directx": "hlsl",
    "opengl": "glsl",
    "slang": "slang",
    "vulkan": "spirv",
    "wgsl": "wgsl",
}


def _translate(tmp_path, name, target):
    path = tmp_path / name
    path.write_text(SOURCES[name].lstrip(), encoding="utf-8")
    return crosstl.translate(str(path), target, format_output=False)


@pytest.mark.parametrize("target", LANGUAGES)
@pytest.mark.parametrize("name", ["block.frag", "nested.cgl"])
def test_a_helper_reads_the_copied_input(tmp_path, name, target):
    language = LANGUAGES[target]
    code = _translate(tmp_path, name, target)
    if not validators.available(language):
        pytest.skip(f"no {language} compiler")

    result = validators.validate(language, code, "fragment")

    assert result.accepted, result.log


@pytest.mark.parametrize("name", SOURCES)
def test_metal_helpers_take_the_copied_input(tmp_path, name):
    code = _translate(tmp_path, name, "metal")
    helpers, entry = code.split("fragment float4")
    functions = re.findall(r"^\w+ \w+\(([^)]*)\) \{\n(.*?)^\}", helpers, re.M | re.S)

    assert functions
    for parameters, body in functions:
        if "input" in body:
            received = re.search(r"\bFragmentInput (cgl_input\w*)", parameters)[1]
            assert set(re.findall(r"\w*input\w*", body)) == {received}
    assert "FragmentInput input;" in entry
    assert re.search(r"\w+\((?:\w[\w.]*, )?input\)", entry)


SHADOWED = """
shader main {
    struct Surface { vec2 uv @ TEXCOORD0; };
    struct FragmentInput { Surface surface; };
    fragment {
        float leaf() {
            float x = 0.0;
            for cgl_input in 0..1 { x += float(cgl_input) + input.surface.uv.x; }
            return x;
        }
        float shade(FragmentInput input) { return input.surface.uv.x + leaf(); }
        float shadow(float input) { return input + leaf(); }
        float loop_item() {
            float x = leaf();
            for input in 7..8 { x += float(input); }
            return x;
        }
        float local() {
            float x = input.surface.uv.x;
            { float input = 7.0; x += input; }
            return x + input.surface.uv.y;
        }
        float pick(vec3 input) { return input.y; }
        float pick(float n) { return n + input.surface.uv.x; }
        vec4 main(FragmentInput input) @ gl_FragColor {
            FragmentInput copy = input;
            copy.surface.uv.x = 7.0;
            vec2 uv = input.surface.uv;
            return vec4(shade(copy), (shadow(7.0) + loop_item()) * 0.5,
                        local(), pick(vec3(7.0)) + pick(0.0)) - vec4(uv.x, uv.x, uv.x + uv.y, uv.x);
        }
    }
}
"""


OVERLOADED = """
shader main {
    fragment {
        float leaf() { return value; }
        float choose(float x) { return x + leaf(); }
        float choose(vec3 y) { return y.x; }
        vec4 main(float value @ TEXCOORD0) @ gl_FragColor {
            return vec4(choose(vec3(7.0)) + choose(0.0) - value);
        }
    }
}
"""


def _shadowed(tmp_path, target, source=SHADOWED):
    path = tmp_path / "shadowed.cgl"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), target, format_output=False)


@pytest.mark.parametrize("target", LANGUAGES)
def test_helpers_can_hide_the_name_of_the_copy(tmp_path, target):
    code = _shadowed(tmp_path, target)
    if target in {"directx", "slang"}:
        assert "loop_item(input)" in code
        assert "shade(copy, input)" in code
    language = LANGUAGES[target]
    if not validators.available(language):
        pytest.skip(f"no {language} compiler")
    result = validators.validate(language, code, "fragment")
    assert result.accepted, result.log


def test_metal_passes_the_stage_input_and_the_argument_separately(tmp_path):
    code = _shadowed(tmp_path, "metal")
    assert re.search(r"return input\.surface\.uv\.x \+ leaf\(cgl_input\w*\);", code)
    assert re.search(r"float\(cgl_input\) \+ cgl_input_\d+\.surface\.uv\.x", code)
    assert "shade(copy, input)" in code
    assert "return input.y;" in code
    assert "x += float(input);" in code


@pytest.mark.parametrize(
    "target, source",
    [
        pytest.param("opengl", SHADOWED, id="glsl"),
        pytest.param("directx", SHADOWED, id="hlsl"),
        pytest.param("slang", SHADOWED, id="slang"),
        pytest.param("directx", OVERLOADED, id="hlsl-overloads"),
        pytest.param("slang", OVERLOADED, id="slang-overloads"),
    ],
)
def test_the_copy_is_only_read_where_the_input_is_visible(tmp_path, target, source):
    if not _vulkan_runtime():
        pytest.skip("no host Vulkan runtime with vkrun")
    code = _shadowed(tmp_path, target, source)
    _check_draw(tmp_path, code, target, scalar=source == OVERLOADED)


def _check_draw(tmp_path, code, target, *, scalar):
    if target == "opengl":
        location = int(re.search(r"layout\(location = (\d+)\) in vec2 ", code)[1])
        fragment = _module(tmp_path, "shade.frag", code)
    else:
        location = 0
        fragment = _spirv(tmp_path, code, target, "fragment")
    vertex = vulkan_draw.vertex(location, scalar=scalar)
    native.execute_vulkan_draw(
        {
            "directory": tmp_path,
            "vertex": _module(tmp_path, "tiles.vert", vertex),
            "binary": fragment,
            "entry": "main",
            "colors": 1,
            "runtime": "vulkan",
        }
    )
    # The varying at each pixel center cancels the free reads in the helpers.
    assert (tmp_path / "pixels.bin").read_bytes() == struct.pack("<64f", *([7.0] * 64))


@pytest.mark.parametrize("target", ["directx", "slang"])
def test_vertex_helper_forwards_the_input_under_a_distinct_name(tmp_path, target):
    source = """
    shader main {
        vertex {
            float leaf() { return value.x; }
            float shade(float value) { return value + leaf(); }
            vec4 main(vec2 value @ TEXCOORD0) @ gl_Position {
                return vec4(shade(1.0), value.y, 0.0, 1.0);
            }
        }
    }
    """
    code = _shadowed(tmp_path, target, source)
    assert "shade(1.0, value)" in code
    assert re.search(r"leaf\(cgl_value\w*\)", code)
    language = LANGUAGES[target]
    if not validators.available(language):
        pytest.skip(f"no {language} compiler")
    result = validators.validate(language, code, "vertex")
    assert result.accepted, result.log


RAW_SHADOWED = """
shader main {
    fragment {
        float leaf() { return value; }
        float shade(float value) { return value + leaf(); }
        vec4 main(float value @ TEXCOORD0) @ gl_FragColor {
            return vec4(shade(7.0) - value);
        }
    }
}
"""


@pytest.mark.parametrize(
    "target, generator", [("directx", HLSLCodeGen), ("slang", SlangCodeGen)]
)
@pytest.mark.parametrize(
    "source", [RAW_SHADOWED, OVERLOADED], ids=["shadow", "overload"]
)
def test_generating_from_a_parsed_tree_preserves_the_entry_input(
    tmp_path, target, generator, source
):
    tree = Parser(Lexer(source).get_tokens()).parse()
    before = pickle.dumps(tree)
    output = generator()
    code = output.generate(tree)
    assert pickle.dumps(tree) == before
    assert output.generate(tree) == code
    assert pickle.dumps(tree) == before
    if source == RAW_SHADOWED:
        assert "shade(7.0, value)" in code
    else:
        assert "choose(0.0, value)" in code
    if not _vulkan_runtime():
        pytest.skip("no host Vulkan runtime with vkrun")
    _check_draw(tmp_path, code, target, scalar=True)


@pytest.mark.parametrize("target", ["directx", "slang"])
@pytest.mark.parametrize(
    "source",
    [
        RAW_SHADOWED.replace("return value;", "return 1.0;"),
        RAW_SHADOWED.replace(
            "shade(float value) { return value", "shade(float x) { return x"
        ),
    ],
    ids=["hidden-but-never-read", "visible-in-all-helpers"],
)
def test_raw_entry_inputs_only_copy_a_program_that_needs_new_arguments(target, source):
    tree = Parser(Lexer(source).get_tokens()).parse()
    assert bind_raw_entry_inputs(tree, target) is tree
