"""``gl_`` built-in value names: unknown names are refused, aliases take the name every generator reads."""

import re

import pytest

import crosstl
from crosstl.translator.semantics.builtin_names import (
    CROSSGL_GL_BUILTIN_NAMES,
    is_crossgl_gl_builtin,
)
from crosstl.translator.semantics.builtin_values import BuiltinValueUnsupportedError

GRAPHICS_TARGETS = ["vulkan", "metal", "directx", "opengl", "webgl"]
ALL_TARGETS = GRAPHICS_TARGETS + ["slang", "cuda", "hip", "rust", "mojo", "wgsl"]

VERTEX_MEMBER = """shader Probe {
    struct VertexOutput {
        vec4 position @gl_Position;
        float value SEMANTIC;
    }
    vertex {
        VertexOutput main() {
            VertexOutput output;
            output.position = vec4(0.0);
            output.value = 1.0;
            return output;
        }
    }
}
"""

FRAGMENT_PARAMETER = """shader Probe {
    fragment {
        vec4 main(float value SEMANTIC) @gl_FragColor {
            return vec4(value);
        }
    }
}
"""

COMPUTE_VARIABLE = """shader Probe {
    compute {
        uint index @input SEMANTIC;
        buffer uint values[];
        @workgroup_size(1, 1, 1)
        void main() {
            values[0] = index;
        }
    }
}
"""

FRONT_FACING = """shader Probe {
    struct FragmentInput {
        bool front @gl_IsFrontFace;
    }
    struct FragmentOutput {
        vec4 colour @gl_FragColor;
    }
    fragment {
        FragmentOutput main(FragmentInput input) {
            FragmentOutput output;
            output.colour = input.front ? vec4(1.0) : vec4(0.0);
            return output;
        }
    }
}
"""

STENCIL = """shader Probe {
    struct FragmentOutput {
        vec4 colour @gl_FragColor;
        uint stencil @gl_FragStencilRefARB;
    }
    fragment {
        FragmentOutput main() {
            FragmentOutput output;
            output.colour = vec4(1.0);
            output.stencil = 3u;
            return output;
        }
    }
}
"""


def _translate(tmp_path, source, backend):
    path = tmp_path / "shader.cgl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("backend", ALL_TARGETS)
@pytest.mark.parametrize(
    "template, context",
    [
        (VERTEX_MEMBER, "member 'value' of 'VertexOutput'"),
        (FRAGMENT_PARAMETER, "parameter 'value' of 'main'"),
        (COMPUTE_VARIABLE, "variable 'index'"),
    ],
    ids=["member", "parameter", "variable"],
)
def test_unknown_gl_names_are_refused(tmp_path, backend, template, context):
    source = template.replace("SEMANTIC", "@gl_FragBogus")
    with pytest.raises(BuiltinValueUnsupportedError) as raised:
        _translate(tmp_path, source, backend)
    message = str(raised.value)
    assert "Unknown built-in value @gl_FragBogus" in message
    assert context in message
    assert raised.value.code == "project.translate.builtin-value-unsupported"


@pytest.mark.parametrize("backend", GRAPHICS_TARGETS)
def test_unknown_gl_name_on_return_value_is_refused(tmp_path, backend):
    source = FRAGMENT_PARAMETER.replace("SEMANTIC", "@location(0)").replace(
        "@gl_FragColor", "@gl_FragColour"
    )
    with pytest.raises(
        BuiltinValueUnsupportedError, match="the return value of 'main'"
    ):
        _translate(tmp_path, source, backend)


@pytest.mark.parametrize(
    "name",
    [
        "gl_Position",
        "gl_position",
        "GL_FRAGCOORD",
        "gl_FragColor",
        "gl_FragColor3",
        "gl_FragData",
        "gl_FragData[2]",
        "gl_ClipDistance1",
        "gl_CullDistance2",
        "gl_SubgroupLtMask",
        "gl_PrimitiveTriangleIndicesEXT",
        "gl_HitTriangleVertexPositionsEXT",
        "gl_QuadGroupInvocationID",
        "gl_FragStencilRefARB",
    ],
)
def test_known_gl_names(name):
    assert is_crossgl_gl_builtin(name)


@pytest.mark.parametrize(
    "name",
    [
        "gl_FragBogus",
        "gl_Position1",
        "gl_FragDepth0",
        "gl_FragData[x]",
        "gl_",
        "gl_PerVertex",
    ],
)
def test_unknown_gl_names(name):
    assert not is_crossgl_gl_builtin(name)


def test_registry_is_glsl_reserved_names_only():
    assert all(name.startswith("gl_") for name in CROSSGL_GL_BUILTIN_NAMES)
    assert len({name.lower() for name in CROSSGL_GL_BUILTIN_NAMES}) == len(
        CROSSGL_GL_BUILTIN_NAMES
    )


def _spirv_builtin_variable(code, builtin):
    """The id of the one interface variable decorated ``BuiltIn builtin``; it has no ``Location``."""
    variables = re.findall(rf"OpDecorate %(\w+) BuiltIn {builtin}\b", code)
    assert len(variables) == 1, code
    assert not re.search(rf"OpDecorate %{re.escape(variables[0])} Location\b", code)
    return variables[0]


def test_spirv_reads_the_front_facing_alias_as_the_builtin(tmp_path):
    code = _translate(tmp_path, FRONT_FACING, "vulkan")
    _spirv_builtin_variable(code, "FrontFacing")
    assert len(re.findall(r"OpDecorate %\w+ Location\b", code)) == 1


@pytest.mark.parametrize(
    "backend, expected",
    [
        ("metal", "[[front_facing]]"),
        ("directx", ": SV_IsFrontFace"),
        ("opengl", "gl_FrontFacing"),
    ],
)
def test_front_facing_alias_keeps_its_builtin(tmp_path, backend, expected):
    assert expected in _translate(tmp_path, FRONT_FACING, backend)


def test_spirv_reads_the_arb_stencil_reference_as_the_builtin(tmp_path):
    code = _translate(tmp_path, STENCIL, "vulkan")
    _spirv_builtin_variable(code, "FragStencilRefEXT")
    assert "OpCapability StencilExportEXT" in code


@pytest.mark.parametrize(
    "backend, expected",
    [
        ("directx", r"uint stencil\s*:\s*SV_StencilRef;"),
        ("opengl", r"gl_FragStencilRefARB = "),
        ("metal", r"uint stencil \[\[stencil\]\];"),
    ],
)
def test_arb_stencil_reference_keeps_its_builtin(tmp_path, backend, expected):
    code = _translate(tmp_path, STENCIL, backend)
    assert re.search(expected, code), code
    assert "gl_FragStencilRefARB;" not in code


FRONT_FACING_BY_NAME = """shader Probe {
    fragment {
        vec4 main() @gl_FragColor {
            float side = gl_IsFrontFace ? 1.0 : 0.0;
            return vec4(side);
        }
    }
}
"""

DRAW_PARAMETERS_BY_NAME = """shader Probe {
    vertex {
        vec4 main() @gl_Position {
            int value = gl_BaseVertexARB + gl_BaseInstanceARB + gl_DrawIDARB;
            return vec4(float(value));
        }
    }
}
"""

DRAW_PARAMETER_ATTRIBUTE = """shader Probe {
    vertex {
        vec4 main(int base @gl_BaseVertexARB) @gl_Position {
            return vec4(float(base));
        }
    }
}
"""

_ALIAS_SPELLINGS = (
    "gl_IsFrontFace",
    "gl_BaseVertexARB",
    "gl_BaseInstanceARB",
    "gl_DrawIDARB",
)


def test_aliases_named_in_a_body_take_their_canonical_names():
    from crosstl.translator import ast as A
    from crosstl.translator.lexer import Lexer
    from crosstl.translator.parser import Parser
    from crosstl.translator.semantics.builtin_names import resolve_builtin_names

    program = Parser(Lexer(DRAW_PARAMETERS_BY_NAME).get_tokens()).parse()
    assert resolve_builtin_names(program, "vulkan") == 3
    names = {node.name for node in program.walk() if isinstance(node, A.IdentifierNode)}
    assert {"gl_BaseVertex", "gl_BaseInstance", "gl_DrawID"} <= names
    assert not names & set(_ALIAS_SPELLINGS)


def test_spirv_reads_the_front_facing_alias_named_in_a_body(tmp_path):
    code = _translate(tmp_path, FRONT_FACING_BY_NAME, "vulkan")
    _spirv_builtin_variable(code, "FrontFacing")


@pytest.mark.parametrize(
    "backend, expected",
    [
        ("metal", "[[front_facing]]"),
        ("directx", ": SV_IsFrontFace"),
        ("opengl", "gl_FrontFacing"),
        ("slang", ": SV_IsFrontFace"),
        ("wgsl", "@builtin(front_facing)"),
    ],
)
def test_front_facing_alias_named_in_a_body_reads_the_builtin(
    tmp_path, backend, expected
):
    code = _translate(tmp_path, FRONT_FACING_BY_NAME, backend)
    assert expected in code, code
    assert "gl_IsFrontFace" not in code, code


def test_spirv_reads_draw_parameter_aliases_named_in_a_body(tmp_path):
    code = _translate(tmp_path, DRAW_PARAMETERS_BY_NAME, "vulkan")
    for builtin in ("BaseVertex", "BaseInstance", "DrawIndex"):
        _spirv_builtin_variable(code, builtin)


@pytest.mark.parametrize("source", [DRAW_PARAMETERS_BY_NAME, DRAW_PARAMETER_ATTRIBUTE])
def test_opengl_spells_draw_parameter_aliases_for_its_version(tmp_path, source):
    # Before GLSL 4.60 the draw parameters exist only as GL_ARB_shader_draw_parameters' suffixed names.
    code = _translate(tmp_path, source, "opengl")
    version = int(re.search(r"#version (\d+)", code).group(1))
    assert version < 460, code
    assert "#extension GL_ARB_shader_draw_parameters : require" in code, code
    assert "gl_BaseVertexARB" in code, code


def test_slang_reads_draw_parameter_aliases_named_in_a_body(tmp_path):
    code = _translate(tmp_path, DRAW_PARAMETERS_BY_NAME, "slang")
    for alias in _ALIAS_SPELLINGS:
        assert alias not in code, code


def test_metal_refuses_the_draw_id_alias_named_in_a_body(tmp_path):
    # MSL has no draw index attribute (MSL 3.2 table 5.2); the alias reached Metal as written before.
    with pytest.raises(Exception, match="@gl_DrawID") as raised:
        _translate(tmp_path, DRAW_PARAMETERS_BY_NAME, "metal")
    assert raised.value.code == "project.translate.metal-lowering-unsupported"
