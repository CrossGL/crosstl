"""Unused GetDimensions results in WebGL and GLSL ES, where no texture level-count query exists."""

import pytest

import crosstl
from crosstl.translator import parse
from crosstl.translator.diagnostics import TranslationDiagnostic
from crosstl.translator.semantics.glsl_es_level_queries import lower_es_level_queries

SOURCE = """Texture2DArray<float4> shadowMap : register(t2);
float4 main() : SV_TARGET {
    int2 size;
    int layers;
    int levels;
    shadowMap.GetDimensions(0, size.x, size.y, layers, levels);
    return float4(size.x, size.y, layers, 1.0);
}
"""


def _emit(source, backend):
    return crosstl.translate(str(source), backend=backend, format_output=False)


@pytest.mark.parametrize("scalar", ["int", "uint"])
def test_only_the_unused_level_count_is_omitted(tmp_path, scalar):
    hlsl = tmp_path / "shadow.frag.hlsl"
    hlsl.write_text(SOURCE.replace("int", scalar))
    saved = tmp_path / "shadow.cgl"
    saved.write_text(_emit(hlsl, "cgl"))
    assert "textureQueryLevels(shadowMap)" in saved.read_text()
    assert "textureQueryLevels(" in _emit(hlsl, "opengl")
    for source in (hlsl, saved):
        for backend in ("gles", "webgl"):
            code = _emit(source, backend)
            assert "textureQueryLevels" not in code and "levels" not in code
            for axis in "xyz":
                assert f"textureSize(shadowMap, 0).{axis}" in code


@pytest.mark.parametrize("backend", ["gles", "webgl"])
@pytest.mark.parametrize(
    "source",
    [
        SOURCE.replace("layers, 1.0", "layers, levels"),
        SOURCE.replace("layers, levels", "layers, layers"),
    ],
)
def test_level_count_used_as_an_output_remains_unsupported(tmp_path, backend, source):
    path = tmp_path / "shadow.frag.hlsl"
    path.write_text(source)
    with pytest.raises(TranslationDiagnostic, match="textureQueryLevels"):
        _emit(path, backend)


def _program(body, setup=""):
    return parse(
        "shader Counts { texture2D tex; "
        + setup
        + " int ask() { "
        + body
        + " return 0; } }"
    )


@pytest.mark.parametrize(
    "body,setup",
    [
        ("count = textureQueryLevels(tex);", "int count;"),
        (
            "int count; count = textureQueryLevels(tex); use(count);",
            "void use(int n) {}",
        ),
        (
            "int count; keep(&count); count = textureQueryLevels(tex);",
            "void keep(int *p) {}",
        ),
        (
            "int count; count = textureQueryLevels(tex); if (count > 1) return count;",
            "",
        ),
        ("int count; count = textureQueryLevels(tex); count = 2;", ""),
        ("int count = 0; count = textureQueryLevels(tex);", ""),
        (
            "int count; count = textureQueryLevels(textures[next()]);",
            "texture2D textures[2];",
        ),
        (
            "int count; count = textureQueryLevels(tex);",
            "int textureQueryLevels(texture2D t) { return 0; }",
        ),
    ],
)
def test_queries_with_an_observable_effect_are_retained(body, setup):
    program = _program(body, setup)
    block = program.functions[-1].body
    before = list(block.statements)
    lower_es_level_queries(program)
    assert block.statements == before


def test_keep_volatile_writes_and_nested_shadows():
    program = _program(
        "int count; count = textureQueryLevels(tex);"
        " if (true) { int count; count = textureQueryLevels(tex); }"
    )
    block = program.functions[-1].body
    block.statements[0].qualifiers.append("volatile")
    lower_es_level_queries(program)
    assert block.statements[1].expression.target.name == "count"
    assert not block.statements[2].then_branch.statements
