"""A fragment position declared with two or three components, which most targets deliver only as four."""

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic
from tools.coverage import validators

LANGUAGES = {
    "directx": "hlsl",
    "opengl": "glsl",
    "vulkan": "spirv",
    "slang": "slang",
    "wgsl": "wgsl",
    "metal": "metal",
}

PROGRAMS = {
    "parameter": (
        "hlsl",
        "float4 PSMain(float2 p : SV_Position) : SV_Target { p += 1.0; return float4(p, 0, 1); }",
    ),
    "three components": (
        "hlsl",
        "float4 PSMain(float3 p : SV_Position) : SV_Target { return float4(p, 1); }",
    ),
    "structure": (
        "cgl",
        """shader Position {
    struct Input { vec2 pos @ gl_FragCoord; vec2 uv @ TEXCOORD0; }
    vec2 sum(Input i) { return i.pos + i.uv; }
    fragment { vec4 main(Input i) @ gl_FragColor { return vec4(sum(i), i.pos); } }
}""",
    ),
    "nested structure": (
        "cgl",
        """shader Position {
    struct Place { vec2 pos @ gl_FragCoord; }
    struct Input { Place place; vec2 uv @ TEXCOORD0; }
    fragment { vec4 main(Input i) @ gl_FragColor { return vec4(i.place.pos, i.uv); } }
}""",
    ),
}


def _translate(tmp_path, name, backend):
    extension, source = PROGRAMS[name]
    path = tmp_path / f"position.{extension}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("backend", LANGUAGES)
@pytest.mark.parametrize("name", PROGRAMS)
def test_the_compiler_accepts_the_position(tmp_path, name, backend):
    if name == "nested structure" and backend == "directx":
        # HLSL output keeps the nested structure.
        with pytest.raises(TranslationDiagnostic, match="requires member 'pos'"):
            _translate(tmp_path, name, backend)
        return
    code = _translate(tmp_path, name, backend)
    if not validators.available(LANGUAGES[backend]):
        pytest.skip(f"no {LANGUAGES[backend]} compiler is installed")
    verdict = validators.validate(LANGUAGES[backend], code, "fragment")
    assert verdict.accepted, f"{verdict.log}\n{code}"


@pytest.mark.parametrize("backend", ["metal", "wgsl"])
@pytest.mark.parametrize("name", ["parameter", "structure"])
def test_the_input_has_four_components(tmp_path, name, backend):
    code = _translate(tmp_path, name, backend)
    wide = {"metal": ("float4", "[[position]]"), "wgsl": ("vec4", "builtin(position)")}
    type_name, attribute = wide[backend]
    lines = [line for line in code.splitlines() if attribute in line]
    assert lines and all(type_name in line for line in lines), code
