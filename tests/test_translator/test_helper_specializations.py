"""Helpers whose parameters reach an operand that the target takes as a constant only are copied for each constant."""

import json
import re

import pytest

import crosstl
from crosstl.project import (
    load_project_config,
    translate_project,
    validate_project_report,
)
from crosstl.translator.semantics import immediate_parameters
from crosstl.translator.semantics.texel_offsets import WGSLTextureOffsetUnsupportedError
from tools.coverage import validators

LANGUAGES = {
    "directx": "hlsl",
    "opengl": "glsl",
    "vulkan": "spirv",
    "wgsl": "wgsl",
    "slang": "slang",
}
REFUSED = "immediate offset|compile-time integer constants|non-constant texel offset|is not a constant"


def _source(helpers, body, extra=""):
    return f"""
shader Probe {{
    {helpers}
    fragment {{
        uniform sampler2D map;
        uniform int k;
        {extra}
        vec4 main(vec2 uv @ TEXCOORD0) @ gl_FragColor {{
            {body}
        }}
    }}
}}
"""


def _translate(tmp_path, source, target, suffix="cgl"):
    path = tmp_path / f"shader.{suffix}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target)
    language = LANGUAGES.get(target)
    if language and validators.available(language):
        verdict = validators.validate(language, code, stage="fragment")
        assert verdict.accepted, verdict.log + code
    return code


def _functions(code):
    """The names of the functions that ``code`` defines, in order."""
    return re.findall(r"^(?:fn )?(?:\w+ )?(\w+)\([^;{]*\)[^;{]*\{", code, re.MULTILINE)


AT = "vec4 at(sampler2D t, vec2 uv, ivec2 o) { return textureOffset(t, uv, o); }"
TWO_OFFSETS = _source(AT, "return at(map, uv, ivec2(1, 0)) + at(map, uv, ivec2(0, 1));")


@pytest.mark.parametrize("target", LANGUAGES)
def test_each_constant_gets_a_copy(tmp_path, target):
    code = _translate(tmp_path, TWO_OFFSETS, target)
    if target != "vulkan":
        assert [name for name in _functions(code) if name.startswith("at")] == [
            "at_1_0",
            "at_0_1",
        ]


def test_the_copies_hold_the_offsets(tmp_path):
    code = _translate(tmp_path, TWO_OFFSETS, "directx")
    assert re.findall(r"\.Sample\(\w+, uv, (int2\(\d, \d\))\)", code) == [
        "int2(1, 0)",
        "int2(0, 1)",
    ]
    assert "o = int2" not in code


def test_calls_with_the_same_constant_share_a_copy(tmp_path):
    body = (
        "const ivec2 right = ivec2(1, 0);"
        "return at(map, uv, right) + at(map, uv * 2.0, ivec2(1, 0)) + at(map, uv, ivec2(1 - 0, 0));"
    )
    code = _translate(tmp_path, _source(AT, body), "opengl")
    assert _functions(code) == ["at_1_0", "main"]


def test_helpers_hand_constants_on(tmp_path):
    helpers = AT + """
    vec4 pair(sampler2D t, vec2 uv, ivec2 d) { return at(t, uv, d) + at(t, uv, -d * 2); }
    """
    body = "return pair(map, uv, ivec2(1, 0)) + pair(map, uv, ivec2(0, 1));"
    code = _translate(tmp_path, _source(helpers, body), "opengl")
    assert _functions(code) == [
        "at_1_0",
        "at_m2_0",
        "at_0_1",
        "at_0_m2",
        "pair_1_0",
        "pair_0_1",
        "main",
    ]


def test_a_parameter_that_bounds_a_loop_of_offsets_is_a_constant_too(tmp_path):
    helpers = AT + """
    vec4 box(sampler2D t, vec2 uv, int radius) {
        vec4 sum = vec4(0.0);
        for (int x = -radius; x <= radius; x++) { sum += at(t, uv, ivec2(x, 0)); }
        return sum;
    }
    """
    body = "return box(map, uv, 1) + box(map, uv, 0);"
    code = _translate(tmp_path, _source(helpers, body), "directx")
    assert {"at_m1_0", "at_0_0", "at_1_0", "box_1", "box_0"} <= set(_functions(code))
    assert "for (" not in code


def test_overloads_are_told_apart_by_the_texture(tmp_path):
    helpers = AT + """
    vec4 at(sampler2DArray t, vec2 uv, ivec2 o) { return textureOffset(t, vec3(uv, 1.0), o); }
    """
    code = _translate(
        tmp_path,
        _source(
            helpers,
            "return at(map, uv, ivec2(1, 0)) + at(layers, uv, ivec2(1, 0));",
            "uniform sampler2DArray layers;",
        ),
        "opengl",
    )
    assert re.search(r"vec4 at_1_0(_2)?\(sampler2D t", code)
    assert re.search(r"vec4 at_1_0(_2)?\(sampler2DArray t", code)


def test_a_copy_keeps_the_parameters_that_vary(tmp_path):
    helpers = """
    vec4 at(sampler2D t, vec2 uv, int scale, ivec2 o) {
        return textureOffset(t, uv, o) * float(scale);
    }
    """
    code = _translate(
        tmp_path, _source(helpers, "return at(map, uv, k, ivec2(1, 0));"), "opengl"
    )
    assert "vec4 at_1_0(sampler2D t, vec2 uv, int scale)" in code
    assert "at_1_0(map, uv, k)" in code


def test_copies_do_not_take_a_name_of_the_program(tmp_path):
    helpers = AT + "vec4 at_1_0(vec2 uv) { return vec4(uv, uv); }"
    body = "return at(map, uv, ivec2(1, 0)) + at_1_0(uv);"
    code = _translate(tmp_path, _source(helpers, body), "opengl")
    assert _functions(code) == ["at_1_0_2", "at_1_0", "main"]


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl"])
@pytest.mark.parametrize(
    "helpers, argument",
    [
        (AT, "ivec2(k, 0)"),
        (
            "vec4 at(sampler2D t, vec2 uv, ivec2 o) { o.x += 1; return textureOffset(t, uv, o); }",
            "ivec2(1, 0)",
        ),
    ],
    ids=["runtime", "written"],
)
def test_other_offsets_stay_refused(tmp_path, target, helpers, argument):
    source = _source(
        helpers,
        f"return at(map, uv, {argument}) + at(map, uv, ivec2(0, 1));",
    )
    with pytest.raises(Exception, match=REFUSED):
        _translate(tmp_path, source, target)


def test_the_number_of_copies_is_limited(tmp_path, monkeypatch):
    monkeypatch.setattr(immediate_parameters, "MAX_COPIES", 0)
    with pytest.raises(Exception, match=REFUSED):
        _translate(tmp_path, TWO_OFFSETS, "directx")


def test_metal_takes_any_offset(tmp_path):
    code = _translate(tmp_path, TWO_OFFSETS, "metal")
    assert "at_1_0" not in code


def test_wgsl_gather_components_are_constants(tmp_path):
    helpers = (
        "vec4 pick(sampler2D t, vec2 uv, int c) { return textureGather(t, uv, c); }"
    )
    body = "return pick(map, uv, 1) + pick(map, uv, 2);"
    code = _translate(tmp_path, _source(helpers, body), "wgsl")
    assert re.findall(r"textureGather\((\d)", code) == ["1", "2"]
    assert "pick_1" not in _translate(tmp_path, _source(helpers, body), "opengl")


def test_wgsl_gather_offsets_are_constants(tmp_path):
    helpers = "vec4 at(sampler2D t, vec2 uv, ivec2 o) { return textureGatherOffset(t, uv, o); }"
    body = """
            vec4 sum = at(map, uv, ivec2(-1, 0));
            for (int i = 1; i < 3; i++) { sum += textureGatherOffset(map, uv, ivec2(i, 0)); }
            return sum;
    """
    code = _translate(tmp_path, _source(helpers, body), "wgsl")
    offsets = re.findall(r"uv, vec2<i32>\((.*?), 0\)", code)
    assert [offset.strip("()") for offset in offsets] == ["-1", "1", "2"]
    varying = _source(helpers, "return at(map, uv, ivec2(k, 0));")
    with pytest.raises(WGSLTextureOffsetUnsupportedError, match="textureGatherOffset"):
        _translate(tmp_path, varying, "wgsl")
    _translate(tmp_path, varying, "vulkan")


@pytest.mark.parametrize("target", LANGUAGES)
def test_texel_fetches_add_an_offset_that_varies(tmp_path, target):
    body = """
            ivec2 p = ivec2(uv * 8.0);
            return texelFetchOffset(map, p, 0, ivec2(k, 1))
                + texelFetchOffset(layers, ivec3(p, 2), 0, ivec2(k, 1));
    """
    source = _source("", body, "uniform sampler2DArray layers;")
    code = _translate(tmp_path, source, target)
    if target == "opengl":
        assert "texelFetch(map, (p + ivec2(k, 1)), 0)" in code
        assert "ivec3(p, 2) + ivec3(ivec2(k, 1), 0)" in code


OVERLOADED_METAL = """
#include <metal_stdlib>
using namespace metal;
float4 at(texture2d<float> t, uint2 p) { return t.read(p); }
float4 at(texture2d_array<float> t, uint2 p) { return t.read(p, 1); }
kernel void k(texture2d<float> t [[texture(0)]], texture2d_array<float> a [[texture(1)]],
              device float4* o [[buffer(0)]], uint2 g [[thread_position_in_grid]]) {
    o[g.x] = at(t, g) + at(a, g);
}
"""


def test_metal_output_calls_functions_overloaded_by_texture_type(tmp_path):
    code = _translate(tmp_path, OVERLOADED_METAL, "metal", "metal")
    assert "at(t, g) + at(a, g)" in code


def _project(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "two.cgl").write_text(TWO_OFFSETS)
    (tmp_path / "crosstl.toml").write_text(
        '[project]\nsource_roots = ["src"]\ntargets = ["directx", "metal"]\noutput_dir = "out"\n'
    )
    return translate_project(load_project_config(tmp_path)).to_json()


def _validated(tmp_path, report):
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report))
    return validate_project_report(path)


def test_project_reports_list_the_copies(tmp_path):
    report = _project(tmp_path)
    records = {
        artifact["target"]: artifact.get("helperSpecializations")
        for artifact in report["artifacts"]
    }
    assert records["metal"] is None
    assert records["directx"] == [
        {
            "function": "at",
            "name": f"at_{x}_{y}",
            "arguments": [{"parameter": "o", "value": [x, y]}],
            "callers": ["main"],
        }
        for x, y in ((1, 0), (0, 1))
    ]
    assert _validated(tmp_path, report)["success"]


@pytest.mark.parametrize(
    "change, reason",
    [
        ({"name": ""}, "name must be a non-empty string"),
        ({"arguments": [{"parameter": "o", "value": [1.5]}]}, "integer values"),
        ({"callers": [1]}, "callers must be an array of names"),
        ({"line": 3}, "must have the fields"),
        ({"name": "at_0_1"}, "must name each copy once"),
    ],
)
def test_wrong_records_fail_the_report_validation(tmp_path, change, reason):
    report = _project(tmp_path)
    for artifact in report["artifacts"]:
        if artifact["target"] == "directx":
            artifact["helperSpecializations"][0].update(change)
    result = _validated(tmp_path, report)
    assert not result["success"]
    assert any(reason in entry["message"] for entry in result["diagnostics"])
