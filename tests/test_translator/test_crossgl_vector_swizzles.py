"""CrossGL selectors on vectors of known width are independent of the target."""

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic


def shader(body, declarations=""):
    return f"""shader Components {{
        {declarations}
        compute {{
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            buffer vec3* points;
            buffer float* outputData;
            void main() {{
                uint i = gl_GlobalInvocationID.x;
                vec3 point = points[i];
                vec2 uv = point.xy;
                {body}
            }}
        }}
    }}"""


@pytest.mark.parametrize(
    "body,selector,width,reason",
    [
        ("outputData[i] = uv.z;", "z", 2, "out-of-range"),
        ("let color = point.rgba;", "rgba", 3, "out-of-range"),
        ("outputData[i] = points[i].q;", "q", 3, "out-of-range"),
        ("outputData[i] = point.xy.b;", "b", 2, "out-of-range"),
        ("let a = uv.xg;", "xg", 2, "mixed-components"),
        ("let b = point.rst;", "rst", 3, "mixed-components"),
        ("let c = uv.xxxxx;", "xxxxx", 2, "too-many-components"),
        ("uv.z = 1.0;", "z", 2, "out-of-range"),
        ("uv.xx += vec2(1.0);", "xx", 2, "repeated-write"),
        ("point.rr = vec2(1.0);", "rr", 3, "repeated-write"),
        ("point.xxy.xy = uv;", "xy", 3, "repeated-write"),
        ("uv.yy++;", "yy", 2, "repeated-write"),
        ("point.rrg.grb.xy += uv;", "xy", 3, "repeated-write"),
        ("let v = vec2(2.0); let x = v.b;", "b", 2, "out-of-range"),
        ("{ ivec2 point = ivec2(1); let lane = point.z; }", "z", 2, "out-of-range"),
    ],
)
def test_check_and_translation_agree_before_generation(
    tmp_path, monkeypatch, body, selector, width, reason
):
    from crosstl import _crosstl

    def fail(*args, **kwargs):
        pytest.fail("invalid swizzle reached code generation")

    source = shader(body)
    path = tmp_path / "select.cgl"
    path.write_text(source)
    monkeypatch.setattr(_crosstl, "_generate_target_code", fail)
    with pytest.raises(TranslationDiagnostic) as error:
        crosstl.check(source)
    assert (
        error.value.project_diagnostic_code
        == "project.translate.crossgl-invalid-swizzle"
    )
    assert error.value.selector == selector
    assert error.value.vector_width == width
    assert error.value.swizzle_reason == reason
    assert selector in str(error.value)
    for backend in crosstl.supported_backends():
        with pytest.raises(type(error.value)) as translated:
            crosstl.translate(path, backend=backend, format_output=False)
        assert translated.value.selector == selector
        assert translated.value.vector_width == width
        assert translated.value.swizzle_reason == reason


@pytest.mark.parametrize(
    "body",
    [
        "let a = uv.xxxx; let b = uv.grrg; let c = point.stpp;",
        "Data d; d.rr.xy = uv; d.rr.yx += uv;",
        "point.xxy.xz = uv; point.yy.x = 1.0;",
        "point.rgb.bgr.xy = uv; uv.rr.x += 2.0;",
        "uv.yx = uv.xx; point.bgr += point.ggg; point.t = uv.x;",
        "let p = point.zy.xx; let q = vec2(1.0).rg;",
        "let value = 1.0; let xx = value.xx;",
        "{ vec4 uv = vec4(1.0); let lane = uv.w; } let pair = uv.st;",
        "Data d; d.z = 1.0; d.xg = d.z; d.rr = uv.xx; let s = d.xg;",
    ],
)
def test_valid_vector_reads_and_writes_and_struct_members(body):
    declarations = "struct Data { float z; float xg; vec2 rr; };"
    assert crosstl.check(shader(body, declarations)) is None
