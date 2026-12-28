"""Slang ReportHitOptix uses the intersection stage's hit attribute interface."""

import pytest

import crosstl
from crosstl.translator.codegen.rust_refusals import RustLoweringRefused

from .test_rust_ray_stages import _assert_crate_compiles


def _translate(tmp_path, report, declarations=""):
    path = tmp_path / "report.slang"
    path.write_text(
        f"""
{declarations}
RWStructuredBuffer<float> distance;
RWStructuredBuffer<uint> kinds;
RWStructuredBuffer<int> accepted;
[shader("intersection")]
void main() {{
    float t = distance[0];
    uint kind = kinds[0];
    {report}
    accepted[0] = hit ? 1 : 0;
}}
""",
        encoding="utf-8",
    )
    return crosstl.translate(str(path), backend="rust", format_output=False)


def test_optix_empty_tuple_keeps_acceptance_without_an_attribute(tmp_path):
    code = _translate(tmp_path, "bool hit = ReportHitOptix(t, kind);")
    assert (
        "let hit: bool = unsafe { spirv_std::arch::report_intersection(t, kind) }"
        in code
    )
    assert "if hit { 1 } else { 0 }" in code
    assert "hit_attribute" not in code
    assert "CrossGLHitTuple" not in code
    _assert_crate_compiles(code, tmp_path)


def test_optix_attributes_keep_order_and_signedness(tmp_path):
    code = _translate(
        tmp_path, "bool hit = ReportHitOptix(t, kind, -2, kind, 3, 4u, 5, 6u, 7, 8u);"
    )
    assert (
        "#[spirv(hit_attribute)] crossgl_hit_attributes: &mut CrossGLHitTuple" in code
    )
    for i in range(8):
        expected = "u32" if i % 2 else "i32"
        assert f"pub _{i}: {expected}," in code
    write = (
        "(*crossgl_hit_attributes) = CrossGLHitTuple::new((-2), kind, 3, 4, 5, 6, 7, 8)"
    )
    assert code.index(write) < code.index(
        "spirv_std::arch::report_intersection(t, kind)"
    )
    _assert_crate_compiles(code, tmp_path)


def test_optix_packs_each_tuple_only_inside_its_guard(tmp_path):
    code = _translate(
        tmp_path,
        """bool hit = kind > 0u && ReportHitOptix(t, kind, kind);
        if (!hit) hit = ReportHitOptix(t, kind, 2u);""",
    )
    assert code.count("#[spirv(hit_attribute)]") == 1
    first = code.index("CrossGLHitTuple::new(kind)")
    second = code.index("CrossGLHitTuple::new(2)")
    assert code.index("&&") < first < code.index("report_intersection(")
    assert code.index("if ", first) < second < code.rindex("report_intersection(")
    _assert_crate_compiles(code, tmp_path)


def test_optix_preserves_user_functions_and_generated_name_collisions(tmp_path):
    code = _translate(
        tmp_path,
        "bool hit = ReportHitOptix(t, kind);",
        "bool ReportHitOptix(float t, uint k) { return float(k) > t; }",
    )
    assert "ReportHitOptix(t, kind)" in code
    assert "report_intersection(" not in code
    code = _translate(
        tmp_path,
        "uint crossgl_hit_attributes = kind; bool hit = ReportHitOptix(t, kind, crossgl_hit_attributes);",
        "struct CrossGLHitTuple { float x; };",
    )
    assert "crossgl_hit_attributes_1: &mut CrossGLHitTuple_1" in code
    assert "CrossGLHitTuple_1::new(crossgl_hit_attributes)" in code


@pytest.mark.parametrize(
    "args,reason",
    [
        ("kind, 1, 2, 3, 4, 5, 6, 7, 8", "at most eight"),
        ("t", "known int or uint"),
        ("uint64_t(kind)", "known int or uint"),
        ("++kind", "side effects"),
    ],
)
def test_optix_refuses_losses_or_reordered_effects(tmp_path, args, reason):
    with pytest.raises(RustLoweringRefused, match=reason):
        _translate(tmp_path, f"bool hit = ReportHitOptix(t, kind, {args});")


def test_optix_refuses_conflicting_hit_interfaces(tmp_path):
    with pytest.raises(RustLoweringRefused, match="single hit attribute layout"):
        _translate(
            tmp_path,
            """bool hit = ReportHitOptix(t, kind, kind);
        if (!hit) hit = ReportHitOptix(t, kind, 2);""",
        )
    with pytest.raises(RustLoweringRefused, match="another hit attribute record"):
        _translate(
            tmp_path,
            """Attributes attrs;
        bool hit = ReportHitOptix(t, kind, kind);
        if (!hit) hit = ReportHit(t, kind, attrs);""",
            "struct Attributes { uint value; };",
        )
    with pytest.raises(RustLoweringRefused, match="ReportHit is shadowed"):
        _translate(
            tmp_path,
            "bool hit = ReportHitOptix(t, kind);",
            "bool ReportHit(float t, uint k) { return float(k) > t; }",
        )


@pytest.mark.parametrize("target", ["directx", "rust"])
def test_no_optix_walk_for_unrelated_stages(target, tmp_path, monkeypatch):
    from crosstl.translator.semantics.optix_reports import OptixReports

    def unexpected_walk(*args):
        pytest.fail("a compute shader should skip hit-attribute analysis")

    monkeypatch.setattr(OptixReports, "__init__", unexpected_walk)
    path = tmp_path / "compute.slang"
    path.write_text(
        "RWStructuredBuffer<uint> outputBuffer;\n"
        "[numthreads(1, 1, 1)] void main() { outputBuffer[0] = 1u; }",
        encoding="utf-8",
    )
    assert "outputBuffer" in crosstl.translate(
        str(path), backend=target, format_output=False
    )
