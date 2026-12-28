"""Tagged glam checked arithmetic and its independent CrossGL counterparts."""

import pytest

from tools.coverage import probes, runner
from tools.coverage.features import glam
from tools.coverage.model import Type


@pytest.mark.parametrize(
    "owner,method,rhs,result",
    [
        ("IVec3", "checked_add", "Self", "Self"),
        ("IVec3", "checked_sub", "Self", "Self"),
        ("IVec3", "checked_add_unsigned", "UVec3", "Self"),
        ("IVec3", "checked_sub_unsigned", "UVec3", "Self"),
        ("UVec3", "checked_add_signed", "IVec3", "Self"),
        ("IVec3", "checked_div", "Self", "Self"),
        ("IVec3", "checked_manhattan_distance", "Self", "u32"),
    ],
)
def test_checked_options_store_the_value_and_the_tag(owner, method, rhs, result):
    sources = {name: f"impl {name} {{\n}}\n" for name in glam.SOURCES}
    sources[owner] = f"""
impl {owner} {{
    pub fn {method}(self, rhs: {rhs}) -> Option<{result}> {{
        None
    }}
}}
"""
    (feature,) = glam.parse(sources)
    assert feature.name == f"{owner}::{method}"
    scalar = "uint" if result == "u32" or owner == "UVec3" else "int"
    width = 2 if result == "u32" else 4
    assert feature.counterpart.result == Type(scalar, (width,))
    rust = probes.build(feature, "rust")
    cgl = probes.build(feature, "crossgl")
    assert rust.reads and rust.reads == cgl.reads
    assert rust.source.count(f".{method}(") == 1
    assert "opt.unwrap_or_default()" in rust.source
    assert "if opt.is_some() { 1 } else { 0 }" in rust.source
    assert "outp[i] = r;" in rust.source and "outp[i] = r;" in cgl.source
    assert "outp[i].w" not in rust.source
    if method == "checked_div":
        for axis in "xyz":
            assert f"a1.{axis} != 0" in cgl.source
            assert f"a1.{axis} != -1" in cgl.source
        assert "? ivec4(a0 / a1, 1) : ivec4(0)" in cgl.source
    elif method == "checked_manhattan_distance":
        assert "uint64_t(0xffffffffu)" in cgl.source
        assert "uint64_t(absdiff(a0.z, a1.z))" in cgl.source
    else:
        for axis in "xyz":
            assert f"int64_t(a0.{axis})" in cgl.source
            assert f"int64_t(a1.{axis})" in cgl.source
    for language in ("rust", "crossgl"):
        baseline = probes.build(feature, language, baseline=True).source
        assert "opt.is_some()" not in baseline and "int64_t(" not in baseline
    translated = runner.translate(cgl.source, cgl.suffix, "rust", "cgl")
    assert "outp[i as usize] = r;" in translated
