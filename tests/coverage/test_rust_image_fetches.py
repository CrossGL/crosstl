"""Coordinates and image operands stay inside the Vulkan texture fixtures."""

from dataclasses import replace

import pytest

from tools.coverage import execution, probes, runner
from tools.coverage.features import spirv_std
from tools.coverage.model import Param, Result, Type

# Only the method signatures and the instruction selecting the sample parameters are used.
_FETCHES = """
impl<T> Image<T> {
    pub fn fetch(&self, xy: impl ImageCoordinate<i32, DIM, ARRAYED>) -> SampledType::SampleResult {}
    pub fn fetch_with_lod(&self, xy: impl ImageCoordinate<i32, DIM, ARRAYED>, lod: u32) -> SampledType::SampleResult {}
}
impl<T> ImageWithMethods<T> for Image<T> {
    fn fetch_with(&self, xy: impl ImageCoordinate<i32, DIM, ARRAYED>, params: SampleParams) -> SampledType::SampleResult {
        asm!("OpImageFetch");
    }
}
"""


@pytest.fixture(scope="module")
def features():
    return {f.name: f for f in spirv_std.images(_FETCHES)}


@pytest.mark.parametrize(
    "method,mask",
    [
        ("fetch", 3),
        ("fetch_with_lod", 1),
        ("fetch_with(lod)", 1),
        ("fetch_with(sample_index)", 3),
    ],
)
def test_fetches_use_the_same_bounded_coordinates_and_operand(features, method, mask):
    feature = features[f"Image::{method}"]
    native = probes.build(feature, "rust")
    crossgl = probes.build(feature, "crossgl")
    arity = 2 if method == "fetch" else 3
    assert (
        native.reads
        == crossgl.reads
        == (
            *("int",) * arity,
            f"-> {Type('float', (4,))!r}",
        )
    )
    assert f"u0.{method.split('(')[0]}(" in native.source
    assert "texelFetch(u0, a1, " in crossgl.source
    if method == "fetch_with_lod":
        assert "let a2: u32 = (iin[i + 2] & 1) as u32;" in native.source
        assert "int a2 = iin[i + 2u] & 1;" in crossgl.source
    if method == "fetch":
        assert "texelFetch(u0, a1, 0)" in crossgl.source

    for probe, suffix in ((native, ""), (crossgl, "u")):
        baseline = probes.build(feature, probe.language, baseline=True)
        assert probe.reads == baseline.reads
        assert "texelFetch" not in baseline.source and ".fetch" not in baseline.source
        for index in range(arity):
            term = f"iin[i + {index}{suffix}] & {mask}"
            assert term in probe.source and term in baseline.source

    imported = runner.translate(native.source, ".rs", "cgl", "rust")
    for direction, source in (("input", imported), ("output", crossgl.source)):
        translated = runner.translate(source, ".cgl", "rust", "cgl")
        result = Result(
            feature, direction, "supported", sources=(native.source, translated)
        )
        assert execution.executable(result)
        assert ".fetch" in translated
        assert ("multisampled" in translated) == (method == "fetch_with(sample_index)")


def test_other_lod_signatures_keep_their_own_input_layout(features):
    feature = features["Image::fetch_with_lod"]
    other = replace(
        feature.signature, params=(*feature.signature.params[:2], Param(Type("float")))
    )
    changed = replace(feature, signature=other)
    assert probes.build(changed, "rust").reads != probes.build(changed, "crossgl").reads
