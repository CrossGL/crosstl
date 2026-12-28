"""Rust image queries must reach the device in both measurement directions."""

from dataclasses import replace

import pytest

from tools.coverage import execution, probes, runner
from tools.coverage.features import spirv_std
from tools.coverage.model import Result, Type


def _query(owner, method):
    size = method.startswith("query_size")
    parsed = (
        "Size: ImageSizeQuery<u32, DIM, ARRAYED>" if size else "",
        "&self, lod: u32" if method.endswith("_lod") else "&self",
        "Size" if size else "u32",
    )
    fixed = (
        {"Multisampled": "True"} if method in ("query_size", "query_samples") else {}
    )
    return spirv_std._feature(f"{owner}::{method}", False, parsed, fixed, owner, "")


@pytest.mark.parametrize(
    "owner,method",
    [
        ("Image", "query_levels"),
        ("Image", "query_samples"),
        ("Image", "query_size"),
        ("SampledImage", "query_size"),
        ("Image", "query_size_lod"),
        ("SampledImage", "query_size_lod"),
    ],
)
def test_image_queries_share_the_unsigned_storage_layout(owner, method):
    feature = _query(owner, method)
    native = probes.build(feature, "rust")
    crossgl = probes.build(feature, "crossgl")
    output = feature.signature.result
    assert native.reads == crossgl.reads == ("uint", f"-> {output!r}")
    assert "uin: &[u32]" in native.source
    assert "buffer uint* uin;" in crossgl.source
    assert f"u0.{method}(" in native.source
    cast = "uvec2" if output.shape else "uint"
    assert f"{cast}({feature.crossgl}(u0" in crossgl.source
    if method.endswith("_lod"):
        assert "let level: u32 = uin[i + 0] & 1;" in native.source
        assert "uint level = uin[i + 0u] & 1u;" in crossgl.source
        assert "textureSize(u0, int(level))" in crossgl.source
    else:
        assert "outp[i] = r ^ " in native.source
        assert "outp[i] = r ^ " in crossgl.source

    for probe in (native, crossgl):
        baseline = probes.build(feature, probe.language, baseline=True)
        assert baseline.reads == probe.reads
        assert feature.spelling not in baseline.source
        assert feature.crossgl not in baseline.source
        assert "uin[i +" in baseline.source
        assert baseline.source.count(" ^ ") == probe.source.count(" ^ ")

    imported = runner.translate(native.source, ".rs", "cgl", "rust")
    for direction, source in (("input", imported), ("output", crossgl.source)):
        translated = runner.translate(source, ".cgl", "rust", "cgl")
        result = Result(
            feature, direction, "supported", sources=(native.source, translated)
        )
        assert execution.executable(result)
        generic = "::<UVec2>" if output.shape else ""
        assert f".{method}{generic}(" in translated
        assert ("multisampled" in translated) == (
            method in ("query_size", "query_samples")
        )


def test_mismatched_query_does_not_claim_an_equivalent_storage_layout():
    feature = _query("Image", "query_size")
    signature = replace(feature.counterpart, result=Type("int"))
    changed = replace(feature, counterpart=signature)
    assert probes.build(changed, "rust").reads != probes.build(changed, "crossgl").reads
