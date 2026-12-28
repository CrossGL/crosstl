"""Both values of a Rust sin_cos pair are live in input and output probes."""

from dataclasses import replace

import pytest

from tools.coverage import execution, probes, runner
from tools.coverage.features import rust
from tools.coverage.model import Result

from .rust_sources import FLOAT, VEC3


@pytest.fixture(scope="module")
def features():
    return {f.name: f for f in rust.parse({}, FLOAT, VEC3, frozenset())}


@pytest.mark.parametrize(
    "owner,components", [("Float", ("",)), ("Vec3", (".x", ".y", ".z"))]
)
def test_each_sine_and_cosine_is_read_back(features, owner, components):
    feature = features[f"{owner}::sin_cos"]
    native = probes.build(feature, "rust")
    crossgl = probes.build(feature, "crossgl")
    kind = feature.signature.params[0].type
    assert (
        native.reads
        == crossgl.reads
        == ("float",) * len(components) + (f"-> {kind!r}",) * 2
    )
    assert "outp: &mut [f32]" in native.source
    assert "buffer float* outp;" in crossgl.source
    assert native.source.count("a0.sin_cos()") == 1
    assert "let (a1, a2) = a0.sin_cos();" in native.source
    assert "sincos(a0, a1, a2);" in crossgl.source
    values = [
        variable + component for variable in ("a1", "a2") for component in components
    ]
    for probe, suffix in ((native, ""), (crossgl, "u")):
        baseline = probes.build(feature, probe.language, baseline=True)
        assert "sin_cos" not in baseline.source and "sincos" not in baseline.source
        assert baseline.reads == probe.reads
        for index, value in enumerate(values):
            statement = f"outp[i * {len(values)}{suffix} + {index}{suffix}] = {value};"
            assert statement in probe.source and statement in baseline.source
    imported = runner.translate(native.source, ".rs", "cgl", "rust")
    for direction, source in (("input", imported), ("output", crossgl.source)):
        translated = runner.translate(source, ".cgl", "rust", "cgl")
        result = Result(
            feature, direction, "supported", sources=(native.source, translated)
        )
        assert execution.executable(result)
        assert translated.count("outp[") == len(values)
        assert all(f" = {value};" in translated for value in values)


def test_other_pairs_keep_their_native_layout(features):
    feature = features["Vec3::sin_cos"]
    changed = replace(feature, counterpart=features["Float::sin_cos"].counterpart)
    assert probes.build(changed, "rust").reads != probes.build(changed, "crossgl").reads
