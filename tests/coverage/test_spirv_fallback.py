"""The Metal matrix can consume a checked Linux input, never inherit its verdict."""

from dataclasses import replace

import pytest

from tools.coverage import __main__ as cli
from tools.coverage import (
    constructs,
    features,
    lowering,
    pairs,
    probes,
    report,
    runner,
    spirv_fallback,
    validators,
)
from tools.coverage.model import Result

from .construct_grammar import construct_feature

ASSEMBLY = 'OpEntryPoint GLCompute %main "main"\n'
HLSL = construct_feature("spirv", "default-argument")
SLANG = construct_feature("spirv", "pointer-local")


def _original(feature, assembly=ASSEMBLY):
    return Result(feature, "input", "supported", sources=(assembly, "round trip"))


@pytest.fixture
def apple(monkeypatch):
    monkeypatch.setattr(lowering, "can_lower", lambda language: language == "glsl")
    monkeypatch.setattr(validators, "version", lambda tool: f"{tool} v1")
    monkeypatch.setattr(validators, "missing", lambda language, target="": "")
    calls = []

    def validate(language, source, stage, entry, *args):
        calls.append((language, source, stage, entry))
        return validators.Verdict(True)

    monkeypatch.setattr(validators, "validate", validate)
    return calls


@pytest.mark.parametrize("feature,tool", [(HLSL, "dxc"), (SLANG, "slangc")])
def test_metal_matrix_compiles_the_translation_of_a_revalidated_input(
    apple, monkeypatch, tmp_path, feature, tool
):
    target = construct_feature("metal", feature.name)
    partner = Result(
        target, "output", "supported", semantic=constructs.semantic_id(target)
    )
    linux = report.build([_original(feature)], ["spirv"], ["input"])
    assert linux["validators"][tool] == f"{tool} v1"
    metal = report.build([partner], ["metal"], ["output"])
    for name, text in report.site(report.merge([linux, metal])).items():
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(text)
    native = probes.build(target, "metal")
    translated = "kernel void translated() {}"

    def translate(source, suffix, backend, importer):
        assert (source, suffix, backend, importer) == (
            ASSEMBLY,
            ".spvasm",
            "metal",
            "vulkan",
        )
        return translated

    monkeypatch.setattr(runner, "translate", translate)
    monkeypatch.setattr(
        features,
        "load",
        lambda language, **kw: [feature if language == "spirv" else target],
    )
    result = tmp_path / "pairs.json"
    args = [
        "run",
        "--pairs",
        str(tmp_path / "coverage.json"),
        "--backend",
        "metal",
        "--strict",
        "--offline",
        "--jobs",
        "1",
        "--output",
        str(result),
    ]
    assert cli.main(args) == 0
    [cell] = report.load(result)["pairs"]
    [verdict] = cell["features"]
    assert verdict["outcome"] == "supported"
    assert not verdict.get("runtime") and "native_spirv" not in verdict
    assert apple == [
        ("spirv", ASSEMBLY, "compute", "main"),
        ("metal", native.source, "compute", native.entry),
        ("metal", translated, "compute", ""),
    ]

    def reject(language, source, *args):
        return validators.Verdict(source != translated, "Metal compiler rejection")

    monkeypatch.setattr(validators, "validate", reject)
    assert cli.main(args) == 0
    [cell] = report.load(result)["pairs"]
    [verdict] = cell["features"]
    assert (
        verdict["outcome"] == "wrong"
        and "Metal compiler rejection" in verdict["detail"]
    )
    assert verdict["rejected"]["source"] == ASSEMBLY


def test_unsupported_and_unrelated_inputs_are_never_retained(apple, monkeypatch):
    eligible = _original(HLSL)
    assert not spirv_fallback.retain(
        [
            replace(eligible, direction="output"),
            replace(eligible, outcome="untested"),
            replace(eligible, outcome="wrong"),
            replace(eligible, sources=()),
            replace(eligible, feature=replace(HLSL, stage="vertex")),
            replace(eligible, feature=replace(HLSL, language="hlsl")),
            _original(construct_feature("spirv", "barrier-in-loop")),
            _original(HLSL, "x" * (spirv_fallback.MAX_BYTES + 1)),
        ]
    )
    monkeypatch.setattr(spirv_fallback, "MAX_PROBES", 1)
    assert list(spirv_fallback.retain([eligible, _original(SLANG)])) == [HLSL.key]


def test_stale_modules_or_compilers_cannot_supply_a_probe(apple, monkeypatch):
    versions = {"dxc": "dxc v1"}
    stamp = spirv_fallback.retain([_original(HLSL)])[HLSL.key]
    recover = spirv_fallback.recover
    assert not recover(HLSL, stamp, {})
    assert not recover(HLSL, stamp, {"dxc": "dxc v2"})
    assert not recover(SLANG, stamp, {"slangc": "slangc v1"})
    for corrupted in (
        {},
        dict(stamp, assembly=None),
        dict(stamp, assembly=ASSEMBLY + " "),
    ):
        assert not recover(HLSL, corrupted, versions)
    for source in (
        ASSEMBLY.replace("GLCompute", "Vertex"),
        ASSEMBLY.replace('"main"', '"other"'),
        ASSEMBLY * 2,
    ):
        stale = spirv_fallback.retain([_original(HLSL, source)])[HLSL.key]
        assert not recover(HLSL, stale, versions)

    original = probes.build(replace(HLSL, language="hlsl"), "hlsl")
    with monkeypatch.context() as change:
        change.setattr(
            probes, "build", lambda *_: replace(original, source=original.source + " ")
        )
        assert not recover(HLSL, stamp, versions)
    with monkeypatch.context() as change:
        change.setattr(spirv_fallback, "_recipe", lambda _: "other flags")
        assert not recover(HLSL, stamp, versions)
    monkeypatch.setattr(lowering, "can_lower", lambda _: True)
    assert not recover(HLSL, stamp, versions)
    assert not apple


def test_only_the_metal_worker_can_use_a_published_module(apple, monkeypatch):
    stamp = spirv_fallback.retain([_original(HLSL)])[HLSL.key]
    saved = stamp, {"dxc": "dxc v1"}
    other = construct_feature("hlsl", HLSL.name)
    assert pairs.run_pair(HLSL, "spirv", "hlsl", other, saved).outcome == "untested"
    assert not apple
    monkeypatch.setattr(
        validators, "validate", lambda *_: validators.Verdict(False, "bad input")
    )
    partner = construct_feature("metal", HLSL.name)
    assert pairs.run_pair(HLSL, "spirv", "metal", partner, saved).outcome == "untested"
    monkeypatch.setattr(validators, "available", lambda *_: False)
    assert not spirv_fallback.recover(HLSL, *saved)
