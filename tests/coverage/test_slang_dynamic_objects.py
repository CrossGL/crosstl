"""The dynamic-object probe links a typed payload and reads it through the interface."""

from dataclasses import replace

import pytest

from tools.coverage import lowering, probes, runner, slang_dynamic, validators
from tools.coverage.features import slang

CORE = """//@ public:
__generic<T, U>
T createDynamicObject(uint typeId, U value);
__generic<T>
T createDynamicObject(uint typeId);
"""


def _feature():
    (feature,) = slang.parse(CORE, "")
    return feature


def test_dynamic_probe_and_baseline_read_the_same_payload():
    feature = _feature()
    assert feature.signature == slang_dynamic.SIGNATURE
    assert feature.crossgl == feature.spelling == slang_dynamic.CALL
    for language, declaration in (("crossgl", "trait"), ("slang", "interface")):
        probe = probes.build(feature, language)
        baseline = probes.build(feature, language, baseline=True)
        assert probe.reads == baseline.reads
        assert f"{declaration} IProbeDynamicValue" in probe.source
        assert f"{slang_dynamic.CALL}(0u, data)" in probe.source
        assert "outp[i] = object.readValue();" in probe.source
        assert "createDynamicObject" not in baseline.source
        assert "outp[i] = data.readValue();" in baseline.source
        for source in (probe.source, baseline.source):
            assert "data.payload = iin[i];" in source
            assert "return payload ^ 13;" in source


def test_no_scalar_fallback_or_linkage_for_an_unrelated_shader():
    feature = _feature()
    source = probes.build(feature, "slang").source
    assert validators.slang_conformance(source) == (
        "-conformance",
        "ProbeDynamicPayload:IProbeDynamicValue=0",
    )
    assert not validators.slang_conformance(
        source.replace("ProbeDynamicPayload", "Other")
    )
    assert not validators.slang_conformance(
        source.replace("createDynamicObject", "other")
    )
    assert not validators.slang_conformance(probes.build(feature, "crossgl").source)
    with pytest.raises(probes.ProbeError, match="typed payload"):
        probes.build(replace(feature, spelling="createDynamicObject<int>"), "slang")
    (stateless,) = slang.parse(
        "//@ public:\n__generic<T>\nT createDynamicObject(uint typeId);", ""
    )
    assert (
        not stateless.signature
        and stateless.note == "no typed dynamic payload overload"
    )


@pytest.mark.parametrize("direction", ["input", "output"])
def test_both_slang_directions_compile_the_linked_object(direction):
    if not validators.available("slang"):
        pytest.skip("needs slangc")
    feature = _feature()
    job = runner.run_input if direction == "input" else runner.run_output
    result = job(feature, "slang")
    assert result.outcome == "supported", result.detail
    if lowering.can_lower("slang"):
        for baseline in (False, True):
            source = probes.build(feature, "slang", baseline=baseline).source
            asm, log = lowering.lower("slang", source)
            assert asm, log
            assert "OpBitwiseXor" in asm
