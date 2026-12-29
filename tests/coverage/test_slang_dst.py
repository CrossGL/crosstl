"""Slang's checked HLSL dst reference is independent of every translation."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tools.coverage import (
    executed,
    execution,
    lowering,
    probes,
    report,
    slang_dst,
    validators,
)
from tools.coverage.model import PAIR, Feature, Param, Result, Signature, Type

from .execution_cases import fake_harness

_FLOAT4 = Type("float", (4,))
_FEATURE = Feature(
    "slang",
    "function",
    "dst",
    Signature(_FLOAT4, (Param(_FLOAT4), Param(_FLOAT4))),
    group="hlsl",
    crossgl="dst",
)
_VULKAN = "vulkan-lavapipe"
_RESULT = Result(_FEATURE, PAIR, "supported", into="gles")


def test_only_the_four_native_compute_pairs_use_the_checked_reference():
    for target in ("gles", "glsl", "hlsl", "rust"):
        assert slang_dst.accepts(replace(_RESULT, into=target))
    for other in (
        replace(_RESULT, reference="gles"),
        replace(_RESULT, into="wgsl"),
        replace(_RESULT, direction="input", into=""),
        replace(_RESULT, direction="output", into=""),
        replace(_RESULT, feature=replace(_FEATURE, stage="fragment")),
        replace(_RESULT, feature=replace(_FEATURE, language="hlsl")),
        replace(
            _RESULT,
            feature=replace(_FEATURE, signature=Signature(_FLOAT4, (Param(_FLOAT4),))),
        ),
    ):
        assert not slang_dst.accepts(other)


def test_the_native_check_requires_every_lane_and_the_unwritten_words(tmp_path):
    data = execution.probe_inputs(_FEATURE, "fin")
    original = data.copy()
    shape = execution.THREADS, execution.WORDS, execution.SPAN, execution._UNWRITTEN
    for bad in (data[:-1], data.view(np.uint32), np.full_like(data, np.nan)):
        assert slang_dst.reference(("fin",), (bad,), *shape) is None
    assert slang_dst.reference(("iin",), (data,), *shape) is None
    check = slang_dst.reference(("fin",), (data,), *shape)
    np.testing.assert_array_equal(data, original)
    path = tmp_path / "probe.spvasm"
    path.write_text("; Capture a synthetic readback only.")
    case = execution._case(
        "00000-native",
        path,
        "spirv",
        (data,),
        None,
        {},
        1,
        word_reference=check,
    )
    out = np.full(case.out_count, execution._UNWRITTEN, np.uint32)
    for i in range(execution.THREADS):
        a = original[i : i + 4]
        b = original[i + 4 : i + 8]
        out.view(np.float32)[4 * i : 4 * i + 4] = [1, a[1] * b[1], a[2], b[3]]
    assert case.check(case.inputs, out) == (True, {})
    for word in (0, 1, 2, 3, 255, 256, len(out) - 1):
        modified = out.copy()
        modified[word] ^= np.uint32(1)
        ok, detail = case.check(case.inputs, modified)
        assert not ok and f"word {word}," in detail["reason"]
    for incomplete in (out[:-1], out.view(np.float32)):
        assert not case.check(case.inputs, incomplete)[0]


@pytest.mark.parametrize(
    "failure", ["slangc", "dxc", "timeout", "missing", "rejected", "spirv"]
)
def test_unavailable_or_failed_compilers_never_measure_a_pair(monkeypatch, failure):
    fake_harness(monkeypatch, "preserved", 0, _VULKAN)
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    monkeypatch.setattr(execution, "_can_lower", lambda _: True)
    monkeypatch.setattr(
        validators, "command", lambda name: () if failure == name else (name,)
    )
    source = probes.build(_FEATURE, "slang").source

    def run(arguments, scratch, *args, **kwargs):
        assert failure not in {"slangc", "dxc"}
        assert Path(scratch, "probe.slang").read_text() == source
        if arguments[0] == "slangc":
            assert arguments[arguments.index("-target") + 1] == "hlsl"
            if failure == "timeout":
                return validators.Verdict(False, timed_out=True)
            if failure != "missing":
                Path(scratch, "probe.hlsl").write_text("generated HLSL")
            return validators.Verdict(True)
        assert arguments[0] == "dxc"
        return validators.Verdict(failure != "rejected")

    def lower(language, text, **options):
        assert failure == "spirv"
        if text == "generated HLSL":
            assert language == "hlsl" and options["dx_layout"]
            return ""
        assert (language, text, options["dx_layout"]) == ("gles", "target", False)
        return "target module"

    monkeypatch.setattr(validators, "run", run)
    monkeypatch.setattr(execution, "as_spirv", lower)
    result = replace(_RESULT, sources=(source, "target"))
    [checked], _ = execution.run([result], _VULKAN, workers=1)
    assert checked.outcome == "supported" and not checked.runtime
    assert slang_dst.COMPILERS in checked.unrun
    assert not checked.runtime_failures and not execution.comparison_tools([checked])


def test_direct_rows_keep_their_own_emission_failure(monkeypatch):
    fake_harness(monkeypatch, "preserved", 0, _VULKAN)
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    monkeypatch.setattr(execution, "_can_lower", lambda _: True)

    def direct(language, text, *, diagnostics, **kwargs):
        assert language == "slang"
        diagnostics.append("error[E29000]: SPIR-V intrinsic snippet")
        return ""

    monkeypatch.setattr(execution, "as_spirv", direct)
    monkeypatch.setattr(
        validators, "checked_slang_hlsl", lambda _: pytest.fail("matrix only")
    )
    source = probes.build(_FEATURE, "slang").source
    rows = [
        Result(_FEATURE, direction, "supported", sources=(source, source))
        for direction in ("input", "output")
    ]
    checked, _ = execution.run(rows, _VULKAN, workers=1)
    for row in checked:
        assert not row.runtime and row.unrun.count("E29000") == 2
        assert "slangc writes no SPIR-V for it" in row.unrun


def test_gles_report_and_saved_verdict_include_the_intermediate_dxc(
    monkeypatch, tmp_path
):
    versions = {"dxc": "first"}
    monkeypatch.setattr(validators, "version", lambda name: versions.get(name, "v1"))
    result = replace(_RESULT, runtime=_VULKAN)
    data = report.build([result], ["gles"], [], execute=True, cells=[("slang", "gles")])
    saved = report.loads(report.dumps(data))
    assert {"slangc", "dxc", "glslangValidator"} <= set(saved["validators"])
    cell = saved["pairs"][0]
    assert cell["validator"] == "glslangValidator"
    assert cell["features"][0]["reference_compiler"] == slang_dst.COMPILERS
    monkeypatch.setattr(executed, "code_digest", lambda: "code")
    kept = executed.Kept(tmp_path, _VULKAN, "same device")
    langs = execution._compiler_languages(result)
    executed._compilers.cache_clear()
    try:
        assert execution._can_keep(result)
        kept.store(_RESULT, langs, result)
        assert kept.lookup(_RESULT, langs).runtime == _VULKAN
        versions["dxc"] = "second"
        executed._compilers.cache_clear()
        assert kept.lookup(_RESULT, langs) is None
        versions["dxc"] = ""
        assert not execution._can_keep(result)
        assert execution._can_keep(replace(result, direction="input", into=""))
    finally:
        executed._compilers.cache_clear()


def test_lavapipe_checks_the_reference_before_judging_the_translation(monkeypatch):
    if not all(lowering.can_lower(language) for language in ("slang", "hlsl")):
        pytest.skip("requires slangc, DXC and SPIR-V tools")
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    native = probes.build(_FEATURE, "slang").source
    target = probes.build(_FEATURE, "hlsl").source
    swapped = native.replace("dst(a0, a1)", "dst(a1, a0)")
    corrupted = target.replace(
        "outp[i] = r;", "if (i == 63u) r.w = asfloat(asuint(r.w) ^ 1u); outp[i] = r;"
    )
    assert native != swapped and target != corrupted
    items = [
        replace(_RESULT, into="hlsl", sources=pair)
        for pair in ((native, target), (native, corrupted), (swapped, corrupted))
    ]
    (good, wrong, unverified), used = execution.run(items, _VULKAN, workers=1)
    if not used:
        pytest.skip("no lavapipe runtime")
    assert good.outcome == "supported" and good.runtime == _VULKAN
    assert wrong.outcome == "wrong" and wrong.runtime == _VULKAN
    assert execution.failure(wrong.detail) == execution.DIVERGED
    assert slang_dst.COMPILERS in wrong.detail
    assert unverified.outcome == "supported" and not unverified.runtime
    assert "its native probe diverged" in unverified.unrun
    assert slang_dst.COMPILERS in unverified.unrun
    assert report._verdict(unverified)["reference_compiler"] == slang_dst.COMPILERS
