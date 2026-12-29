"""Compare translated WGSL with the original Vulkan workgroup-array probe."""

import hashlib
import json
from dataclasses import replace
from subprocess import CompletedProcess

import numpy as np
import pytest

from tools.coverage import execution, issues, lowering, pairs, report, tint, validators
from tools.coverage.model import PAIR, VOID, Feature, Result, Signature

from .construct_grammar import construct_feature

_VULKAN = "vulkan-lavapipe"
_WEBGPU = "webgpu-vulkan"
_MIXED = f"{_VULKAN}-to-{_WEBGPU}"
_VUID = "[VUID-StandaloneSpirv-None-10684] Workgroup storage class has an explicit layout from the ArrayStride decoration"
_FEATURE = construct_feature("glsl", "specialization-array-size")
_SOURCE = "@compute @workgroup_size(1, 1, 1) fn main() {}"
_PAIR = Result(_FEATURE, PAIR, "supported", sources=("fin", _SOURCE), into="wgsl")
_COUNT = execution.THREADS * execution.WORDS
_BARRIER = Feature(
    "rust",
    "function",
    "workgroup_memory_barrier_with_group_sync",
    Signature(VOID, ()),
    crossgl="barrier",
)


def _words():
    data = np.full(_COUNT, execution._UNWRITTEN, np.uint32)
    data[:64] = (execution.inputs("fin")[:64] * 4 + 4).view(np.uint32)
    return data


@pytest.fixture
def evidence(monkeypatch):
    native = {
        "case": "00000-native",
        "outcome": "preserved",
        "runtime": _VULKAN,
        "execution": {"status": "executed", "runtime": _VULKAN},
        "inputSHA256": hashlib.sha256(execution.inputs("fin").tobytes()).hexdigest(),
        "inputUnchanged": True,
        "outputGuardIntact": True,
    }
    target = {
        "case": "00000-translated",
        "outcome": "invalid",
        "runtime": _VULKAN,
        "message": _VUID,
        "inputSHA256": native["inputSHA256"],
    }
    outputs = {"00000-native": _words()}

    def run(language, items, selection, root, workers, via_spirv):
        assert language in ("glsl", "rust") and via_spirv
        assert selection in ("available", _VULKAN)
        within, floating = (None, False) if language == "rust" else (0.0, True)
        record = (native, target, outputs, False, "", True, None, within, floating)
        return {0: record}, _VULKAN, {}

    monkeypatch.setattr(execution, "_kept", lambda _: None)
    monkeypatch.setattr(execution, "_pass", run)
    return native, target, outputs


@pytest.mark.parametrize("selection", ["available", _MIXED, f"{_VULKAN},{_WEBGPU}"])
def test_dawn_reads_the_translation_once_and_retains_the_naga_failure(
    monkeypatch, evidence, selection
):
    calls = []

    def readback(source, bits, count):
        calls.append(source)
        assert count == _COUNT
        assert bits == execution.inputs("fin").view(np.uint32).tolist()
        return _words().tolist() + bits, ""

    monkeypatch.setattr(tint, "translation", readback)
    (checked,), used = execution.run([_PAIR], selection)
    assert calls == [_SOURCE] and used == [_VULKAN, _WEBGPU]
    assert checked.outcome == "supported" and checked.runtime == _MIXED
    assert checked.unrun.startswith(f"on {_VULKAN}, ") and _VUID in checked.unrun
    assert _VUID in checked.detail and "Dawn/Tint" in checked.detail
    monkeypatch.setattr(validators, "version", lambda tool: tool)
    data = report.build([checked], [], [], True, cells=[("glsl", "wgsl")])
    assert {"glslangValidator", "naga", "tint", "spirv-val"} <= data[
        "validators"
    ].keys()
    assert [device for _, device in report.execution_verdicts(data["pairs"][0])] == [
        _MIXED
    ]


@pytest.mark.parametrize("word", [0, 63, 64, _COUNT - 1])
def test_dawn_compares_every_word_without_dismissing_missing_writes(
    monkeypatch, evidence, word
):
    words = _words().tolist()
    words[word] = execution._UNWRITTEN if word < 64 else 0
    monkeypatch.setattr(tint, "translation", lambda _, bits, count: (words + bits, ""))
    (checked,), _ = execution.run([_PAIR])
    assert checked.outcome == "wrong" and checked.runtime == _MIXED
    assert f"word {word}," in checked.detail
    assert issues.device_check(checked.detail) == ("runtime", _MIXED)


def test_changed_input_is_detected_even_with_matching_output(monkeypatch, evidence):
    def changed(_, bits, count):
        after = bits.copy()
        after[-1] ^= 1
        return _words().tolist() + after, ""

    monkeypatch.setattr(tint, "translation", changed)
    (checked,), _ = execution.run([_PAIR])
    assert checked.outcome == "wrong" and checked.runtime == _MIXED
    assert "into its input buffer" in checked.detail


@pytest.mark.parametrize(
    "case",
    [
        "device",
        "execution-device",
        "not-vulkan",
        "native",
        "input",
        "digest",
        "stale",
        "guard",
        "count",
        "missing",
        "tail",
        "different-error",
        "different-case",
        "valid",
        "dispatch",
        "host-only",
        "different-probe",
    ],
)
def test_other_results_and_incomplete_evidence_never_select_dawn(
    monkeypatch, evidence, case
):
    monkeypatch.setattr(
        tint, "translation", lambda *_: pytest.fail("unexpected WGSL readback")
    )
    native, translated, outputs = evidence
    result = _PAIR
    if case == "device":
        translated["runtime"] = "another-device"
    elif case == "execution-device":
        native["execution"]["runtime"] = "another-device"
    elif case == "not-vulkan":
        translated["runtime"] = native["runtime"] = native["execution"]["runtime"] = (
            _WEBGPU
        )
    elif case == "native":
        native["execution"] = {}
    elif case == "input":
        native["inputUnchanged"] = False
    elif case == "digest":
        translated["inputSHA256"] = "b" * 64
    elif case == "stale":
        old = execution.inputs("fin").view(np.uint32)
        old[-1] ^= 1
        stale = hashlib.sha256(old.tobytes()).hexdigest()
        native["inputSHA256"] = translated["inputSHA256"] = stale
    elif case == "guard":
        native["outputGuardIntact"] = False
    elif case == "count":
        outputs["00000-native"] = _words()[:-1]
    elif case == "missing":
        outputs["00000-native"][63] = execution._UNWRITTEN
    elif case == "tail":
        outputs["00000-native"][-1] = 0
    elif case == "different-error":
        translated["message"] = "unrelated validation error\n" + _VUID
    elif case == "different-case":
        native["case"] = "00001-native"
    elif case == "valid":
        translated["outcome"] = "preserved"
        outputs["00000-translated"] = _words()
    elif case == "dispatch":
        result = replace(
            result,
            sources=(
                "fin",
                "// " + _SOURCE + "\n@compute @workgroup_size(64) fn main() {}",
            ),
        )
    elif case == "different-probe":
        result = replace(
            result, feature=replace(_FEATURE, name="specialization-workgroup-size")
        )
    (checked,), used = execution.run(
        [result], _VULKAN if case == "host-only" else "available"
    )
    assert used == [_VULKAN]
    assert checked.runtime == (_VULKAN if case == "valid" else "")


def test_unusable_dawn_output_preserves_the_original_failure(monkeypatch, evidence):
    def run(payload):
        assert payload == (
            None,
            _SOURCE,
            execution.inputs("fin").view(np.uint32).tolist(),
            {},
            _COUNT,
        )
        return CompletedProcess([], 0, "[1, 2]"), ""

    monkeypatch.setattr(tint, "_run", run)
    (checked,), used = execution.run([_PAIR])
    assert used == [_VULKAN] and not checked.runtime
    assert _VUID in checked.unrun and "No usable WGSL" in checked.unrun


@pytest.mark.parametrize("message", ["no Vulkan adapter", "/tmp/private/profile"])
def test_unavailable_adapter_is_unmeasured_without_exposing_paths(
    monkeypatch, evidence, message
):
    monkeypatch.setattr(tint, "translation", lambda *_: (None, message))
    (checked,), used = execution.run([_PAIR])
    assert used == [_VULKAN] and not checked.runtime
    assert _VUID in checked.unrun and "/tmp" not in checked.unrun
    assert ("no Vulkan adapter" in checked.unrun) == (message == "no Vulkan adapter")


@pytest.mark.parametrize("source", ["glsl", "gles", "slang", "spirv"])
def test_specialization_matches_the_wgsl_result_and_detects_a_changed_sum(
    monkeypatch,
    source,
):
    feature = construct_feature(source, _FEATURE.name)
    lower_as = "glsl" if source == "gles" else source
    if not validators.available(source, feature.target) or not validators.available(
        "wgsl"
    ):
        pytest.skip("requires the source validator, naga and Tint")
    if not lowering.can_lower("wgsl") or (
        source != "spirv" and not lowering.can_lower(lower_as)
    ):
        pytest.skip("requires SPIR-V lowering")
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    pair = pairs.run_pair(
        feature, source, "wgsl", construct_feature("wgsl", _FEATURE.name)
    )
    assert pair.outcome == "supported", pair.detail
    native, translated = pair.sources
    changed = translated.replace("+ f32(count)", "- f32(count)")
    assert translated != changed
    (good, bad), used = execution.run(
        [pair, replace(pair, sources=(native, changed))], workers=1
    )
    if not used or "no Vulkan adapter" in good.unrun:
        pytest.skip("no Vulkan runtime")
    assert good.outcome == "supported" and good.runtime, good.unrun
    assert bad.runtime == good.runtime and bad.outcome == "wrong"
    assert "64 output words differ" in bad.detail
    if _WEBGPU in used:
        assert good.runtime.endswith("-to-" + _WEBGPU) and "10684" in good.unrun


@pytest.mark.parametrize(
    "case", ["correct", "self", "bad-reference", "stale", "group", "other-barrier"]
)
def test_rust_barrier_requires_the_exact_peer_words_in_one_workgroup(
    monkeypatch, evidence, case
):
    native, target, outputs = evidence
    raw = execution.inputs("uin")
    words = raw.tolist()
    if case == "stale":
        raw[
            -1
        ] ^= (
            1  # The 64 peer words still agree. Only the full input identifies this run.
        )
    native["inputSHA256"] = target["inputSHA256"] = hashlib.sha256(
        raw.tobytes()
    ).hexdigest()
    own = [(words[i] + i * 16) ^ 1 for i in range(64)]
    peers = own[32:] + own[:32]
    outputs["00000-native"][:64] = own if case == "bad-reference" else peers
    source = _SOURCE.replace("1, 1, 1", "64, 1, 1") if case != "group" else _SOURCE
    feature = _BARRIER
    if case == "other-barrier":
        feature = replace(feature, name="all_memory_barrier_with_group_sync")
    pair = replace(_PAIR, feature=feature, sources=("uin", source))

    def readback(request):
        assert case in {"correct", "self"}
        assert request == (None, source, words, {}, _COUNT, None, True)
        result = (own if case == "self" else peers) + [execution._UNWRITTEN] * (
            _COUNT - 64
        )
        return CompletedProcess([], 0, json.dumps(result + words)), ""

    monkeypatch.setattr(tint, "_run", readback)
    (result,), used = execution.run([pair], _MIXED)
    if case in {"correct", "self"}:
        assert result.runtime == _MIXED and _WEBGPU in used
        assert (result.outcome == "wrong") == (case == "self")
        assert "rust-gpu" in result.detail
    else:
        assert used == [_VULKAN] and not result.runtime
    assert _VUID in result.unrun


def test_rust_barrier_rejects_a_wgsl_read_of_the_writers_own_word(monkeypatch):
    if (
        not validators.available("wgsl")
        or not lowering.can_lower("wgsl")
        or not lowering.can_lower("rust")
    ):
        pytest.skip("requires rust-gpu, naga and Tint")
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    other = Feature(
        "wgsl", "function", "workgroupBarrier", Signature(VOID, ()), crossgl="barrier"
    )
    pair = pairs.run_pair(_BARRIER, "rust", "wgsl", other)
    assert pair.outcome == "supported", pair.detail
    native, translated = pair.sources
    changed = translated.replace("i + 32)", "i + 0)")
    assert changed != translated
    (good, bad), used = execution.run(
        [pair, replace(pair, sources=(native, changed))], workers=1
    )
    if not used or "no Vulkan adapter" in good.unrun:
        pytest.skip("no Vulkan runtime")
    assert good.outcome == "supported" and good.runtime, good.unrun
    assert bad.runtime == good.runtime and bad.outcome == "wrong"
    assert "64 output words differ" in bad.detail
