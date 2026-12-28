"""Compare subgroup elections across Dawn and Vulkan only on equal, measured layouts."""

from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import execution, lowering, pairs, probes, tint, validators
from tools.coverage.model import Feature, Result, Signature, Type

_FEATURE = Feature(
    "wgsl",
    "function",
    "subgroupElect",
    Signature(Type("bool"), ()),
    group="subgroups",
    crossgl="subgroupElect",
    extension="subgroups",
)
_SOURCE = probes.build(_FEATURE, "wgsl").source
_PAIR = Result(
    _FEATURE, "pair", "supported", sources=(_SOURCE, "translation"), into="glsl"
)
_VULKAN = "vulkan-lavapipe"
_MIXED = f"webgpu-vulkan-to-{_VULKAN}"
_COUNT = execution.THREADS * execution.WORDS


def _buffers(width=8):
    words = np.full(_COUNT, 0xA5A5A5A5, dtype=np.uint32)
    layout = words.copy()
    for i in range(64):
        layout[i] = 256 * width + i % width
        if i % 3:
            words[i] = int(i % width == 0 or (i % width == 1 and i % 3 == 1))
    return words, layout


@pytest.fixture
def devices(monkeypatch):
    words, layout = _buffers()
    capture = {"00000-native": layout, "00000-translated": words}
    native = {"outcome": "preserved", "runtime": _VULKAN}
    translated = dict(native)
    readback = words.tolist() + layout.tolist()

    def webgpu(source, count):
        assert source == _SOURCE and count == _COUNT
        return readback, ""

    def vulkan(language, items, selection, root, workers, via_spirv):
        assert language == "wgsl" and via_spirv
        assert items[0][1].sources == (tint.ELECTION_LAYOUT, "translation")
        records = (native, translated, capture, False, "", True, None, None, False)
        return {0: records}, _VULKAN, {}

    monkeypatch.setattr(execution, "_pass", vulkan)
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    monkeypatch.setattr(execution, "_missing_election", lambda _: True)
    monkeypatch.setattr(lowering, "can_lower", lambda _: True)
    monkeypatch.setattr(tint, "election", webgpu)
    return capture, readback, translated


@pytest.mark.parametrize("selection", ["available", _MIXED, f"webgpu-vulkan,{_VULKAN}"])
def test_election_preserves_the_shader_and_reports_both_devices(devices, selection):
    (checked,), used = execution.run([_PAIR], selection)
    assert checked.sources == _PAIR.sources and checked.runtime == _MIXED
    assert used == [_VULKAN, "webgpu-vulkan"] and not execution.idle([checked])
    assert "8 lanes per subgroup" in checked.detail
    assert tint.NAGA_ELECTION_ERROR in checked.detail
    assert checked.outcome == "supported" and not checked.unrun


@pytest.mark.parametrize("word", [0, 1, 2, 63, 64, _COUNT - 1])
def test_election_checks_inactive_lanes_and_guards(devices, word):
    capture, _, _ = devices
    capture["00000-translated"][word] ^= 1
    (checked,), _ = execution.run([_PAIR])
    assert checked.outcome == "wrong" and checked.runtime == _MIXED
    assert execution.failure(checked.detail) == execution.DIVERGED
    assert f"word {word}," in checked.detail


@pytest.mark.parametrize("status", ["timeout", "runtime-error"])
def test_only_a_verified_layout_can_identify_a_runtime_failure(devices, status):
    capture, _, target = devices
    target.update(outcome=status, execution={"status": status})
    del capture["00000-translated"]
    (measured,), _ = execution.run([_PAIR])
    assert measured.runtime_failures == {_MIXED: status}
    capture["00000-native"] = _buffers(16)[1]
    (unmeasured,), _ = execution.run([_PAIR])
    assert not unmeasured.runtime_failures and not unmeasured.runtime


@pytest.mark.parametrize(
    "fault",
    [
        "width",
        "unsupported width",
        "lane",
        "guard",
        "no winner",
        "two winners",
        "different device",
        "missing layout",
        "missing result",
        "missing adapter",
    ],
)
def test_unverified_elections_stay_unmeasured(devices, monkeypatch, fault):
    capture, readback, target = devices
    if fault == "width":
        capture["00000-native"] = _buffers(16)[1]
    elif fault == "unsupported width":
        capture["00000-native"] = _buffers(3)[1]
        readback[_COUNT:] = capture["00000-native"].tolist()
    elif fault == "lane":
        capture["00000-native"][[2, 3]] = capture["00000-native"][[3, 2]]
    elif fault == "guard":
        readback[-1] ^= 1
    elif fault == "no winner":
        readback[1] = 0
    elif fault == "two winners":
        readback[2] = 1
    elif fault == "different device":
        target["runtime"] = "another-device"
    elif fault == "missing layout":
        del capture["00000-native"]
    elif fault == "missing result":
        del capture["00000-translated"]
    else:
        monkeypatch.setattr(tint, "election", lambda *_: (None, "no adapter"))
    (checked,), used = execution.run([_PAIR])
    assert checked.outcome == "supported" and not checked.runtime
    assert checked.unrun and not checked.runtime_failures
    assert used == [_VULKAN] and execution.idle([checked]) == ["wgsl to glsl"]


@pytest.mark.parametrize(
    "selection,diagnostic",
    [
        (_VULKAN, tint.NAGA_ELECTION_ERROR),
        ("available", "error: missing binding"),
        ("available", ""),
    ],
)
def test_only_the_known_naga_gap_uses_dawn(monkeypatch, selection, diagnostic):
    def compile_wgsl(language, source):
        assert selection != _VULKAN and source == _SOURCE
        return ("", diagnostic) if diagnostic else ("module", "")

    def vulkan(language, items, *args):
        assert items == [(0, _PAIR)]
        return {}, _VULKAN, {0: "original diagnostic"}

    monkeypatch.setattr(execution, "_kept", lambda _: None)
    monkeypatch.setattr(lowering, "can_lower", lambda _: True)
    monkeypatch.setattr(tint, "command", lambda: ("node",))
    monkeypatch.setattr(lowering, "lower", compile_wgsl)
    monkeypatch.setattr(execution, "_pass", vulkan)
    (checked,), used = execution.run([_PAIR], selection)
    assert used == [_VULKAN] and "original diagnostic" in checked.unrun


def test_missing_dawn_never_replaces_the_source(monkeypatch):
    monkeypatch.setattr(tint, "command", lambda: ())
    assert not execution._missing_election(_SOURCE)


@pytest.mark.parametrize(
    "earlier_error,missing", [("", True), ("error: missing binding\n", False)]
)
def test_naga_election_checks_the_first_error_after_a_long_warning(
    monkeypatch, earlier_error, missing
):
    # With naga's default log level this warning is longer than the report excerpt.
    diagnostic = (
        "[WARN  naga::front::wgsl::parse::directive] error: unknown diagnostic rule\n"
        + "warning context\n" * 7
        + "Could not parse WGSL:\n"
        + earlier_error
        + tint.NAGA_ELECTION_ERROR
    )
    monkeypatch.setattr(tint, "command", lambda: ("node",))
    monkeypatch.setattr(lowering, "can_lower", lambda _: True)
    monkeypatch.setattr(lowering, "lower", lambda *_: ("", diagnostic))
    assert execution._missing_election(_SOURCE) is missing


def test_election_rejects_an_inverted_vulkan_result(monkeypatch):
    if not tint.command() or not all(
        validators.available(lang) and lowering.can_lower(lang)
        for lang in ("wgsl", "glsl")
    ):
        pytest.skip("needs Dawn, naga and glslang with SPIR-V lowering")
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    monkeypatch.delenv("RUST_LOG", raising=False)
    partner = replace(
        _FEATURE, language="glsl", extension="GL_KHR_shader_subgroup_basic"
    )
    pair = pairs.run_pair(_FEATURE, "wgsl", "glsl", partner)
    assert pair.outcome == "supported", pair.detail
    native, translated = pair.sources
    reversed_vote = translated.replace("r ? 1 : 0", "r ? 0 : 1")
    assert reversed_vote != translated
    modified = replace(pair, sources=(native, reversed_vote))
    (checked, wrong), used = execution.run([pair, modified], workers=1)
    if not used or "no Vulkan adapter" in checked.unrun:
        pytest.skip(checked.unrun or "no Vulkan runtime")
    assert checked.runtime == wrong.runtime == _MIXED, checked.unrun
    assert checked.outcome == "supported" and wrong.outcome == "wrong"
    assert execution.failure(wrong.detail) == execution.DIVERGED
