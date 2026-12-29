"""WebGPU reference readbacks for WGSL workgroup arrays translated to a Vulkan target."""

from dataclasses import replace
from subprocess import CompletedProcess

import numpy as np
import pytest

from tools.coverage import execution, lowering, pairs, probes, tint, validators
from tools.coverage.model import Feature, Result

_VULKAN = "vulkan-lavapipe"
_WEBGPU = "webgpu-vulkan"
_MIXED = f"{_WEBGPU}-to-{_VULKAN}"
_VUID = "[VUID-StandaloneSpirv-None-10684] Workgroup storage class has an explicit layout from the ArrayStride decoration"
_FEATURE = Feature("wgsl", "compute", "barrier-in-loop", None)
_SOURCE = probes.build(_FEATURE, "wgsl").source
_PAIR = Result(
    _FEATURE, "pair", "supported", sources=(_SOURCE, "translation"), into="glsl"
)
_COUNT = execution.THREADS * execution.WORDS


def _words():
    raw = execution.inputs("iin")[:64]
    result = np.full(_COUNT, 0xA5A5A5A5, dtype=np.uint32)
    result[:64] = (6 * raw + 8).astype(np.float32).view(np.uint32)
    return result


def _vulkan(
    monkeypatch, *, error=_VUID, translated="preserved", changed=None, rebound=""
):
    def run(language, items, selection, root, workers, via_spirv):
        assert selection in ("available", _VULKAN)
        assert language == "wgsl" and via_spirv
        output = _words()
        if changed is not None:
            output[changed] ^= 1
        native = {"outcome": "invalid", "message": error, "runtime": _VULKAN}
        target = {
            "outcome": translated,
            "message": "target log",
            "runtime": _VULKAN,
            "execution": {"status": translated},
        }
        capture = {"00000-translated": output}
        if not error:
            native["outcome"] = "preserved"
            capture["00000-native"] = _words()
        return (
            {0: (native, target, capture, False, rebound, True, None, None, True)},
            _VULKAN,
            {},
        )

    monkeypatch.setattr(execution, "_pass", run)
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    monkeypatch.setattr(tint, "readback", _native)


def _native(source, words, count):
    assert source == _SOURCE
    assert words == execution.inputs("iin").view(np.uint32).tolist()
    assert count == _COUNT
    return _words().tolist(), ""


@pytest.mark.parametrize("selection", ["available", _MIXED, f"{_WEBGPU},{_VULKAN}"])
def test_mixed_readback_runs_once_with_both_compilers_and_preserves_the_diagnostic(
    monkeypatch, selection
):
    _vulkan(monkeypatch)

    class Cache:
        def lookup(self, *args):
            pytest.fail("cached SPIR-V verdict")

        def store(self, *args):
            pytest.fail("cache must not store a WebGPU verdict")

        def forget_unused(self):
            pass

    monkeypatch.setattr(execution, "_kept", lambda _: Cache())
    (checked,), used = execution.run([_PAIR], selection)
    assert used == [_VULKAN, _WEBGPU]
    assert checked.runtime == _MIXED
    assert checked.outcome == "supported" and not checked.unrun
    assert _VUID in checked.detail
    assert "Dawn/Tint" in checked.detail and "glslangValidator" in checked.detail
    assert not execution.idle([checked])


@pytest.mark.parametrize("word", [0, 63, 64, _COUNT - 1])
def test_mixed_readback_checks_every_word(monkeypatch, word):
    _vulkan(monkeypatch, changed=word)
    (checked,), _ = execution.run([_PAIR])
    assert checked.outcome == "wrong" and checked.runtime == _MIXED
    assert execution.failure(checked.detail) == execution.DIVERGED
    assert f"word {word}," in checked.detail


@pytest.mark.parametrize(
    "status,rebound,reason",
    [
        ("preserved", "expected binding 1", execution.REBOUND),
        ("driver-rejected", "", execution.REJECTED),
        (
            "memory-corruption",
            "",
            "writes outside its output buffer or into its input buffer",
        ),
    ],
)
def test_mixed_readback_keeps_target_errors(monkeypatch, status, rebound, reason):
    _vulkan(monkeypatch, translated=status, rebound=rebound)
    (checked,), _ = execution.run([_PAIR])
    assert checked.outcome == "wrong" and checked.runtime == _MIXED
    assert execution.failure(checked.detail) == reason
    assert _VUID in checked.detail


@pytest.mark.parametrize("status", ["invalid", "timeout", "runtime-error"])
def test_missing_translation_readback_is_not_a_match(monkeypatch, status):
    _vulkan(monkeypatch, translated=status)
    (checked,), used = execution.run([_PAIR])
    assert not checked.runtime
    assert used == [_VULKAN, _WEBGPU]
    assert checked.unrun.startswith(
        f"on {_MIXED}, the translation did not run ({status})"
    )
    assert _VUID in checked.detail
    assert checked.runtime_failures == ({} if status == "invalid" else {_MIXED: status})


@pytest.mark.parametrize(
    "selection,error",
    [
        (_VULKAN, _VUID),
        ("available", "another invalid module"),
        ("available", _VUID.replace("ArrayStride", "Offset")),
    ],
)
def test_other_invalid_modules_and_vulkan_only_stay_unmeasured(
    monkeypatch, selection, error
):
    _vulkan(monkeypatch, error=error)
    monkeypatch.setattr(
        tint, "readback", lambda *_: pytest.fail("unexpected WebGPU read")
    )
    (checked,), used = execution.run([_PAIR], selection)
    assert used == [_VULKAN] and not checked.runtime
    assert error in checked.unrun


def test_a_valid_naga_module_stays_on_vulkan(monkeypatch):
    _vulkan(monkeypatch, error="")
    monkeypatch.setattr(
        tint, "readback", lambda *_: pytest.fail("unexpected WebGPU read")
    )
    (checked,), used = execution.run([_PAIR])
    assert used == [_VULKAN] and checked.runtime == _VULKAN
    assert checked.outcome == "supported" and not checked.detail


def test_webgpu_alone_does_not_select_vulkan_for_the_target(monkeypatch):
    monkeypatch.setattr(
        execution, "_pass", lambda *_: pytest.fail("unexpected Vulkan run")
    )
    monkeypatch.setattr(
        tint, "readback", lambda *_: pytest.fail("unexpected WebGPU read")
    )
    (checked,), used = execution.run([_PAIR], _WEBGPU)
    assert not used and not checked.runtime


def test_missing_dawn_keeps_the_vulkan_failure_and_the_cell_idle(monkeypatch):
    _vulkan(monkeypatch)
    monkeypatch.setattr(lowering, "can_lower", lambda _: True)
    monkeypatch.setattr(tint, "readback", lambda *_: (None, "no adapter"))
    (checked,), used = execution.run([_PAIR])
    assert used == [_VULKAN] and not checked.runtime
    assert checked.unrun.startswith(f"on {_VULKAN}, its native probe did not run")
    assert _VUID in checked.unrun and "no adapter" in checked.unrun
    assert execution.idle([checked]) == ["wgsl to glsl"]


def test_readback_does_not_hide_a_missing_ordinary_wgsl_execution(monkeypatch):
    _vulkan(monkeypatch)
    monkeypatch.setattr(lowering, "can_lower", lambda _: True)
    (checked,), _ = execution.run([_PAIR])
    ordinary = replace(_PAIR, feature=replace(_FEATURE, name="other"))
    assert execution.idle([ordinary, checked]) == ["wgsl to glsl"]
    assert execution.idle([replace(ordinary, runtime=_VULKAN), checked]) == []


@pytest.mark.parametrize("payload", ["", "[1]", "[1,true]", "[1,-1]", "[1,4294967296]"])
def test_readback_transport_rejects_missing_or_malformed_words(monkeypatch, payload):
    monkeypatch.setattr(tint, "_run", lambda _: (CompletedProcess([], 0, payload), ""))
    values, reason = tint.readback(_SOURCE, [1, 2], 2)
    assert values is None and "invalid" in reason


@pytest.mark.skipif(not tint.command(), reason="Dawn is not installed")
def test_webgpu_reads_the_exact_native_bits_and_checks_all_guards():
    words = execution.inputs("iin").view(np.uint32).tolist()
    native, reason = tint.readback(_SOURCE, words, _COUNT)
    if "no Vulkan adapter" in reason:
        pytest.skip(reason)
    assert native == _words().tolist(), reason
    for update, failure in (
        ("if (i != 0u) { outp[i] = acc; }", "at lane 0"),
        ("outp[i] = acc; outp[i + 64u] = acc;", "at lane 64"),
        ("outp[i] = acc; iin[i] += 1;", "changed its input"),
    ):
        damaged = _SOURCE.replace("outp[i] = acc;", update)
        assert damaged != _SOURCE
        data, error = tint.readback(damaged, words, _COUNT)
        assert data is None and failure in error, error


@pytest.mark.parametrize("target", ["glsl", "gles", "hlsl", "rust", "slang", "spirv"])
def test_wgsl_barrier_reference_matches_only_the_unmodified_translation(
    monkeypatch, target
):
    if not validators.available("wgsl") or not validators.available(target):
        pytest.skip("needs naga, Tint and the target compiler")
    lower_as = "glsl" if target == "gles" else target
    if not lowering.can_lower("wgsl") or (
        target != "spirv" and not lowering.can_lower(lower_as)
    ):
        pytest.skip("needs SPIR-V lowering")
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    pair = pairs.run_pair(_FEATURE, "wgsl", target, replace(_FEATURE, language=target))
    assert pair.outcome == "supported", pair.detail
    native, translated = pair.sources
    # Keep the source, resources and synchronizations. Change only the accumulation.
    original, changed = (
        ("OpFAdd", "OpFSub") if target == "spirv" else ("acc +=", "acc -=")
    )
    assert translated.count(original) == 1
    control = replace(pair, sources=(native, translated.replace(original, changed)))
    (checked, wrong), used = execution.run([pair, control], workers=1)
    if not used or "no Vulkan adapter" in checked.unrun:
        pytest.skip(checked.unrun or "no Vulkan runtime")
    assert checked.outcome == "supported" and checked.runtime, checked.unrun
    assert wrong.outcome == "wrong" and wrong.runtime == checked.runtime
    assert execution.failure(wrong.detail) == execution.DIVERGED
    assert "word 0," in wrong.detail
    if _WEBGPU in used:
        assert checked.runtime.startswith(_WEBGPU + "-to-")
        assert "VUID-StandaloneSpirv-None-10684" in checked.detail
