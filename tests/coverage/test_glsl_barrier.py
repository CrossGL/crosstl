"""Desktop GLSL barriers must publish the independently checked lane before the read."""

from dataclasses import replace

import pytest

from tools.coverage import execution, gles_shared, lowering, runner, validators
from tools.coverage.model import Result


def _row(direction="input"):
    feature = gles_shared.DESKTOP_BARRIER
    compiled = runner._row_probe(feature, "glsl")
    if direction == "input":
        hub = runner.translate(
            compiled.source, compiled.suffix, "cgl", runner.INPUT_BACKENDS["glsl"]
        )
    else:
        hub = runner._row_probe(feature, "crossgl").source
    result = runner.translate(hub, ".cgl", "glsl", "cgl")
    return Result(feature, direction, "supported", sources=(compiled.source, result))


@pytest.mark.parametrize("direction", ["input", "output"])
def test_barrier_accepts_only_the_known_desktop_exchange(direction):
    row = _row(direction)
    assert execution._glsl_barrier(row)
    for changes in (dict(into="slang"), dict(reference="glsl"), dict(direction="pair")):
        assert not execution._glsl_barrier(replace(row, **changes))
    for changes in (
        dict(category="compute"),
        dict(language="gles"),
        dict(target="vulkan"),
        dict(signature=None),
        dict(group=""),
    ):
        other = replace(row, feature=replace(row.feature, **changes))
        assert not execution._glsl_barrier(other)
        assert not execution.executable(other)
    for text in row.sources:
        lowered = execution.runnable("glsl", text)
        assert not gles_shared.barrier_schedule(lowered)
        assert gles_shared.barrier_schedule(lowered, desktop=True)
        for a, b in (
            ("== 32u", "== 64u"),
            ("== 32u", "!= 32u"),
            ("local_size_x = 64", "local_size_x = 32"),
            ("binding = 0", "binding = 2"),
            ("outp[i]", "outp[i+1024u]"),
            ("barrier();", "if(i > 0u) barrier();"),
            ("barrier();", "barrier(); tile = 0u;"),
            ("shared uint", "#define barrier()\nshared uint"),
        ):
            changed = lowered.replace(a, b)
            assert (
                changed != lowered
                and gles_shared.barrier_schedule(changed, desktop=True) is None
            )
        for value in ("", "memoryBarrierShared();"):
            assert (
                gles_shared.barrier_schedule(
                    lowered.replace("barrier();", value), desktop=True
                )
                is False
            )


def test_vulkan_replay_requires_a_known_publisher_and_matching_module(monkeypatch):
    from tools.coverage import workgroup_barrier

    row = _row()
    source = row.sources[0]
    assert execution.executable(row)
    monkeypatch.setattr(execution, "_spirv_buffers", lambda _: ({}, []))
    for compiled in (True, False, None):
        monkeypatch.setattr(
            workgroup_barrier, "synchronized", lambda *args, **kwargs: compiled
        )
        for text in (source, source.replace("barrier();", "")):
            value = execution._workgroup_order(row, text, "module", desktop=False)
            assert value is (compiled if compiled == ("barrier();" in text) else None)
        unknown = source.replace("== 32u", "!= 32u")
        assert execution._workgroup_order(row, unknown, "module", desktop=False) is None
    monkeypatch.setattr(execution, "THREADS", 32)
    assert not execution.executable(row)


def test_only_the_native_shader_reaches_gl_when_the_translation_loses_the_barrier(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from tests.conformance import runner as harness

    row = _row()
    native, target = row.sources
    submitted = []

    def capture(cases, *args, **kwargs):
        submitted.extend(c.id for c in cases)
        return []

    monkeypatch.setattr(harness, "run_suite", capture)
    selection = {"glsl": [(SimpleNamespace(id="opengl-llvmpipe"), None)]}

    def run(sources):
        execution._execute(
            "glsl", [(0, replace(row, sources=sources))], selection, tmp_path, False
        )

    run((native.replace("barrier();", ""), target))
    run((native, target.replace("== 32u", "!= 32u")))
    assert not submitted
    run((native, target.replace("barrier();", "memoryBarrierShared();")))
    assert submitted == ["00000-native"]


def test_lost_desktop_barrier_requires_the_same_recorded_device_and_case():
    row = _row()
    native, target = row.sources
    unsafe = replace(row, sources=(native, target.replace("barrier();", "")))
    host = "opengl-llvmpipe"
    proof = dict(
        case="00000-native",
        runtime=host,
        execution=dict(status="executed", runtime=host),
        outcome="preserved",
        numericalMatch=True,
        inputUnchanged=True,
        outputGuardIntact=True,
    )

    def judge(result=unsafe, **changes):
        return execution._judge(
            result,
            proof | changes,
            None,
            {},
            True,
            execution.LOST_BARRIER,
            False,
            None,
            None,
            0,
        )

    for damaged in (
        dict(case="00001-native"),
        dict(runtime="vulkan-lavapipe"),
        dict(execution=None),
        dict(execution={"status": "executed", "runtime": "vulkan-lavapipe"}),
        dict(numericalMatch=False),
        dict(outputGuardIntact=False),
        dict(inputUnchanged=False),
    ):
        measured = judge(**damaged)
        assert (
            measured.unrun and not measured.runtime and measured.outcome == "supported"
        )
    measured = judge()
    assert measured.outcome == "wrong" and not measured.runtime
    assert "translated GLSL" in measured.detail and "not dispatched" in measured.detail


@pytest.mark.parametrize("device", ["opengl-llvmpipe", "vulkan-lavapipe"])
@pytest.mark.parametrize("direction", ["input", "output"])
def test_the_published_word_cannot_be_wrong_on_both_sides(
    monkeypatch, direction, device
):
    from tests.conformance import runtimes

    if not validators.available("glsl") or (
        device == "vulkan-lavapipe" and not lowering.can_lower("glsl")
    ):
        pytest.skip("requires glslang and the selected compiler tools")
    if not runtimes.provision(runtimes.RUNTIMES[device]).available:
        pytest.skip("requires the selected Mesa device")
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    row = _row(direction)
    native, target = row.sources
    damaged = tuple(s.replace("== 32u", "== 31u") for s in row.sources)
    assert all(a != b for a, b in zip(row.sources, damaged))
    cases = [
        row,
        replace(row, sources=damaged),
        replace(row, sources=(damaged[0], target)),
        replace(row, sources=(native, damaged[1])),
        replace(row, sources=(native, target.replace("^ 1u", "^ 0u"))),
        replace(
            row,
            sources=(native, target.replace("barrier();", "memoryBarrierShared();")),
        ),
        replace(row, sources=(damaged[0], target.replace("barrier();", ""))),
    ]
    rows, devices = execution.run(cases, device, workers=1)
    assert devices == [device]
    good, both, bad_native, bad_target, no_tag, weak, unverified = rows
    assert good.runtime == device and good.outcome == "supported", good
    for result in (both, bad_native, unverified):
        assert result.outcome == "supported" and not result.runtime
        assert "the native barrier wrote" in result.unrun
    for result in (bad_target, no_tag):
        assert result.outcome == "wrong" and result.runtime == device
        assert execution.failure(result.detail) == execution.DIVERGED
    assert not weak.runtime and weak.outcome == "wrong"
    assert execution.failure(weak.detail) == execution.LOST_BARRIER
