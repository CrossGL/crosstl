"""Counter comparisons need both API contexts and the full, independently expected state."""

from dataclasses import replace

import pytest

from tools.coverage import (
    execution,
    gles_counters,
    linking,
    opengl_counter_pairs,
    probes,
    runner,
)
from tools.coverage.model import PAIR, Feature, Param, Result, Signature, Type

GL = "opengl-llvmpipe"
ES = "opengles-llvmpipe"
BOTH = f"{GL},{ES}"


def _pair(language="gles", name="atomicCounterIncrement"):
    target = "gles" if language == "glsl" else "glsl"
    feature = Feature(
        language,
        "function",
        name,
        Signature(Type("uint"), (Param(Type.other("atomic_uint")),)),
        group="atomic-counter-functions",
        crossgl=name,
    )
    probe = probes.build(feature, language)
    translated = runner.translate(
        probe.source,
        probe.suffix,
        runner.OUTPUT_BACKENDS[target],
        runner.INPUT_BACKENDS[language],
    )
    return Result(
        feature, PAIR, "supported", into=target, sources=(probe.source, translated)
    )


def _mutate(row, side, old, new):
    sources = list(row.sources)
    assert sources[side].count(old) == 1
    sources[side] = sources[side].replace(old, new)
    return replace(row, sources=tuple(sources))


@pytest.mark.parametrize("language", ["glsl", "gles"])
def test_only_matching_single_lane_counter_profiles_use_the_two_apis(language):
    row = _pair(language)
    assert execution.executable(row)
    for change in (
        dict(reference="glsl"),
        dict(partner_target="vulkan"),
        dict(storage_offset=1),
        dict(sources=row.sources[::-1]),
    ):
        assert not execution.executable(replace(row, **change))
    for change in (
        dict(stage="vertex"),
        dict(group="other"),
        dict(target="vulkan"),
        dict(signature=None),
        dict(crossgl="atomicCounterDecrement"),
        dict(extension="unknown"),
    ):
        assert not execution.executable(
            replace(row, feature=replace(row.feature, **change))
        )
    for old, new in (
        ("local_size_x = 1", "local_size_x = 2"),
        ("float fin[]", "int iin[]"),
        ("binding = 1", "binding = 2"),
        ("atomicCounterIncrement(u0)", "atomicCounter(u0)"),
    ):
        assert not execution.executable(_mutate(row, 0, old, new))
    assert not opengl_counter_pairs.applies(replace(row, into="spirv"))
    assert not opengl_counter_pairs.applies(replace(row, direction="input", into=""))


def test_neither_api_alone_can_replay_an_atomic_counter_pair(monkeypatch):
    row = _pair()
    monkeypatch.setattr(
        linking, "_link_chunk", lambda *args: pytest.fail("unrequested worker")
    )
    for selected in (GL, ES, "vulkan-lavapipe", f"{GL}-to-{ES}-other,{ES}"):
        checked, used = execution.run([row], selected)
        assert not used and not checked[0].runtime
        assert checked[0].unrun == opengl_counter_pairs.NOT_SELECTED
        assert not execution.idle(checked)


@pytest.mark.parametrize("missing", ["opengl", "opengles"])
@pytest.mark.parametrize(
    "failure",
    [
        "context",
        "partial",
        "wrong-device",
        "wrong-record",
        "missing",
        "failed",
        "contradictory",
    ],
)
def test_missing_or_broken_native_evidence_does_not_count(
    monkeypatch, missing, failure
):
    def read(api, jobs, directory):
        context = GL if api == "opengl" else ES
        data = {"device": context, "context": context, "matched": True}
        if api == missing:
            if failure == "context":
                return {}, ""
            if failure == "missing":
                return {}, context
            if failure == "wrong-device":
                return {0: data}, "other"
            if failure == "wrong-record":
                data["device"] = ES if context == GL else GL
            if failure == "contradictory":
                data["wrong"] = execution.DIVERGED
            if failure == "partial":
                data.pop("matched")
            if failure == "failed":
                data["unrun"] = "driver stopped"
        return {0: data}, context

    monkeypatch.setattr(linking, "_link_chunk", read)
    row = _pair()
    checked, used = execution.run(
        [replace(row, runtime="stale", linked="stale")], f"{ES}-to-{GL}"
    )
    assert not used and not checked[0].runtime and not checked[0].linked
    assert checked[0].outcome == "supported" and checked[0].unrun
    assert execution.idle(checked)
    monkeypatch.setattr(execution, "_can_lower", lambda _: False)
    assert execution.idle(checked) and not execution.unlowered(checked)


def test_both_gl_contexts_observe_counter_returns_side_effects_and_bounds():
    pytest.importorskip("moderngl")
    from .test_linking import _context

    if not all(_context(api) for api in ("opengl", "opengles")):
        pytest.skip("requires desktop and ES contexts")
    rows = []
    for language in ("glsl", "gles"):
        for name in gles_counters.PROBES:
            row = _pair(language, name)
            other = (
                "atomicCounter" if name != "atomicCounter" else "atomicCounterIncrement"
            )
            rows.append(row)
            for old, new in (
                (" = r;", " = r + 1u;"),
                (f"{name}(u0)", f"{other}(u0)"),
                ("outp[i]", "outp[i + 1u]"),
                ("layout(binding = 0)", "layout(binding = 0, offset = 4)"),
            ):
                rows.extend(_mutate(row, side, old, new) for side in (0, 1))
    checked, used = execution.run(rows, BOTH)
    assert set(used) == {ES, GL}
    assert len(checked) == len(rows) == 54
    for start in range(0, len(rows), 9):
        ok, *broken = checked[start : start + 9]
        runtime = f"{ES}-to-{GL}" if ok.into == "glsl" else f"{GL}-to-{ES}"
        assert ok.runtime == runtime and not ok.linked and ok.outcome == "supported"
        assert ok.sources == rows[start].sources
        assert "OpenGL ES" in ok.detail and "binding 0, offset 0" in ok.detail
        assert (
            "storage bindings 0 and 1" in ok.detail and ok.detail.count("llvmpipe") >= 2
        )
        if ok.into == "gles":
            assert "#version 450 core replay of #version 460" in ok.detail
        for index, native in enumerate(broken[::2]):
            assert native.outcome == "supported" and not native.runtime
            if index == 1:
                # The substituted operation no longer matches the declaration.
                assert not execution.executable(native)
            else:
                assert native.unrun
        for wrong, reason in zip(
            broken[1::2],
            (
                execution.DIVERGED,
                execution.DIVERGED,
                execution._BROKEN["memory-corruption"],
                execution.REBOUND,
            ),
            strict=True,
        ):
            assert wrong.outcome == "wrong" and wrong.runtime == runtime, wrong
            assert execution.failure(wrong.detail) == reason
