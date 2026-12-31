"""ES viewport-index is an ES driver operation, including in a Vulkan comparison."""

import os
import struct
from dataclasses import replace

import pytest

from tests.conformance import runtimes
from tools.coverage import (
    execution,
    gles_viewport_pairs,
    lowering,
    probes,
    runner,
    validators,
    vulkan_draws,
)
from tools.coverage.model import PAIR, Result
from tools.tracker.sources import probes as tracker

from .construct_grammar import construct_feature

_ES, _VK = gles_viewport_pairs.DEVICES


def _feature(language):
    return construct_feature(language, "viewport-index")


def _pair(source, target):
    partner = _feature(target)
    return Result(
        _feature(source),
        PAIR,
        "supported",
        into=target,
        partner_target=partner.target,
        sources=("source", "translation"),
    )


@pytest.mark.parametrize("other", ["glsl", "hlsl", "slang", "rust", "spirv"])
def test_only_two_exact_fragment_profiles_can_select_the_mixed_host(other):
    for source, target in (("gles", other), (other, "gles")):
        row = _pair(source, target)
        assert execution.executable(row) and not vulkan_draws.accepts(row)
        assert gles_viewport_pairs.accepts(row, _feature(target))
        for field, value in (
            ("category", "function"),
            ("stage", "vertex"),
            ("crossgl", "unknown"),
            ("target", "vulkan"),
            ("group", "BuiltIn.Layer"),
        ):
            assert not gles_viewport_pairs.accepts(
                replace(row, feature=replace(row.feature, **{field: value}))
            )
            assert not gles_viewport_pairs.accepts(
                row, replace(_feature(target), **{field: value})
            )
        for changes in (
            dict(direction="input"),
            dict(reference="glsl"),
            dict(into="wgsl"),
            dict(partner_target="vulkan"),
        ):
            assert not gles_viewport_pairs.accepts(replace(row, **changes))


def _pixels():
    return b"".join(
        struct.pack("<4f", (x + 0.5) / 4, (y + 0.5) / 4, x // 2, 1)
        for y in range(4)
        for x in range(4)
    )


@pytest.mark.parametrize("source,target", [("gles", "glsl"), ("glsl", "gles")])
def test_demand_both_devices_every_word_and_the_correct_reference(source, target):
    row = _pair(source, target)
    es = dict(device=_ES, context="OpenGL ES 3.2 Mesa", pixels=_pixels().hex())
    vk = dict(device=_VK, context="llvmpipe Mesa", pixels=es["pixels"])
    device = f"{_ES}-to-{_VK}" if source == "gles" else f"{_VK}-to-{_ES}"

    def check(native, translation):
        left, right = (
            (native, translation) if source == "gles" else (translation, native)
        )
        return gles_viewport_pairs._compare(row, left, right)

    native, translation = (es, vk) if source == "gles" else (vk, es)
    good = check(native, translation)
    assert good.runtime == device and good.outcome == "supported"
    assert set(validators.toolchain("spirv")) <= execution.comparison_tools([good])
    for bad in (
        dict(context=""),
        dict(unrun="missing extension"),
        dict(pixels=None),
        dict(pixels=es["pixels"][:-2]),
        dict(device="opengl-llvmpipe"),
    ):
        for skipped in (
            check(native, translation | bad),
            check(native | bad, translation),
        ):
            assert not skipped.runtime and skipped.unrun
    for word in range(64):
        data = bytearray(_pixels())
        data[4 * word + 3] ^= 128
        fault = dict(pixels=data.hex())
        wrong = check(native, translation | fault)
        assert wrong.outcome == "wrong" and wrong.runtime == device
        assert execution.failure(wrong.detail) == execution.DIVERGED
        assert f"1 output words differ. The first, word {word}," in wrong.detail
        blocked = check(native | fault, translation | fault)
        assert not blocked.runtime and "its native probe diverged" in blocked.unrun
    feature = dict(
        category="graphics",
        name="viewport-index",
        outcome="supported",
        unrun=[blocked.unrun],
    )
    cell = dict(
        source=source,
        target=target,
        executes=True,
        executed=0,
        executions={},
        features=[feature],
    )
    (finding,) = tracker.matrix(
        dict(pairs=[cell], matrix=dict(commit="abc")), "o/r"
    ).findings
    assert finding.key == f"pair-check/{source}/runtime/{device}"


def test_selection_preserves_a_real_link_without_reusing_an_earlier_draw(monkeypatch):
    original = replace(_pair("glsl", "gles"), linked=_ES)
    device = f"{_VK}-to-{_ES}"
    prior = replace(original, runtime=device)

    def run(items, root):
        assert items == [(0, original)]
        yield 0, replace(original, unrun="missing ES context")

    monkeypatch.setattr(gles_viewport_pairs, "run", run)
    monkeypatch.setattr(execution, "_can_lower", lambda languages: True)
    for selection in (_ES, _VK, "none"):
        held, used = execution.run([prior], selection)
        assert not used and not execution.idle(held)
        assert held == [replace(original, unrun=gles_viewport_pairs.NOT_SELECTED)]
    for selection in (device, "available", f"{_ES},{_VK}"):
        held, used = execution.run([prior], selection)
        assert held == [replace(original, unrun="missing ES context")]
        assert not used and execution.idle(held) == ["glsl to gles (indexed viewports)"]


def test_failed_es_preflight_never_reaches_the_draw():
    class Driver:
        def identity(self, api):
            return _ES

        def glGetString(self, _):
            return b"OpenGL ES 3.2 Mesa"

    text = probes.build(_feature("gles"), "gles").source
    for before, after in (
        ("gl_ViewportIndex", "0"),
        ("in vec2 uv;", "in vec2 coord;"),
        ("location = 0) in", "location = 5) in"),
        ("require", "enable"),
        ("1.0", "gl_FragCoord.x"),
    ):
        assert before in text
        job = dict(source=text.replace(before, after), location=0)
        assert "unrun" in gles_viewport_pairs.capture(Driver(), "opengles", job)


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires ES and Vulkan"
)
def test_real_index_changes_and_broken_native_draws():
    from tests.coverage.test_linking import _context

    device = runtimes.provision(runtimes.RUNTIMES[_VK])
    if not device.available or not _context("opengles"):
        pytest.skip("the two Mesa drivers are required")
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("the pinned GLSL and SPIR-V compilers are required")
    jobs = [
        (_feature(a), PAIR, b, _feature(b))
        for a, b in (("gles", "glsl"), ("glsl", "gles"))
    ]
    rows = runner.run(jobs, workers=1)
    cases = []
    for row in rows:
        assert row.outcome == "supported" and execution.executable(row)
        original, output = row.sources

        def mask(code):
            return code.replace("gl_ViewportIndex", "(gl_ViewportIndex & 2)")

        cases.extend(
            (
                row,
                replace(row, sources=(original, mask(output))),
                replace(row, sources=(mask(original), mask(output))),
            )
        )
    results, used = execution.run(cases, f"{_ES},{_VK}", workers=1)
    assert set(used) == {_ES, _VK}
    for start, device in ((0, f"{_ES}-to-{_VK}"), (3, f"{_VK}-to-{_ES}")):
        good, bad, both = results[start : start + 3]
        assert good.outcome == "supported" and good.runtime == device
        assert bad.outcome == "wrong" and bad.runtime == device
        assert "8 output words differ. The first, word 10," in bad.detail
        assert not both.runtime and "8 output words differ" in both.unrun


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1",
    reason="requires ES and Vulkan",
)
def test_rust_and_es_draw_both_viewports():
    from tests.coverage.test_linking import _context

    if not lowering.can_lower("rust") or not validators.available("gles"):
        pytest.skip("the pinned Rust, GLSL and SPIR-V compilers are required")
    if not _context("opengles"):
        pytest.skip("requires a surfaceless OpenGL ES context")
    if not runtimes.provision(runtimes.RUNTIMES[_VK]).available:
        pytest.skip("requires lavapipe")
    jobs = [
        (_feature(a), PAIR, b, _feature(b))
        for a, b in (("gles", "rust"), ("rust", "gles"))
    ]
    cases = []
    for row in runner.run(jobs, workers=1):
        assert row.outcome == "supported" and execution.executable(row), row.detail
        # Break only the ES shader. An invalid reference must block credit,
        # while the same change in the translation must report a mismatch.
        changed = list(row.sources)
        slot = int(row.into == "gles")
        assert changed[slot].count("gl_ViewportIndex") == 1
        changed[slot] = changed[slot].replace(
            "gl_ViewportIndex", "(gl_ViewportIndex & 2)"
        )
        cases.extend((row, replace(row, sources=tuple(changed))))

    results, used = execution.run(cases, workers=1)
    assert set(used) == {_ES, _VK}
    forward, bad_source, reverse, bad_output = results
    assert forward.outcome == reverse.outcome == "supported"
    assert forward.runtime == f"{_ES}-to-{_VK}", forward.unrun
    assert reverse.runtime == f"{_VK}-to-{_ES}", reverse.unrun
    assert not bad_source.runtime and "8 output words differ" in bad_source.unrun
    assert bad_output.outcome == "wrong" and bad_output.runtime == reverse.runtime
    assert "8 output words differ" in bad_output.detail
