"""Prove the native desktop GLSL words before crediting a PoCL translation."""

import os
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import execution
from tools.coverage import glsl_opencl_desktop as desktop
from tools.coverage import linking, opencl_compute, pairs, probes, validators
from tools.coverage import vulkan_to_opencl as host
from tools.coverage.model import PAIR, DirectCompute, Feature, Result

ARRAY = Feature(
    "glsl", "type", "array-initializer", None, "OpTypeArray OpConstantComposite"
)
LOGIC = Feature(
    "glsl", "control-flow", "short-circuit-logic", None, "OpLogicalAnd OpLogicalOr"
)


def _row():
    source = probes.build(ARRAY, "glsl").source
    return Result(
        ARRAY,
        PAIR,
        "supported",
        into="opencl",
        sources=(source, "kernel"),
        direct=DirectCompute(ARRAY, source),
    )


def test_only_unmodified_glsl_460_work_items_are_eligible():
    row = _row()
    source, kernel = row.sources
    partner = replace(ARRAY, language="opencl")
    assert host.matches(ARRAY, partner) and execution.executable(row)
    assert not execution.unlowered([row])
    for other in (
        replace(partner, stage="fragment"),
        replace(partner, category="operator"),
        replace(partner, group=""),
        replace(partner, target="vulkan"),
        replace(partner, name="array"),
    ):
        assert not host.matches(ARRAY, other)
    for change in (
        dict(direct=None),
        dict(sources=(source + "\n", kernel)),
        dict(storage_offset=1),
        dict(reference="opencl"),
        dict(partner_target="vulkan"),
    ):
        assert not host.accepts(replace(row, **change))
    for before, after in (
        ("460", "450 core"),
        ("460", "320 es"),
        ("binding = 0", "binding = 1"),
        ("local_size_x = 1", "local_size_x = 2"),
        ("iin[i]", "iin[0]"),
        ("int iin[]", "float iin[]"),
        ("outp[i]", "outp[i+1u]"),
        ("void main()", "uniform float extra;\nvoid main()"),
    ):
        assert before in source
        changed = source.replace(before, after)
        assert not host.accepts(
            replace(
                row, sources=(changed, kernel), direct=DirectCompute(ARRAY, changed)
            )
        )


def test_incomplete_or_disagreeing_device_evidence_cannot_validate_a_pair():
    record = dict(
        case="glsl-8",
        route="reference",
        target="spirv",
        config="strict",
        runtime=host.DEVICES[0],
        outcome="preserved",
        execution=dict(runtime=host.DEVICES[0], status="executed", device="llvmpipe"),
        numericalMatch=True,
        inputUnchanged=True,
        outputGuardIntact=True,
    )
    capture = {"glsl-8": (np.arange(64, dtype=np.uint32), True)}
    assert host._receipt(record, capture)["words"] == list(range(64))
    for key in (
        "case",
        "runtime",
        "target",
        "route",
        "execution",
        "config",
        "numericalMatch",
        "inputUnchanged",
        "outputGuardIntact",
    ):
        assert host._receipt({**record, key: None}, capture).get("unrun"), key
    for field in ("runtime", "status", "device"):
        changed = {**record, "execution": {**record["execution"], field: ""}}
        assert host._receipt(changed, capture).get("unrun")
    for key in ("inputUnchanged", "outputGuardIntact"):
        assert (
            host._receipt({**record, key: False}, capture).get("wrong")
            == execution._BROKEN["memory-corruption"]
        )
    assert host._receipt(record, {}).get("unrun")
    assert host._receipt(
        {**record, "outcome": "diverged", "numericalMatch": False}, capture
    ).get("unrun")


def test_unavailable_native_compiler_keeps_the_pair_idle(monkeypatch):
    row = _row()
    monkeypatch.setattr(host.lowering, "can_lower", lambda lang: False)
    monkeypatch.setattr(
        opencl_compute, "_batch", lambda _: pytest.fail("ran target without GLSL")
    )
    (missing,), used = execution.run([row], host.RUNTIME)
    assert not used and not missing.runtime and "spirv-dis" in missing.unrun
    assert execution.idle([missing]) == ["glsl to opencl"]
    for runtime in host.DEVICES + ("opengles-llvmpipe-to-opencl-pocl",):
        (skipped,), used = execution.run([row], runtime)
        assert not used and not skipped.runtime and skipped.unrun == host.NOT_SELECTED
        assert not execution.idle([skipped])


def _pair(feature):
    native = probes.build(feature, "glsl")
    assert validators.validate("glsl", native.source, "compute", native.entry).accepted
    row = pairs.run_pair(feature, "glsl", "opencl", replace(feature, language="opencl"))
    assert execution.executable(row) and row.sources[0] == native.source
    return row


def _controls():
    row = _pair(ARRAY)
    source, kernel = row.sources
    yield row, ""
    yield _pair(LOGIC), ""
    wrapped = _pair(
        Feature("glsl", "operator", "unsigned-wraparound", None, "OpIAdd OpIMul OpISub")
    )
    yield wrapped, ""
    raw, translated = wrapped.sources
    last = next(line for line in translated.splitlines() if "b1[(i + 192u)] =" in line)
    yield replace(wrapped, sources=(raw, translated.replace(last, ""))), "Word 192:"
    store = next(line for line in kernel.splitlines() if "b1[i] = " in line)
    for before, after, expected in (
        ("8.0f", "9.0f", "Word 3:"),
        (store, "", "Word 0:"),
        (store, store + " b0[i]++;", execution._BROKEN["memory-corruption"]),
        ("b1[i]", "b1[0]", "unverified OpenCL"),
    ):
        assert before in kernel
        yield replace(row, sources=(source, kernel.replace(before, after))), expected
    # Matching incorrect devices cannot be their own reference.
    changed = source.replace("8.0", "9.0")
    assert changed != source
    yield (
        replace(
            row,
            sources=(changed, kernel.replace("8.0f", "9.0f")),
            direct=DirectCompute(ARRAY, changed),
        ),
        "native probe diverged",
    )
    changed = source.replace("outp[i] =", "iin[i]++; outp[i] =")
    yield (
        replace(row, sources=(changed, kernel), direct=DirectCompute(ARRAY, changed)),
        "native probe changed",
    )


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires lavapipe and PoCL"
)
def test_scalar_words_and_conditional_stores_on_lavapipe_and_pocl(monkeypatch):
    monkeypatch.setenv("CROSSTL_CONFORMANCE_MESA", "host")
    cases = list(_controls())
    results, used = execution.run(
        [row for row, _ in cases], ",".join(host.DEVICES), workers=1
    )
    assert len(results) == len(cases) and set(used) == set(host.DEVICES)
    assert {
        "glslangValidator",
        "spirv-dis",
        "spirv-as",
        "spirv-val",
        "clang",
    } <= execution.comparison_tools(results)
    _check_controls(cases, results, host.RUNTIME)


def _check_controls(cases, results, runtime):
    assert len(cases) == len(results)
    for (sent, reason), result in zip(cases, results):
        assert result.sources == sent.sources
        if reason.startswith(("native ", "unverified ")):
            assert not result.runtime and reason in result.unrun, result
            if reason.startswith("native "):
                assert result.unrun.startswith(f"on {runtime},")
        else:
            assert result.runtime == runtime
            assert result.outcome == ("wrong" if reason else "supported"), result
            assert reason in result.detail


def test_desktop_is_an_explicit_alternative_to_the_default_vulkan_profile():
    assert desktop.selected([desktop.RUNTIME])
    assert desktop.selected(desktop.DEVICES)
    for selection in (
        ["available"],
        [host.RUNTIME],
        [desktop.RUNTIME, host.RUNTIME],
        [*desktop.DEVICES, *host.DEVICES],
        [desktop.DEVICES[0]],
        [desktop.DEVICES[1]],
        ["opengles-llvmpipe", desktop.DEVICES[1]],
    ):
        assert not desktop.selected(selection)


def test_an_incomplete_opengl_context_cannot_supply_the_native_probe(monkeypatch):
    job = {"glsl_pocl": _row().sources[0]}
    device = desktop.DEVICES[0]
    versions = {}

    class Driver:
        glGetString = staticmethod(versions.get)

        def link(self, stage, source):
            assert stage == linking.SHADER_TYPES["compute"]
            assert source == job["glsl_pocl"]
            return {"status": "rejected", "log": "actual compiler diagnostic"}

    driver = Driver()
    assert "unrun" in desktop.capture(driver, "opengles-llvmpipe", job)
    for key in ("MESA_GL_VERSION_OVERRIDE", "MESA_GLSL_VERSION_OVERRIDE"):
        monkeypatch.setenv(key, "460")
        assert "override" in desktop.capture(driver, device, job)["unrun"]
        monkeypatch.delenv(key)
    for gl, glsl in (
        (b"4.5 (Core Profile)", b"4.60"),
        (b"4.6", b"4.50"),
        (b"OpenGL ES 3.2", b"4.60"),
        (b"4.6", None),
        (None, b"4.60"),
        (b"4.6", b"4.60x"),
    ):
        versions.update({linking._GL_VERSION: gl, 0x8B8C: glsl})
        assert "needs OpenGL" in desktop.capture(driver, device, job)["unrun"]
    versions.update({linking._GL_VERSION: b"4.6 (Core Profile)", 0x8B8C: b"4.60"})
    assert "unverified" in desktop.capture(driver, device, job)["unrun"]
    job["feature"] = ARRAY.name
    assert "actual compiler diagnostic" in desktop.capture(driver, device, job)["unrun"]


def test_missing_desktop_context_neither_retries_on_vulkan_nor_runs_pocl(monkeypatch):
    monkeypatch.setattr(linking, "_link_chunk", lambda *args: ({}, ""))
    monkeypatch.setattr(host, "run", lambda *args: pytest.fail("retried on Vulkan"))
    monkeypatch.setattr(
        opencl_compute, "_batch", lambda *_: pytest.fail("launched without a reference")
    )
    for runtime in (desktop.RUNTIME, ",".join(desktop.DEVICES)):
        (row,), used = execution.run([_row()], runtime)
        assert not used and not row.runtime and "no native GLSL" in row.unrun
        assert execution.idle([row], runtimes=runtime) == ["glsl to opencl"]


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires llvmpipe and PoCL"
)
def test_original_shader_profile_on_the_installed_desktop_driver():
    cases = list(_controls())
    # Establish support in a separate EGL context before invoking the pair host.
    # A machine with only OpenGL 4.5 must decline the entire original 4.60 batch.
    direct = subprocess.check_output(
        [
            sys.executable,
            "-c",
            """
import sys
from tools.coverage import linking
ctx = linking._Context(*linking.CONTEXTS['glsl'])
print(ctx.identity('opengl'))
print(ctx.glGetString(linking._GL_VERSION).decode())
print(ctx.glGetString(0x8B8C).decode())
print(ctx.link(linking.SHADER_TYPES['compute'], sys.stdin.read())['status'])
""",
        ],
        env={**os.environ, "LIBGL_ALWAYS_SOFTWARE": "1"},
        input=cases[0][0].sources[0],
        text=True,
        timeout=30,
    )
    identity, gl, glsl, status = direct.splitlines()
    assert identity == desktop.DEVICES[0]
    results, used = execution.run([row for row, _ in cases], desktop.RUNTIME, workers=1)
    assert not execution.comparison_tools(results)
    if status != "linked":
        assert gl.startswith("4.5 ") and glsl == "4.50"
        assert not used and len(results) == len(cases)
        for row in results:
            assert not row.runtime and f"found OpenGL {gl}, GLSL {glsl}" in row.unrun
        assert execution.idle(results, runtimes=desktop.RUNTIME) == ["glsl to opencl"]
        return
    assert set(used) == set(desktop.DEVICES)
    assert not execution.idle(results, runtimes=desktop.RUNTIME)
    _check_controls(cases, results, desktop.RUNTIME)
    for result in results:
        if result.outcome == "wrong":
            assert f"OpenGL {gl}, GLSL {glsl}" in result.detail
