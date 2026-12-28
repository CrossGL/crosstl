"""GLSL ES rows distinguish a link from an observed, comparable compute result."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tools.coverage import execution, gles_compute, issues, linking, probes, report
from tools.coverage.model import Feature, Result

SOURCE = """#version 320 es
precision highp float;
precision highp int;
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(std430, binding = 0) buffer In { int iin[]; };
layout(std430, binding = 1) buffer Out { int outp[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    outp[i] = iin[i] + 1;
}
"""
WRITE = "outp[i] = iin[i] + 1;"


def _probe(native=SOURCE, translated=SOURCE, direction="output"):
    feature = Feature("gles", "operator", "addition", None)
    return Result(feature, direction, "supported", sources=(native, translated))


@pytest.mark.parametrize(
    "native",
    [
        SOURCE.replace("1, local_size_y", "2, local_size_y"),
        SOURCE.replace("binding = 0", "binding = 2"),
        SOURCE.replace("void main", "shared int tile[2];\nvoid main"),
        SOURCE.replace("void main", "uniform float gain;\nvoid main"),
        SOURCE.replace(WRITE, "barrier(); outp[i] = 0;"),
        SOURCE.replace(WRITE, "memoryBarrierBuffer(); outp[i] = 0;"),
        SOURCE.replace(WRITE, "groupMemoryBarrier(); outp[i] = 0;"),
        SOURCE.replace("iin", "unknown"),
    ],
)
def test_resource_and_dispatch_requirements_keep_the_link_only_verdict(native):
    probe = _probe(native, native)
    assert linking.linkable(probe)
    assert not execution.executable(probe)
    assert not execution.idle([probe])


def test_only_glsl_es_compute_rows_use_the_es_host(monkeypatch):
    original = _probe()
    assert execution.executable(original)
    assert not execution.executable(
        replace(original, feature=replace(original.feature, target="vulkan"))
    )
    assert not execution.executable(
        replace(original, feature=replace(original.feature, stage="fragment"))
    )
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    monkeypatch.setattr(
        gles_compute, "run", lambda *_: pytest.fail("unexpected ES run")
    )
    webgl = replace(original, feature=replace(original.feature, language="webgl"))
    pair = replace(original, into="glsl")
    results = [original, webgl, pair]
    assert execution.run(results, "vulkan-lavapipe") == (results, [])
    assert execution.run([webgl, pair]) == ([webgl, pair], [])


def test_direct_rows_share_neither_the_device_selector_nor_the_verdict_cache(
    monkeypatch,
):
    def check(items, root, workers):
        assert root.name == "other" and workers == 2
        [(index, result)] = items
        yield index, replace(result, runtime="other-device")

    fake = SimpleNamespace(RUNTIME="other-device", accepts=lambda _: True, run=check)
    monkeypatch.setitem(execution._DIRECT, "other", fake)
    selections = []
    monkeypatch.setattr(execution, "_kept", lambda spec: selections.append(spec))
    original = _probe()
    other = replace(original, feature=replace(original.feature, language="other"))
    (unchanged, checked), used = execution.run(
        [original, other], "other-device,vulkan-lavapipe", workers=2
    )
    assert selections == ["vulkan-lavapipe"]
    assert unchanged == original and used == [checked.runtime] == ["other-device"]
    execution.run([other], "other-device", workers=2)
    assert selections == ["vulkan-lavapipe"]


def test_a_different_egl_device_only_links_the_shaders(monkeypatch, tmp_path):
    context = SimpleNamespace(
        identity=lambda _: "opengles-other",
        link=lambda *_: {"status": "linked"},
    )
    monkeypatch.setattr(linking, "_Context", lambda *_: context)
    monkeypatch.setattr(gles_compute, "compare", lambda *_: pytest.fail("wrong device"))
    request, answers = tmp_path / "request.json", tmp_path / "out.jsonl"
    job = {"id": 1, "stage": "compute", "inputs": ["iin"], "sources": [SOURCE, SOURCE]}
    request.write_text(json.dumps({"api": "opengles", "jobs": [job]}))
    assert linking._serve(request, answers) == 0
    device, verdict = map(json.loads, answers.read_text().splitlines())
    assert device["context"] == "opengles-other"
    assert verdict["translated"]["status"] == "linked" and "readback" not in verdict


def test_a_missing_readback_cannot_be_counted_or_recover_an_issue(monkeypatch):
    def links(api, items, root, workers, *, readback):
        assert api == "opengles" and readback
        verdict = {"native": {"status": "linked"}, "translated": {"status": "linked"}}
        return {index: verdict for index, _ in items}, gles_compute.RUNTIME

    monkeypatch.setattr(linking, "_link_all", links)
    (linked,), used = execution.run([_probe()], gles_compute.RUNTIME)
    assert linked.linked == gles_compute.RUNTIME and not linked.runtime and not used
    assert "no readback" in linked.unrun and execution.idle([linked]) == ["gles"]
    data = report.build([linked], ["gles"], ["output"], execute=True)
    row = data["backends"][0]
    assert row["executes"] and row["executed"] == 0 and row["linked"] == 1


def test_short_circuit_requires_the_complete_native_pattern():
    import numpy as np

    name = "short-circuit-logic"
    assert execution.direct_inputs(name, "fin")[:6].tolist() == [2, -1, 2, 2, 1, -1]
    assert execution.direct_inputs(name, "iin")[:6].tolist() == [1, 0, -1, 2, 0, 1]
    pattern = np.array([1, 2, 2, 0, 0, 2], np.float32).view(np.uint32)
    pattern[3:5] = execution._UNWRITTEN
    words = np.resize(pattern, execution.THREADS)
    assert execution.short_circuit_writes("float", words)
    assert not execution.short_circuit_writes("int", words)
    assert not execution.short_circuit_writes("float", words[:-1])
    for lane in (0, 2, 3, 4, 5, execution.THREADS - 1):
        changed = words.copy()
        changed[lane] ^= 1
        assert not execution.short_circuit_writes("float", changed)


def test_es_short_circuit_distinguishes_missing_and_extra_writes():
    pytest.importorskip("moderngl")
    from tests.coverage.test_linking import _context

    if not _context("opengles"):
        pytest.skip("EGL cannot make an OpenGL ES context here")
    feature = Feature("gles", "control-flow", "short-circuit-logic", None)
    source = probes.build(feature, "gles").source
    extra = source.replace("if (iin[i] >", "outp[i] = 0.0; if (iin[i] >")
    missing = source.replace("iin[i] < 0 || ", "")
    changed = source.replace("outp[i] = 1.0;", "outp[i] = 3.0;")
    pairs = [(source, s) for s in (source, extra, missing, changed)]
    pairs += [(s, s) for s in (extra, missing, changed)]
    cases = [replace(_probe(a, b), feature=feature) for a, b in pairs]
    results, used = execution.run(cases, gles_compute.RUNTIME, workers=1)
    assert used == [gles_compute.RUNTIME]
    assert results[0].runtime == used[0] and results[0].outcome == "supported"
    for result, lane in zip(results[1:4], (3, 2, 0)):
        assert result.outcome == "wrong" and result.runtime == used[0]
        assert f"word {lane}" in result.detail
    for result in results[4:]:
        assert result.outcome == "supported" and result.linked == used[0]
        assert not result.runtime and "native conditional writes" in result.unrun


def test_es_comparisons_are_isolated_from_the_next_probe_and_the_link_pass(monkeypatch):
    pytest.importorskip("moderngl")
    from tests.coverage.test_linking import _context

    if not _context("opengles"):
        pytest.skip("EGL cannot make an OpenGL ES context here")
    minus_one = SOURCE.replace("iin[i] + 1", "-1")
    probes = [
        _probe(direction="input"),
        _probe(minus_one, minus_one.replace("-1;", "-2;")),
        _probe(SOURCE, SOURCE.replace(WRITE, WRITE + " iin[i] = 42;")),
        _probe(SOURCE, SOURCE.replace(WRITE, WRITE + " if (i == 0u) outp[64] = 42;")),
        _probe(SOURCE.replace(WRITE, "if (i != 63u) " + WRITE)),
        _probe(),
    ]
    results, used = execution.run(probes, gles_compute.RUNTIME, workers=1)
    assert used == [gles_compute.RUNTIME]
    first, wrong, changed, overflow, invalid, last = results
    for result in (first, last):
        assert (
            result.outcome == "supported" and result.runtime == result.linked == used[0]
        )
    assert (
        wrong.outcome == "wrong"
        and execution.failure(wrong.detail) == execution.DIVERGED
    )
    assert "4294967294" in wrong.detail and "4294967295" in wrong.detail
    for result in (changed, overflow):
        assert result.outcome == "wrong" and result.runtime == used[0]
        assert "outside its output buffer" in result.detail
    assert (
        invalid.outcome == "supported"
        and not invalid.runtime
        and invalid.linked == used[0]
    )
    assert "native probe" in invalid.unrun
    monkeypatch.setattr(linking, "_link_all", lambda *_: pytest.fail("linked twice"))
    assert linking.run(results) == (results, used, [])
    for direction in ("input", "output"):
        data = report.build(
            [replace(wrong, direction=direction)], ["gles"], [direction], execute=True
        )
        [bug] = [a for a in issues.plan(data, []) if a.key.startswith("wrong/")]
        assert bug.key.startswith(f"wrong/gles/{direction}/")
        assert f"--direction {direction} --feature addition --execute" in bug.body


@pytest.mark.parametrize(
    "kind,partial,last",
    [
        ("vec3", "outp[i].xy = vec2(iin[i]);", "outp[i].z = 2.0;"),
        ("ivec3", "outp[i].xy = ivec2(iin[i]);", "outp[i].z = 2;"),
        ("uvec4", "outp[i].xyz = uvec3(iin[i]);", "outp[i].w = 2u;"),
        ("mat2", "outp[i][0] = vec2(iin[i]);", "outp[i][1] = vec2(2.0);"),
        ("mat2x3", "outp[i][0] = vec3(iin[i]);", "outp[i][1] = vec3(2.0);"),
        (
            "layout(row_major) mat2x3",
            "outp[i][0] = vec3(iin[i]);",
            "outp[i][1] = vec3(2.0);",
        ),
    ],
)
def test_readback_requires_each_component_but_not_std430_padding(kind, partial, last):
    pytest.importorskip("moderngl")
    from tests.coverage.test_linking import _context

    if not _context("opengles"):
        pytest.skip("EGL cannot make an OpenGL ES context here")
    header = SOURCE.replace("int outp[]", f"{kind} outp[]")
    short = header.replace(WRITE, partial)
    full = header.replace(WRITE, f"{partial} {last}")
    cases = [_probe(full, full), _probe(short, short), _probe(full, short)]
    (valid, invalid, wrong), used = execution.run(
        cases, gles_compute.RUNTIME, workers=1
    )
    assert used == [gles_compute.RUNTIME]
    assert valid.runtime == used[0] and valid.outcome == "supported"
    assert not invalid.runtime and "leaves output lanes unwritten" in invalid.unrun
    assert wrong.outcome == "wrong" and execution.DIVERGED in wrong.detail
