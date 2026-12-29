"""The GLSL ES Vulkan profile needs Vulkan evidence, even beside a working ES context."""

from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import (
    execution,
    gles_compute,
    gles_vulkan,
    linking,
    lowering,
    report,
    runner,
    validators,
)
from tools.coverage.model import DIRECTIONS, Feature, Result
from tools.coverage.storage_probes import buffer_probe

_NAMES = ("push-constant", "push-constant-offset", "descriptor-set")
_VULKAN = "vulkan-lavapipe"
_ES = gles_compute.RUNTIME
_TOOLS = {"spirv-dis", "spirv-as", "spirv-val", "glslangValidator"}


def _feature(name):
    return Feature("gles", "resource", name, None, target="vulkan")


def _row(name="push-constant"):
    return Result(
        _feature(name), "input", "supported", sources=("float fin[];", "other")
    )


@pytest.mark.parametrize("name", _NAMES)
def test_exact_64_word_reference_only_for_the_vulkan_profile(name):
    result = _row(name)
    assert execution.executable(result)
    assert not gles_compute.accepts(result)
    assert not linking.linkable(result)
    assert not buffer_probe(result, via_spirv=False)
    probe = buffer_probe(result)
    assert probe.slots(False) == probe.slots(True) == (0, 1)
    assert probe.threads == probe.out_count == 64 and not probe.writable_inputs
    (data,) = probe.inputs()
    assert data[0] < 0 == data[32] < data[63]
    constants = np.frombuffer(execution.CONSTANTS, "<f4")
    first = 4 if name == "push-constant-offset" else 0
    bias = constants[first + 1] if name != "descriptor-set" else 0
    words = (data * constants[first] + bias).view(np.uint32)
    assert probe.check_native(words) == (True, {})
    assert not probe.check_native(words[:-1])[0]
    second, upload = probe.alternate(execution.CONSTANTS)
    changed = np.frombuffer(upload, "<f4")
    second_bias = changed[first + 1] if name != "descriptor-set" else 0
    second_words = (data * changed[first] + second_bias).view(np.uint32)
    assert second.check_native(second_words) == (True, {})
    assert not second.check_native(words)[0]
    words[-1] ^= 1
    assert not probe.check_native(words)[0]


@pytest.mark.parametrize(
    "change",
    [
        {"name": "specialization-constant"},
        {"category": "function"},
        {"stage": "fragment"},
        {"language": "webgl"},
        {"target": ""},
        {"extension": "GL_EXT_unsupported"},
    ],
)
def test_other_profiles_do_not_acquire_a_vulkan_fixture(change):
    row = _row()
    assert not buffer_probe(replace(row, feature=replace(row.feature, **change)))
    assert not buffer_probe(replace(row, direction="pair", into="hlsl"))
    assert not buffer_probe(replace(row, reference="glsl"))


def test_selectors_and_idle_checks_are_independent(monkeypatch):
    row = _row()
    monkeypatch.setattr(
        execution, "_pass", lambda *_: pytest.fail("unexpected Vulkan run")
    )
    monkeypatch.setattr(
        gles_compute, "run", lambda *_: pytest.fail("unexpected ES run")
    )
    assert execution.run([row], _ES) == ([row], [])
    assert execution.idle([row]) == ["gles (Vulkan)"]
    assert execution.idle([row], runtimes=_ES) == []
    monkeypatch.setattr(gles_compute, "accepts", lambda _: True)
    ordinary = replace(row, feature=replace(row.feature, target=""))
    ran = replace(row, runtime=_VULKAN)
    drawn = replace(ordinary, runtime=_ES)
    assert execution.idle([ordinary, ran]) == ["gles"]
    assert execution.idle([drawn, row]) == ["gles (Vulkan)"]
    assert not execution.idle([drawn, ran])
    assert not execution.comparison_tools([drawn, row])
    assert execution.comparison_tools([ran]) == _TOOLS
    assert not execution.comparison_tools([replace(row, runtime=_ES)])


def _vulkan():
    if not validators.available("spirv") or not lowering.can_lower("glsl"):
        pytest.skip("requires glslang and SPIR-V tools")
    from tests.conformance import runner as harness

    if not any(
        device.available
        for _, device in harness.select_runtimes(_VULKAN, ["spirv"])["spirv"]
    ):
        pytest.skip("requires Vulkan lavapipe")


@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize("name", _NAMES)
def test_original_es_probes_and_mutations_on_vulkan(direction, name):
    _vulkan()
    action = runner.run_input if direction == "input" else runner.run_output
    row = action(_feature(name), "gles")
    assert row.outcome == "supported", row.detail
    native, generated = row.sources
    changed = generated.replace("* scale", "* (scale + float(i == 63u))")
    bad_reference = native.replace("* pc.scale", "* (pc.scale + 1.0)").replace(
        "* scale", "* (scale + 1.0)"
    )
    if name == "descriptor-set":
        moved = generated.replace(
            "CROSSGL_BINDING(1, 3, 3)", "CROSSGL_BINDING(0, 3, 3)"
        )
    elif name == "push-constant-offset":
        moved = generated.replace("offset = 16", "offset = 8")
    else:
        moved = generated.replace("binding = 1", "binding = 2")
    assert moved != generated and changed != generated and bad_reference != native
    literal = "1.5" if name == "push-constant-offset" else "2.5"
    fixed = generated.replace("* scale", f"* {literal}")
    cases = [
        row,
        replace(row, sources=(native, fixed)),
        replace(row, sources=(native, changed)),
        replace(row, sources=(native, moved)),
        replace(row, sources=(bad_reference, generated)),
    ]
    (same, hardcoded, wrong, rebound, missing), used = execution.run(
        cases, _VULKAN, workers=1
    )
    assert used == [_VULKAN]
    assert same.outcome == "supported" and same.runtime == _VULKAN, same.unrun
    assert not same.linked
    assert hardcoded.outcome == "wrong" and execution.DIVERGED in hardcoded.detail
    assert hardcoded.runtime == wrong.runtime == rebound.runtime == _VULKAN
    assert wrong.outcome == rebound.outcome == "wrong"
    assert execution.DIVERGED in wrong.detail
    assert execution.REBOUND in rebound.detail and "not dispatched" in rebound.detail
    assert not missing.runtime and "its native probe diverged" in missing.unrun
    data = report.build([same], ["gles"], [direction], execute=True)
    assert set(data["validators"]) >= _TOOLS
    row = report.loads(report.dumps(data))["backends"][0]
    assert row["executions"] == {_VULKAN: 1} and row["linked"] == 0


@pytest.mark.parametrize("missing", ["primary", "alternate"])
@pytest.mark.parametrize("field", ["record", "readback", "partial"])
def test_both_constant_uploads_need_records_and_readbacks(missing, field):
    records = {
        name: {"case": name, "outcome": "preserved"}
        for name in ("primary", "alternate")
    }
    outputs = {name: np.arange(64, dtype=np.uint32) for name in records}
    if field == "partial":
        outputs[missing] = outputs[missing][:-1]
    else:
        (records if field == "record" else outputs).pop(missing)
    assert not gles_vulkan.combine(records.values(), outputs, {"primary": "alternate"})


def test_second_upload_failure_is_not_a_match():
    first = {"case": "primary", "outcome": "preserved"}
    second = {"case": "alternate", "outcome": "timeout"}
    [found] = gles_vulkan.combine([first, second], {}, {"primary": "alternate"})
    assert found == {**first, "outcome": "timeout"}


def test_shared_sampler_payloads_detect_an_image_exchange():
    from tests.conformance import glsl_resources

    probe = buffer_probe(_row("shared-sampler"))
    (coordinates,) = probe.inputs()
    assert np.min(coordinates) < 0 and np.max(coordinates) > 1
    x = np.floor((coordinates % 1) * 4).astype(int)
    assert set(x) == {0, 1, 2, 3}

    def texels(seed):
        record = {"dimension": "2D", "format": "rgba32f"}
        data = glsl_resources.texels(record, seed)
        return np.frombuffer(data, "<f4").reshape(4, 4, 4)[2, x]

    for current, seed in (
        (probe, 0),
        (probe.alternate(None)[0], gles_vulkan.SECOND_SEED),
    ):
        a, b = texels(seed), texels(seed + 1)
        actual = (a[:, 0] + b[:, 1]).view(np.uint32)
        swapped = (b[:, 0] + a[:, 1]).view(np.uint32)
        assert current.check_native(actual) == (True, {})
        assert current.check_native(swapped)[0] == (seed == 0)


def _swap_images(source):
    assert "binding = 3)" in source and "binding = 4)" in source
    return (
        source.replace("binding = 3)", "binding = 9)")
        .replace("binding = 4)", "binding = 3)")
        .replace("binding = 9)", "binding = 4)")
    )


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_shared_sampler_needs_two_images_and_both_payloads(direction):
    _vulkan()
    action = runner.run_input if direction == "input" else runner.run_output
    row = action(_feature("shared-sampler"), "gles")
    assert row.outcome == "supported", row.detail
    native, generated = row.sources
    assert not linking.linkable(row)
    sampler = 2 if direction == "output" else 5
    relocated = generated.replace(
        f"binding = {sampler}) uniform sampler ", "binding = 6) uniform sampler "
    )
    combined = generated.replace("#ifdef VULKAN", "#if 0")
    assert generated != relocated and generated != combined
    cases = [
        row,
        replace(row, sources=(native, _swap_images(generated))),
        replace(row, sources=(native, relocated)),
        replace(row, sources=(native, combined)),
        replace(row, sources=(_swap_images(native), generated)),
    ]
    (same, swapped, moved, joined, bad_native), used = execution.run(
        cases, _VULKAN, workers=1
    )
    assert used == [_VULKAN] and same.runtime == _VULKAN and same.outcome == "supported"
    assert swapped.outcome == "wrong" and execution.DIVERGED in swapped.detail
    for wrong in (moved, joined):
        assert wrong.outcome == "wrong" and execution.REBOUND in wrong.detail
    assert (
        not bad_native.runtime
        and "unexpected native shared-sampler" in bad_native.unrun
    )


@pytest.mark.parametrize(
    "name,default,override",
    [
        ("specialization-constant", (3, 0), (5, 0)),
        ("specialization-constant-bool", (-1, 0), (1, 0)),
        ("specialization-constant-expression", (7, 0), (11, 0)),
        ("specialization-constant-float", (1.5, 0), (-2.25, 0)),
        ("specialization-constant-in-helper", (3, 1), (5, 1)),
        ("specialization-constant-vector", (4, 0), (6, 0)),
        ("specialization-array-size", (4, 4), (6, 6)),
        ("specialization-workgroup-size", (1, 0), (4, 0)),
    ],
)
def test_specialization_needs_both_exact_readbacks(name, default, override):
    feature = Feature("gles", "compute", name, None, target="vulkan")
    row = replace(_row(), feature=feature)
    assert execution.executable(row) and not linking.linkable(row)
    assert not gles_compute.accepts(row)
    assert not buffer_probe(row, via_spirv=False)
    first = buffer_probe(row)
    second, upload = first.alternate(None)
    assert upload is None
    for probe, other, (scale, bias) in (
        (first, second, default),
        (second, first, override),
    ):
        values = probe.inputs()[0] * scale
        if bias:
            values += bias
        words = values.view(np.uint32)
        assert probe.check_native(words)[0]
        assert not other.check_native(words)[0]
        assert not probe.check_native(words[:-1])[0]
        words[-1] ^= 1
        assert not probe.check_native(words)[0]


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_vulkan_uses_the_module_default_and_a_real_override(direction):
    _vulkan()
    action = runner.run_input if direction == "input" else runner.run_output
    rows = {
        name: action(Feature("gles", "compute", name, None, target="vulkan"), "gles")
        for name in gles_vulkan.SPECIALIZATIONS
    }
    assert len(rows) == 8 and all(r.outcome == "supported" for r in rows.values())
    scalar = rows["specialization-constant"]
    native, generated = scalar.sources
    # Both mutants keep a working specification ID. Only the last invocation
    # of one dispatch diverges, so a check of either dispatch alone can pass.
    broken = [
        generated.replace(
            "float(scale)", f"float(scale) + float(i == 63u && scale == {value})"
        )
        for value in (3, 5)
    ]
    bad_native = native.replace("float(scale)", "float(scale == 3 ? 3 : 0)")
    moved = generated.replace("constant_id = 0", "constant_id = 1")
    tile = rows["specialization-array-size"]
    fixed = tile.sources[1].replace("tile[count]", "tile[6]")
    assert all(s != generated for s in [*broken, moved])
    assert bad_native != native and fixed != tile.sources[1]
    cases = [
        *rows.values(),
        *(replace(scalar, sources=(native, s)) for s in [*broken, moved]),
        replace(tile, sources=(tile.sources[0], fixed)),
        replace(scalar, sources=(bad_native, generated)),
    ]
    results, used = execution.run(cases, _VULKAN, workers=1)
    assert used == [_VULKAN]
    *same, default, override, relocated, fixed_size, missing = results
    for r in same:
        assert (
            r.runtime == _VULKAN and r.outcome == "supported" and not r.linked
        ), r.unrun
    for r in (default, override):
        assert r.outcome == "wrong" and execution.DIVERGED in r.detail
    for r in (relocated, fixed_size):
        assert r.outcome == "wrong" and execution.REBOUND in r.detail
    assert not missing.runtime and "unexpected native specialization" in missing.unrun


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_workgroup_size_is_observed_and_bound_to_x(direction):
    _vulkan()
    action = runner.run_input if direction == "input" else runner.run_output
    row = action(
        Feature("gles", "compute", gles_vulkan.GROUP_X, None, target="vulkan"), "gles"
    )
    native, generated = row.sources
    frozen = generated.replace("gl_WorkGroupSize.x", "1u")
    moved = generated.replace("local_size_x_id", "local_size_y_id")
    reference = native.replace("gl_WorkGroupSize.x", "1u")
    assert generated != frozen and generated != moved and reference != native
    (wrong, rebound, missing), used = execution.run(
        [
            replace(row, sources=(native, frozen)),
            replace(row, sources=(native, moved)),
            replace(row, sources=(reference, generated)),
        ],
        _VULKAN,
        workers=1,
    )
    assert used == [_VULKAN]
    assert wrong.outcome == "wrong" and execution.DIVERGED in wrong.detail
    assert rebound.outcome == "wrong" and execution.REBOUND in rebound.detail
    assert not missing.runtime and "unexpected native specialization" in missing.unrun


def test_declared_es_profile_does_not_require_a_compute_fixture(monkeypatch):
    feature = Feature(
        "gles", "function", "subpassLoad", None, stage="fragment", target="vulkan"
    )
    row = Result(feature, "input", "supported", sources=("native", "translated"))
    # A profile alone cannot supply a missing signature or a draw.
    assert not gles_vulkan.accepts(row)
    assert not execution.executable(row)
    assert execution.idle([row]) == []
    assert execution._label(row) == "gles (Vulkan)"
    assert execution._label(replace(row, into="rust")) == "gles to rust"
    assert not execution.comparison_tools([row])
    assert execution.comparison_tools([replace(row, runtime=_VULKAN)]) == _TOOLS

    # Model selection after the graphics host has checked the signature.
    # No native ES execution can clear the separate Vulkan requirement.
    monkeypatch.setattr(execution, "executable", lambda result: True)
    monkeypatch.setattr(
        gles_compute, "run", lambda *_: pytest.fail("unexpected direct ES run")
    )
    assert execution.run([row], _ES) == ([row], [])
    ordinary = replace(row, feature=replace(feature, target=""))
    measured = replace(ordinary, runtime=_ES)
    assert execution.idle([measured, row]) == ["gles (Vulkan)"]
    assert execution.idle([row], runtimes=_ES) == []
    assert execution.idle([row], runtimes=_VULKAN) == ["gles (Vulkan)"]
    assert execution.idle([ordinary, replace(row, runtime=_VULKAN)]) == ["gles"]
