"""A Metal vertex row needs the original vertex function and an independent image."""

import struct
from dataclasses import replace

import pytest

from tests.conformance.native import DriverRejected
from tools.coverage import execution
from tools.coverage import metal_draws as draws
from tools.coverage import probes, runner, validators
from tools.coverage.model import Feature, Result

_VERTEX = Feature(
    "metal", "stage", "vertex", None, group="ExecutionModel.Vertex", stage="vertex"
)
_INDEX = Feature(
    "metal",
    "graphics",
    "vertex-index",
    None,
    group="BuiltIn.VertexIndex",
    stage="vertex",
)
_NAMES = (
    "vertex",
    "vertex-index",
    "instance-index",
    "base-vertex",
    "base-instance",
    "point-size",
    "clip-distance",
    "invariant-position",
)


def _feature(name):
    if name == "vertex":
        return _VERTEX
    return replace(_INDEX, name=name, group=draws._GROUPS[name])


def _row(feature=_INDEX):
    accepted = validators.Verdict(True)
    return runner._with_sources(
        Result(feature, "input", "supported"),
        probes.build(feature, "metal").source,
        "translated",
        accepted,
        accepted,
    )


@pytest.mark.parametrize("name", _NAMES)
@pytest.mark.parametrize("direction", ("input", "output"))
def test_only_the_two_checked_sources_reach_the_host(name, direction, monkeypatch):
    seen = []

    def validated(language, source, stage, *args):
        assert (language, stage) == ("metal", "vertex")
        seen.append(source)
        return validators.Verdict(True)

    monkeypatch.setattr(validators, "available", lambda lang, *args: lang == "metal")
    monkeypatch.setattr(runner, "_validated", validated)
    monkeypatch.setattr(validators, "air", lambda source: "")
    feature = _feature(name)
    run = runner.run_input if direction == "input" else runner.run_output
    result = run(feature, "metal")
    assert result.outcome == "supported", result.detail
    assert len(seen) == 2 and result.sources == tuple(seen)
    assert seen[0] == probes.build(feature, "metal").source
    assert (" probe(" if direction == "input" else " vertex_main(") in seen[1]
    assert execution.executable(result)
    assert runner._runs(feature, "metal")


def test_no_draw_credit_for_a_different_probe_or_incomplete_pair():
    row = _row()
    yes, no = validators.Verdict(True), validators.Verdict(False)
    for native, translated in ((None, yes), (no, yes), (yes, no)):
        checked = runner._with_sources(
            replace(row, sources=()), *row.sources, native, translated
        )
        assert (
            not checked.sources and checked.unrun and not execution.executable(checked)
        )
    for other in (
        replace(row, direction="pair"),
        replace(row, reference="metal"),
        replace(row, into="metal"),
        replace(row, partner_target="other"),
        *(
            replace(row, feature=replace(row.feature, **change))
            for change in (
                {"language": "glsl"},
                {"category": "function"},
                {"group": "BuiltIn.BaseVertex"},
                {"name": "other"},
                {"target": "other"},
                {"stage": "fragment"},
            )
        ),
    ):
        assert not draws.accepts(other)
    for other in (replace(row, outcome="wrong"), replace(row, sources=())):
        assert not execution.executable(other)


@pytest.mark.parametrize(
    "name,ids",
    [
        ("vertex-index", ((6, 2, 4), (6, 8, 5))),
        ("instance-index", ((5, 5, 5), (2, 2, 2))),
        ("base-vertex", ((2, 2, 2), (5, 5, 5))),
        ("base-instance", ((5, 5, 5), (2, 2, 2))),
        ("vertex", ((0, 0, 0), (0, 0, 0))),
    ],
)
def test_two_index_buffers_start_at_the_same_pixel_corners(name, ids):
    for case, offsets in zip(draws._DRAWS, ids, strict=True):
        vertices = case.vertices(name)
        positions = []
        for index, offset in zip(case.indices, offsets, strict=True):
            x, y, z, w = struct.unpack_from(
                "<4f", vertices, 16 * (case.base_vertex + index)
            )
            positions.append((4 + 4 * (2 * x + offset) / (2 * w), 4 - 4 * y / w, z / w))
        assert positions == [(1, 1, 0.5), (7, 1, 0.5), (1, 6, 0.5)]


def test_readback_masks_include_the_disjoint_instance_and_check_homogeneous_scale():
    first, second = draws._DRAWS

    def mask(case, name):
        image = case.expected(name)
        color = b"\xff\xff\xff\xff" if case == first else b"\xff\x00\xff\xff"
        pixels = tuple(struct.iter_unpack("4s", image))
        assert len(pixels) == 64 and set(pixels) == {(color,), (bytes(4),)}
        return tuple(
            sum(
                1 << i for i, (pixel,) in enumerate(pixels[y : y + 8]) if pixel == color
            )
            for y in range(0, 64, 8)
        )

    for case in (first, second):
        for name in (
            "vertex",
            "vertex-index",
            "base-vertex",
            "base-instance",
            "invariant-position",
        ):
            assert mask(case, name) == (0, 62, 30, 14, 6, 2, 0, 0)
        assert mask(case, "clip-distance") == (0, 48, 16, 0, 0, 0, 0, 0)
        assert mask(case, "point-size") == (195, 195, 0, 0, 0, 3, 3, 0)
    assert mask(first, "instance-index") == (0, 254, 126, 62, 30, 10, 0, 0)
    assert mask(second, "instance-index") == (0, 126, 62, 30, 14, 6, 0, 0)


def test_replacing_either_checked_program_or_the_draw_invalidates_the_verdict():
    row = replace(_row(), runtime=draws.RUNTIME)
    native, generated = row.sources
    for changed in (
        replace(row, sources=(native + " ", generated)),
        replace(row, sources=(native, generated + " ")),
        replace(row, feature=_VERTEX),
        replace(row, direction="output"),
        replace(row, metal_draw=None),
    ):
        assert not execution.executable(changed)
        checked, devices = execution.run([changed], draws.RUNTIME)
        assert not devices and not checked[0].runtime and checked[0].unrun


def test_guard_rows_are_separate_from_pitch_padding():
    pitch = draws._PITCH
    data = (
        draws._GUARD
        + b"".join(bytes([i]) * 32 + bytes(pitch - 32) for i in range(8))
        + draws._GUARD
    )
    assert draws._pixels(data) == b"".join(bytes([i]) * 32 for i in range(8))
    for broken in (data[:-1], b"x" + data[1:], data[:-1] + b"x"):
        with pytest.raises(RuntimeError, match="guard"):
            draws._pixels(broken)


@pytest.mark.parametrize("direction", ("input", "output"))
def test_wrong_native_or_translation_never_passes(direction):
    row = replace(_row(), direction=direction)

    def render(source, entry, name):
        assert entry == (
            "vertex_main"
            if source == "translated" and direction == "output"
            else "probe"
        )
        assert name == "vertex-index"
        return [case.expected(name) for case in draws._DRAWS]

    assert draws._compare(row, render).runtime == draws.RUNTIME
    for fail_native in (True, False):
        for error in ("blank", "short", "reject"):

            def faulty(source, entry, name):
                images = render(source, entry, name)
                if fail_native or source == "translated":
                    if error == "reject":
                        raise DriverRejected("driver error")
                    images[1] = bytes(256) if error == "blank" else b""
                return images

            checked = draws._compare(row, faulty)
            if fail_native:
                assert (
                    checked.outcome == "supported"
                    and not checked.runtime
                    and checked.unrun
                )
            else:
                assert checked.outcome == "wrong" and checked.runtime == draws.RUNTIME
                assert execution.found(checked.detail)


def test_vertex_and_compute_verdicts_cannot_substitute_for_each_other(monkeypatch):
    stale = replace(
        _row(),
        runtime=draws.RUNTIME,
        withheld="old",
        runtime_failures={draws.RUNTIME: "timeout"},
    )

    def no_device(items):
        for index, row in items:
            assert not row.runtime and not row.withheld and not row.runtime_failures
            yield index, replace(row, unrun="no device")

    monkeypatch.setattr(draws, "run", no_device)
    for selection in ("available", draws.RUNTIME):
        rows, devices = execution.run([stale, replace(stale, sources=())], selection)
        assert not devices and all(
            not r.runtime and r.unrun and not r.runtime_failures for r in rows
        )
        compute = replace(stale, feature=replace(stale.feature, stage="compute"))
        assert execution.idle([compute, *rows]) == ["metal"]
    expired, devices = execution.run(
        [
            replace(stale, feature=replace(stale.feature, group="changed")),
            replace(stale, sources=("", stale.sources[1])),
        ],
        draws.RUNTIME,
    )
    assert not devices
    assert all(
        r.unrun and not r.runtime and not execution.executable(r) for r in expired
    )
    rows, devices = execution.run([stale], "vulkan-lavapipe")
    assert not devices and not rows[0].runtime and rows[0].unrun == draws.NOT_SELECTED
    assert not execution.idle(rows, runtimes="vulkan-lavapipe")


def test_vertex_draws_match_the_native_image_and_catch_a_changed_scale():
    metal = pytest.importorskip("Metal")
    if metal.MTLCreateSystemDefaultDevice() is None or not validators.available(
        "metal"
    ):
        pytest.skip("requires a Metal device and the Metal compiler")
    rows = [
        run(_feature(name), "metal")
        for name in _NAMES
        for run in (runner.run_input, runner.run_output)
    ]
    for row in rows:
        assert execution.executable(row), (row.feature.key, row.direction, row.detail)
    original = rows[1]
    source, translated = original.sources
    faulty = translated.replace("* 2.0", "* 1.0")
    assert faulty != translated
    native = runner._validated("metal", source, "vertex")
    damaged = runner._validated("metal", faulty, "vertex")
    assert native.accepted and damaged.accepted
    rows.append(runner._with_sources(original, source, faulty, native, damaged))
    rows.append(replace(original, sources=(source + "\n", translated)))
    results, devices = execution.run(rows, draws.RUNTIME)
    assert devices == [draws.RUNTIME]
    for row in results[:-2]:
        assert row.outcome == "supported" and row.runtime == draws.RUNTIME, (
            row.feature.key,
            row.direction,
            row.detail,
            row.unrun,
        )
    wrong, expired = results[-2:]
    assert (
        wrong.outcome == "wrong"
        and execution.found(wrong.detail)
        and "pixel" in wrong.detail
    )
    assert not expired.runtime and "probe changed" in expired.unrun
