"""Only synchronized GLSL ES workgroups can earn a barrier readback."""

from dataclasses import replace

import pytest

from tests.coverage.test_gles_images import _run
from tools.coverage import execution, gles_compute, gles_shared, runner
from tools.coverage.model import Result


def _row(direction="input"):
    feature = gles_shared.BARRIER
    probe = runner._row_probe(feature, "gles")
    if direction == "input":
        cgl = runner.translate(
            probe.source, probe.suffix, "cgl", runner.INPUT_BACKENDS["gles"]
        )
    else:
        cgl = runner._row_probe(feature, "crossgl").source
    translated = runner.translate(cgl, ".cgl", "gles", "cgl")
    return Result(feature, direction, "supported", sources=(probe.source, translated))


def test_only_the_direct_one_workgroup_exchange_runs(monkeypatch):
    row = _row()
    native, target = row.sources
    assert execution.executable(row)
    assert all(gles_shared.barrier_schedule(s) for s in row.sources)
    for changes in (
        dict(into="opencl"),
        dict(reference="glsl"),
        dict(direction="pair"),
    ):
        assert not gles_compute.accepts(replace(row, **changes))
    for changes in (
        dict(language="glsl"),
        dict(stage="fragment"),
        dict(category="compute"),
        dict(group=""),
        dict(target="vulkan"),
        dict(signature=None),
    ):
        assert not gles_compute.accepts(
            replace(row, feature=replace(row.feature, **changes))
        )
    for before, after in (
        ("local_size_x = 64", "local_size_x = 32"),
        ("binding = 1", "binding = 2"),
        ("uint outp", "float outp"),
        ("== 32u", "== 64u"),
        ("== 32u", "!= 32u"),
        ("barrier();", "if (i != 1u) barrier();"),
        ("barrier();", "barrier(); tile = 5u;"),
        ("shared uint", "#define barrier()\nshared uint"),
        ("outp[i]", "outp[i+256u]"),
        ("uin[i + 0u]", "uin[i + 1u]"),
    ):
        changed = native.replace(before, after)
        assert native != changed and gles_shared.barrier_schedule(changed) is None
        assert not execution.executable(replace(row, sources=(changed, target)))
    monkeypatch.setattr(execution, "THREADS", 32)
    assert not execution.executable(row)


def test_untagged_or_ambiguous_worker_replies_cannot_claim_a_lost_barrier():
    row = replace(_row(), linked=gles_compute.RUNTIME)
    native, target = row.sources
    missing = replace(row, sources=(native, target.replace("barrier();", "")))
    assert gles_shared.barrier_schedule(missing.sources[1]) is False
    withheld = {"native_verified": True, "withheld": execution.LOST_BARRIER}
    for result, reply in (
        (row, withheld),
        (missing, {"matched": True}),
        (missing, {"wrong": "mismatch"}),
        (missing, {"withheld": execution.LOST_BARRIER}),
        (missing, withheld | {"native_verified": 1}),
        (missing, withheld | {"matched": True}),
        (missing, withheld | {"unrun": "timeout"}),
        (replace(missing, linked="opengl-llvmpipe"), withheld),
        (replace(missing, sources=missing.sources[::-1]), withheld),
    ):
        actual = gles_compute.judge(result, reply)
        assert (
            not actual.runtime and actual.outcome == "supported" and not actual.detail
        )


def test_native_and_translation_use_two_different_payloads_in_one_group():
    np = pytest.importorskip("numpy")
    cases = list(gles_shared._cases("barrier"))
    assert len(cases) == 2
    assert cases[0][0][32] != cases[1][0][32]
    for data, expected, groups, _ in cases:
        assert groups == 1 and expected.dtype == np.uint32
        published = 32 * 16 + int(data[32])
        assert expected.tolist() == [
            (i * 16 + int(data[i])) ^ published ^ 1 for i in range(64)
        ]


def test_an_unsafe_shared_read_is_never_dispatched(monkeypatch):
    moderngl = pytest.importorskip("moderngl")
    native, target = _row().sources
    submitted = []

    def compare(*sources):
        return gles_shared.compare(sources, ["uin"], "barrier")

    monkeypatch.setattr(moderngl, "get_context", object)
    monkeypatch.setattr(
        gles_shared, "_difference", lambda ctx, text, name: submitted.append(text) or ""
    )
    assert compare(native.replace("barrier();", ""), target) == {
        "unrun": gles_shared.NO_BARRIER
    }
    assert not submitted
    weak = target.replace("barrier();", "memoryBarrierShared();")
    assert compare(native, weak) == {
        "native_verified": True,
        "withheld": execution.LOST_BARRIER,
    }
    assert submitted == [native]
    submitted.clear()
    assert "unrun" in compare(native, target.replace("== 32u", "== 64u"))
    assert submitted == [native]


@pytest.mark.parametrize("direction", ["input", "output"])
def test_the_publisher_and_guards_must_match_before_comparing_the_translation(
    direction,
):
    row = _row(direction)
    native, target = row.sources

    def changed(before, after, *, reference=False):
        source = native if reference else target
        assert before in source
        bad = source.replace(before, after)
        return replace(row, sources=(bad, target) if reference else (native, bad))

    cases = [
        row,
        changed("== 32u", "== 63u"),
        changed("^ 1u", "^ 0u"),
        changed("outp[i]", "outp[i+1u]"),
        changed("barrier();", ""),
        changed("barrier();", "memoryBarrierShared();"),
        changed("== 32u", "== 2u", reference=True),
        changed("outp[i]", "outp[i+1u]", reference=True),
        changed("barrier();", "", reference=True),
        changed("16u", "8u"),
    ]
    results = _run(cases)
    assert all(r.linked == gles_compute.RUNTIME for r in results)
    ok, lane, tag, guard, lost, weak, bad, corrupted, unsafe, unknown = results
    assert ok.outcome == "supported" and ok.runtime == gles_compute.RUNTIME
    for r in (lane, tag, guard):
        assert r.outcome == "wrong" and r.runtime == gles_compute.RUNTIME
    assert all(gles_shared.WORD_MISMATCH in r.detail for r in (lane, tag))
    assert "outside" in guard.detail
    for r in (lost, weak):
        assert (
            r.outcome == "wrong"
            and not r.runtime
            and execution.LOST_BARRIER in r.detail
        )
    for r in (bad, corrupted, unsafe, unknown):
        assert r.outcome == "supported" and not r.runtime
    assert gles_shared.WORD_MISMATCH in bad.unrun
    assert "outside" in corrupted.unrun
    assert gles_shared.NO_BARRIER in unsafe.unrun
    assert "different dispatch" in unknown.unrun
