"""Direct GLSL ES row probes exchange values between two invocations."""

from dataclasses import replace

import pytest

from tests.coverage.test_gles_images import _run
from tools.coverage import execution, gles_compute, gles_shared, probes, runner
from tools.coverage.model import Feature, Result


def _row(name, direction="input"):
    feature = Feature("gles", "compute", name, None)
    native = runner._row_probe(feature, "gles")
    if direction == "input":
        cgl = runner.translate(
            native.source, native.suffix, "cgl", runner.INPUT_BACKENDS["gles"]
        )
    else:
        cgl = runner._row_probe(feature, "crossgl").source
    translated = runner.translate(cgl, ".cgl", "gles", "cgl")
    return Result(feature, direction, "supported", sources=(native.source, translated))


@pytest.mark.parametrize("name", sorted(gles_shared.PROBES))
def test_only_direct_gles_compute_rows_use_the_two_lane_exchange(name):
    row = _row(name)
    assert execution.executable(row)
    for language in ("gles", "crossgl"):
        assert "local_size_x = 2" in runner._row_probe(row.feature, language).source
        assert "local_size_x = 1" in probes.build(row.feature, language).source
    for fields in (
        dict(language="glsl"),
        dict(target="vulkan"),
        dict(stage="fragment"),
        dict(category="resource"),
    ):
        changed = replace(row.feature, **fields)
        assert not gles_shared.accepts(changed)
    native = row.sources[0]
    assert not execution.executable(
        replace(row, sources=(probes.build(row.feature, "gles").source, native))
    )
    for before, after in (
        ("local_size_x = 2", "local_size_x = 1"),
        ("binding = 0", "binding = 4"),
        ("gl_LocalInvocationID.x", "gl_GlobalInvocationID.x"),
        ("tile[lane]", "tile[other]"),
        ("lane ^ 1u", "lane ^ 3u"),
        ("barrier();", ""),
        ("barrier();", "if (lane == 0u) barrier();"),
        ("void main()", "#define barrier()\nvoid main()"),
        ("outp[i]", "outp[i + 200u]"),
    ):
        bad = native.replace(before, after)
        assert bad != native and not execution.executable(
            replace(row, sources=(bad, native))
        )


def test_reject_missing_loop_fence_and_wrong_shared_extent_before_dispatch():
    row = _row("barrier-in-loop")
    native, translated = row.sources
    for bad in (
        translated.replace("barrier();", "", 1),
        "".join(translated.rsplit("barrier();", 1)),
        translated.replace("k < 3", "k < 2"),
        translated.replace("tile[2]", "tile[1]"),
    ):
        assert bad != translated and not gles_shared.safe(bad, row.feature.name)
    missing = replace(row, sources=(native, translated.replace("barrier();", "", 1)))
    ok, result = _run([row, missing])
    assert ok.runtime == gles_compute.RUNTIME
    assert result.linked == gles_compute.RUNTIME and not result.runtime
    assert "different dispatch" in result.unrun


def test_generated_rows_exchange_values_and_check_all_lanes_and_guards():
    cases = []
    for name in sorted(gles_shared.PROBES):
        for direction in ("input", "output"):
            row = _row(name, direction)
            native, translated = row.sources
            cases.append(row)
            for before, after in (
                ("tile[other]", "tile[lane]"),
                ("outp[i]", "outp[i+1u]"),
            ):
                bad = translated.replace(before, after)
                assert bad != translated and gles_shared.safe(bad, name)
                cases.append(replace(row, sources=(native, bad)))
            invalid = native.replace("lane ^ 1u", "lane ^ 0u")
            assert native != invalid
            cases.append(replace(row, sources=(invalid, translated)))
    results = _run(cases)
    assert len(results) == len(cases)
    for i in range(0, len(results), 4):
        ok, wrong, guard, invalid = results[i : i + 4]
        assert ok.outcome == "supported" and ok.runtime == gles_compute.RUNTIME, ok
        assert wrong.outcome == "wrong" and execution.DIVERGED in wrong.detail, wrong
        assert guard.outcome == "wrong" and "outside" in guard.detail, guard
        assert invalid.outcome == "supported" and not invalid.runtime
        assert "native shared probe failed the host check" in invalid.unrun
