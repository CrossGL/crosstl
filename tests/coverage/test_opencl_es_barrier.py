"""Only a fully synchronized, one-workgroup publication can be read back."""

import os
from dataclasses import replace

import pytest

from tools.coverage import execution, gles_from_opencl
from tools.coverage import opencl_es_barrier as barrier
from tools.coverage import opencl_from_gles, pairs, probes
from tools.coverage.model import PAIR, VOID, DirectCompute, Result, Signature


def _source():
    return probes.build(barrier.SOURCE, "gles").source


def test_requires_the_live_es_publication_and_single_opencl_fence_argument():
    native = _source()
    feature, partner = barrier.SOURCE, barrier.PARTNER
    assert opencl_from_gles.matches(feature, partner)
    # The one-lane OpenCL source writes a constant after its barrier.
    assert not gles_from_opencl.matches(partner, feature)
    for other in (
        replace(partner, name="work_group_barrier"),
        replace(partner, signature=Signature(VOID, ())),
        replace(partner, counterpart=None),
    ):
        assert not opencl_from_gles.matches(feature, other)
    for other in (
        replace(feature, stage="fragment"),
        replace(feature, crossgl=""),
        replace(feature, extension="other"),
    ):
        assert not opencl_from_gles.matches(other, partner)
    row = Result(
        feature,
        PAIR,
        "supported",
        into="opencl",
        sources=(native, "other"),
        direct=DirectCompute(feature, native),
    )
    assert opencl_from_gles.accepts(row)
    assert not opencl_from_gles.accepts(replace(row, direct=None))
    assert not opencl_from_gles.accepts(
        replace(row, sources=(native.replace("32u", "12u"), "other"))
    )
    assert barrier.bounded(native, native=True)
    for before, after in (
        ("local_size_x = 64", "local_size_x = 1"),
        ("binding = 0", "binding = 1"),
        ("uin[i + 0u]", "uin[i + 1u]"),
        ("i == 32u", "i <= 32u"),
        ("i == 32u", "i == 64u"),
        ("barrier();", ""),
        ("barrier();", "if (i != 0u) barrier();"),
        ("tile = value", "tile += value"),
        ("outp[i]", "outp[0]"),
    ):
        assert before in native
        assert not barrier.bounded(native.replace(before, after), native=True)


def test_all_64_tagged_words_depend_on_the_only_publisher():
    (data,), initial, expected = barrier.samples("barrier")
    assert data.dtype == expected.dtype == initial.dtype == "uint32"
    assert len(expected) == len(data) == len(set(expected)) == 64
    assert len(initial) > 64 and not set(initial).intersection(expected)
    assert set(data) == set(range(16))
    published = (32 * 16 + int(data[32])) ^ 1
    for i, word in enumerate(data):
        assert expected[i] == ((i << 4) | int(word)) ^ published
    assert expected[32] == 1


def _controls(row):
    native, translated = row.sources
    assert barrier.bounded(translated, native=False)
    yield row, ""
    # None of these modified kernels can race. A shifted store can touch
    # only the first word of the allocated output guard.
    for before, after, reason in (
        ("i == 32u", "i == 63u", "Word 0:"),
        ("value ^ 1u", "value ^ 0u", "Word 0:"),
        ("(tile ^ value)", "value", "Word 0:"),
        ("(tile ^ value)", "tile", "Word 0:"),
        ("    b1[i] = (tile ^ value);\n", "", "Word 0:"),
        ("b1[i]", "b1[i + 1u]", execution._BROKEN["memory-corruption"]),
        (
            "(tile ^ value);",
            "(tile ^ value);\n    b0[i] = 0u;",
            execution._BROKEN["memory-corruption"],
        ),
    ):
        changed = translated.replace(before, after)
        assert changed != translated and barrier.bounded(changed, native=False)
        yield replace(row, sources=(native, changed)), reason
    # Safety must be checked before the PoCL worker starts a launch.
    for before, after in (
        ("size(64,", "size(32,"),
        ("get_global_id(0)", "get_global_id(1)"),
        ("__local", "__private"),
        ("i == 32u", "i != 32u"),
        ("i == 32u", "i == 64u"),
        ("CLK_LOCAL_MEM_FENCE | ", ""),
        ("    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);\n", ""),
        ("barrier(", "if (i == 32u) barrier("),
        ("b1[i]", "b1[0]"),
    ):
        changed = translated.replace(before, after)
        assert changed != translated and not barrier.bounded(changed, native=False)
        yield replace(row, sources=(native, changed)), "unverified OpenCL"
    # Identical wrong publishers on both devices cannot validate each other.
    changed = native.replace("i == 32u", "i == 31u")
    yield (
        replace(
            row,
            sources=(changed, translated.replace("i == 32u", "i == 31u")),
            direct=replace(row.direct, source=changed),
        ),
        "native probe diverged",
    )


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PoCL and llvmpipe"
)
def test_lane_32_publishes_its_value_in_one_complete_workgroup():
    row = pairs.run_pair(barrier.SOURCE, "gles", "opencl", barrier.PARTNER)
    assert execution.executable(row) and row.sources[0] == _source(), row
    cases = list(_controls(row))
    results, used = execution.run(
        [r for r, _ in cases], ",".join(opencl_from_gles.DEVICES)
    )
    assert len(results) == len(cases) and set(used) == set(opencl_from_gles.DEVICES)
    for (sent, expected), result in zip(cases, results):
        assert result.sources == sent.sources
        if expected in ("unverified OpenCL", "native probe diverged"):
            assert not result.runtime and expected in result.unrun, result
        else:
            assert result.runtime == opencl_from_gles.RUNTIME
            assert result.outcome == ("wrong" if expected else "supported"), result
            assert expected in result.detail
