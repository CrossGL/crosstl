"""A single invocation per workgroup can observe both sides of a shared atomic."""

import os
import re
from dataclasses import replace

import pytest

from tools.coverage import (
    execution,
    gles_from_opencl,
    gles_opencl_atomics,
    opencl_from_gles,
    pairs,
    probes,
)
from tools.coverage.model import DirectCompute, Feature, Result

ROUTES = (("gles", "opencl"), ("opencl", "gles"))


def _features(source, target):
    for name, group in gles_opencl_atomics.CELLS.items():
        feature = Feature(source, "compute", name, None, group=group)
        yield feature, replace(feature, language=target)


@pytest.mark.parametrize("source,target", ROUTES)
def test_single_invocation_cell_shape_and_exact_reference(source, target):
    host = execution.DIRECT_PAIRS[source, target]
    for feature, partner in _features(source, target):
        assert host.matches(feature, partner)
        assert not host.matches(feature, replace(partner, category="function"))
        assert not host.matches(feature, replace(partner, group="OpAtomicIAdd"))
        native = probes.build(feature, source).source
        row = Result(
            feature,
            "pair",
            "supported",
            direct=DirectCompute(feature, native),
            sources=(native, "target"),
            into=target,
        )
        assert host.accepts(row)
        assert not host.accepts(
            replace(row, sources=(native.replace("iin[i]", "iin[0]"), "target"))
        )
        values, expected = gles_opencl_atomics.cell_samples(feature.name)
        assert min(values) < 0 and max(values) > 10 and set(values & 3) == set(range(4))
        assert len(values) == len(expected) == 64
        words = expected.tolist()

        def valid():
            if source == "opencl":
                return gles_from_opencl._expected(feature, words)
            return not opencl_from_gles._unverified(
                row, {"version": "ES", "words": words}
            )

        assert valid()
        for i in range(64):
            words[i] ^= 1
            assert not valid()
            words[i] ^= 1


def test_the_only_permitted_address_is_the_initialized_local_cell():
    body = "    cell = b0[i];\n    int a = atomic_add(&cell, 5);\n    b1[i] = (float)a;\n}\n"
    assert gles_opencl_atomics.cell_body(body)
    for bad in (
        body.replace("    cell = b0[i];\n", ""),
        body.replace("&cell", "&b0[i]"),
        body.replace("&cell", "&cell + 1"),
        body.replace("b1[i]", "b1[i + 1]"),
    ):
        assert not gles_opencl_atomics.cell_body(bad)
    es = "shared int probe_cell;\nuint i = gl_GlobalInvocationID.x;\n    probe_cell = iin[i];\n"
    assert gles_opencl_atomics.cell_resources(es) is not None
    assert gles_opencl_atomics.cell_resources(es + "shared int cell;") is None
    assert gles_opencl_atomics.cell_resources(es.replace("iin[i]", "iin[0]")) is None


def _altered(row):
    native, translated = row.sources
    es = row.into == "gles"
    cell = "probe_cell" if es else "cell"
    output = "outp[i]" if es else "b1[i]"
    line = next(s for s in translated.splitlines() if output + " =" in s)
    for dropped in ("a", cell):
        changed = re.sub(rf"\b{dropped}\b", "0", line)
        assert changed != line
        yield replace(row, sources=(native, translated.replace(line, changed)))
    yield replace(row, sources=(native, translated.replace(line, "")))
    # The value computes correctly, but the input is also changed.
    write = "iin[i] = 0;" if es else "b0[i] = 0;"
    yield replace(
        row, sources=(native, translated.replace(line, line + "\n    " + write))
    )
    yield replace(
        row, sources=(native, translated.replace(output, output.replace("i", "0")))
    )
    old, new = (
        ("local_size_x = 1", "local_size_x = 2") if es else ("(1, 1, 1)", "(2, 1, 1)")
    )
    assert old in translated
    yield replace(row, sources=(native, translated.replace(old, new)))


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PoCL and llvmpipe"
)
def test_both_directions_observe_the_return_and_final_shared_value():
    rows = []
    for source, target in ROUTES:
        for feature, partner in _features(source, target):
            row = pairs.run_pair(feature, source, target, partner)
            assert execution.executable(row), row
            rows.extend((row, *_altered(row)))
    # The second atomic in a min/max pair must return the first update.
    for row in rows[::7]:
        if row.feature.name != "atomic-min-max":
            continue
        native, translated = row.sources
        line = next(s for s in translated.splitlines() if "[i] = " in s)
        changed = re.sub(r"\bb\b", "0", line)
        assert changed != line
        rows.append(replace(row, sources=(native, translated.replace(line, changed))))
    checked, used = execution.run(rows, ",".join(gles_from_opencl.DEVICES))
    assert set(used) == set(gles_from_opencl.DEVICES)
    assert len(checked) == 8 * 7 + 2
    assert all(r.runtime and r.outcome == "wrong" for r in checked[-2:])
    for i in range(0, len(checked) - 2, 7):
        ok, returned, updated, missing, input_write, alias, race = checked[i : i + 7]
        assert ok.runtime and ok.outcome == "supported", ok
        for bad in (returned, updated, missing, input_write):
            assert bad.runtime == ok.runtime and bad.outcome == "wrong", bad
        assert execution._BROKEN["memory-corruption"] in input_write.detail
        for unsafe in (alias, race):
            assert not unsafe.runtime and "unverified" in unsafe.unrun, unsafe
