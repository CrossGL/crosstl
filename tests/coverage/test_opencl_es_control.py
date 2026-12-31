"""Require both OpenCL loop hints in the compiled source and verify their observable results."""

import os
from dataclasses import replace

import pytest

from tools.coverage import execution
from tools.coverage import gles_from_opencl as host
from tools.coverage import opencl_from_gles, pairs, probes, validators
from tools.coverage.model import PAIR, DirectCompute, Result

CL = host.CONTROL
ES = replace(CL, language="gles")


def test_control_attribute_keeps_the_original_bound_loops_and_both_inputs():
    probe = probes.build(CL, "opencl")
    source = probe.source
    assert host.matches(CL, ES)
    assert not host.matches(replace(CL, stage="vertex"), ES)
    assert not host.matches(CL, replace(ES, group="OpLoopMerge"))
    assert not opencl_from_gles.matches(ES, CL)
    row = Result(
        CL,
        PAIR,
        "supported",
        sources=(source, "generated"),
        into="gles",
        direct=DirectCompute(CL, source),
    )
    assert host.accepts(row)
    assert not host.accepts(replace(row, storage_offset=1))
    assert not host.accepts(replace(row, direct=None))
    assert host._interface(source, CL.name) == (("fin", "iin"), "float")
    assert host._interface(source, CL.name, wide=True) is None
    for before, after in (
        ("#pragma unroll\n", ""),
        ("#pragma unroll 1", "#pragma unroll"),
        ("#pragma unroll 1", "#pragma unroll 1\n    #pragma unroll 1"),
        ("#pragma unroll 1", "#define k i\n    #pragma unroll 1"),
        ("k < 4", "k < 5"),
        ("j++", "j--"),
        ("iin[i]", "iin[i + 1u]"),
        ("fin[i]", "fin[0]"),
        ("__global int* iin", "__global float* iin"),
    ):
        assert before in source
        changed = source.replace(before, after)
        assert not host.accepts(replace(row, sources=(changed, "generated")))
        assert host._interface(changed, CL.name) is None


def test_control_attribute_covers_both_sides_and_the_exact_threshold():
    import numpy as np

    (f, k), initial = host._inputs(("fin", "iin"), CL.name)
    assert len(k) == len(f) == 64 and len(initial) > 64
    assert set(k & 7) == set(range(8)) and {-1, 0, 6, 7, 8} <= set(k)
    assert f.min() < 0 < f.max()
    words = []
    for x, n in zip(f, k):
        acc = sum(range(4))
        for _ in range(int(n) & 7):
            acc += 8
        if n > 7:
            acc += 128
        acc += -512 if n & 1 else 256
        words.append(acc + 2048 * float(x))
    bits = np.array(words, dtype=np.float32).view(np.uint32)
    assert len(set(bits)) == len(k) and host._expected(CL, bits)
    assert not host._expected(CL, bits[:-1])
    bits[-1] ^= 1
    assert not host._expected(CL, bits)


def _cases(row):
    native, out = row.sources
    store = next(line for line in out.splitlines() if "outp[i] = " in line)
    yield row, ""
    for before, after, expected in (
        ("k < 4", "k < 3", "Word 0:"),
        ("iin[i] & 7", "iin[i] & 3", "Word 4:"),
        ("iin[i] > 7", "iin[i] >= 7", "Word 23:"),
        ("iin[i] > 7", "uint(iin[i]) > 7u", "Word 0:"),
        ("iin[i] & 1", "iin[i] & 0", "Word 1:"),
        ("fin[i] * 2048.0", "0.0", "Word 0:"),
        (store, "", "Word 0:"),
        (store, store + " iin[i]++;", execution._BROKEN["memory-corruption"]),
        ("binding = 1", "binding = 3", execution.REBOUND),
        ("iin[i]", "iin[i + 1u]", "unverified"),
    ):
        assert before in out
        yield replace(row, sources=(native, out.replace(before, after))), expected
    # Identical mistakes in both programs do not establish a match.
    wrong = native.replace("iin[i] > 7", "iin[i] >= 7")
    assert wrong != native
    yield (
        replace(
            row,
            sources=(wrong, out.replace("iin[i] > 7", "iin[i] >= 7")),
            direct=replace(row.direct, source=wrong),
        ),
        "native probe diverged",
    )


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PoCL and llvmpipe"
)
def test_opencl_control_hints_preserve_loops_and_selections_on_mesa_es():
    source = probes.build(CL, "opencl")
    assert validators.validate(
        "opencl", source.source, "compute", source.entry
    ).accepted
    row = pairs.run_pair(CL, "opencl", "gles", ES)
    assert execution.executable(row) and row.sources[0] == source.source
    cases = list(_cases(row))
    results, used = execution.run([r for r, _ in cases], ",".join(host.DEVICES))
    assert len(results) == len(cases) and set(used) == set(host.DEVICES)
    for (sent, expected), result in zip(cases, results):
        assert result.sources == sent.sources
        if expected in ("unverified", "native probe diverged"):
            assert not result.runtime and expected in result.unrun, result
            if expected == "native probe diverged":
                assert "Word 23:" in result.unrun
        else:
            assert result.runtime == host.RUNTIME
            assert result.outcome == ("wrong" if expected else "supported"), result
            assert expected in result.detail
