"""Require complete transfers between global and local memory and observe their results."""

import os
from dataclasses import replace

import pytest

from tools.coverage import decorations, features, probes, runner, validators
from tools.coverage.features import opencl
from tools.coverage.model import OPENCL_EVENT_FUNCTIONS, VOID, Feature, Signature


def _feature(name):
    if name == "wait_group_events":
        signature = opencl._signature("void", "int, event_t *")
    else:
        extra = "size_t, " if name == "async_work_group_strided_copy" else ""
        signature = opencl._signature(
            "event_t",
            "__local float *, const __global float *, size_t, " + extra + "event_t",
        )
    return opencl.counterpart(
        Feature("opencl", "function", name, signature, "async-copy"), set()
    )


def _variants(feature):
    native = probes.build(feature, "opencl")
    crossgl = probes.build(feature, "crossgl")
    assert native.reads == crossgl.reads
    intermediate = runner.translate(native.source, ".cl", "cgl", "opencl")
    assert "workgroupBarrier()" in intermediate and "event_t" not in intermediate
    return (
        native.source,
        runner.translate(crossgl.source, ".cgl", "opencl", "cgl"),
        runner.translate(native.source, ".cl", "opencl", "opencl"),
        runner.translate(intermediate, ".cgl", "opencl", "cgl"),
    )


@pytest.mark.parametrize("name", sorted(OPENCL_EVENT_FUNCTIONS))
def test_transfers_wait_for_live_data_and_keep_the_selected_overload(name):
    feature = _feature(name)
    for lang in ("opencl", "crossgl"):
        assert name not in probes.build(feature, lang, baseline=True).source
        with pytest.raises(probes.ProbeError, match="overload"):
            probes.build(replace(feature, signature=Signature(VOID, ())), lang)
    native, output, direct, saved = _variants(feature)
    for code in native, output, direct:
        assert name + "(" in code
        assert "event_t done" in code and "wait_group_events(" in code
        assert not decorations.lost(feature, "opencl", code)
        for call in {name, "wait_group_events"}:
            mutant = code.replace(call + "(", "absent(") + f"\n// {call}("
            assert call in decorations.lost(feature, "opencl", mutant)
    assert not decorations.lost(feature, "opencl", saved, imported="opencl")
    assert "synchronization" in decorations.lost(
        feature, "opencl", saved.replace("barrier(", "absent("), imported="opencl"
    )
    if validators.available("opencl"):
        for check in runner.run_input, runner.run_output:
            result = check(feature, "opencl")
            assert result.outcome == "supported", result.detail


@pytest.mark.parametrize(
    "statement, reason",
    [
        ("async_work_group_copy(tile, fin, 3u);", "requires 4"),
        ("async_work_group_copy(outp, fin, 3u, 0);", "local and global"),
        ("async_work_group_copy(tile, &ids[i], 3u, 0);", "matching numeric"),
        ("async_work_group_copy(fin, tile, 3u, 0);", "writable destination"),
        ("async_work_group_copy(tile, fin, 3u, 2);", "event"),
        ("async_work_group_copy(tile, fin, 3.0, 0);", "integer scalar"),
        ("async_work_group_strided_copy(tile, fin, 3u, 0u, 0);", "zero stride"),
        ("wait_group_events(1);", "count and a list"),
        ("wait_group_events(1, &i);", "event_t list"),
        ("wait_group_events(1.0, &copied);", "integer scalar"),
        ("event_t invalid = 1;", "event"),
    ],
)
def test_invalid_event_and_address_uses_are_refused(statement, reason):
    source = f"""shader Probe {{
        readonly buffer float* fin;
        buffer float* outp;
        readonly buffer int* ids;
        shared float tile[3];
        compute {{ void main() {{ uint i = 0u; event_t copied = 0; {statement} }} }}
    }}"""
    with pytest.raises(runner.Refused, match=reason):
        runner.translate(source, ".cgl", "opencl", "cgl")


def test_explicit_null_event_and_user_defined_helper():
    source = """kernel void k(global int *buf) {
        local int scratch[4];
        event_t e = (event_t)0;
        e = async_work_group_copy(scratch, buf, 4, e);
        wait_group_events(1, &e);
        buf[0] = scratch[1];
    }"""
    direct = runner.translate(source, ".cl", "opencl", "opencl")
    assert "event_t e = " in direct and "async_work_group_copy(" in direct
    user = """void wait_group_events(int n, __global int* p) { p[0] = n; }
        __kernel void run(__global int* out) { wait_group_events(3, out); }"""
    code = runner.translate(user, ".cl", "opencl", "opencl")
    assert "cgl_wait_group_events(3, out)" in code and "barrier(" not in code


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"),
    reason="requires PyOpenCL, a device and the feature cache",
)
def test_copy_events_and_strides_on_opencl():
    import numpy as np
    import pyopencl as cl

    from tests.test_translator.test_opencl_event_copies import KERNEL

    device = next(
        d
        for p in cl.get_platforms()
        for d in p.get_devices()
        if d.available and d.compiler_available
    )
    context = cl.Context([device])
    queue = cl.CommandQueue(context)
    flags = cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR

    def check(code, count, width, inputs, expected):
        program = cl.Program(context, code).build(options=["-cl-std=CL3.0"])
        (kernel,) = program.all_kernels()
        src = cl.Buffer(context, flags, hostbuf=inputs)
        output = np.full_like(expected, -999)
        dst = cl.Buffer(context, flags, hostbuf=output)
        kernel(queue, (count,), (width,), src, dst)
        after = np.empty_like(inputs)
        cl.enqueue_copy(queue, after, src).wait()
        cl.enqueue_copy(queue, output, dst).wait()
        np.testing.assert_array_equal(after, inputs)
        np.testing.assert_array_equal(output, expected)

    cases = {
        f.name: f
        for f in features.load("opencl", offline=True)
        if f.name in OPENCL_EVENT_FUNCTIONS
    }
    assert cases.keys() == OPENCL_EVENT_FUNCTIONS
    values = (np.arange(68, dtype=np.float32) ** 2 + 3) % 79 - 45
    for name, feature in cases.items():
        stride = 2 if name == "async_work_group_strided_copy" else 1
        expected = np.full(72, -999.0, np.float32)
        expected[:64] = sum(
            (1 << j) * values[stride * j : 64 + stride * j] for j in range(3)
        )
        for code in _variants(feature):
            check(code, 64, 1, values, expected)

    # Four work-items exercise both directions and a private array of events.
    values = np.arange(32, dtype=np.int32) + 100
    expected = np.full(41, -999, np.int32)
    expected[:18:3] = values[1:25:4]
    expected[20:33] = values[2:15] * 10
    intermediate = runner.translate(KERNEL, ".cl", "cgl", "opencl")
    for code in (
        KERNEL,
        runner.translate(KERNEL, ".cl", "opencl", "opencl"),
        runner.translate(intermediate, ".cgl", "opencl", "cgl"),
    ):
        check(code, 4, 4, values, expected)
