"""Check relaxed and default OpenCL atomics against native kernels and a cross-workgroup ticket counter."""

import os

import pytest

from tools.coverage import execution, features, probes, runner
from tools.coverage.features.opencl import _EXPLICIT_ATOMICS, DEFAULT_ATOMICS

pytestmark = pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"),
    reason="requires the pinned feature cache and an OpenCL device with device scope",
)


@pytest.fixture(scope="module")
def runtime():
    cl = pytest.importorskip("pyopencl")
    device = next(
        d
        for p in cl.get_platforms()
        for d in p.get_devices()
        if d.available and d.compiler_available
    )
    return cl, cl.Context([device])


def _buffer(cl, context, values):
    flags = cl.mem_flags
    return cl.Buffer(context, flags.READ_WRITE | flags.COPY_HOST_PTR, hostbuf=values)


@pytest.mark.parametrize(
    "operations,count",
    [(_EXPLICIT_ATOMICS, 14), (DEFAULT_ATOMICS, 15)],
    ids=["relaxed", "default"],
)
def test_atomic_operations_match_native_readback(runtime, operations, count):
    import numpy as np

    cl, context = runtime
    cases = {}
    for feature in features.load("opencl", offline=True):
        name = feature.name
        if name not in operations:
            continue
        native = probes.build(feature, "opencl")
        probe = probes.build(feature, "crossgl")
        generated = runner.translate(probe.source, probe.suffix, "opencl", "cgl")
        # Each generated kernel is a separate translation unit. The two
        # compare-exchange variants may declare the same helper.
        program = cl.Program(context, native.source + "\n" + generated).build(
            options=["-cl-std=CL3.0"]
        )
        returns_word = feature.signature.result.scalar == "int"
        cases[name] = (program, native.entry, "iin" in native.source, returns_word)
    assert len(cases) == len(operations) == count
    data = np.array([3, 5, -2, 9, -7, 0, 11, 42, -8], np.int32)
    values = _buffer(cl, context, data)
    with cl.CommandQueue(context) as queue:
        for name, (program, reference, reads, returns_word) in cases.items():
            initial = np.array([3, 7, -1, 9, 5, -6, 11, 0], np.int32)
            if "flag" in name:
                initial &= 1
            if "exchange_weak" in name:
                # On a match the specification also allows a spurious failure.
                initial = data[:-1] + 1
            args = [values] if reads else []
            # Dispatch the same eight work-items. The shared probe layout
            # puts previous values at the offset used by the full-size run.
            second = slice(execution.THREADS, execution.THREADS + len(initial))
            seeded = np.full(second.stop + 8, -71, np.int32)
            seeded[: len(initial)] = initial
            expected = seeded.copy()
            if returns_word:
                expected[second] = initial
            results = []
            for entry in (reference, "compute_main"):
                target = _buffer(cl, context, seeded)
                result = np.empty_like(seeded)
                cl.Kernel(program, entry)(queue, initial.shape, (1,), *args, target)
                cl.enqueue_copy(queue, result, target).wait()
                np.testing.assert_array_equal(
                    result[len(initial) :], expected[len(initial) :], err_msg=name
                )
                results.append(result)
            np.testing.assert_array_equal(*results, err_msg=name)


def test_device_scope_across_128_workgroups(runtime):
    import numpy as np

    cl, context = runtime
    code = runner.translate(
        """shader Tickets {
    compute {
        layout(local_size_x = 8, local_size_y = 1, local_size_z = 1) in;
        buffer int* count;
        buffer int* tickets;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            tickets[i + 1u] = atomicAdd(count[1], 1);
        }
    }
}""",
        ".cgl",
        "opencl",
        "cgl",
    )
    assert "memory_order_relaxed, memory_scope_device" in code
    program = cl.Program(context, code).build(options=["-cl-std=CL3.0"])
    count = np.array([-77, 0, 77], np.int32)
    tickets = np.full(1026, -9, np.int32)
    counter, target = (_buffer(cl, context, a) for a in (count, tickets))
    with cl.CommandQueue(context) as queue:
        cl.Kernel(program, "compute_main")(queue, (1024,), (8,), counter, target)
        cl.enqueue_copy(queue, count, counter).wait()
        cl.enqueue_copy(queue, tickets, target).wait()
    np.testing.assert_array_equal(count, [-77, 1024, 77])
    np.testing.assert_array_equal(tickets[[0, -1]], [-9, -9])
    np.testing.assert_array_equal(np.sort(tickets[1:-1]), np.arange(1024))


def test_compare_swap_returns_the_original_value_on_both_paths(runtime):
    import numpy as np

    cl, context = runtime
    code = runner.translate(
        """shader Compare {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer int* cell;
        buffer int* states;
        void main() {
            states[0] = atomicCompSwap(cell[1], 3, 11);
            states[1] = atomicCompSwap(cell[1], 3, 22);
            states[2] = atomicLoad(cell[1]);
            atomicStore(cell[1], -3);
            states[3] = atomicSub(cell[1], 2);
        }
    }
}""",
        ".cgl",
        "opencl",
        "cgl",
    )
    program = cl.Program(context, code).build(options=["-cl-std=CL3.0"])
    cell = np.array([-77, 3, 77], np.int32)
    states = np.zeros(4, np.int32)
    obj, target = (_buffer(cl, context, a) for a in (cell, states))
    with cl.CommandQueue(context) as queue:
        cl.Kernel(program, "compute_main")(queue, (1,), (1,), obj, target)
        cl.enqueue_copy(queue, cell, obj).wait()
        cl.enqueue_copy(queue, states, target).wait()
    np.testing.assert_array_equal(cell, [-77, -5, 77])
    np.testing.assert_array_equal(states, [3, 11, 11, -3])


_ORDERED = """
kernel void ordered(global atomic_int *values, global atomic_flag *flags, global int *out) {
    uint i = get_global_id(0) + 1u;
    uint base = i * 16u;
    atomic_init(&values[i], (int)i);
    out[base] = atomic_load(&values[i]);
    atomic_store(&values[i], 19);
    out[base + 1u] = atomic_fetch_add(&values[i], 9);
    out[base + 2u] = atomic_fetch_sub(&values[i], 35);
    out[base + 3u] = atomic_fetch_min(&values[i], -3);
    out[base + 4u] = atomic_fetch_max(&values[i], 21);
    out[base + 5u] = atomic_fetch_xor(&values[i], 5);
    out[base + 6u] = atomic_fetch_or(&values[i], 6);
    out[base + 7u] = atomic_fetch_and(&values[i], 7);
    out[base + 8u] = atomic_exchange(&values[i], 77);
    int expected = -1;
    out[base + 9u] = atomic_compare_exchange_weak(&values[i], &expected, 1);
    out[base + 10u] = expected;
    out[base + 11u] = atomic_compare_exchange_strong(&values[i], &expected, 37);
    out[base + 12u] = expected;
    atomic_flag_clear(&flags[i]);
    out[base + 13u] = atomic_flag_test_and_set(&flags[i]);
    out[base + 14u] = atomic_flag_test_and_set(&flags[i]);
    atomic_flag_clear(&flags[i]);
    out[base + 15u] = atomic_load(&values[i]);
}
"""


def test_default_operands_return_values_and_expected_writeback(runtime):
    import numpy as np

    cl, context = runtime
    hub = runner.translate(_ORDERED, ".cl", "cgl", "opencl")
    direct = runner.translate(_ORDERED, ".cl", "opencl", "opencl")
    restored = runner.translate(hub, ".cgl", "opencl", "cgl")
    count = 128
    for source in (_ORDERED, direct, restored):
        for name in DEFAULT_ATOMICS:
            assert source.count(name + "(") == _ORDERED.count(name + "(")
        assert "memory_order_relaxed" not in source
        program = cl.Program(context, source).build(options=["-cl-std=CL3.0"])
        cells = np.full(count + 2, -71, np.int32)
        flags = np.zeros_like(cells)
        results = np.full((count + 2, 16), -71, np.int32)
        buffers = [_buffer(cl, context, host) for host in (cells, flags, results)]
        with cl.CommandQueue(context) as queue:
            cl.Kernel(program, "ordered")(queue, (count,), (1,), *buffers)
            for host, buf in zip((cells, flags, results), buffers):
                cl.enqueue_copy(queue, host, buf).wait()
        # Weak exchange necessarily misses. The following strong exchange
        # succeeds only if the native expected pointer was updated to 77.
        expected = np.full_like(results, -71)
        expected[1:-1, 0] = np.arange(1, count + 1)
        expected[1:-1, 1:] = [19, 28, -7, -7, 21, 16, 22, 6, 0, 77, 1, 77, 0, 1, 37]
        np.testing.assert_array_equal(results, expected)
        np.testing.assert_array_equal(cells, expected[:, -1])
        np.testing.assert_array_equal(flags, 0)
