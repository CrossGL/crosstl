"""Check relaxed OpenCL atomics against native kernels and a cross-workgroup ticket counter."""

import os

import pytest

from tools.coverage import features, probes, runner
from tools.coverage.features.opencl import _EXPLICIT_ATOMICS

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


def test_atomic_operations_match_native_readback(runtime):
    import numpy as np

    cl, context = runtime
    cases, sources = {}, []
    for feature in features.load("opencl", offline=True):
        name = feature.name
        if name not in _EXPLICIT_ATOMICS:
            continue
        native = probes.build(feature, "opencl")
        probe = probes.build(feature, "crossgl")
        generated = runner.translate(probe.source, probe.suffix, "opencl", "cgl")
        entries = (f"reference_{name}", f"translated_{name}")
        cases[name] = (entries, "iin" in native.source)
        for code, entry, unique in zip(
            (native.source, generated), (native.entry, "compute_main"), entries
        ):
            sources.append(code.replace(f"void {entry}(", f"void {unique}("))
    assert len(cases) == len(_EXPLICIT_ATOMICS) == 14
    program = cl.Program(context, "\n".join(sources)).build(options=["-cl-std=CL3.0"])
    data = np.array([3, 5, -2, 9, -7, 0, 11, 42, -8], np.int32)
    values = _buffer(cl, context, data)
    with cl.CommandQueue(context) as queue:
        for name, (entries, reads) in cases.items():
            initial = np.array([3, 7, -1, 9, 5, -6, 11, 0], np.int32)
            if "flag" in name:
                initial &= 1
            if "exchange_weak" in name:
                # On a match the specification also allows a spurious failure.
                initial = data[:-1] + 1
            args = [values] if reads else []
            results = []
            for entry in entries:
                target = _buffer(cl, context, initial)
                result = np.empty_like(initial)
                cl.Kernel(program, entry)(queue, initial.shape, (1,), *args, target)
                cl.enqueue_copy(queue, result, target).wait()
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
    counter, target = [_buffer(cl, context, a) for a in (count, tickets)]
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
    obj, target = [_buffer(cl, context, a) for a in (cell, states)]
    with cl.CommandQueue(context) as queue:
        cl.Kernel(program, "compute_main")(queue, (1,), (1,), obj, target)
        cl.enqueue_copy(queue, cell, obj).wait()
        cl.enqueue_copy(queue, states, target).wait()
    np.testing.assert_array_equal(cell, [-77, -5, 77])
    np.testing.assert_array_equal(states, [3, 11, 11, -3])
