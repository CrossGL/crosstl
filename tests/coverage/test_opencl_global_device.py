"""Observe storage across launches and program instances on a real OpenCL device."""

import os

import pytest

from tests.coverage.construct_grammar import construct_feature
from tools.coverage import probes, runner

pytestmark = pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires an OpenCL device"
)


@pytest.fixture(scope="module")
def runtime():
    cl = pytest.importorskip("pyopencl")
    for platform in cl.get_platforms():
        for device in platform.get_devices():
            if (
                device.available
                and device.compiler_available
                and device.max_global_variable_size >= 256
            ):
                return cl, cl.Context([device])
    pytest.skip("no device with OpenCL program-scope globals")


def test_device_object_is_shared_across_entries_and_private_to_a_program(runtime):
    import numpy as np

    cl, ctx = runtime
    native = """
    global int values[4] = {3, -1};
    int tick(uint i) { int old = values[i]; values[i] += 7; return old; }
    kernel void first(global int* outp) { outp[get_global_id(0)] = tick(get_global_id(0)); }
    kernel void second(global int* outp) { outp[get_global_id(0)] = tick(get_global_id(0)); }
    """
    exported = runner.translate(native, ".cl", "cgl", "opencl")
    for source in (
        native,
        runner.translate(native, ".cl", "opencl", "opencl"),
        runner.translate(exported, ".cgl", "opencl", "cgl"),
    ):
        programs = [
            cl.Program(ctx, source).build(options=["-cl-std=CL3.0"]) for _ in range(2)
        ]
        actual = np.zeros(4, dtype=np.int32)
        dest = cl.Buffer(ctx, cl.mem_flags.WRITE_ONLY, actual.nbytes)
        initial = np.array([3, -1, 0, 0], dtype=np.int32)
        with cl.CommandQueue(ctx) as queue:
            for index, name, visits in (
                (0, "first", 0),
                (0, "second", 1),
                (1, "second", 0),
                (0, "first", 2),
            ):
                kernel = cl.Kernel(programs[index], name)
                kernel(queue, (4,), (1,), dest)
                cl.enqueue_copy(queue, actual, dest).wait()
                np.testing.assert_array_equal(
                    actual, initial + 7 * visits, err_msg=source
                )


def test_device_global_probe_persists_when_the_grid_changes(runtime):
    import numpy as np

    cl, ctx = runtime
    probe = construct_feature("opencl", "device-global")
    native = probes.build(probe, "opencl").source
    crossgl = probes.build(probe, "crossgl").source
    flags = cl.mem_flags
    fin = np.arange(1, 65, dtype=np.float32)
    src = cl.Buffer(ctx, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=fin)
    for source in (
        native,
        runner.translate(native, ".cl", "opencl", "opencl"),
        runner.translate(crossgl, ".cgl", "opencl", "cgl"),
    ):
        program = cl.Program(ctx, source).build(options=["-cl-std=CL3.0"])
        (kernel,) = program.all_kernels()
        values = np.zeros_like(fin)
        values[:3] = (1, 2, 4)
        with cl.CommandQueue(ctx) as queue:
            for count in (64, 17, 64):
                values[:count] = values[:count] * 2 + fin[:count]
                actual = np.full_like(fin, -1)
                expected = actual.copy()
                expected[:count] = values[:count]
                dest = cl.Buffer(
                    ctx, flags.READ_WRITE | flags.COPY_HOST_PTR, hostbuf=actual
                )
                kernel(queue, (count,), (1,), src, dest)
                cl.enqueue_copy(queue, actual, dest).wait()
                np.testing.assert_array_equal(actual, expected, err_msg=source)


def test_equal_stage_declarations_are_distinct_even_when_initializers_match(runtime):
    import numpy as np

    cl, ctx = runtime
    stage = """compute ENTRY {
        device int counter = 1;
        buffer int* outp;
        void main() { outp[0] = counter++; outp[1] = total++; }
    }"""
    shader = (
        "shader P { device int total = 7; "
        + "".join(stage.replace("ENTRY", name) for name in ("first", "second"))
        + "}"
    )
    source = runner.translate(shader, ".cgl", "opencl", "cgl")
    program = cl.Program(ctx, source).build(options=["-cl-std=CL3.0"])
    actual = np.zeros(2, dtype=np.int32)
    dest = cl.Buffer(ctx, cl.mem_flags.WRITE_ONLY, actual.nbytes)
    with cl.CommandQueue(ctx) as queue:
        for i, name in enumerate(("first", "second", "first", "second")):
            cl.Kernel(program, name)(queue, (1,), (1,), dest)
            cl.enqueue_copy(queue, actual, dest).wait()
            np.testing.assert_array_equal(actual, [1 + i // 2, 7 + i], err_msg=source)
