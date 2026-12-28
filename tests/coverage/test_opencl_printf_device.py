"""A successful OpenCL printf returns zero and writes the values once."""

import os

import pytest

from tools.coverage import runner


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires an OpenCL device"
)
def test_printf_status_and_text_across_import_and_export(capfd):
    import numpy as np

    cl = pytest.importorskip("pyopencl")
    device = next(
        device
        for platform in cl.get_platforms()
        for device in platform.get_devices()
        if device.available and device.compiler_available
    )
    ctx = cl.Context([device])
    native = r"""
    kernel void print_one(global float* fin, global int* outp) {
        outp[0] = printf("score = %+.2f %% (%d)\n", fin[0], -3);
        printf("done\n");
    }
    """
    direct = r"""
    shader Log {
        compute {
            buffer float* fin;
            buffer int* outp;
            void main() {
                outp[0] = opencl_printf("score = %+.2f %% (%d)\n", fin[0], -3);
                printf("done\n");
            }
        }
    }
    """
    exported = runner.translate(native, ".cl", "cgl", "opencl")
    assert "opencl_printf(" in exported
    flags = cl.mem_flags
    fin = np.array([1.5], dtype=np.float32)
    src = cl.Buffer(ctx, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=fin)
    with cl.CommandQueue(ctx) as queue:
        for source in (
            native,
            runner.translate(native, ".cl", "opencl", "opencl"),
            runner.translate(exported, ".cgl", "opencl", "cgl"),
            runner.translate(direct, ".cgl", "opencl", "cgl"),
        ):
            program = cl.Program(ctx, source).build(options=["-cl-std=CL3.0"])
            (kernel,) = program.all_kernels()
            actual = np.array([91, 92], dtype=np.int32)
            outp = cl.Buffer(
                ctx, flags.READ_WRITE | flags.COPY_HOST_PTR, hostbuf=actual
            )
            capfd.readouterr()
            kernel(queue, (1,), (1,), src, outp)
            cl.enqueue_copy(queue, actual, outp).wait()
            queue.finish()
            assert capfd.readouterr().out == "score = +1.50 % (-3)\ndone\n"
            np.testing.assert_array_equal(actual, [0, 92], err_msg=source)
