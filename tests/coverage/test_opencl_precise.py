"""Check both roundings and the explicit fused operation on the OpenCL device."""

import os

import pytest

from tools.coverage import runner


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"),
    reason="requires an OpenCL device",
)
def test_cuda_rounded_product_and_explicit_fma_on_opencl():
    import numpy as np

    cl = pytest.importorskip("pyopencl")
    source = """
    extern "C" __global__ void product(
        const double *src, const double *factor, const double *bias, double *dst
    ) {
        unsigned i = threadIdx.x + 1;
        double x = src[i];
        double y = factor[i];
        double z = bias[i];
        dst[i] = __dadd_rn(__dmul_rn(x, y), z);
        dst[4 + i] = __dsub_rn(__dmul_rn(x, y), z);
        dst[8 + i] = __fma_rn(x, y, z);
    }
    """
    code = runner.translate(source, ".cu", "opencl", "cuda", threadgroup_size=[4, 1, 1])
    device = next(
        d
        for p in cl.get_platforms()
        for d in p.get_devices()
        if d.available and d.compiler_available and d.double_fp_config
    )
    context = cl.Context([device])
    program = cl.Program(context, code).build(options=["-cl-std=CL3.0"])

    # 1 - 2^-54 is exactly halfway between 1 and its lower neighbor.
    # The product alone rounds to 1, while fma retains the residual.
    x, y = 1 + 2**-27, 1 - 2**-27
    src = np.array([37, x, x, -x, -0.0, -19], np.float64)
    factor = np.array([23, y, y, y, 1, -41], np.float64)
    bias = np.array([29, -1, 1, 1, -0.0, -43], np.float64)
    dst = np.full(14, 97.0, np.float64)
    expected = dst.copy()
    expected[1:5] = [0.0, 2, 0.0, -0.0]
    expected[5:9] = [2, 0.0, -2, 0.0]
    expected[9:13] = [-(2**-54), 2, 2**-54, -0.0]
    flags = cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR
    buffers = [cl.Buffer(context, flags, hostbuf=a) for a in (src, factor, bias, dst)]
    with cl.CommandQueue(context) as queue:
        cl.Kernel(program, "product")(queue, (4,), (4,), *buffers).wait()
        for buffer, reference in zip(buffers, (src, factor, bias, expected)):
            actual = np.empty_like(reference)
            cl.enqueue_copy(queue, actual, buffer, is_blocking=True)
            assert actual.tobytes() == reference.tobytes()
