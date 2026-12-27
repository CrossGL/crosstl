"""Check one generated OpenCL C kernel on a device. The language rows themselves are compile-only."""

import os

import pytest

from tools.coverage import runner, validators

SOURCE = """
shader Transform {
    compute {
        layout(local_size_x = 4, local_size_y = 1, local_size_z = 1) in;
        buffer readonly float* src;
        buffer float* dst;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            dst[i + 1u] = 2.0 * src[i] + 3.0;
        }
    }
}
"""


@pytest.mark.skipif(not validators.available("opencl"), reason="clang is missing")
def test_opencl_compute_result_and_guards():
    import numpy as np

    cl = pytest.importorskip("pyopencl")
    try:
        platforms = cl.get_platforms()
    except cl.LogicError as error:
        if error.code != cl.status_code.PLATFORM_NOT_FOUND_KHR:
            raise
        pytest.skip("no OpenCL platform")
    if os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"):
        platforms = [p for p in platforms if "PoCL" in p.version]
    devices = [
        d
        for p in platforms
        for d in p.get_devices()
        if d.available and d.compiler_available
    ]
    if not devices:
        pytest.skip("no OpenCL device with a compiler")
    code = runner.translate(SOURCE, ".cgl", "opencl", "cgl")
    verdict = validators.validate("opencl", code)
    assert verdict.accepted, verdict.log
    device = devices[0]
    print(f"OpenCL C device: {device.platform.version}, {device.name}")
    context = cl.Context([device])
    program = cl.Program(context, code).build()
    kernel = cl.Kernel(program, "compute_main")
    local = kernel.get_work_group_info(
        cl.kernel_work_group_info.COMPILE_WORK_GROUP_SIZE, device
    )
    assert tuple(local) == (4, 1, 1)
    assert kernel.num_args == 2
    values = np.array([-3, 0, 0.5, 1.25, 4, -2, 16, 8], dtype=np.float32)
    result = np.full(values.size + 2, -12345.0, dtype=np.float32)
    expected = result.copy()
    expected[1:-1] = 2 * values + 3
    flags = cl.mem_flags
    src = cl.Buffer(context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=values)
    dst = cl.Buffer(context, flags.READ_WRITE | flags.COPY_HOST_PTR, hostbuf=result)
    with cl.CommandQueue(context) as queue:
        kernel(queue, (values.size,), (local[0],), src, dst)
        cl.enqueue_copy(queue, result, dst).wait()
    np.testing.assert_array_equal(result, expected)
