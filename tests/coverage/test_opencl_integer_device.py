"""Check signed OpenCL C integer arithmetic against unbounded host integers."""

import os

import pytest

from tools.coverage import runner

_LO, _HI, _MASK = -(2**31), 2**31 - 1, 2**32 - 1


def _saturate(x):
    return min(_HI, max(_LO, x))


def _expected(a, b, c):
    x = a & _MASK
    shift = b & 31
    high = (a * b) >> 32
    # mul24 and mad24 have a restricted input domain.
    narrow = (a & 0xFFFFFF) - 0x800000
    factor = (b & 0xFFFFFF) - 0x800000
    return (
        _saturate(a + b),
        _saturate(a - b),
        _saturate(a * b + c),
        high,
        high + c,
        abs(a - b),
        (a + b) // 2,
        (a + b + 1) // 2,
        (x << shift) | (x >> (32 - shift)),
        32 - x.bit_length(),
        (x & -x).bit_length() - 1 if x else 32,
        narrow * factor,
        narrow * factor + c,
    )


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"),
    reason="requires an OpenCL device",
)
def test_fixed_width_integer_results():
    import numpy as np

    cl = pytest.importorskip("pyopencl")
    device = next(
        d
        for p in cl.get_platforms()
        for d in p.get_devices()
        if d.available and d.compiler_available
    )
    expressions = [
        "addsat(a, b)",
        "subsat(a, b)",
        "madsat(a, b, c)",
        "mulhi(a, b)",
        "madhi(a, b, c)",
        "absdiff(a, b)",
        "hadd(a, b)",
        "rhadd(a, b)",
        "rotate(a, b)",
        "clz(a)",
        "ctz(a)",
        "mul24(x, y)",
        "mad24(x, y, c)",
    ]
    values = [_LO, _LO + 1, -3, -1, 0, 1, 2, 31, _HI]
    triples = [
        (a, b, values[(i + j) % len(values)])
        for i, a in enumerate(values)
        for j, b in enumerate(values)
    ]
    stores = [
        f"outp[{len(expressions)}u * i + {index}u] = uint({expr});"
        for index, expr in enumerate(expressions)
    ]
    source = (
        """shader Integer {
        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            buffer readonly int* values;
            buffer uint* outp;
            void main() {
                uint i = gl_GlobalInvocationID.x;
                int a = values[3u * i];
                int b = values[3u * i + 1u];
                int c = values[3u * i + 2u];
                int x = (a & 16777215) - 8388608;
                int y = (b & 16777215) - 8388608;
    """
        + "\n".join(stores)
        + "} } }"
    )
    code = runner.translate(source, ".cgl", "opencl", "cgl")
    context = cl.Context([device])
    program = cl.Program(context, code).build(options=["-cl-std=CL3.0"])
    flags = cl.mem_flags
    expected = np.asarray(
        [[x & _MASK for x in _expected(*triple)] for triple in triples], np.uint32
    )
    inputs = np.asarray(triples, np.int32)
    actual = np.empty_like(expected)
    src = cl.Buffer(context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=inputs)
    dst = cl.Buffer(context, flags.WRITE_ONLY, actual.nbytes)
    with cl.CommandQueue(context) as queue:
        cl.Kernel(program, "compute_main")(queue, (len(triples),), (1,), src, dst)
        cl.enqueue_copy(queue, actual, dst).wait()
    np.testing.assert_array_equal(actual, expected)
