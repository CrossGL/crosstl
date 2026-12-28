"""Check each byte signedness, packed input and accumulator limit with host integers."""

import os

import pytest

from tools.coverage import runner

_SIGNS = ("ss", "us", "su", "uu")


def _signed(value, width):
    sign = 1 << (width - 1)
    return (value ^ sign) - sign


def _lanes(word, sign):
    for byte in word.to_bytes(4, "little"):
        yield _signed(byte, 8) if sign == "s" else byte


def _expected(x, y, z, unused):
    for a, b in _SIGNS:
        dot = sum(i * j for i, j in zip(_lanes(x, a), _lanes(y, b)))
        if a == b == "u":
            added = min(2**32 - 1, dot + z)
        else:
            added = min(2**31 - 1, max(-(2**31), dot + _signed(z, 32)))
        for result in (dot, added, dot, added):
            yield result & 0xFFFFFFFF


def _calls():
    for signs in _SIGNS:
        a, b = signs
        kind = "uint" if signs == "uu" else "int"
        acc = "z" if signs == "uu" else "acc"
        yield f"dot(x{a}, y{b})"
        yield f"dot_acc_sat(x{a}, y{b}, {acc})"
        yield f"dot_4x8packed_{signs}_{kind}(x, y)"
        yield f"dot_acc_sat_4x8packed_{signs}_{kind}(x, y, {acc})"


def _sources():
    body = """
        uint x = inputs[i].x;
        uint y = inputs[i].y;
        uint z = inputs[i].z;
    """
    native = (
        """
        kernel void imported(global const uint4* inputs, global uint* outp) {
            uint i = get_global_id(0);
    """
        + body
        + """
            int acc = (int)z;
            char4 xs = as_char4(x);
            char4 ys = as_char4(y);
            uchar4 xu = as_uchar4(x);
            uchar4 yu = as_uchar4(y);
    """
    )
    shader = (
        """
        shader Dot {
            compute {
                buffer readonly uvec4* inputs;
                buffer uint* outp;
                void main() {
                    uint i = gl_GlobalInvocationID.x;
    """
        + body
        + """
                    int acc = int(z);
                    u8vec4 xu = u8vec4(x, x >> 8u, x >> 16u, x >> 24u);
                    u8vec4 yu = u8vec4(y, y >> 8u, y >> 16u, y >> 24u);
                    i8vec4 xs = i8vec4(xu);
                    i8vec4 ys = i8vec4(yu);
    """
    )
    expressions = list(_calls())
    for j, expr in enumerate(expressions):
        lhs = f"outp[{len(expressions)}u * i + {j}u]"
        native += f"{lhs} = (uint)({expr});\n"
        shader += f"{lhs} = uint({expr});\n"
    yield "compute_main", runner.translate(shader + " } } }", ".cgl", "opencl", "cgl")
    yield "imported", runner.translate(native + "}", ".cl", "opencl", "opencl")


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires an OpenCL device"
)
def test_signed_and_unsigned_byte_dots():
    import numpy as np

    cl = pytest.importorskip("pyopencl")
    device = next(
        d
        for p in cl.get_platforms()
        for d in p.get_devices()
        if d.available and d.compiler_available
    )
    words = [0, 0xFFFFFFFF, 0x80808080, 0x7F7F7F7F, 0x80017FFE, 0x01028304]
    data = np.array(
        [
            (x, y, z, 0)
            for x in words
            for y in words
            for z in (0, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF)
        ],
        dtype=np.uint32,
    )
    expected = np.array(
        [list(_expected(*row)) for row in data.tolist()], dtype=np.uint32
    )
    fallback = (
        "#undef __opencl_c_integer_dot_product_input_4x8bit\n"
        "#undef __opencl_c_integer_dot_product_input_4x8bit_packed\n"
    )
    ctx = cl.Context([device])
    flags = cl.mem_flags
    src = cl.Buffer(ctx, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=data)
    with cl.CommandQueue(ctx) as queue:
        for entry, code in _sources():
            for prefix in ("", fallback):
                program = cl.Program(ctx, prefix + code).build(
                    options=["-cl-std=CL3.0"]
                )
                actual = np.bitwise_not(expected)
                dest = cl.Buffer(
                    ctx, flags.READ_WRITE | flags.COPY_HOST_PTR, hostbuf=actual
                )
                cl.Kernel(program, entry)(queue, (len(data),), (1,), src, dest)
                cl.enqueue_copy(queue, actual, dest).wait()
                np.testing.assert_array_equal(
                    actual, expected, err_msg=f"{entry} {prefix!r}"
                )
