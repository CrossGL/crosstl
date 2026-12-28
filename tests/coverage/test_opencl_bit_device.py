"""Exercise both OpenCL C extended bit paths at every valid bitfield boundary."""

import os

import pytest

from tools.coverage import runner


def _expected(x, y, offset, count, width):
    full = (1 << width) - 1
    mask = (1 << count) - 1
    sign = (1 << (count - 1)) if count else 0
    field = (x >> offset) & mask
    return (
        int(f"{x:0{width}b}"[::-1], 2),
        ((field ^ sign) - sign) & full,
        field,
        (x & ~(mask << offset)) | ((y & mask) << offset),
    )


def _kernel(word, signed, unsigned):
    return f"""shader Bits {{
        compute {{
            buffer readonly uvec2* ranges;
            buffer readonly {word}* words;
            buffer {word}* reversed_bits;
            buffer {signed}* signed_fields;
            buffer {unsigned}* unsigned_fields;
            buffer {word}* merged;
            void main() {{
                uint i = gl_GlobalInvocationID.x;
                uint start = ranges[i].x;
                uint count = ranges[i].y;
                {word} x = words[2u * i];
                {word} y = words[2u * i + 1u];
                reversed_bits[i] = bit_reverse(x);
                signed_fields[i] = bitfield_extract_signed(x, start, count);
                unsigned_fields[i] = bitfield_extract_unsigned(x, start, count);
                merged[i] = bitfield_insert(x, y, start, count);
            }}
        }}
    }}"""


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires an OpenCL device"
)
@pytest.mark.parametrize(
    "width,lanes,signed,unsigned,negative",
    [
        (8, 1, "i8", "u8", True),
        (16, 2, "i16vec2", "u16vec2", False),
        (32, 4, "ivec4", "uvec4", True),
        (64, 1, "i64", "u64", False),
    ],
)
def test_bitfield_operations(width, lanes, signed, unsigned, negative):
    import numpy as np

    cl = pytest.importorskip("pyopencl")
    device = next(
        d
        for p in cl.get_platforms()
        for d in p.get_devices()
        if d.available and d.compiler_available
    )
    ranges = np.array(
        [(o, c) for o in range(width + 1) for c in range(width - o + 1)],
        dtype=np.uint32,
    )
    dtype = np.dtype(f"uint{width}")
    rng = np.random.default_rng(42)
    words = rng.integers(0, 1 << width, (len(ranges), 2, lanes), dtype=dtype)
    expected = np.array(
        [
            [_expected(x, y, off, count, width) for x, y in zip(hi, lo)]
            for (hi, lo), (off, count) in zip(words.tolist(), ranges.tolist())
        ],
        dtype=dtype,
    )
    program = _kernel(signed if negative else unsigned, signed, unsigned)
    code = runner.translate(program, ".cgl", "opencl", "cgl")
    ctx = cl.Context([device])
    flags = cl.mem_flags
    inputs = [
        cl.Buffer(ctx, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=v)
        for v in (ranges, words)
    ]
    with cl.CommandQueue(ctx) as queue:
        for prefix in ("", "#undef cl_khr_extended_bit_ops\n"):
            binary = cl.Program(ctx, prefix + code).build(options=["-cl-std=CL3.0"])
            outputs = [np.bitwise_not(expected[:, :, j]).copy() for j in range(4)]
            buffers = [
                cl.Buffer(ctx, flags.READ_WRITE | flags.COPY_HOST_PTR, hostbuf=v)
                for v in outputs
            ]
            cl.Kernel(binary, "compute_main")(
                queue, (len(ranges),), (1,), *inputs, *buffers
            )
            for j, (dest, actual) in enumerate(zip(buffers, outputs)):
                cl.enqueue_copy(queue, actual, dest).wait()
                np.testing.assert_array_equal(
                    actual, expected[:, :, j], err_msg=f"output {j}, {prefix!r}"
                )
