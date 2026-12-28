"""Compare OpenCL C and CrossGL relational functions to independent integer masks."""

import os

import pytest

from tools.coverage import runner


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"),
    reason="requires an OpenCL device",
)
def test_opencl_relational_masks():
    import numpy as np

    cl = pytest.importorskip("pyopencl")
    device = next(
        d
        for p in cl.get_platforms()
        for d in p.get_devices()
        if d.available and d.compiler_available
    )
    # Nonzero scalar selectors include a clear sign bit. Float comparisons cover NaNs,
    # equal signed zeros and both infinities, with positive and negative selector lanes.
    x = np.array(
        [[0, -0.0, np.nan, np.inf], [1, -2, -np.inf, 4], [5, 2, -4, np.nan]],
        dtype=np.float32,
    )
    y = np.array(
        [[-0.0, 0, 3, -np.inf], [0, -1, 5, 4], [-5, 2, np.inf, np.nan]],
        dtype=np.float32,
    )
    m = np.array(
        [[1, 0, -1, -(1 << 31)], [0, 1, 2, 0x55555555], [-7, -1, -3, -6]],
        dtype=np.int32,
    )
    a, b = x.view(np.int32), y.view(np.int32)
    relations = {
        "isequal": x == y,
        "isnotequal": x != y,
        "isless": x < y,
        "islessequal": x <= y,
        "isgreater": x > y,
        "isgreaterequal": x >= y,
        "islessgreater": (x < y) | (x > y),
    }
    results = {
        f"{name}(x, y)": -mask.astype(np.int32) for name, mask in relations.items()
    }
    results["select(a, b, m)"] = np.where(m < 0, b, a)
    results["select(a, b, m != 0)"] = np.where(m != 0, b, a)
    results["bitselect(a, b, m)"] = (a & ~m) | (b & m)
    results["select(a, b, isless(x, y))"] = np.where(x < y, b, a)
    scalar_calls = "any(m), all(m), select(a.x, b.x, m.x), isless(x.y, y.y)"
    scalar = np.column_stack(
        (
            np.any(m < 0, axis=1),
            np.all(m < 0, axis=1),
            np.where(m[:, 0] != 0, b[:, 0], a[:, 0]),
            x[:, 1] < y[:, 1],
        )
    ).astype(np.int32)
    expected = np.stack([*results.values(), scalar], axis=1)
    count = expected.shape[1]
    # Native OpenCL select reads the sign bit of a vector. CrossGL's vector
    # condition reads nonzero lanes. Test both with positive, nonzero selectors.
    crossgl = {
        "select(a, b, m)": "select(a, b, lessThan(m, ivec4(0)))",
        "select(a, b, m != 0)": "select(a, b, m)",
    }

    def stores(names):
        return "\n".join(
            f"outp[{count} * i + {j}] = {names.get(call, call)};"
            for j, call in enumerate(results)
        )

    last = f"outp[{count} * i + {count - 1}] = "
    reference = """
        kernel void reference(global const float4* xs, global const float4* ys,
                              global const int4* masks, global int4* outp) {
            uint i = get_global_id(0);
            float4 x = xs[i], y = ys[i];
            int4 a = as_int4(x), b = as_int4(y), m = masks[i];
    """ + stores({}) + last + f"(int4)({scalar_calls}); }}"
    shader = """
        shader Relations {
            compute {
                layout(local_size_x=1, local_size_y=1, local_size_z=1) in;
                buffer readonly vec4* xs;
                buffer readonly vec4* ys;
                buffer readonly ivec4* masks;
                buffer ivec4* outp;
                void main() {
                    uint i = gl_GlobalInvocationID.x;
                    vec4 x = xs[i];
                    vec4 y = ys[i];
                    ivec4 a = floatBitsToInt(x);
                    ivec4 b = floatBitsToInt(y);
                    ivec4 m = masks[i];
    """ + stores(crossgl) + last + f"ivec4({scalar_calls});" + " } } }"
    code = runner.translate(shader, ".cgl", "opencl", "cgl")
    imported = runner.translate(
        reference.replace("void reference(", "void imported("),
        ".cl",
        "opencl",
        "opencl",
    )
    context = cl.Context([device])
    program = cl.Program(context, "\n".join((reference, code, imported))).build(
        options=["-cl-std=CL3.0"]
    )
    flags = cl.mem_flags
    inputs = [
        cl.Buffer(context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=v)
        for v in (x, y, m)
    ]
    with cl.CommandQueue(context) as queue:
        for entry in ("reference", "compute_main", "imported"):
            actual = np.bitwise_not(expected)
            dest = cl.Buffer(
                context, flags.READ_WRITE | flags.COPY_HOST_PTR, hostbuf=actual
            )
            cl.Kernel(program, entry)(queue, (len(x),), (1,), *inputs, dest)
            cl.enqueue_copy(queue, actual, dest).wait()
            np.testing.assert_array_equal(actual, expected, err_msg=entry)
