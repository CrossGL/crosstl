"""Check OpenCL data operations against host integer arithmetic and lane selection."""

import os

import pytest

from tools.coverage import runner


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires an OpenCL device"
)
def test_vector_data_functions():
    import numpy as np

    cl = pytest.importorskip("pyopencl")
    device = next(
        d
        for p in cl.get_platforms()
        for d in p.get_devices()
        if d.available and d.compiler_available
    )
    words = np.array(
        [[-1, 0, 1, 2], [3, -4, -5, 6], [-(2**31), 2**31 - 1, 7, -9]],
        dtype=np.int32,
    )
    masks = np.array(
        [[3, 0, 5, 2], [2**32 - 1, 2**31, 9, 6], [0, 2**31 - 1, 11, 12]],
        dtype=np.uint32,
    )
    expected = []
    for data, mask in zip(words.tolist(), masks.tolist()):
        row = [(a << 32) | b for a, b in zip(data[:2], mask[:2])]
        row.append((mask[2] << 32) | mask[3])
        row.extend(data[j % 2] for j in mask)
        row.extend(data[j % 4] for j in mask)
        row.extend([1, 4, 2, 7])
        expected.append([v % 2**64 for v in row])
    expected = np.array(expected, dtype=np.uint64)
    expressions = [
        "combined.x",
        "combined.y",
        "upsample(m.z, m.w)",
        *(f"one.{c}" for c in "xyzw"),
        *(f"two.{c}" for c in "xyzw"),
        "vec_step(counter++)",
        "vec_step(v.xyz)",
        "vec_step(x)",
        "counter",
    ]
    stores = "\n".join(
        f"outp[{len(expressions)}u * i + {j}u] = {expr};"
        for j, expr in enumerate(expressions)
    )
    reference = """
        kernel void reference(global const int4* words, global const uint4* masks, global ulong* outp) {
            uint i = get_global_id(0);
            int4 v = words[i];
            uint4 m = masks[i];
            int2 x = v.xy;
            long2 combined = upsample(x, m.xy);
            int4 one = shuffle(x, m);
            int4 two = shuffle2(x, v.zw, m);
            int counter = 7;
    """ + stores + "}"
    shader = """
        shader Data {
            compute {
                buffer readonly ivec4* words;
                buffer readonly uvec4* masks;
                buffer u64* outp;
                void main() {
                    uint i = gl_GlobalInvocationID.x;
                    ivec4 v = words[i];
                    uvec4 m = masks[i];
                    ivec2 x = v.xy;
                    i64vec2 combined = upsample(x, m.xy);
                    ivec4 one = shuffle(x, m);
                    ivec4 two = shuffle2(x, v.zw, m);
                    int counter = 7;
    """ + stores + " } } }"
    code = runner.translate(shader, ".cgl", "opencl", "cgl")
    imported = runner.translate(
        reference.replace("void reference(", "void imported("),
        ".cl",
        "opencl",
        "opencl",
    )
    # Leave the increment in both translation paths. The reference compiler
    # diagnoses side effects in an unevaluated operand even though it ignores them.
    reference = reference.replace("vec_step(counter++)", "vec_step(counter)")
    ctx = cl.Context([device])
    program = cl.Program(ctx, "\n".join((reference, code, imported))).build(
        options=["-cl-std=CL3.0"]
    )
    flags = cl.mem_flags
    inputs = [
        cl.Buffer(ctx, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=v)
        for v in (words, masks)
    ]
    with cl.CommandQueue(ctx) as queue:
        for entry in ("reference", "compute_main", "imported"):
            actual = np.bitwise_not(expected)
            dest = cl.Buffer(
                ctx, flags.READ_WRITE | flags.COPY_HOST_PTR, hostbuf=actual
            )
            cl.Kernel(program, entry)(queue, (len(words),), (1,), *inputs, dest)
            cl.enqueue_copy(queue, actual, dest).wait()
            np.testing.assert_array_equal(actual, expected, err_msg=entry)
