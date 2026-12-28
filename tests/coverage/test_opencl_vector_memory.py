"""Compare vector memory, including binary16 storage without binary16 arithmetic."""

import os

import pytest

from tools.coverage import probes, runner, validators
from tools.coverage.features import opencl

HEADER = """
// OpenCL v2.0 s6.13.7 - Vector Data Load and Store Functions
float4 __ovld vload4(size_t, const float *);
void __ovld vstore4(float4, size_t, float *);
float3 __ovld vloada_half3(size_t, const half *);
void __ovld vstorea_half3_rte(float3, size_t, half *);
"""
CATALOG = {f.name: opencl.counterpart(f, set()) for f in opencl.parse(HEADER)}


@pytest.mark.parametrize(
    "name", ("vloadn", "vstoren", "vloada_halfn", "vstorea_halfn_rte")
)
def test_vector_probe_uses_a_bounded_offset_and_keeps_the_result(name):
    feature = CATALOG[name]
    for language in ("opencl", "crossgl"):
        code = probes.build(feature, language).source
        assert "% 4u" in code
        assert feature.spelling + "(" in code
        if name.startswith("vstore"):
            assert "a2[a1 * 4u]" in code
            assert "a2[a1 * 4u + 2u]" in code
        else:
            assert "a1[a0 * 4u] = a1[0];" in code
            assert "a1[a0 * 4u + 2u] =" in code
        if language == "opencl" and "half" in name:
            assert "__attribute__((aligned(8)))" in code
    if validators.available("opencl"):
        result = runner.run_output(feature, "opencl")
        assert result.outcome == "supported", result.detail


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"),
    reason="requires an OpenCL device",
)
def test_vector_memory_preserves_every_lane_and_guard():
    import numpy as np

    cl = pytest.importorskip("pyopencl")
    device = next(
        d
        for p in cl.get_platforms()
        for d in p.get_devices()
        if d.available and d.compiler_available
    )
    context = cl.Context([device])

    def rounded(x, mode):
        nearest = np.float16(x)
        if mode == "_rtz":
            mode = "_rtn" if x >= 0 else "_rtp"
        if mode == "_rtp" and nearest < x:
            return np.nextafter(nearest, np.float16(np.inf))
        if mode == "_rtn" and nearest > x:
            return np.nextafter(nearest, np.float16(-np.inf))
        return nearest

    # Values between neighboring binary16 numbers on both sides of zero.
    tie, above = 1 + 2**-11, 1 + 3 * 2**-12
    data = np.array([9.0, tie, -tie, above, -above], np.float32)
    raw = np.full(400, -11, np.float16)
    reads = np.full(400, -19, np.float32)
    stored, loaded = raw.copy(), reads.copy()
    padding = []
    statements = []
    for op, width, stride in (
        ("_half", 1, 1),
        ("_half4", 4, 4),
        ("a_half4", 4, 4),
        ("a_half3", 3, 4),
        ("_half3", 3, 3),
    ):
        for mode in ("", "_rte", "_rtn", "_rtp", "_rtz"):
            # Use a nonzero vector offset in a separate region for each operation.
            offset = 16 * (len(statements) // 2) // stride + 1
            base = offset * stride
            if width != stride:
                # OpenCL C, Vector Data Load and Store Functions. An aligned
                # half3 store may write the fourth half in the padded vector.
                padding.append(base + width)
            argument = "source[1]" if width == 1 else f"vload{width}(0u, source + 1u)"
            statements.append(f"vstore{op}{mode}({argument}, {offset}u, halves);")
            result = f"vload{op}({offset}u, halves)"
            if width == 1:
                statements.append(f"target[{base}] = {result};")
            else:
                statements.append(f"vstore{width}({result}, 0u, target + {base}u);")
            slot = slice(base, base + width)
            stored[slot] = [rounded(x, mode) for x in data[1 : 1 + width]]
            loaded[slot] = stored[slot]
    body = "\n".join(statements)
    native = (
        "__kernel void reference(__global const float* source, __global half* halves, "
        "__global float* target) {" + body + "}"
    )
    crossgl = """shader Memory {
        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            buffer readonly float* source;
            buffer float16* halves;
            buffer float* target;
            void main() {
    """ + body + "} } }"
    generated = runner.translate(crossgl, ".cgl", "opencl", "cgl")
    program = cl.Program(context, native + "\n" + generated)
    program.build(options=["-cl-std=CL3.0"])
    flags = cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR
    with cl.CommandQueue(context) as queue:
        for entry in ("reference", "compute_main"):
            buffers = [cl.Buffer(context, flags, hostbuf=x) for x in (data, raw, reads)]
            cl.Kernel(program, entry)(queue, (1,), (1,), *buffers)
            for expected, buffer in zip((stored, loaded), buffers[1:]):
                actual = np.empty_like(expected)
                cl.enqueue_copy(queue, actual, buffer).wait()
                checked = np.ones(expected.size, dtype=bool)
                if expected is stored:
                    checked[padding] = False
                np.testing.assert_array_equal(
                    actual[checked], expected[checked], err_msg=entry
                )
