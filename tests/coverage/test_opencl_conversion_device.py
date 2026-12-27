"""Optional native differential check after measuring the pinned OpenCL C rows.

Run CROSSTL_COVERAGE_CHECK_OPENCL=1 python -m pytest -qs tests/coverage/test_opencl_conversion_device.py
with the PoCL and PyOpenCL versions used in the Linux coverage workflow.
"""

import os

import numpy as np
import pytest

from tools.coverage import features, probes, runner


def _inputs(feature):
    scalar = feature.signature.params[0].type.scalar
    if scalar in {"float", "double", "half"}:
        # Outside the destination range an unsaturated float conversion is implementation-defined.
        data = [0.0, 0.25, 0.5, 0.75, 1.5, 2.5, 3.5, 12.75, 125.5, 126.75]
        if not feature.name.startswith("convert_u"):
            data += [-x for x in data]
        if "_sat" in feature.name:
            data += [
                -np.inf,
                -1e30,
                -(2**31),
                -65537,
                -32769,
                -129,
                -128.5,
                -1,
                -0.5,
                127.5,
                255.5,
                32768,
                65536,
                2**31,
                2**32,
                1e30,
                np.inf,
                np.nan,
            ]
        return np.array(data, np.float32)
    data = [
        0,
        1,
        2,
        127,
        128,
        255,
        256,
        32767,
        32768,
        65535,
        65536,
        2**24 + 1,
        2**31 - 1,
    ]
    if scalar.startswith("u"):
        return np.array(data + [2**31, 2**32 - 1], np.uint32)
    return np.array(data + [-1, -128, -32768, -(2**31)], np.int32)


def _execute(cl, queue, code, entry, values):
    context = queue.context
    program = cl.Program(context, code).build(options=["-cl-std=CL3.0"])
    flags = cl.mem_flags
    source = cl.Buffer(context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=values)
    # Each probe stores one 32-bit word per invocation. Compare the bits, including the sign of zero.
    words = np.empty(values.shape, np.uint32)
    target = cl.Buffer(context, flags.WRITE_ONLY, words.nbytes)
    cl.Kernel(program, entry)(queue, values.shape, (1,), source, target)
    cl.enqueue_copy(queue, words, target).wait()
    return words


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"),
    reason="requires the pinned feature cache and an OpenCL device",
)
def test_native_opencl_conversion_probes_match_crossgl_on_device():
    cl = pytest.importorskip("pyopencl")
    device = next(
        d
        for p in cl.get_platforms()
        for d in p.get_devices()
        if d.available and d.compiler_available
    )
    checked, skipped = set(), []
    with cl.CommandQueue(cl.Context([device])) as queue:
        for feature in features.load("opencl", offline=True):
            if (
                feature.group not in {"as-type", "explicit-conversions"}
                or not feature.crossgl
            ):
                continue
            native = probes.build(feature, "opencl")
            if any(
                extension in native.source and extension not in device.extensions
                for extension in ("cl_khr_fp16", "cl_khr_fp64")
            ):
                skipped.append(feature.name)
                continue
            source = probes.build(feature, "crossgl")
            generated = runner.translate(source.source, source.suffix, "opencl", "cgl")
            values = _inputs(feature)
            expected = _execute(cl, queue, native.source, native.entry, values)
            actual = _execute(cl, queue, generated, "compute_main", values)
            np.testing.assert_array_equal(actual, expected, err_msg=feature.name)
            checked.add(feature.name)
    assert {
        "convert_int_rte",
        "convert_char_sat_rte",
        "convert_float",
        "convert_float_rtn",
        "convert_ulong_sat",
        "as_char",
    } <= checked
    print(
        f"Compared {len(checked)} conversions and bitcasts on {device.name}, missing extensions for {skipped}."
    )


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"),
    reason="requires an OpenCL device with 64-bit integers and double precision",
)
def test_opencl_full_width_conversion_results():
    """Exercise bits above the 32-bit result buffers used in the catalog."""
    import math

    cl = pytest.importorskip("pyopencl")
    device = next(
        d
        for p in cl.get_platforms()
        for d in p.get_devices()
        if d.available and d.compiler_available and "cl_khr_fp64" in d.extensions
    )
    context = cl.Context([device])
    flags = cl.mem_flags
    modes = {"rte": round, "rtn": math.floor, "rtp": math.ceil, "rtz": math.trunc}
    statements = []
    for index, mode in enumerate(modes):
        slot = f"i * 4u + {index}u"
        for target, output, source in (
            ("long_sat", "signedOut", "values"),
            ("ulong_sat", "unsignedOut", "values"),
            ("double", "wideOut", "wide"),
            ("float", "narrowOut", "narrow"),
        ):
            call = f"__cgl_convert_{target}_{mode}({source}[i])"
            statements.append(f"{output}[{slot}] = {call};")
    source = (
        """shader Limits {
        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            buffer float* values;
            buffer int64_t* wide;
            buffer int* narrow;
            buffer int64_t* signedOut;
            buffer uint64_t* unsignedOut;
            buffer double* wideOut;
            buffer float* narrowOut;
            void main() {
                uint i = gl_GlobalInvocationID.x;
    """
        + "\n".join(statements)
        + "} } }"
    )
    code = runner.translate(source, ".cgl", "opencl", "cgl")
    program = cl.Program(context, code).build(options=["-cl-std=CL3.0"])
    values = np.array(
        [
            0,
            -0.5,
            1.5,
            2.5,
            -2.5,
            2**45,
            -(2**45),
            2**63,
            -(2**63),
            2**64,
            -(2**64),
            np.inf,
            -np.inf,
            np.nan,
        ],
        np.float32,
    )

    def ties(bits, dtype):
        base = 1 << bits
        values = [sign * (base + n) for sign in (1, -1) for n in range(7)]
        return np.array(values, dtype=dtype)

    wide, narrow = ties(53, np.int64), ties(24, np.int32)

    def saturated(x, rounding, lo, hi):
        if np.isnan(x):
            return 0
        if np.isinf(x):
            return hi if x > 0 else lo
        return min(hi, max(lo, rounding(float(x))))

    def directed(x, mode, dtype):
        rounded = dtype(x)
        exact, nearest = int(x), int(rounded)
        if mode == "rtz":
            mode = "rtn" if exact >= 0 else "rtp"
        if mode == "rtp" and nearest < exact:
            return np.nextafter(rounded, dtype(np.inf))
        if mode == "rtn" and nearest > exact:
            return np.nextafter(rounded, dtype(-np.inf))
        return rounded

    expected = [
        np.array(
            [[saturated(x, op, lo, hi) for op in modes.values()] for x in values],
            dtype=dtype,
        )
        for dtype, lo, hi in (
            (np.int64, -(2**63), 2**63 - 1),
            (np.uint64, 0, 2**64 - 1),
        )
    ]
    expected += [
        np.array(
            [[directed(x, mode, dtype) for mode in modes] for x in inputs], dtype=dtype
        )
        for inputs, dtype in ((wide, np.float64), (narrow, np.float32))
    ]
    inputs = [
        cl.Buffer(context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=x)
        for x in (values, wide, narrow)
    ]
    outputs = [cl.Buffer(context, flags.WRITE_ONLY, x.nbytes) for x in expected]
    with cl.CommandQueue(context) as queue:
        kernel = cl.Kernel(program, "compute_main")
        kernel(queue, (len(values),), (1,), *inputs, *outputs)
        for reference, output in zip(expected, outputs):
            actual = np.empty_like(reference)
            cl.enqueue_copy(queue, actual, output).wait()
            np.testing.assert_array_equal(actual, reference)
