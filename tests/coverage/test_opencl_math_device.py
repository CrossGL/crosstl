"""Run both the native OpenCL C math overloads and their translated CrossGL probes."""

import os

import pytest

from crosstl.translator.semantics.opencl_intrinsics import APPROXIMATE_MATH, OPENCL_MATH
from tools.coverage import features, opencl_results, probes, runner


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"),
    reason="requires the pinned feature cache and an OpenCL device",
)
def test_opencl_math_against_native_overloads():
    import numpy as np

    cl = pytest.importorskip("pyopencl")
    device = next(
        d
        for p in cl.get_platforms()
        for d in p.get_devices()
        if d.available and d.compiler_available
    )
    context = cl.Context([device])
    names = set(OPENCL_MATH) | {"cross", "mad", "fma"}
    assert len(names) == 43
    kernels, sources, widths = {}, [], {}
    for feature in features.load("opencl", offline=True):
        name = feature.name
        if name not in names:
            continue
        native = probes.build(feature, "opencl")
        widths[name] = (
            4 if name == "cross" else 2 if opencl_results.accepts(feature) else 1
        )
        probe = probes.build(feature, "crossgl")
        generated = runner.translate(probe.source, probe.suffix, "opencl", "cgl")
        assert f"{name}(" in generated
        # Build the reference, CrossGL output and saved-source round trips together.
        variants = [(native.source, native.entry), (generated, "compute_main")]
        if name in APPROXIMATE_MATH or name in {"mad", "fma"}:
            hub = runner.translate(native.source, native.suffix, "cgl", "opencl")
            roundtrip = runner.translate(hub, ".cgl", "opencl", "cgl")
            assert f"{name}(" in roundtrip
            variants.append((roundtrip, native.entry))
        kernels[name] = []
        for index, (code, entry) in enumerate(variants):
            unique = f"check_{index}_{name}"
            kernels[name].append(unique)
            sources.append(code.replace(f"void {entry}(", f"void {unique}("))
    assert set(kernels) == names
    sources.append(
        runner.translate(
            """
        shader Extra {
            compute {
                layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
                buffer float* o;
                void main() {
                    float x = o[0];
                    vec2 pair = vec2(0.0);
                    int signum;
                    o[0] = fract(x, o[1]);
                    o[2] = sincos(x, pair.y);
                    o[3] = pair.y;
                    o[4] = lgamma_r(x, signum);
                    o[5] = float(signum);
                    ivec2 quotient = ivec2(23, 42);
                    o[6] = remquo(x, 0.1875, quotient.y);
                    o[7] = float(quotient.y);
                    o[8] = float(quotient.x);
                }
            }
        }""",
            ".cgl",
            "opencl",
            "cgl",
        )
    )
    program = cl.Program(context, "\n".join(sources)).build(options=["-cl-std=CL3.0"])
    flags = cl.mem_flags

    def buffer(values):
        return cl.Buffer(
            context, flags.READ_WRITE | flags.COPY_HOST_PTR, hostbuf=values
        )

    # Values in the domains of all the approximate functions. The cross probe reads two consecutive float4s.
    values = np.array([0.25, 0.5, 1.0, 0.75, 1.25, 0.625, 0.875, 0.375] * 2, np.float32)
    # Include products that distinguish fused and separate rounding on PoCL.
    values[:3] = np.random.default_rng(0).uniform(0.0625, 0.9375, 3)
    source = buffer(values)
    powers = buffer(np.array([-3, -2, -1, 1, 2, 3, 4, 5], np.int32))
    payloads = buffer(np.arange(8, dtype=np.uint32))
    with cl.CommandQueue(context) as queue:
        for name, entries in kernels.items():
            inputs = [payloads if name == "nan" else source]
            if name in ("pown", "rootn"):
                inputs.append(powers)
            results = []
            for index, entry in enumerate(entries):
                # Compare all bits, including the sign of zero and NaN payloads.
                values = np.full((8, widths[name]), index + 1, np.uint32)
                output = buffer(values)
                cl.Kernel(program, entry)(queue, (8,), (1,), *inputs, output)
                cl.enqueue_copy(queue, values, output).wait()
                results.append(values)
            for actual in results[1:]:
                np.testing.assert_array_equal(results[0], actual, err_msg=name)
        # Also check nontrivial out arguments, including vector components.
        output = np.array([-0.5] + [99.0] * 8, np.float32)
        stored = buffer(output)
        cl.Kernel(program, "compute_main")(queue, (1,), (1,), stored)
        cl.enqueue_copy(queue, output, stored).wait()
        expected = [
            0.5,
            -1.0,
            np.sin(-0.5),
            np.cos(-0.5),
            np.log(2 * np.sqrt(np.pi)),
            -1.0,
            0.0625,
            -3.0,
            23.0,
        ]
        np.testing.assert_allclose(output, expected, rtol=2e-6)
    print(f"Compared {len(names)} OpenCL math operations on {device.name}")


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires an OpenCL device"
)
@pytest.mark.parametrize("source,suffix", [("cuda", ".cu"), ("hip", ".hip")])
def test_binary64_trig_results_on_opencl(source, suffix):
    import numpy as np

    from tests.conformance.libm64_accuracy import reference, ulp_error

    cl = pytest.importorskip("pyopencl")
    device = next(
        d
        for p in cl.get_platforms()
        for d in p.get_devices()
        if d.available and d.compiler_available and d.double_fp_config
    )
    code = runner.translate(
        """
        extern "C" __global__ void wave(const double* xs, double* out) {
            unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
            double x = xs[i];
            double s;
            double c;
            sincos(x, &s, &c);
            out[4*i] = sin(x);
            out[4*i + 1] = cos(x);
            out[4*i + 2] = s;
            out[4*i + 3] = c;
        }
        """,
        suffix,
        "opencl",
        source,
    )
    # Signed zero, subnormals, cancellation close to pi/2 and the largest range reduction.
    x = np.array(
        [
            0.0,
            -0.0,
            5e-324,
            -5e-324,
            0.625,
            -np.pi / 2,
            2.0**19 * np.pi / 2,
            6381956970095103 * 2.0**797,
            -np.finfo(float).max,
            np.inf,
            -np.inf,
            np.nan,
        ]
    )
    results = np.full((len(x) + 1, 4), 849.0)
    context = cl.Context([device])
    program = cl.Program(context, code).build(options=["-cl-std=CL3.0"])
    flags = cl.mem_flags
    src = cl.Buffer(context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=x)
    dst = cl.Buffer(context, flags.READ_WRITE | flags.COPY_HOST_PTR, hostbuf=results)
    with cl.CommandQueue(context) as queue:
        cl.Kernel(program, "wave")(queue, (len(x),), (1,), src, dst)
        cl.enqueue_copy(queue, results, dst).wait()
    assert np.all(results[-1] == 849.0)
    values = results[:-1]
    np.testing.assert_array_equal(
        values[:, :2].view(np.uint64), values[:, 2:].view(np.uint64)
    )
    np.testing.assert_array_equal(values[:2, 0].view(np.uint64), x[:2].view(np.uint64))
    assert np.all(values[:2, 1] == 1.0)
    assert np.isnan(values[~np.isfinite(x)]).all()
    for value, row in zip(x, values):
        if np.isfinite(value) and value != 0.0:
            for name, actual in zip(("sin", "cos"), row[:2]):
                assert ulp_error(actual, reference(name, float(value))) <= 2.0, (
                    name,
                    value,
                )
