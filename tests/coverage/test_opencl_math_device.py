"""Run both the native OpenCL C math overloads and their translated CrossGL probes."""

import os

import pytest

from crosstl.translator.semantics.opencl_intrinsics import OPENCL_MATH
from tools.coverage import features, probes, runner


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
    names = set(OPENCL_MATH) | {"cross"}
    assert len(names) == 40
    kernels, sources = {}, []
    for feature in features.load("opencl", offline=True):
        name = feature.name
        if name not in names:
            continue
        native = probes.build(feature, "opencl")
        probe = probes.build(feature, "crossgl")
        generated = runner.translate(probe.source, probe.suffix, "opencl", "cgl")
        assert f"{name}(" in generated
        # Link both variants into one program so each device needs just one build.
        kernels[name] = (f"reference_{name}", f"translated_{name}")
        for code, entry, unique in zip(
            (native.source, generated), (native.entry, "compute_main"), kernels[name]
        ):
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
                values = np.full((8, 4 if name == "cross" else 1), index + 1, np.uint32)
                output = buffer(values)
                cl.Kernel(program, entry)(queue, (8,), (1,), *inputs, output)
                cl.enqueue_copy(queue, values, output).wait()
                results.append(values)
            np.testing.assert_array_equal(*results, err_msg=name)
        # The standard probes consume the primary result. Check all three secondary outputs too.
        output = np.array([-0.5] + [99.0] * 5, np.float32)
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
        ]
        np.testing.assert_allclose(output, expected, rtol=2e-6)
    print(f"Compared {len(names)} OpenCL math operations on {device.name}")
