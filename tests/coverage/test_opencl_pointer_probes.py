"""Read through converted pointers and retain address queries on OpenCL C round trips."""

import os
from dataclasses import replace

import pytest

from tools.coverage import decorations, features, probes, runner, validators
from tools.coverage.features import opencl
from tools.coverage.model import (
    OPENCL_POINTER_FUNCTIONS,
    VOID,
    Feature,
    Param,
    Signature,
    Type,
)


def _feature(name):
    signature = opencl.specified(name)
    if name == "prefetch":
        signature = Signature(
            VOID, (Param(Type.other("const __global float *")), Param(Type("uint64")))
        )
    if name == "get_fence":
        signature = Signature(
            Type("uint", opaque="cl_mem_fence_flags"),
            (Param(Type.other("const void *")),),
        )
    return opencl.counterpart(Feature("opencl", "function", name, signature), set())


def _translations(feature):
    native = probes.build(feature, "opencl")
    counterpart = probes.build(feature, "crossgl")
    assert native.reads == counterpart.reads
    original = native.source
    intermediate = runner.translate(original, ".cl", "cgl", "opencl")
    return (
        original,
        runner.translate(counterpart.source, ".cgl", "opencl", "cgl"),
        runner.translate(original, ".cl", "opencl", "opencl"),
        runner.translate(intermediate, ".cgl", "opencl", "cgl"),
    )


@pytest.mark.parametrize("name", sorted(OPENCL_POINTER_FUNCTIONS))
def test_pointer_probe_preserves_native_operation_and_uses_a_bounded_address(name):
    feature = _feature(name)
    for source in _translations(feature):
        assert f"{name}(" in source
        assert not decorations.lost(feature, "opencl", source)
        mutant = source.replace(f"{name}(", "omitted(") + f"\n// {name}("
        assert name in decorations.lost(feature, "opencl", mutant)
        if name == "prefetch":
            assert "1u);" in source
            assert "outp[i] = fin[i];" in source
        elif name.startswith("to_"):
            assert ")[0];" in source
    for language in ("opencl", "crossgl"):
        assert name + "(" not in probes.build(feature, language, baseline=True).source
    if validators.available("opencl"):
        for check in (runner.run_input, runner.run_output):
            verdict = check(feature, "opencl")
            assert verdict.outcome == "supported", verdict.detail


def test_an_unmodelled_overload_cannot_borrow_the_pointer_probe():
    feature = replace(_feature("prefetch"), signature=Signature(VOID, ()))
    with pytest.raises(probes.ProbeError, match="overload"):
        probes.build(feature, "crossgl")


@pytest.mark.parametrize(
    "statement,reason",
    [
        ("prefetch(&item, 1u);", "global pointer"),
        ("prefetch(outp, 1.0);", "integer scalar"),
        ("prefetch(outp);", "element count"),
        ("to_local(item);", "pointer"),
        ("to_global(outp, outp);", "one pointer"),
        ("get_fence(1);", "pointer"),
    ],
)
def test_invalid_pointer_queries_are_refused(statement, reason):
    source = f"shader P {{ compute {{ buffer int* outp; void main() {{ int item = 0; {statement} }} }} }}"
    with pytest.raises(runner.Refused, match=reason):
        runner.translate(source, ".cgl", "opencl", "cgl")


def test_private_fence_query_and_argument_evaluation_survive_import():
    source = """kernel void probe(global uint *outp) {
        uint item = 1u;
        outp[0] = get_fence(&item);
        outp[1] = get_fence(&outp[item++]);
        outp[2] = item;
    }"""
    exported = runner.translate(source, ".cl", "cgl", "opencl")
    assert exported.count("get_fence(") == 2 and exported.count("item++") == 1
    translated = runner.translate(exported, ".cgl", "opencl", "cgl")
    assert translated.count("get_fence(") == 2 and translated.count("item++") == 1


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"),
    reason="requires the OpenCL device and feature cache",
)
def test_native_pointer_readbacks_and_guards():
    import numpy as np
    import pyopencl as cl

    device = next(
        d
        for p in cl.get_platforms()
        for d in p.get_devices()
        if d.available and d.compiler_available
    )
    context = cl.Context([device])
    queue = cl.CommandQueue(context)
    flags = cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR
    cases = {
        f.name: f
        for f in features.load("opencl", offline=True)
        if f.name in OPENCL_POINTER_FUNCTIONS
    }
    assert len(cases) == 5
    for name, feature in cases.items():
        values = (
            np.arange(-32, 32, dtype=np.float32 if name == "prefetch" else np.int32)
            * 17
            + 9
        )
        for index, code in enumerate(_translations(feature)):
            program = cl.Program(context, code).build(options=["-cl-std=CL3.0"])
            (kernel,) = program.all_kernels()
            output = np.full(values.size + 8, -183, dtype=values.dtype)
            source = cl.Buffer(context, flags, hostbuf=values)
            destination = cl.Buffer(context, flags, hostbuf=output)
            kernel(queue, (values.size,), (1,), source, destination)
            cl.enqueue_copy(queue, output, destination).wait()
            assert np.all(output[values.size :] == -183), name
            if index == 0:
                expected = output[: values.size].copy()
                if name == "get_fence":
                    # A device may include more than the global flag.
                    assert np.all(expected & 2)
                else:
                    np.testing.assert_array_equal(expected, values)
            else:
                np.testing.assert_array_equal(
                    output[: values.size], expected, err_msg=name
                )


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl"])
def test_folded_private_pointer_reads_and_writes_the_same_scalar(target):
    source = """
    __kernel void probe(__global int* iin, __global int* outp) {
        int item = iin[0];
        to_private(&item)[0u] = item + 5;
        outp[0] = to_private(&item)[0];
    }
    """
    translated = runner.translate(source, ".cl", target, "opencl")
    assert "to_private" not in translated and "item[" not in translated
    language = {"directx": "hlsl", "opengl": "glsl", "vulkan": "spirv", "wgsl": "wgsl"}[
        target
    ]
    if validators.available(language):
        verdict = validators.validate(language, translated, "compute")
        assert verdict.accepted, verdict.log
