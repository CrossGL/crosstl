"""Atomic types that a CrossGL program names for shared memory: ``groupshared atomic_uint bins[16]``."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

TARGETS = ("metal directx opengl vulkan wgsl slang cuda hip opencl rust mojo").split()

SOURCE = """shader Histogram {
    struct Range { atomic_int low; uint plain; atomic_uint seen[2]; };
    struct Unused { atomic_uint count; };
    groupshared atomic_uint bins[4];
    groupshared atomic_int total;
    groupshared atomic<uint> mask;
    groupshared Range ranges[2];
    RWStructuredBuffer<atomic_uint> counts @register(u0);
    RWStructuredBuffer<Range> stored @register(u1);
    RWStructuredBuffer<uint> o @register(u2);
    compute { layout(local_size_x = 8) in;
        void main(uint i @ gl_LocalInvocationIndex) {
            if (i < 4u) { atomicExchange(bins[i], 0u); }
            if (i == 0u) {
                atomicExchange(total, 0); atomicExchange(mask, 0u);
                atomicExchange(ranges[1].low, 100); atomicExchange(ranges[1].seen[1], 0u);
            }
            workgroupBarrier();
            atomicAdd(bins[i % 4u], i);
            atomicAdd(total, -2);
            atomicOr(mask, 1u << i);
            atomicMin(ranges[1].low, 5 - int(i));
            atomicAdd(ranges[1].seen[1], 3u);
            uint old = atomicAdd(counts[i], 10u);
            atomicMax(stored[0].low, int(i) * 2);
            atomicAdd(stored[0].seen[1], 1u);
            workgroupBarrier();
            uint seen = atomicAdd(ranges[1].seen[1], 0u);
            int low = atomicAdd(ranges[1].low, 0);
            if (i < 4u) { o[i] = atomicAdd(bins[i], 0u); }
            if (i == 4u) { o[i] = uint(atomicAdd(total, 0) + 100); }
            if (i == 5u) { o[i] = atomicAdd(mask, 0u); }
            if (i == 6u) { o[i] = seen * 1000u + uint(low + 10); }
            if (i == 7u) { o[i] = old; }
        } }
}
"""


def _translate(tmp_path, source, target):
    path = tmp_path / "program.cgl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", TARGETS)
def test_atomic_types_of_shared_memory_translate(tmp_path, target):
    code = _translate(tmp_path, SOURCE, target)
    if target == "opencl":
        # Shared declarations keep scalar types. Global accesses alone use
        # atomic pointers to get device scope without changing storage layout.
        assert "__local uint bins[4];" in code
        assert "__local int total;" in code
        assert "__global uint* counts" in code
        assert "(volatile __global atomic_uint*)&counts[i]" in code
        assert "(volatile __global atomic_int*)&stored[0].low" in code
        declarations = code.replace("(volatile __global atomic_uint*)", "").replace(
            "(volatile __global atomic_int*)", ""
        )
        assert "atomic_uint" not in declarations and "atomic_int" not in declarations
    elif target in {"directx", "opengl", "slang", "cuda", "hip", "mojo"}:
        assert "atomic_uint" not in code and "atomic_int" not in code
    language = VALUE_TARGETS.get(target, target) or "spirv"
    if language in {"mojo", "rust"} or not validators.available(language):
        return
    verdict = validators.validate(language, code, "compute")
    assert verdict.accepted, verdict.log


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_atomic_types_of_shared_memory_count(tmp_path, target):
    buffers = [("I", list(range(8))), ("i", [3, 7, 1, 2]), ("I", [0] * 8)]
    counts, stored, o = kernel_values(
        tmp_path, SOURCE, target, buffers, 1, suffix=".cgl"
    )
    assert list(counts) == [10 + i for i in range(8)]
    assert list(stored) == [14, 7, 1, 10]
    assert list(o) == [4, 6, 8, 10, 84, 255, 24008, 7]


COUNTER = """shader Counted {
    layout(binding = 0, offset = 0) uniform atomic_uint hits;
    groupshared atomic_uint bins[4];
    compute { layout(local_size_x = 1) in;
        void main() { atomicAdd(bins[0], 1u); uint n = atomicCounterIncrement(hits); } }
}
"""


def test_an_atomic_counter_stays_beside_a_shared_atomic(tmp_path):
    code = _translate(tmp_path, COUNTER, "opengl")
    assert "uniform atomic_uint hits;" in code
    assert "shared uint bins[4];" in code
    code = _translate(tmp_path, COUNTER, "directx")
    assert "groupshared uint bins[4];" in code
    assert "RWStructuredBuffer<uint> atomicCounters0" in code


def test_crossgl_output_and_program_types_keep_the_names(tmp_path):
    assert "atomic_uint bins[4]" in _translate(tmp_path, SOURCE, "cgl")
    source = """shader S { struct atomic_int { float x; };
        groupshared atomic_int cell; RWStructuredBuffer<float> o;
        compute { layout(local_size_x = 1) in; void main() { cell.x = 2.5; o[0] = cell.x; } } }"""
    assert "groupshared atomic_int cell" in _translate(tmp_path, source, "directx")
