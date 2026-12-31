"""Metal output gives each entry its own argument table (#3629, #3664).

A Metal entry function takes its resources as parameters, and ``[[buffer(n)]]`` indexes that function's own
argument table, so two kernels of one file may bind different buffers at the same index. OpenCL C and CUDA input
hoist each kernel's parameters to program scope and mark them with their kernel; CrossGL declares a stage's own
resources in its stage block. Metal output passes such a declaration to its own entry only and checks its binding in
that entry's table. Before, it checked every binding program-wide and passed every resource to every kernel: it
refused two kernels whose ``<kernel>_Args`` blocks or buffers shared an index, and it bound the second kernel's
``out`` at the first kernel's index when two kernels named different buffers ``out``.

An artifact scoped to one entry (``entry_point=``) keeps only that entry's argument table. It used to keep the
other kernels' ``<kernel>_Args`` blocks whenever they had a member of the same name, and their buffers of the same
name, and then refused the overlapping binding or the differing declaration.
"""

import re
import shutil
import struct
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.metal_refusals import MetalLoweringRefused

TWO_SCALAR_KERNELS = """
extern "C" __global__ void fill(float* x, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { x[i] = 1.0f; }
}
extern "C" __global__ void scale(float* x, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { x[i] = x[i] * 2.0f; }
}
"""

OPENCL_SHARED_INDEX = """
__kernel void k1(__global const float* a, __global float* b) {
    size_t i = get_global_id(0);
    b[i] = a[i];
}

__kernel void k2(__global float* x) {
    size_t i = get_global_id(0);
    x[i] = 1.0f;
}
"""

CUDA_SHARED_INDEX = """
__global__ void k1(const float* a, float* b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    b[i] = a[i];
}

__global__ void k2(float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    x[i] = 1.0f;
}
"""

# Both kernels name a buffer `out`, at different indices.
CUDA_SAME_NAME = """
__global__ void k1(const float* a, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = a[i] + 1.0f;
}

__global__ void k2(float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = 7.0f;
}
"""

CROSSGL_STAGE_BUFFERS = """
shader S {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        layout(binding = 0) buffer float* a;
        layout(binding = 1) buffer float* out;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            out[i] = a[i] * 3.0;
        }
    }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        layout(binding = 0) buffer float* out;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            out[i] = 5.0;
        }
    }
}
"""

# A shader-scope helper that names `out` becomes a function of each stage that calls it, reading that stage's `out`.
CROSSGL_SHARED_HELPER = """
shader S {
    void store(uint i, float v) {
        out[i] = v;
    }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        layout(binding = 1) buffer float* out;
        void main() {
            store(gl_GlobalInvocationID.x, 4.0);
        }
    }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        layout(binding = 0) buffer float* out;
        void main() {
            store(gl_GlobalInvocationID.x, 9.0);
        }
    }
}
"""

# Two stages declare different functions named `helper`.
CROSSGL_STAGE_HELPERS = """
shader S {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        layout(binding = 0) buffer float* a;
        float helper(float v) { return v * 2.0; }
        void main() {
            uint i = gl_GlobalInvocationID.x;
            a[i] = helper(a[i]);
        }
    }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        layout(binding = 0) buffer float* b;
        float helper(float v) { return v + 1.0; }
        void main() {
            uint i = gl_GlobalInvocationID.x;
            b[i] = helper(b[i]);
        }
    }
}
"""


# Two kernels whose `part` buffers differ in access, as in a histogram's partial and merge kernels.
CUDA_SAME_NAME_ACCESS = """
__global__ void partial(float* part, const float* data) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    part[i] = data[i] + 1.0f;
}
__global__ void merge(float* hist, const float* part) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    hist[i] = part[i] * 2.0f;
}
"""


PAIR = "struct Pair { float x; float y; };\n"
READ_PAIRS = """
extern "C" __global__ void peek(const void *data, float *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const Pair *view = (const Pair *)data;
    out[i] = view[i].x;
}
"""
WRITE_PAIRS = """
extern "C" __global__ void fill(void *data) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    Pair *view = (Pair *)data;
    view[i].x = 10.0f;
}
"""


def _translate(tmp_path, name, source, entry_point=None):
    path = tmp_path / name
    path.write_text(source)
    if entry_point is None:
        return crosstl.translate(str(path), backend="metal")
    return crosstl.translate(str(path), backend="metal", entry_point=entry_point)


def _kernel(metal, name):
    """The signature and body of kernel ``name``, up to the next kernel."""
    start = metal.index(f"kernel void {name}(")
    end = metal.find("kernel void ", start + 1)
    text = metal[start:] if end < 0 else metal[start:end]
    # clang-format, when it is installed, writes `float* a`; without it the output
    # reads `float *a`. Compare one spelling.
    return re.sub(r"\s*([*&])\s*", r" \1", text)


def _compile(tmp_path, metal):
    if shutil.which("xcrun") is None:
        return
    source = tmp_path / "out.metal"
    source.write_text(metal)
    result = subprocess.run(
        [
            "xcrun",
            "-sdk",
            "macosx",
            "metal",
            "-c",
            str(source),
            "-o",
            str(tmp_path / "out.air"),
        ],
        capture_output=True,
        text=True,
    )
    if "unable to find utility" in result.stderr:
        return
    assert result.returncode == 0, result.stderr


def _device():
    metal = pytest.importorskip("Metal")
    device = metal.MTLCreateSystemDefaultDevice()
    if device is None:
        pytest.skip("no Metal device")
    return metal, device


def _run(source, kernel, buffers, count, constants=None):
    """Dispatch ``count`` threads of ``kernel`` with float ``buffers`` (index -> values); return every buffer."""
    metal, device = _device()
    options = metal.MTLCompileOptions.new()
    options.setMathMode_(metal.MTLMathModeSafe)
    library, error = device.newLibraryWithSource_options_error_(source, options, None)
    assert library is not None, error
    pipeline, error = device.newComputePipelineStateWithFunction_error_(
        library.newFunctionWithName_(kernel), None
    )
    assert pipeline is not None, error
    commands = device.newCommandQueue().commandBuffer()
    encoder = commands.computeCommandEncoder()
    encoder.setComputePipelineState_(pipeline)
    handles = {}
    for index, values in buffers.items():
        data = struct.pack(f"{len(values)}f", *values)
        handles[index] = device.newBufferWithBytes_length_options_(data, len(data), 0)
        encoder.setBuffer_offset_atIndex_(handles[index], 0, index)
    for index, data in (constants or {}).items():
        encoder.setBytes_length_atIndex_(data, len(data), index)
    encoder.dispatchThreads_threadsPerThreadgroup_(
        metal.MTLSizeMake(count, 1, 1), metal.MTLSizeMake(1, 1, 1)
    )
    encoder.endEncoding()
    commands.commit()
    commands.waitUntilCompleted()
    return {
        index: list(
            struct.unpack(
                f"{len(buffers[index])}f",
                handle.contents().as_buffer(4 * len(buffers[index])),
            )
        )
        for index, handle in handles.items()
    }


@pytest.mark.parametrize("suffix,prefix", [("cu", "kernel_"), ("hip", "")])
@pytest.mark.parametrize("reader_first", [True, False])
def test_generic_views_keep_their_own_entry_access(
    tmp_path, suffix, prefix, reader_first
):
    kernels = READ_PAIRS + WRITE_PAIRS if reader_first else WRITE_PAIRS + READ_PAIRS
    metal = _translate(tmp_path, "views." + suffix, PAIR + kernels)

    peek, fill = _kernel(metal, prefix + "peek"), _kernel(metal, prefix + "fill")
    assert "const device Pair *view = reinterpret_cast<const device Pair *>" in peek
    assert "device Pair *view = reinterpret_cast<device Pair *>" in fill
    _compile(tmp_path, metal)


def test_generic_views_run_with_independent_argument_tables(tmp_path):
    metal = _translate(tmp_path, "views.cu", PAIR + READ_PAIRS + WRITE_PAIRS)
    pairs = [2.0, 3.0, -4.0, 5.0, -6.0, 7.0]
    read = _run(metal, "kernel_peek", {0: pairs, 1: [0.0, 0.0, 42.0]}, 2)
    assert read == {0: pairs, 1: [2.0, -4.0, 42.0]}
    written = _run(metal, "kernel_fill", {0: pairs}, 2)
    assert written == {0: [10.0, 3.0, 10.0, 5.0, -6.0, 7.0]}


@pytest.mark.parametrize("write", ["view[i].x = 1.0f;", "save(view, i);"])
def test_another_entry_cannot_make_a_generic_view_writable(tmp_path, write):
    helper = "__device__ void save(Pair *p, int i) { p[i].x = 1.0f; }\n"
    invalid = READ_PAIRS.replace("const Pair", "Pair").replace(
        "out[i] = view[i].x;", write
    )
    with pytest.raises(MetalLoweringRefused, match="writes through .*read-only device"):
        _translate(tmp_path, "readonly.cu", PAIR + helper + invalid + WRITE_PAIRS)


COUNT = """
__kernel void count_items(__global float *counts, int n) {
    counts[0] = (float)n;
}
"""

DIRECTIONS = """
float direction(float n) { return sign(n); }

__kernel void directions(__global float *result, float n) {
    result[0] = sign(n);
}
__kernel void pair(__global float *xy, float2 n) {
    xy[0] = sign(n).x;
    xy[1] = sign(n).y;
}
__kernel void from_local(__global float *values, float value) {
    float n = value;
    values[0] = sign(n) + direction(n);
}
"""


@pytest.mark.parametrize(
    "source",
    [COUNT + DIRECTIONS, DIRECTIONS + COUNT],
    ids=["integer_first", "integer_last"],
)
def test_each_kernel_uses_its_own_argument_types(tmp_path, source):
    metal = _translate(tmp_path, "directions.cl", source)
    assert "crosstl_sign_" not in metal
    assert "sign(directions_Args.n)" in _kernel(metal, "kernel_directions")
    assert "sign(pair_Args.n).x" in _kernel(metal, "kernel_pair")
    assert "sign(n) + direction(n)" in _kernel(metal, "kernel_from_local")
    assert "return sign(n);" in metal
    for entry in ("directions", "pair", "from_local"):
        selected = _translate(tmp_path, "directions.cl", source, entry)
        name = f"kernel_{entry}"
        # The next kernel's banner belongs to the surrounding module.
        complete = _kernel(metal, name).partition("// Compute Shader")[0].strip()
        assert _kernel(selected, name).strip() == complete
    _compile(tmp_path, metal)


REAL = 'extern "C" __global__ void earlier(float *out, float n) { out[0] = n; }\n'
INTEGER = (
    'extern "C" __global__ void remainder3(float *dst, int n) { dst[0] = n % 3; }\n'
)


@pytest.mark.parametrize("extension", ["cu", "hip"])
@pytest.mark.parametrize(
    "source", [REAL + INTEGER, INTEGER + REAL], ids=["float_first", "float_last"]
)
def test_integer_remainders_do_not_use_a_sibling_float_parameter(
    tmp_path, extension, source
):
    path = f"remainder.{extension}"
    for entry in (None, "remainder3"):
        metal = _translate(tmp_path, path, source, entry)
        assert "n % 3" in metal
        assert "fmod(" not in metal
        _compile(tmp_path, metal)


def test_entry_argument_types_on_metal(tmp_path):
    metal = _translate(tmp_path, "directions.cl", COUNT + DIRECTIONS)
    for entry, value, expected in [
        ("directions", struct.pack("f", 0.25), [1.0, 42.0, 43.0]),
        ("pair", struct.pack("ff", -0.25, 0.75), [-1.0, 1.0, 43.0]),
        ("from_local", struct.pack("f", -0.25), [-2.0, 42.0, 43.0]),
    ]:
        result = _run(metal, f"kernel_{entry}", {0: [41.0, 42.0, 43.0]}, 1, {1: value})
        assert result[0] == expected

    metal = _translate(tmp_path, "remainder.cu", REAL + INTEGER)
    # As a float, 16_777_217 rounds down, changing its remainder from 2 to 1.
    result = _run(
        metal,
        "kernel_remainder3",
        {0: [41.0, 42.0]},
        1,
        {1: struct.pack("i", 16_777_217)},
    )
    assert result[0] == [2.0, 42.0]


def test_two_cuda_kernels_take_their_own_args_block_at_the_same_index(tmp_path):
    metal = _translate(tmp_path, "k.cu", TWO_SCALAR_KERNELS)
    fill, scale = _kernel(metal, "kernel_fill"), _kernel(metal, "kernel_scale")
    assert "constant fill_Args &fill_Args [[buffer(1)]]" in fill
    assert "scale_Args" not in fill
    assert "constant scale_Args &scale_Args [[buffer(1)]]" in scale
    assert "fill_Args" not in scale
    assert "fill_Args.n" in fill and "scale_Args.n" in scale
    _compile(tmp_path, metal)


def test_two_cuda_kernels_with_args_blocks_compute_their_sources(tmp_path):
    metal = _translate(tmp_path, "k.cu", TWO_SCALAR_KERNELS)
    n = struct.pack("I", 3)
    filled = _run(metal, "kernel_fill", {0: [0.0] * 5}, 5, {1: n})[0]
    assert filled == [1.0, 1.0, 1.0, 0.0, 0.0]
    scaled = _run(metal, "kernel_scale", {0: [1.0, 2.0, 3.0, 4.0, 5.0]}, 5, {1: n})[0]
    assert scaled == [2.0, 4.0, 6.0, 4.0, 5.0]


@pytest.mark.parametrize(
    "name, source",
    [("k.cl", OPENCL_SHARED_INDEX), ("k.cu", CUDA_SHARED_INDEX)],
)
def test_kernels_bind_different_buffers_at_the_same_index(tmp_path, name, source):
    metal = _translate(tmp_path, name, source)
    k1, k2 = _kernel(metal, "kernel_k1"), _kernel(metal, "kernel_k2")
    assert "*a [[buffer(0)]]" in k1 and "*b [[buffer(1)]]" in k1
    assert "*x [[buffer(0)]]" in k2
    assert " a [[" not in k2 and "*a" not in k2 and "*b" not in k2
    assert "*x" not in k1
    _compile(tmp_path, metal)
    copied = _run(metal, "kernel_k1", {0: [1.0, 2.0, 3.0], 1: [0.0] * 3}, 3)
    assert copied[1] == [1.0, 2.0, 3.0]
    assert _run(metal, "kernel_k2", {0: [0.0] * 3}, 3)[0] == [1.0] * 3


def test_kernels_that_name_different_buffers_alike_bind_each_at_its_own_index(
    tmp_path,
):
    metal = _translate(tmp_path, "k.cu", CUDA_SAME_NAME)
    k1, k2 = _kernel(metal, "kernel_k1"), _kernel(metal, "kernel_k2")
    assert "*out [[buffer(1)]]" in k1
    # k2's `out` is its buffer 0; Metal output used to pass k1's `out` at buffer 1 to k2 as well.
    assert "[[buffer(0)]]" in k2 and "[[buffer(1)]]" not in k2
    _compile(tmp_path, metal)
    first = _run(metal, "kernel_k1", {0: [1.0, 2.0], 1: [0.0, 0.0]}, 2)
    assert first[1] == [2.0, 3.0]
    assert _run(metal, "kernel_k2", {0: [0.0, 0.0]}, 2)[0] == [7.0, 7.0]


def test_crossgl_stage_buffers_bind_in_their_own_entry(tmp_path):
    metal = _translate(tmp_path, "s.cgl", CROSSGL_STAGE_BUFFERS)
    first, second = _kernel(metal, "kernel_main"), _kernel(metal, "kernel_main_2")
    assert "*a [[buffer(0)]]" in first and "*out [[buffer(1)]]" in first
    assert "[[buffer(0)]]" in second and "[[buffer(1)]]" not in second
    _compile(tmp_path, metal)
    tripled = _run(metal, "kernel_main", {0: [1.0, 2.0], 1: [0.0, 0.0]}, 2)
    assert tripled[1] == [3.0, 6.0]
    assert _run(metal, "kernel_main_2", {0: [0.0, 0.0]}, 2)[0] == [5.0, 5.0]


def test_a_shared_helper_reads_the_buffer_of_the_entry_that_calls_it(tmp_path):
    metal = _translate(tmp_path, "s.cgl", CROSSGL_SHARED_HELPER)
    _compile(tmp_path, metal)
    first = _run(metal, "kernel_main", {1: [0.0, 0.0]}, 2)
    assert first[1] == [4.0, 4.0]
    second = _run(metal, "kernel_main_2", {0: [0.0, 0.0]}, 2)
    assert second[0] == [9.0, 9.0]


@pytest.mark.parametrize("size", ["2", ""], ids=["direct", "argument-buffer"])
def test_overloads_forward_resources_for_each_entry(tmp_path, size):
    source = """
shader S {
    cbuffer Config @binding(4) { float gain; };
    uniform sampler2D tex[SIZE];
    void store(float v) { out[0] = gain + textureLod(tex[int(v)], vec2(0.5), 0.0).x; }
    void store(int v) { out[1] = float(v); }
    void relay(float v) { store(v); }
    void relay(int v) { out[2] = float(v); }
    compute {
        layout(binding = 1) buffer float* out;
        void main() { float v = 0.0; relay(v); relay(1); store(2); }
    }
    compute {
        layout(binding = 2) buffer float* out;
        void main() { float v = 1.0; relay(v); relay(2); store(3); }
    }
}
"""
    path = tmp_path / "overloads.cgl"
    path.write_text(source.replace("SIZE", size))
    metal = crosstl.translate(str(path), backend="metal", format_output=False)
    for index, suffix in enumerate(("", "_1")):
        output = f"out{suffix}"
        resources = f"tex, {output}, texSampler" if size else f"{output}, tex"
        for name in ("store", "relay"):
            definitions = re.findall(rf"void {name}{suffix}\(([^)]*)\)", metal)
            assert len(definitions) == 2
            for params in definitions:
                assert "constant Config& config" in params
                assert f"device float* {output}" in params
                assert (
                    "array<sampler, 2> texSampler" if size else "tex_slot* tex"
                ) in params
        assert f"store{suffix}(v, config, {resources});" in metal
        assert f"relay{suffix}(v, config, {resources});" in metal
        assert f"store{suffix}({index + 2}, config, {resources});" in metal
    _compile(tmp_path, metal)


def test_explicit_texture_argument_keeps_its_own_value_in_an_overload(tmp_path):
    path = tmp_path / "overloads.cgl"
    path.write_text("""
shader S {
    texture2D tex;
    texture2D other;
    sampler smp;
    float lookup(float v) { return textureLod(tex, smp, vec2(v), 0.0).x; }
    float lookup(texture2D tex) { return textureLod(tex, smp, vec2(0.0), 0.0).x; }
    compute {
        buffer float* out;
        void main() { out[0] = lookup(1.0) + lookup(other); }
    }
}
""")
    metal = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "lookup(texture2d<float> tex_, texture2d<float> tex, sampler smp)" in metal
    assert "return tex_.sample(smp," in metal
    assert "lookup(other, tex, smp)" in metal
    _compile(tmp_path, metal)


def test_stage_functions_of_one_name_in_two_stages_stay_two_functions(tmp_path):
    metal = _translate(tmp_path, "s.cgl", CROSSGL_STAGE_HELPERS)
    _compile(tmp_path, metal)
    assert _run(metal, "kernel_main", {0: [1.0, 2.0]}, 2)[0] == [2.0, 4.0]
    assert _run(metal, "kernel_main_2", {0: [1.0, 2.0]}, 2)[0] == [2.0, 3.0]


@pytest.mark.parametrize("entry, other", [("fill", "scale"), ("scale", "fill")])
def test_an_entry_artifact_takes_only_its_own_args_block(tmp_path, entry, other):
    metal = _translate(tmp_path, "k.cu", TWO_SCALAR_KERNELS, entry_point=entry)
    assert f"constant {entry}_Args &{entry}_Args [[buffer(1)]]" in _kernel(
        metal, f"kernel_{entry}"
    )
    assert f"{other}_Args" not in metal and f"kernel_{other}" not in metal
    _compile(tmp_path, metal)
    n = struct.pack("I", 3)
    result = _run(metal, f"kernel_{entry}", {0: [1.0, 2.0, 3.0, 4.0]}, 4, {1: n})[0]
    expected = {"fill": [1.0, 1.0, 1.0, 4.0], "scale": [2.0, 4.0, 6.0, 4.0]}
    assert result == expected[entry]


def _binds(kernel, name, index):
    # clang-format writes "float *part", the unformatted output "float* part".
    pattern = rf"\*\s*{name} \[\[buffer\({index}\)\]\]"
    return re.search(pattern, kernel) is not None


def test_entry_artifacts_of_kernels_naming_buffers_alike_bind_their_own(tmp_path):
    path = tmp_path / "k.cu"
    path.write_text(CUDA_SAME_NAME_ACCESS)
    artifacts = crosstl.translate_entries(str(path), "metal", ["partial", "merge"])
    partial, merge = artifacts["partial"], artifacts["merge"]
    assert partial == _translate(tmp_path, "k.cu", CUDA_SAME_NAME_ACCESS, "partial")
    partial_kernel = _kernel(partial, "kernel_partial")
    assert _binds(partial_kernel, "part", 0) and _binds(partial_kernel, "data", 1)
    merge_kernel = _kernel(merge, "kernel_merge")
    assert _binds(merge_kernel, "hist", 0)
    assert _binds(merge_kernel, "part", 1)
    assert "kernel_merge" not in partial and "kernel_partial" not in merge
    for metal in (partial, merge):
        _compile(tmp_path, metal)
    values = [0.0, 1.0, 2.0, 3.0]
    assert _run(partial, "kernel_partial", {0: [0.0] * 4, 1: values}, 4)[0] == [
        1.0,
        2.0,
        3.0,
        4.0,
    ]
    assert _run(merge, "kernel_merge", {0: [0.0] * 4, 1: values}, 4)[0] == [
        0.0,
        2.0,
        4.0,
        6.0,
    ]


def test_only_search_reachable_helpers_for_readers_of_a_renamed_buffer(monkeypatch):
    from crosstl.translator.codegen import metal_argument_tables as tables
    from crosstl.translator.codegen.metal_codegen import MetalCodeGen
    from crosstl.translator.source_registry import (
        SOURCE_REGISTRY,
        register_default_sources,
    )

    source = """
shader S {
    void store(float value) { out[0] = value; }
    void first() { store(4.0); }
    void relay() { store(9.0); }
    compute {
        layout(binding = 1) buffer float* out;
        void main() { first(); }
    }
    compute {
        layout(binding = 0) buffer float* out;
        void main() { relay(); }
    }
}
"""
    visited = set()
    called_names = tables._called_names

    def record(function):
        visited.add(function.name)
        return called_names(function)

    monkeypatch.setattr(tables, "_called_names", record)
    register_default_sources()
    program = SOURCE_REGISTRY.get("cgl").parse(source)
    assigned = tables.assign_metal_argument_tables(program, MetalCodeGen())
    # Only the second entry renames out. Its helper calls store indirectly.
    assert "first" not in visited
    functions = {f.name: f for f in assigned.functions}
    assert set(functions) == {"first", "relay", "store", "relay_1", "store_1"}
    assert called_names(functions["first"]) == {"store"}
    assert called_names(functions["relay_1"]) == {"store_1"}
