"""``thread_elements()`` of Metal's SIMD-group matrices, in targets without such matrices."""

import json

import pytest

import crosstl
from crosstl.project import ProjectConfig, translate_project
from tests.kernel_value_helpers import run_code
from tools.coverage import validators

# The compute languages of the targets with software subgroups, which have 32 lanes on any device.
SOFTWARE = {"directx": "hlsl", "opengl": "glsl"}
SIZE = 8


def held(lane):
    """The row and the two columns that ``lane`` holds, as llama.cpp's ``mul_mv_mma`` computes them."""
    quad = lane // 4
    column = (quad & 2) * 2 + lane % 2 * 2
    return (quad & 4) + lane // 2 % 4, (column, column + 1)


def lanes_of(matrix):
    """``matrix``, 64 numbers by row, as the 32 lanes hold it: element ``e`` of lane ``l`` is number ``2 * l + e``."""
    return [
        matrix[row * SIZE + column]
        for row, columns in map(held, range(32))
        for column in columns
    ]


def product(a, b, start=None):
    start = start or [0.0] * 64
    return [
        start[row * SIZE + column]
        + sum(a[row * SIZE + k] * b[k * SIZE + column] for k in range(SIZE))
        for row in range(SIZE)
        for column in range(SIZE)
    ]


A = [float((k * 37) % 23 - 11) for k in range(64)]
B = [float((k * 29) % 31 - 15) / 4 for k in range(64)]
KERNEL = """#include <metal_stdlib>
using namespace metal;
template <typename T>
inline void put(thread simdgroup_matrix<T, 8, 8>& m, device const float* from, uint lane) {{
    for (uint e = 0; e < 2; ++e) {{ m.thread_elements()[e] = T(from[lane * 2 + e]); }}
}}
kernel void run(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                device float* out [[buffer(2)]], uint lane [[thread_index_in_simdgroup]]) {{
{body}
}}
"""
_OUT = """    out[lane * 2] = {0}.thread_elements()[0];
    out[lane * 2 + 1] = {0}.thread_elements()[1];"""

# Name -> (the body of the kernel, the 64 values of its output buffer).
KERNELS = {
    "a product": (
        """    simdgroup_float8x8 A, B, C;
    put(A, a, lane); put(B, b, lane);
    simdgroup_multiply(C, A, B);
""" + _OUT.format("C"),
        lanes_of(product(A, B)),
    ),
    "sums of mixed products in an array": (
        """    simdgroup_float8x8 C[2][1];
    for (short r = 0; r < 2; ++r) { C[r][0] = make_filled_simdgroup_matrix<float, 8>(float(r)); }
    for (short s = 0; s < 3; ++s) {
        simdgroup_half8x8 A;
        put(A, a, lane);
        for (short r = 0; r < 2; ++r) {
            simdgroup_float8x8 B;
            put(B, b, lane);
            simdgroup_multiply_accumulate(C[r][0], A, B, C[r][0]);
        }
    }
    out[lane * 2] = C[1][0].thread_elements()[0];
    out[lane * 2 + 1] = C[0][0].thread_elements()[1] + 1.0f;""",
        [3 * value + 1 for value in lanes_of(product(A, B))],
    ),
    "a load, seen by lanes": (
        """    simdgroup_float8x8 A;
    simdgroup_load(A, a, 8);
""" + _OUT.format("A"),
        lanes_of(A),
    ),
    "a transposed load": (
        """    simdgroup_float8x8 A;
    simdgroup_load(A, a, 8, ulong2(0, 0), true);
""" + _OUT.format("A"),
        lanes_of([A[column * 8 + row] for row in range(8) for column in range(8)]),
    ),
    "a store of what lanes wrote": (
        """    simdgroup_float8x8 A;
    simdgroup_load(A, a, 8);
    A.thread_elements()[1] = -A.thread_elements()[1];
    simdgroup_store(A, out, 8);""",
        [value * (-1 if k % 2 else 1) for k, value in enumerate(A)],
    ),
    "sums with a diagonal": (
        """    simdgroup_float8x8 A, D(2.0f);
    simdgroup_load(A, a, 8);
    A = A + D;
    A.thread_elements()[0] += 1.0f;
    simdgroup_store(A, out, 8);""",
        [
            value + 2.0 * (k // 8 == k % 8) + (1.0 if k % 2 == 0 else 0.0)
            for k, value in enumerate(A)
        ],
    ),
}


def _project(tmp_path, source, target):
    (tmp_path / "kernel.metal").write_text(source)
    options = {"software_subgroup_width": 32}
    if target == "directx":
        options["relative_wave_shuffle_out_of_range"] = "self"
    report = translate_project(
        ProjectConfig(
            root=tmp_path,
            include_patterns=("kernel.metal",),
            targets=(target,),
            output_dir="out",
            workgroup_size=(32, 1, 1),
            source_options={"metal": {"target_options": {target: options}}},
        ),
        format_output=False,
    ).to_json()
    assert report["summary"]["failedCount"] == 0, json.dumps(report["diagnostics"])
    return (tmp_path / report["artifacts"][0]["path"]).read_text()


@pytest.mark.parametrize("target", SOFTWARE)
@pytest.mark.parametrize("name", KERNELS)
def test_lanes_hold_the_elements_that_they_hold_on_apple_gpus(tmp_path, target, name):
    body, expected = KERNELS[name]
    code = _project(tmp_path, KERNEL.format(body=body), target)
    as_held = "lanes" not in name and "diagonal" not in name and "load" not in name
    inputs = [lanes_of(A), lanes_of(B)] if as_held else [A, B]
    buffers = [("f", inputs[0]), ("f", inputs[1]), ("f", [0.0] * 64)]
    assert run_code(tmp_path, SOFTWARE[target], code, buffers, 1)[2] == expected


@pytest.mark.parametrize(
    "target,language",
    {
        "vulkan": "spirv",
        "wgsl": "wgsl",
        "slang": "slang",
        "opencl": "opencl",
        "rust": "rust",
    }.items(),
)
def test_targets_with_wave_operations_compile(tmp_path, target, language):
    if not validators.available(language):
        pytest.skip(f"requires a {language} compiler")
    source = tmp_path / "kernel.metal"
    for body, _expected in KERNELS.values():
        source.write_text(KERNEL.format(body=body))
        code = crosstl.translate(str(source), backend=target, format_output=False)
        result = validators.validate(language, code, "compute")
        assert result.accepted, result.log
