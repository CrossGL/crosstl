"""The offsets of the memory that a CUDA or HIP host fills, where it holds enumerations or lies behind a pointer."""

import struct

import pytest

import crosstl
from crosstl.translator.refusals import CudaSyntaxError, HipSyntaxError
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

KINDS = """
enum Kind { Matte, Mirror = 5 };
struct Material { Kind kind; float3 color; };
__global__ void shade(const Material* materials, float* out) {
  int i = threadIdx.x;
  out[i] = materials[i + 1].kind == Mirror ? materials[i + 1].color.z : -1.0f;
}
"""
BEHIND_A_POINTER = """
enum Kind { Matte, Mirror = 5 };
struct Material { Kind kind; float3 color; };
struct Scene { const Material* materials; float* out; int first; };
__global__ void shade(Scene scene) {
  int i = threadIdx.x;
  const Material& m = scene.materials[i + scene.first];
  scene.out[i] = m.kind == Mirror ? m.color.z : -1.0f;
}
"""
MATERIALS = [0, 1.0, 2.0, 3.0, 5, 4.0, 5.0, 6.0]


def _words(values):
    return [
        (
            struct.unpack("<I", struct.pack("<f", value))[0]
            if isinstance(value, float)
            else value
        )
        for value in values
    ]


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("suffix", (".cu", ".hip"))
def test_a_structure_with_an_enumeration_keeps_its_offsets(tmp_path, target, suffix):
    buffers = [("I", _words(MATERIALS)), ("f", [0.0])]
    results = kernel_values(
        tmp_path, KINDS, target, buffers, 1, suffix=suffix, dx_layout=True
    )
    assert results[1] == [6.0]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_memory_behind_a_pointer_of_a_structure_keeps_its_offsets(tmp_path, target):
    buffers = [
        ("I", [0, 0, 0, 0, 1, 0]),
        ("I", _words(MATERIALS)),
        ("f", [0.0]),
    ]
    results = kernel_values(
        tmp_path, BEHIND_A_POINTER, target, buffers, 1, suffix=".cu", dx_layout=True
    )
    assert results[2] == [6.0]


@pytest.mark.parametrize("target", ("cuda", "hip"))
def test_the_native_targets_keep_the_enumeration(tmp_path, target):
    path = tmp_path / "shade.cu"
    path.write_text(KINDS)
    flat = " ".join(crosstl.translate(str(path), backend=target).split())
    kind = "Kind" if target == "cuda" else "int"
    assert f"{{ {kind} kind; float3 color; }}" in flat


@pytest.mark.parametrize("target", ("metal", "vulkan", "opengl", "rust", "wgsl"))
def test_a_constant_and_a_plain_argument_have_bindings_of_their_own(tmp_path, target):
    path = tmp_path / "read.cu"
    path.write_text(
        "struct Params { int n; float gain; }; __constant__ Params params;"
        "__device__ float gain(int q) { return params.gain * q; }"
        "__global__ void read(int q) { float x = gain(q); }"
    )
    output = crosstl.translate(str(path), backend=target)
    if target == "metal":
        assert "[[buffer(0)]]" in output and "[[buffer(1)]]" in output
    if target == "rust":
        assert "binding = 1" in output


def test_single_precision_functions_stay_in_single_precision(tmp_path):
    path = tmp_path / "clamp.cu"
    path.write_text(
        "struct Curve { __device__ static float at(float x) { return erff(x * M_SQRT1_2); } };"
        "__global__ void clamp_all(float* o, int n) {"
        "  o[0] = fminf(o[0], 1); o[1] = fmaxf(n, Curve::at(o[1])); o[2] = fmodf(o[2], n); }"
    )
    for target in ("cuda", "hip"):
        output = crosstl.translate(str(path), backend=target)
        assert "fminf(o[0], 1)" in output
        assert "fmaxf(n, " in output
        assert "fmodf(o[2], n)" in output
    # No target has a binary64 error function.
    assert crosstl.translate(str(path), backend="metal")


ROWS = """
struct Table { const float (*rows)[4]; float* out; int first; };
__global__ void pick(Table table) {
  int i = threadIdx.x;
  table.out[i] = table.rows[i + table.first][2];
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("suffix", (".cu", ".hip"))
def test_a_member_points_to_arrays(tmp_path, target, suffix):
    buffers = [
        ("I", [0, 0, 0, 0, 1, 0]),
        ("f", [float(i) for i in range(8)]),
        ("f", [0.0]),
    ]
    results = kernel_values(
        tmp_path, ROWS, target, buffers, 1, suffix=suffix, dx_layout=True
    )
    assert results[2] == [6.0]


@pytest.mark.parametrize("target", ("cuda", "hip", "mojo", "opencl"))
def test_the_arrays_of_a_member_have_a_structure(tmp_path, target):
    path = tmp_path / "pick.cu"
    path.write_text(ROWS)
    output = crosstl.translate(str(path), backend=target, format_output=False)
    declared = [output.find(f"struct {name}") for name in ("cgl_elements", "Table")]
    if target != "opencl":
        assert 0 <= declared[0] < declared[1]
        assert "].elements[2]" in output


@pytest.mark.parametrize(
    "suffix, error", ((".cu", CudaSyntaxError), (".hip", HipSyntaxError))
)
def test_a_member_of_an_unknown_form_is_an_error(tmp_path, suffix, error):
    """Without the member, the host's values of the others would be read from other places."""
    path = tmp_path / f"call{suffix}"
    path.write_text(
        "struct Calls { float (*f)(float); int n; };"
        "__global__ void call(Calls calls, int* out) { out[0] = calls.n; }"
    )
    with pytest.raises(error):
        crosstl.translate(str(path), backend="metal")
