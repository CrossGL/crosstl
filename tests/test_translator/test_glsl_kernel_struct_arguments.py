"""Kernel arguments passed by value in GLSL output: structures and fixed-size arrays of plain data.

A CUDA, HIP or Mojo kernel takes ``Params params`` by value, which the host sets as a kernel argument. GLSL
output declared a uniform block for a scalar or vector argument and nothing for a structure or an array, so the body
read an undeclared ``params`` (#5479, #5480).
"""

import re
import shutil
import subprocess

import pytest

import crosstl

MOJO = """from max.gpu import global_idx

@fieldwise_init
struct Params(TrivialRegisterPassable):
    var scale: Float32
    var bias: SIMD[DType.float32, 4]

def probe(a: UnsafePointer[Float32, MutAnyOrigin], params: Params, n: Int32):
    var i: Int = global_idx.x
    a[i] = a[i] * params.scale + params.bias[1] + Float32(n)
"""

CUDA = """struct Weight { float3 axis; float scale; };
struct Params { float bias; Weight weights[2]; int steps[3]; bool on; };
__global__ void probe(float* a, Params params, Params other) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    Params copy = params;
    copy.bias += 1.0f;
    if (params.on)
        a[i] = copy.bias * params.weights[1].axis.y + params.steps[i % 3] + other.bias;
}
"""


def translate(tmp_path, source, suffix, backend="opengl"):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def assert_compiles(tmp_path, code):
    if shutil.which("glslangValidator") is None:
        pytest.skip("glslangValidator is not on PATH")
    path = tmp_path / "kernel.comp"
    path.write_text(code)
    for options in (["--target-env", "opengl"], ["--target-env", "vulkan1.2"]):
        if options[1] != "opengl" and code.startswith("#version 310 es"):
            continue
        result = subprocess.run(
            ["glslangValidator", *options, str(path)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stdout + code


@pytest.mark.parametrize("backend", ["opengl", "gles"])
def test_structure_argument_is_a_uniform_block(tmp_path, backend):
    code = translate(tmp_path, MOJO, ".mojo", backend)
    assert re.search(
        r"layout\(std140, .*\) uniform probe_params_Args \{\s*Params probe_params_Args_params;\s*\};",
        code,
    ), code
    assert "a[i] * probe_params_Args_params.scale" in code
    assert not re.search(r"(?<!_)\bparams\b", code)
    assert_compiles(tmp_path, code)


def test_nested_structures_and_copies_read_the_block(tmp_path):
    code = translate(tmp_path, CUDA, ".cu")
    assert "Params copy = probe_params_Args_params;" in code
    assert "probe_params_Args_params.weights[1].axis.y" in code
    assert "probe_other_Args_other.bias" in code
    assert_compiles(tmp_path, code)


def test_fixed_size_array_argument_is_a_uniform_block(tmp_path):
    source = """
    shader Arrays {
        struct Item { float x; int y; };
        RWStructuredBuffer<float> o @binding(0);
        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            void main(float weights[4], Item items[2], uvec3 id @ gl_GlobalInvocationID) {
                o[id.x] = weights[id.x % 4u] + items[1].x;
            }
        }
    }
    """
    code = translate(tmp_path, source, ".cgl")
    assert "float main_weights_Args_weights[4];" in code
    assert "Item main_items_Args_items[2];" in code
    assert_compiles(tmp_path, code)


def test_blocks_of_two_kernels_have_their_own_names(tmp_path):
    source = CUDA + CUDA[CUDA.index("__global__") :].replace("probe", "second")
    path = tmp_path / "kernels.cu"
    path.write_text(source)
    for entry in ("probe", "second"):
        code = crosstl.translate(str(path), backend="opengl", entry_point=entry)
        assert f"{entry}_params_Args_params.on" in code
