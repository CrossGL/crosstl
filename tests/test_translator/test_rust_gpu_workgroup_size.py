"""The workgroup size of rust-gpu entry points (:mod:`crosstl.translator.codegen.rust_gpu_workgroup_size`).

rust-gpu takes the size as literals, so an entry whose size the host chooses is the body of a macro that the host's
``crossgl_workgroup_size!`` expands. ``gl_WorkGroupSize`` is a local of the entry point. Each crate compiles with
rust-gpu for Vulkan 1.1 when it is available.
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.rust_refusals import RustLoweringRefused
from tools.coverage import rustgpu

from .test_codegen.test_rust_codegen import generate_code, parse_code, tokenize_code

CUDA_KERNELS = """
__device__ float scaled(unsigned int lane) {
    return float(lane * blockDim.x);
}
extern "C" __global__ void first(float* outp) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    outp[i] = scaled(threadIdx.x);
}
extern "C" __global__ void second(float* outp) {
    __shared__ float tile[8];
    tile[threadIdx.x] = float(threadIdx.y);
    __syncthreads();
    outp[blockIdx.x * blockDim.x + threadIdx.x] = tile[threadIdx.x];
}
"""
FIXED = """
shader Sized {
    float scaled(uint i) { return float(i * gl_WorkGroupSize.y); }
    compute {
        layout(local_size_x = 8, local_size_y = 4, local_size_z = 1) in;
        buffer float* outp;
        void main() {
            outp[gl_GlobalInvocationID.x] = scaled(gl_LocalInvocationID.x) + float(gl_WorkGroupSize.x);
        }
    }
}
"""


def _rust(source):
    return generate_code(parse_code(tokenize_code(source)))


def _cuda_to_rust(tmp_path, kernels=CUDA_KERNELS, format_output=False):
    path = tmp_path / "kernels.cu"
    path.write_text(kernels, encoding="utf-8")
    return crosstl.translate(str(path), backend="rust", format_output=format_output)


def _compile(code, tmp_path, host=""):
    """The SPIR-V assembly rust-gpu writes for ``code`` with the items ``host`` defined at the start of the crate."""
    command = rustgpu.command(rustgpu.TARGET)
    if not command:
        pytest.skip(
            "rust-gpu is not built; set CROSSTL_COVERAGE_RUST_GPU to a built checkout"
        )
    crate = "#![no_std]\n"
    assert code.startswith(crate)
    (tmp_path / "generated.rs").write_text(
        crate + host + code[len(crate) :], encoding="utf-8"
    )
    result = subprocess.run(
        [*command, "generated.rs", "--out-dir", str(tmp_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0 or not shutil.which("spirv-dis"):
        return result.returncode, result.stderr
    [module] = tmp_path.glob("*.spv")
    listing = subprocess.run(
        ["spirv-dis", str(module)], capture_output=True, text=True, check=True
    )
    return 0, listing.stdout


def test_a_host_sized_kernel_is_a_macro_of_its_dimensions(tmp_path):
    code = _cuda_to_rust(tmp_path)

    assert code.count("#[spirv(compute(threads($x, $y, $z)))]") == 2
    for entry in ("first", "second"):
        header = f"macro_rules! {entry} {{\n    ($x:tt, $y:tt, $z:tt) => {{\n"
        assert header in code
        assert f"\n}}\ncrossgl_workgroup_size!({entry});\n" in code
    # The size is a local of the entry that reads it, and a parameter of the helper that does.
    assert "let gl_WorkGroupSize: UVec3 = UVec3::new($x, $y, $z);" in code
    assert "pub fn scaled(lane: u32, gl_WorkGroupSize: UVec3) -> f32" in code


def test_the_host_sizes_each_entry_of_a_crate(tmp_path):
    host = (
        "macro_rules! crossgl_workgroup_size {\n"
        "    (first) => { first!(64, 1, 1); };\n"
        "    ($entry:ident) => { $entry!(8, 4, 1); };\n"
        "}\n"
    )
    status, output = _compile(_cuda_to_rust(tmp_path), tmp_path, host)

    assert status == 0, output
    if shutil.which("spirv-dis"):
        assert "LocalSize 64 1 1" in output
        assert "LocalSize 8 4 1" in output


def test_a_crate_without_the_hosts_size_does_not_compile(tmp_path):
    status, output = _compile(_cuda_to_rust(tmp_path), tmp_path)

    assert status != 0
    assert "cannot find macro `crossgl_workgroup_size`" in output


@pytest.mark.skipif(
    not shutil.which("clang-format"), reason="clang-format is not installed"
)
def test_formatting_keeps_the_macro(tmp_path):
    formatted = _cuda_to_rust(tmp_path, format_output=True)

    assert "($x:tt, $y:tt, $z:tt) => {\n" in formatted
    assert "= >" not in formatted


def test_a_kernel_with_a_size_of_its_own_is_a_plain_function(tmp_path):
    code = _rust(FIXED)

    assert "macro_rules!" not in code
    assert "crossgl_workgroup_size" not in code
    assert "#[spirv(compute(threads(8, 4, 1)))]\npub fn main(" in code
    assert "let gl_WorkGroupSize: UVec3 = UVec3::new(8, 4, 1);" in code
    assert "pub fn scaled(i: u32, gl_WorkGroupSize: UVec3) -> f32" in code
    status, output = _compile(code, tmp_path)
    assert status == 0, output


def test_a_mesh_entry_reads_its_workgroup_size():
    code = _rust("""
    struct Vertex { vec4 position @ gl_Position; };
    shader Mesh {
        mesh {
            @numthreads(4, 2, 1)
            @outputtopology("triangle")
            void main(out Vertex verts[3] @vertices, out uvec3 tris[1] @indices) {
                SetMeshOutputCounts(3, 1);
                verts[0].position = vec4(float(gl_WorkGroupSize.x));
                tris[0] = uvec3(0u, 1u, 2u);
            }
        }
    }
    """)
    assert "let gl_WorkGroupSize: UVec3 = UVec3::new(4, 2, 1);" in code


def test_a_stage_without_a_workgroup_refuses_its_size():
    with pytest.raises(
        RustLoweringRefused, match="gl_WorkGroupSize.*without a workgroup size"
    ):
        _rust("""
        shader Flat {
            fragment {
                vec4 main() @ gl_FragColor {
                    return vec4(float(gl_WorkGroupSize.x));
                }
            }
        }
        """)
