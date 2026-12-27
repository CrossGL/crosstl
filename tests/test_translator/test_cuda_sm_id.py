"""The physical SM identifier in CUDA output comes from PTX, including in a device function."""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.hip_refusals import HipLoweringRefused
from crosstl.translator.refusals import CudaRefusal

SOURCE = """shader Multiprocessor {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer uint* outp;
        uint read_id() { return gl_SMIDNV; }
        void main() {
            uint i = gl_GlobalInvocationID.x;
            outp[i] = gl_SMIDNV + read_id();
        }
    }
}
"""


def _translate(tmp_path, source, backend="cuda"):
    path = tmp_path / "probe.cgl"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _stage_input(name):
    return SOURCE.replace("gl_SMIDNV", name).replace(
        "uint read_id()", f"uint {name} @input @gl_SMIDNV;\n        uint read_id()"
    )


@pytest.mark.parametrize(
    "source", [SOURCE, _stage_input("gl_SMIDNV"), _stage_input("core")]
)
def test_kernel_and_helper_read_the_sm_id_at_each_use(tmp_path, source):
    code = _translate(tmp_path, source)
    assert code.count('asm volatile("mov.u32 %0, %%smid;" : "=r"(id));') == 1
    assert "return cgl_cuda_smid();" in code
    assert "outp[i] = (cgl_cuda_smid() + read_id());" in code
    assert "void compute_main()" in code
    assert "gl_SMIDNV" not in code and "uint core;" not in code


def test_sm_id_parameter_is_supplied_by_the_device(tmp_path):
    source = SOURCE.replace("gl_SMIDNV", "core").replace(
        "void main()", "void main(uint core @gl_SMIDNV)"
    )
    code = _translate(tmp_path, source)
    assert "void compute_main()" in code
    assert "outp[i] = (cgl_cuda_smid() + read_id(cgl_cuda_smid()));" in code


def test_user_function_and_shadowing_local_keep_their_names(tmp_path):
    source = (
        _stage_input("core")
        .replace("read_id", "cgl_cuda_smid")
        .replace("uint i =", "uint core = 2u; uint i =")
    )
    code = _translate(tmp_path, source)
    assert "return cgl_cuda_smid_1();" in code
    assert "outp[i] = (core + cgl_cuda_smid());" in code


def test_sm_id_can_index_a_store_but_cannot_be_assigned(tmp_path):
    source = SOURCE.replace("outp[i]", "outp[gl_SMIDNV]")
    assert "outp[cgl_cuda_smid()] =" in _translate(tmp_path, source)
    with pytest.raises(CudaRefusal, match="read-only.*gl_SMIDNV"):
        _translate(tmp_path, SOURCE.replace("outp[i]", "gl_SMIDNV"))


@pytest.mark.parametrize(
    "source",
    [
        _stage_input("core").replace("uint core", "float core"),
        SOURCE.replace("void main()", "void main(float core @gl_SMIDNV)"),
    ],
)
def test_sm_id_input_is_unsigned(tmp_path, source):
    with pytest.raises(CudaRefusal, match="gl_SMIDNV.*expected uint"):
        _translate(tmp_path, source)


def test_hip_still_refuses_the_nvidia_register(tmp_path):
    with pytest.raises(HipLoweringRefused, match="gl_SMIDNV: no HIP equivalent"):
        _translate(tmp_path, SOURCE, "hip")


def test_nvcc_keeps_both_sm_id_register_reads(tmp_path):
    nvcc = shutil.which("nvcc")
    if not nvcc:
        pytest.skip("nvcc is not installed")
    path = tmp_path / "probe.cu"
    path.write_text(_translate(tmp_path, _stage_input("core")), encoding="utf-8")
    ptx = tmp_path / "probe.ptx"
    built = subprocess.run(
        [nvcc, "-std=c++17", "-arch=sm_80", "--ptx", str(path), "-o", str(ptx)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert built.returncode == 0, built.stderr
    assembly = ptx.read_text(encoding="utf-8")
    assert ".entry compute_main()" in assembly
    assert len(re.findall(r"mov\.u32\s+%r\d+,\s*%smid;", assembly)) == 2
