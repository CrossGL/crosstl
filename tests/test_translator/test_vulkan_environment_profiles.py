"""The SPIR-V version selected by spirv-as must match the module interface."""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen import get_codegen, normalize_backend_name

SOURCE = """
shader Resources {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer int* source;
        buffer int* destination;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            threadgroup int[4] scratch;
            scratch[0] = source[i] + 2;
            destination[i] = scratch[0];
        }
    }
}
"""


def _translate(tmp_path, profile):
    path = tmp_path / "resources.cgl"
    path.write_text(SOURCE)
    return crosstl.translate(str(path), profile, format_output=False)


@pytest.mark.parametrize(
    "profile,version", [("vulkan1.2", "1.5"), ("vulkan1.3", "1.6")]
)
def test_profile_lists_all_used_storage_and_workgroup_variables(
    tmp_path, profile, version
):
    assert normalize_backend_name(profile) == "vulkan"
    assert not get_codegen(profile).cooperative_matrix_khr_enabled
    module = _translate(tmp_path, profile)
    assert f"; Version: {version}\n" in module
    assert "BufferBlock" not in module
    assert len(re.findall(r"^OpDecorate %\d+ Block$", module, re.M)) == 2
    storage = re.findall(r"^(%\d+) = OpVariable %\d+ StorageBuffer\b", module, re.M)
    shared = re.findall(r"^(%\d+) = OpVariable %\d+ Workgroup\b", module, re.M)
    assert len(storage) == 2
    assert len(shared) == 1
    (entry,) = (
        line for line in module.splitlines() if line.startswith("OpEntryPoint ")
    )
    for variable in storage + shared:
        assert entry.split()[4:].count(variable) == 1


@pytest.mark.parametrize("profile", ["vulkan", "spirv", "spv"])
def test_default_profile_keeps_its_existing_interface(tmp_path, profile):
    module = _translate(tmp_path, profile)
    assert "; Version: 1.0\n" in module
    assert "BufferBlock" in module
    assert "StorageBuffer" not in module


@pytest.mark.parametrize("environment", ["vulkan1.2", "vulkan1.3"])
def test_assemble_and_validate_in_requested_environment(tmp_path, environment):
    if not all(shutil.which(tool) for tool in ["spirv-as", "spirv-val"]):
        pytest.skip("SPIRV-Tools are required")
    source = tmp_path / "compute.spvasm"
    binary = tmp_path / "compute.spv"
    source.write_text(_translate(tmp_path, environment))
    subprocess.run(
        ["spirv-as", "--target-env", environment, source, "-o", binary], check=True
    )
    subprocess.run(["spirv-val", "--target-env", environment, binary], check=True)
