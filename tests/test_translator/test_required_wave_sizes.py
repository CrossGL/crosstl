"""HLSL's ``[WaveSize(...)]`` in the targets that cannot state it (issue #3154)."""

import re
import shutil
import subprocess

import pytest

import crosstl

SOURCE = """RWStructuredBuffer<uint> outp : register(u0);
[WaveSize({sizes})]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {{ outp[id.x] = WaveActiveSum(id.x); }}
"""


def _translate(tmp_path, sizes, backend):
    path = tmp_path / "waves.hlsl"
    path.write_text(SOURCE.format(sizes=sizes))
    return crosstl.translate(str(path), backend=backend, format_output=False)


def test_slang_keeps_an_exact_size(tmp_path):
    slang = _translate(tmp_path, "32", "slang")
    assert "[WaveSize(32)]" in slang
    assert "WaveGetLaneCount" not in slang


@pytest.mark.parametrize("sizes", ["8, 64", "8, 64, 32"])
def test_slang_checks_a_range(sizes, tmp_path):
    slang = _translate(tmp_path, sizes, "slang")
    assert "WaveSize(" not in slang
    assert "if (WaveGetLaneCount() < 8u || WaveGetLaneCount() > 64u)" in slang


@pytest.mark.parametrize(
    ("sizes", "comparisons"),
    [("32", ["OpINotEqual"]), ("8, 64", ["OpULessThan", "OpUGreaterThan"])],
)
def test_spirv_checks_the_size_first(sizes, comparisons, tmp_path):
    assembly = _translate(tmp_path, sizes, "vulkan")
    assert "BuiltIn SubgroupSize" in assembly
    for comparison in comparisons:
        assert assembly.index(comparison) < assembly.index("OpGroupNonUniformIAdd")
    if shutil.which("spirv-as") is None or shutil.which("spirv-val") is None:
        pytest.skip("SPIRV-Tools are not installed")
    listing, module = tmp_path / "waves.spvasm", tmp_path / "waves.spv"
    listing.write_text(assembly)
    environment = ["--target-env", "vulkan1.1"]
    for command in (
        ["spirv-as", *environment, str(listing), "-o", str(module)],
        ["spirv-val", *environment, str(module)],
    ):
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("sizes", ["32", "8, 64"])
def test_slangc_accepts_the_output(sizes, tmp_path):
    if shutil.which("slangc") is None:
        pytest.skip("slangc is not installed")
    path = tmp_path / "waves.slang"
    path.write_text(_translate(tmp_path, sizes, "slang"))
    result = subprocess.run(
        ["slangc", str(path), "-target", "spirv", "-o", str(tmp_path / "out.spv")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


# The number of lanes in a wave, as each target spells it.
_COUNTS = {
    "wgsl": "subgroup_size",
    "metal": "crossglWaveLaneCount",
    "opencl": "get_max_sub_group_size()",
    "hip": "warpSize",
    "rust": "gl_SubgroupSize",
    "mojo": "WARP_SIZE",
}


@pytest.mark.parametrize("target", _COUNTS)
def test_targets_without_the_attribute_check_the_size_first(tmp_path, target):
    code = _translate(tmp_path, "64", target)
    body = code[re.search(r"\bmain|_main|\brun", code).start() :]
    check = re.search(rf"if [^\n]*{re.escape(_COUNTS[target])}[^\n]*!= 64", body)
    assert check, code
    assert check.start() < body.index("outp[")


def test_a_cuda_warp_has_32_lanes(tmp_path):
    for sizes in ("32", "8, 64"):
        assert "warpSize !=" not in _translate(tmp_path, sizes, "cuda")
        assert "return;" not in _translate(tmp_path, sizes, "cuda")
    assert "warpSize != 64" in _translate(tmp_path, "64", "cuda")
