"""WGSL modules with several entry points of one stage, and workgroup sizes named by overrides."""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl

KERNELS = """@group(0) @binding(0) var<storage, read_write> a: array<f32>;
var<workgroup> hits: atomic<u32>;
@compute @workgroup_size(8, 8) fn first(@builtin(local_invocation_index) i: u32) {
    atomicAdd(&hits, 1u);
    a[i] = f32(atomicLoad(&hits));
}
@compute @workgroup_size(1) fn main() { a[0] = 2.0; }
@fragment fn red() -> @location(0) vec4f { return vec4f(1, 0, 0, 1); }
"""

LIFE = """override size = 8;
@group(0) @binding(0) var<storage, read_write> a: array<u32>;
@compute @workgroup_size(size, size) fn main(@builtin(local_invocation_index) i: u32) { a[i] = u32(size); }
"""


def _write(tmp_path, source, backend):
    path = tmp_path / "shader.wgsl"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    if backend == "wgsl" and shutil.which("naga"):
        (tmp_path / "out.wgsl").write_text(code, encoding="utf-8")
        result = subprocess.run(
            ["naga", "out.wgsl"], cwd=tmp_path, capture_output=True, text=True
        )
        assert result.returncode == 0, result.stderr + code
    return code


def test_entries_of_one_stage_keep_their_names(tmp_path):
    code = _write(tmp_path, KERNELS, "cgl")
    assert len(re.findall(r"@ stage_entry\s+void (?:first|main_)\(", code)) == 2
    # The only fragment entry point is the main of its stage.
    assert "vec4 main() @location(0)" in code


@pytest.mark.parametrize(
    "backend, entry",
    [
        ("wgsl", "@compute"),
        ("directx", "[numthreads("),
        ("metal", "kernel void"),
        ("slang", "[numthreads("),
        ("vulkan", "OpEntryPoint GLCompute"),
    ],
)
def test_every_entry_is_written(tmp_path, backend, entry):
    assert _write(tmp_path, KERNELS, backend).count(entry) == 2


def test_a_built_in_read_by_name_is_the_parameter_that_carries_it(tmp_path):
    """The importer clears workgroup variables from local invocation 0, which it reads by name."""
    code = _write(tmp_path, KERNELS, "wgsl")
    assert "(i == 0u)" in code
    assert code.count("@builtin(local_invocation_index)") == 1


def test_one_override_sizes_two_dimensions(tmp_path):
    code = _write(tmp_path, LIFE, "cgl")
    assert "local_size_x = 8, local_size_x_id = 0" in code
    assert "local_size_y = 8, local_size_y_id = 0" in code
    assert "@workgroup_size(size, size, 1)" in _write(tmp_path, LIFE, "wgsl")
    assert "[numthreads(size, size, 1)]" in _write(tmp_path, LIFE, "slang")
    spirv = _write(tmp_path, LIFE, "vulkan")
    assert re.search(r"OpSpecConstantComposite %\d+ (%\d+) \1 ", spirv)
