"""GLSL output for workgroup variables: compare-and-exchange on any of them and assignment of a whole array."""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.refusals import OpenGLRefusal

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
EXCHANGE = "atomic_compare_exchange_weak_explicit(&{}, &old, {}, memory_order_relaxed, memory_order_relaxed);"
KERNEL = """
struct Cell {{ atomic_int count; atomic_int counts[2]; float weight; }};
kernel void run(device int* values [[buffer(0)]], threadgroup atomic_int& bound [[threadgroup(0)]],
                uint lane [[thread_index_in_threadgroup]]) {{
    threadgroup atomic_int single;
    threadgroup atomic_int several[4];
    threadgroup Cell cell;
    int old = 3;
    {body}
    values[lane] = old;
}}
"""


def translate(tmp_path, suffix, source, backend):
    path = tmp_path / f"shader.{suffix}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    validator = shutil.which("glslangValidator")
    if validator:
        shader = tmp_path / "shader.comp"
        version, rest = code.split("\n", 1)
        size = [f"#define CROSSGL_WORKGROUP_SIZE_{axis} 1" for axis in "XYZ"]
        shader.write_text("\n".join([version, *size, rest]))
        result = subprocess.run(
            [validator, str(shader)], capture_output=True, text=True, check=False
        )
        assert result.returncode == 0, result.stdout + code
    return re.sub(r"\s+", " ", code)


@pytest.mark.parametrize("backend", ["opengl", "gles"])
@pytest.mark.parametrize(
    "target, written",
    [
        ("single", "run_single"),
        ("bound", "run_bound"),
        ("cell.count", "run_cell.count"),
        ("cell.counts[lane & 1]", "run_cell.counts[crossgl_atomic_index0]"),
        ("several[lane & 3]", "run_several[crossgl_atomic_index0]"),
    ],
)
def test_compare_and_exchange_on_threadgroup_variables(
    tmp_path, backend, target, written
):
    source = HEADER + KERNEL.format(body=EXCHANGE.format(target, 20))
    code = translate(tmp_path, "metal", source, backend)
    assert f"atomicCompSwap({written}, crossgl_atomic_expected" in code


def test_equal_targets_share_a_helper(tmp_path):
    body = EXCHANGE.format("single", 20) + EXCHANGE.format("single", 21)
    code = translate(tmp_path, "metal", HEADER + KERNEL.format(body=body), "opengl")
    assert code.count("atomicCompSwap(") == 1


WGSL = """
@group(0) @binding(0) var<storage, read_write> values: array<i32>;
var<workgroup> cell: atomic<i32>;
var<workgroup> tile: array<{element}, {size}>;
@compute @workgroup_size(4)
fn main(@builtin(local_invocation_index) lane: u32) {{
    let old = atomicCompareExchangeWeak(&cell, 0, i32(lane)).old_value;
    tile[lane % {size}] = {element}(old);
    workgroupBarrier();
    values[lane] = i32(tile[0]);
}}
"""


@pytest.mark.parametrize("backend", ["opengl", "gles"])
@pytest.mark.parametrize("element, size", [("f32", 1), ("i32", 3), ("u32", 64)])
def test_wgsl_workgroup_variables(tmp_path, backend, element, size):
    code = translate(tmp_path, "wgsl", WGSL.format(element=element, size=size), backend)
    assert "atomicCompSwap(cell, crossgl_atomic_expected" in code
    if size == 1:
        assert "tile = float[1](0.0);" in code


def test_a_local_variable_does_not_become_the_shared_one_it_hides(tmp_path):
    path = tmp_path / "shader.cgl"
    path.write_text("""
shader main {
    shared int cell;
    buffer int* values;
    compute {
        layout(local_size_x = 1) in;
        void main() {
            int cell = 1;
            int expected = 1;
            atomicCompareExchangeWeak(cell, expected, 2);
            values[0] = expected;
        }
    }
}
""")
    with pytest.raises(
        OpenGLRefusal, match="requires a storage buffer or shared target"
    ):
        crosstl.translate(str(path), backend="opengl", format_output=False)
