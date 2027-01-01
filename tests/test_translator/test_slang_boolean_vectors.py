"""Keep the storage layout of structured Boolean vectors when targeting Slang."""

import shutil
import subprocess

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values


def _program(width):
    return f"""
StructuredBuffer<bool{width}> flags : register(t0);
RWStructuredBuffer<bool{width}> saved : register(u1);
RWStructuredBuffer<uint> summary : register(u2);
bool{width} take(StructuredBuffer<bool{width}> src, uint index) {{ return src[index]; }}
void swapIn(inout bool{width} dest, bool2 mask) {{ dest.yx = mask; }}
[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {{
    uint i = id.x;
    uint n, stride, m, step;
    flags.GetDimensions(n, stride);
    saved.GetDimensions(m, step);
    saved[i] = take(flags, 2 - i);
    swapIn(saved[i], flags.Load(i).xy);
    summary[6 * i] = n;
    summary[6 * i + 1] = stride;
    summary[6 * i + 2] = m;
    summary[6 * i + 3] = step;
    summary[6 * i + 4] = uint(saved[i].x);
    summary[6 * i + 5] = uint(saved[i].y);
}}
"""


@pytest.mark.parametrize("width", [2, 3, 4])
def test_boolean_vectors_preserve_element_count_stride_and_lane_order(tmp_path, width):
    rows = [[1, 0, 1, 0], [1, 1, 0, 0], [0, 1, 1, 1]]
    data = [v for row in rows for v in row[:width]]
    guard = [13, 22, 33, 41][:width]
    buffers = [("I", data), ("I", [88] * len(data) + guard), ("I", [59] * 19)]
    source = _program(width)
    result = kernel_values(tmp_path, source, "slang", buffers, 3, suffix=".hlsl")
    expected = []
    summary = []
    for i, row in enumerate(rows):
        expected.extend([row[1], row[0], *rows[2 - i][2:width]])
        summary.extend([3, width * 4, 4, width * 4, row[1], row[0]])
    assert result[0] == data
    assert result[1] == expected + guard
    assert result[2] == summary + [59]


def _slang(tmp_path, source, suffix=".hlsl"):
    path = tmp_path / ("test" + suffix)
    path.write_text(source)
    return crosstl.translate(str(path), backend="slang", format_output=False)


def test_descriptor_and_element_subscripts_are_distinct(tmp_path):
    source = """shader main {
        @ register(u0) RWStructuredBuffer<bvec2> flags[2];
        @ register(u2) RWStructuredBuffer<bool> single;
        compute {
            @ numthreads(1, 1, 1)
            void main(uvec3 id @ gl_GlobalInvocationID) {
                flags[1][id.x].x = single[id.x];
                single[id.x] = flags[0][id.x].y;
            }
        }
    }"""
    code = _slang(tmp_path, source, ".cgl")
    assert "flags[1][id.x].v.x = single[id.x];" in code
    assert "single[id.x] = flags[0][id.x].v.y;" in code
    assert "RWStructuredBuffer<bool> single" in code


def test_append_and_consume_use_the_same_element_type(tmp_path):
    source = """
ConsumeStructuredBuffer<bool3> incoming : register(u0);
AppendStructuredBuffer<bool3> outgoing : register(u1);
[numthreads(1, 1, 1)] void main() {
    outgoing.Append(incoming.Consume().zyx);
}
"""
    code = _slang(tmp_path, source)
    assert code.count("bool3 v;") == 1
    assert code.count("incoming.Consume().v.zyx") == 1
    assert "outgoing.Append(CrossGLStorageArray_bool3(" in code


@pytest.mark.parametrize("width", [2, 3, 4])
def test_slangc_emits_valid_buffer_element_types(tmp_path, width):
    if not all(shutil.which(tool) for tool in ("slangc", "spirv-val")):
        pytest.skip("needs slangc and spirv-val")
    shader = tmp_path / "flags.slang"
    shader.write_text(_slang(tmp_path, _program(width)))
    binary = tmp_path / "flags.spv"
    for command in (
        [
            "slangc",
            str(shader),
            "-target",
            "spirv",
            "-profile",
            "spirv_1_5",
            "-entry",
            "main",
            "-stage",
            "compute",
            "-o",
            str(binary),
        ],
        [
            "spirv-val",
            "--target-env",
            "vulkan1.2",
            "--scalar-block-layout",
            str(binary),
        ],
    ):
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stdout + result.stderr
