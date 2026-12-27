"""Arrays of buffers whose length only the host knows, in GLSL output.

OpenGL GLSL has no unsized array of blocks for an index that is not constant, so the host defines the length with a
macro. See :mod:`crosstl.translator.codegen.opengl_unbounded_arrays`.
"""

import re

import pytest

from crosstl.translator.codegen.resource_array_bounds import (
    ResourceArrayIndexUnboundedError,
)
from tests.test_translator.test_opengl_nonuniform_blocks import (
    CASES,
    HLSL,
    MANY,
    _compile_for_vulkan,
    _run,
    _translate,
)

# ``outs`` holds zeros, so that ``k`` has the values of the other tests without a bound that shows.
UNSIZED = HLSL.replace(
    "many[4] : register(u0)", "many[] : register(u0, space1)"
).replace("k = id.x & 3", "k = (id.x & 3) + outs[id.x]")
METAL = """
#include <metal_stdlib>
using namespace metal;
struct Column { device const uint* values; };
uint total(constant Column* columns, uint count, uint i) {
    uint sum = 0;
    for (uint n = 0; n < count; n++) { sum += columns[n].values[i]; }
    return sum;
}
kernel void sums(constant Column* columns [[buffer(0)]], device uint* outs [[buffer(4)]],
                 uint i [[thread_position_in_grid]]) {
    outs[i + 1] = total(columns, outs[i] + 3, i);
}
"""


def first_binding(code, name):
    line = next(line for line in code.splitlines() if f" {name}[" in line)
    found = re.search(r"binding = (\d+)|CROSSGL_BINDING\(\d+, \d+, (\d+)\)", line)
    return int(found[1] or found[2])


def host(code, length=4):
    """``code`` as a host compiles it that binds ``length`` buffers."""
    macro = re.search(r"\[(CROSSGL_BUFFERS_\w+)\];", code)[1]
    version, rest = code.split("\n", 1)
    return f"{version}\n#define {macro} {length}\n{rest}"


@pytest.mark.parametrize("name", [name for name in CASES if CASES[name][0] is HLSL])
def test_each_invocation_uses_its_own_buffer(tmp_path, name):
    _source, body, values, many = CASES[name]
    code = _translate(tmp_path, UNSIZED, body)
    _compile_for_vulkan(tmp_path, code)
    assert first_binding(code, "many") == 5
    assert _run(host(code), first=5) == (values, many)


def test_pointers_in_a_table_of_the_host(tmp_path):
    code = _translate(tmp_path, METAL, "", suffix=".metal")
    assert first_binding(code, "columns_values") == 5
    assert _run(host(code), first=5)[0] == [0, 300, 0, 0, 0, 0, 0, 0]


def test_the_host_must_define_the_length(tmp_path):
    code = _translate(tmp_path, METAL, "", suffix=".metal")
    guard = code[: code.index("layout(std430")]
    macro = "CROSSGL_BUFFERS_COLUMNS_VALUES"
    assert f"#ifdef VULKAN\n#define {macro}\n#else\n#error" in guard
    assert f"define {macro} with its length after #version" in guard


def test_a_bounded_index_sizes_the_array(tmp_path):
    body = "value = many[NonUniformResourceIndex(outs[i] & 3)][i];"
    code = _translate(tmp_path, UNSIZED, body)
    assert "many[4];" in code and "CROSSGL_BUFFERS" not in code
    assert _run(code, first_binding(code, "many"))[0] == MANY[0]


def test_two_arrays_without_a_length_are_refused(tmp_path):
    source = UNSIZED + "StructuredBuffer<uint> more[] : register(t0, space2);"
    with pytest.raises(ResourceArrayIndexUnboundedError, match="declare the array"):
        _translate(tmp_path, source, "value = many[k][i] + more[k + i][i];")
