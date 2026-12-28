"""Small workgroup arrays can be private when there is one invocation."""

import pytest

import crosstl
from crosstl.translator import parse
from crosstl.translator.codegen.wgsl_codegen import WGSLCodeGen
from tests.kernel_value_helpers import run_code

SOURCE = """#version 460
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer B0 { int src[]; };
layout(std430, binding = 1) buffer B1 { int dst[]; };
shared int tile[2][3];

int read_tile(int k) {
    return tile[k][2] + tile[1 - k][0] + tile[0][1];
}

void main() {
    uint i = gl_GlobalInvocationID.x;
    int x = src[i];
    tile[0][2] = x;
    tile[1][2] = x + 1;
    tile[0][0] = 9;
    tile[0][1] = 0;
    tile[1][0] = 6;
    barrier();
    dst[i] = read_tile(x & 1);
}
"""


def _translate(tmp_path, source):
    path = tmp_path / "tile.comp"
    path.write_text(source)
    return crosstl.translate(str(path), backend="wgsl", format_output=False)


def test_private_tile_survives_helper_calls_and_dynamic_reads(tmp_path):
    code = _translate(tmp_path, SOURCE)
    assert "var<private> tile: array<array<i32, 3>, 2>;" in code
    assert "workgroupBarrier();" in code
    inputs = list(range(-12, 12))
    result = run_code(
        tmp_path,
        "wgsl",
        code,
        [("i", inputs), ("i", [-99] * len(inputs))],
        groups=len(inputs),
    )
    assert result[1] == [x + (10 if x & 1 else 6) for x in inputs]


@pytest.mark.parametrize(
    "layout",
    ["local_size_x = 2", "local_size_y = 3", "local_size_z_id = 5"],
)
def test_other_invocations_can_still_access_the_array(tmp_path, layout):
    code = _translate(tmp_path, SOURCE.replace("local_size_x = 1", layout))
    assert "var<workgroup> tile: array<array<i32, 3>, 2>;" in code


def test_large_array_stays_in_workgroup_storage(tmp_path):
    code = _translate(tmp_path, SOURCE.replace("tile[2][3]", "tile[2][32]"))
    assert "var<workgroup> tile: array<array<i32, 32>, 2>;" in code


ARRAY = """
shader Array {
    shared int tile[2];
    compute {
        layout(local_size_x=1) in;
        buffer int* outp;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            tile[0] = 7;
            outp[i] = BODY;
        }
    }
}
"""


def test_atomic_and_uniform_load_keep_workgroup_addresses_on_reuse():
    generator = WGSLCodeGen()

    def emit(body):
        return generator.generate(parse(ARRAY.replace("BODY", body)))

    assert "var<private> tile: array<i32, 2>;" in emit("tile[i % 2u]")
    uniform = emit("workgroupUniformLoad(tile[0])")
    assert "var<workgroup> tile: array<i32, 2>;" in uniform
    assert "workgroupUniformLoad(&tile[0])" in uniform
    atomic = emit("atomicAdd(tile[0], 1)")
    assert "var<workgroup> tile: array<atomic<i32>, 2>;" in atomic
