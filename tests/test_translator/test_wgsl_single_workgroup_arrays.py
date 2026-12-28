"""A single shared element can stay shared without an array type in WGSL."""

import pytest

import crosstl
from crosstl.translator import parse
from crosstl.translator.codegen.wgsl_codegen import WGSLCodeGen
from tests.kernel_value_helpers import run_code

GROUP = """#version 460
layout(local_size_x = 8) in;
layout(std430, binding = 0) buffer B0 { int src[]; };
layout(std430, binding = 1) buffer B1 { int dst[]; };
shared int cell[1];
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (gl_LocalInvocationID.x == 0u) cell[0] = src[i];
    barrier();
    OPERATION
    dst[i] = cell[0];
}
"""


@pytest.mark.parametrize("atomic", [False, True])
def test_each_group_shares_its_element(tmp_path, atomic):
    operation = "atomicAdd(cell[0], 1); barrier();" if atomic else ""
    path = tmp_path / "shared.comp"
    path.write_text(GROUP.replace("OPERATION", operation))
    code = crosstl.translate(str(path), backend="wgsl", format_output=False)
    element = "atomic<i32>" if atomic else "i32"
    assert f"var<workgroup> cell: {element};" in code
    if atomic:
        assert "atomicAdd(&cell, 1);" in code
    assert "workgroupUniformLoad(&cell)" in code
    inputs = list(range(24))
    result = run_code(
        tmp_path,
        "wgsl",
        code,
        [("i", inputs), ("i", [-1] * len(inputs))],
        groups=3,
    )
    assert result[1] == [inputs[i // 8 * 8] + (8 if atomic else 0) for i in inputs]


SINGLE = """
shader Test {
    shared int cell[1];
    HELPER
    compute {
        layout(local_size_x=1) in;
        buffer int* outp;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            cell[0] = 7;
            outp[i] = BODY;
        }
    }
}
"""


def _shader(helper, body):
    return parse(SINGLE.replace("HELPER", helper).replace("BODY", body))


@pytest.mark.parametrize(
    "helper, body, read",
    [
        ("", "cell[i % 1u]", "cell[(i % 1u)]"),
        ("", "cell[i++]", "cell[_crosstl_prior_"),
        ("int pick(int arg[1]) { return arg[0]; }", "pick(cell)", "pick(cell)"),
        ("int pick(int cell) { return cell + 1; }", "pick(cell[0])", "pick(cell[0])"),
    ],
)
def test_array_uses_and_shadowed_names_keep_the_array(helper, body, read):
    generator = WGSLCodeGen()
    first = generator.generate(_shader("int pick() { return cell[0]; }", "pick()"))
    assert "var<workgroup> cell: i32;" in first
    assert "return cell;" in first
    code = generator.generate(_shader(helper, body))
    assert "var<workgroup> cell: array<i32, 1>;" in code
    assert "cell[0] = 7;" in code
    assert read in code


def test_an_override_default_of_one_keeps_the_array(tmp_path):
    path = tmp_path / "specialized.comp"
    source = GROUP.replace("OPERATION", "").replace(
        "shared int cell[1];",
        "layout(constant_id = 4) const int count = 1;\nshared int cell[count];",
    )
    path.write_text(source)
    code = crosstl.translate(str(path), backend="wgsl", format_output=False)
    assert "var<workgroup> cell: array<i32, count>;" in code
    assert "cell[0]" in code
