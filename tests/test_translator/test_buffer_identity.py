"""A kernel that asks whether two buffers are the same one reads the answer from a constant the host sets."""

import re
import shutil
from unittest.mock import patch

import pytest

import crosstl
from crosstl.translator import parse
from crosstl.translator.codegen import host_workgroup_size_ids
from crosstl.translator.codegen.pointer_reinterpret import PointerReinterpretationError
from crosstl.translator.semantics import buffer_identity
from crosstl.translator.semantics.buffer_identity import ask_host_about_buffers
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

# llama.cpp's softmax adds the values of its mask when the mask is another buffer than the values.
MASK = """#include <metal_stdlib>
using namespace metal;
kernel void add_mask(device const char * src0 [[buffer(0)]], device const char * src1 [[buffer(1)]],
                     device char * dst [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    device const float * a = (device const float *) (src0 + 4 * i);
    device const float * mask = src1 != src0 ? (device const float *) (src1 + 4) : nullptr;
    float v = a[0] + (mask ? mask[i] : 0.5f);
    if (src0 == src1) { v += 100.0f; }
    ((device float *) dst)[i] = v;
}
"""
NAME = "add_mask_src1_is_src0"


def test_buffer_constants_scan_specialization_ids_once_across_entries():
    program = parse("""shader S {
            constant bool flag @function_constant(1);
            constant int mode @constant_id(6) = 0;
            @compute void first(StructuredBuffer<int> a @buffer(0), StructuredBuffer<int> b @buffer(1)) {
                bool empty = a == nullptr;
                bool same = a == b;
            }
            compute {
                layout(local_size_x_id = 4) in;
                void main(StructuredBuffer<int> a @buffer(0), StructuredBuffer<int> b @buffer(1)) {
                    bool empty = a == nullptr;
                    bool same = a == b;
                    bool repeated = b == a;
                }
            }
        }""")
    with patch.object(
        host_workgroup_size_ids, "walk_nodes", wraps=host_workgroup_size_ids.walk_nodes
    ) as scans:
        assert ask_host_about_buffers(program, "opengl") == 5
        assert scans.call_count == 1
        # A second pass has no comparisons left and needs no ids.
        assert ask_host_about_buffers(program, "opengl") == 0
        assert scans.call_count == 1
    # The declarations and workgroup layout use 1, 4 and 6. Host sizes reserve 0, 2 and 3.
    assert [
        (variable.name, variable.attributes[0].arguments[0].value)
        for variable in program.global_variables
        if variable.name not in {"flag", "mode"}
    ] == [
        ("first_a_is_null", 5),
        ("first_a_is_b", 7),
        ("main_a_is_null", 8),
        ("main_a_is_b", 9),
    ]


def test_one_kernel_shadowing_a_global_buffer_does_not_hide_it_from_the_next():
    program = parse("""shader S {
        StructuredBuffer<int> data @binding(0);
        @compute void shadow(int data) { bool empty = data == 0; }
        @compute void local(StructuredBuffer<int> secondary @buffer(1)) {
            bool same = secondary == data;
        }
        @compute void last() { bool empty = data == nullptr; }
    }""")
    with patch.object(
        buffer_identity, "iter_functions", wraps=buffer_identity.iter_functions
    ) as scans:
        with patch.object(
            buffer_identity,
            "_tested_by_helpers",
            wraps=buffer_identity._tested_by_helpers,
        ) as lookups:
            assert ask_host_about_buffers(program, "opengl") == 2
    assert scans.call_count == 1
    assert [call.args[1].name for call in lookups.call_args_list] == ["last"]
    assert [variable.name for variable in program.global_variables] == [
        "data",
        "local_secondary_is_data",
        "last_data_is_null",
    ]


def _specialised(target, code, same):
    """``code`` as the host specialises it, and the change of its SPIR-V."""
    if target == "directx":
        return f"#define CROSSGL_SPECIALIZE_{NAME} {int(same)}\n{code}"
    if target == "wgsl":
        assert f"override {NAME}: bool;" in code
        value = f"const {NAME}: bool = {str(same).lower()};"
        return re.sub(rf"@id\(\d+\)\s*override {NAME}: bool;", value, code)
    return code


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("same", (False, True))
def test_the_host_says_whether_two_buffers_are_one(tmp_path, target, same):
    from tests.test_translator.test_memory_pointers import _run, _vulkan_runtime
    from tools.coverage import execution, validators

    path = tmp_path / "mask.metal"
    path.write_text(MASK)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert NAME in code
    tools = ("spirv-as", "dxc", "glslangValidator")
    env = _vulkan_runtime() if all(map(shutil.which, tools)) else None
    if env is None:
        pytest.skip("needs lavapipe and vkrun, DXC and Tint")
    language = VALUE_TARGETS[target]
    if language and not validators.available(language):
        pytest.skip(f"needs the {language} compiler")
    code = _specialised(target, code, same)
    assembly = execution.as_spirv(language, code) if language else code
    if target not in ("directx", "wgsl"):
        constant = r"OpSpecConstantFalse( %\w+)|OpSpecConstant( %\w+) 0\b"
        assert len(re.findall(constant, assembly)) == 1
        if same:
            assembly = re.sub(
                constant,
                lambda m: (
                    f"OpSpecConstantTrue{m[1]}" if m[1] else f"OpSpecConstant{m[2]} 1"
                ),
                assembly,
            )
    values = ("f", [1.0, 2.0, 3.0])
    mask = values if same else ("f", [0.0, 10.0, 20.0, 30.0])
    buffers = [values, mask, ("f", [0.0] * 3)]
    *_read, written = _run(tmp_path, env, assembly, buffers, 3)
    assert written == ([101.5, 102.5, 103.5] if same else [11.0, 22.0, 33.0])


@pytest.mark.parametrize("target", ("metal", "cuda", "hip"))
def test_targets_with_addresses_compare_them(tmp_path, target):
    path = tmp_path / "mask.metal"
    path.write_text(MASK)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert NAME not in code
    assert re.search(r"src1\w* != src0", code), code


def test_two_kernels_have_constants_of_their_own(tmp_path):
    second = MASK[MASK.index("kernel void") :].replace("add_mask", "mask_twice")
    path = tmp_path / "mask.metal"
    path.write_text(MASK + second)
    code = crosstl.translate(str(path), backend="wgsl", format_output=False)
    ids = re.findall(r"@id\((\d+)\)\s*override (\w+_src1_is_src0): bool;", code)
    assert {name for _, name in ids} == {NAME, "mask_twice_src1_is_src0"}
    assert len({number for number, _ in ids}) == 2


@pytest.mark.parametrize("target", ("slang", "wgsl"))
def test_a_comparison_in_a_helper_is_refused(tmp_path, target):
    source = """#include <metal_stdlib>
using namespace metal;
static bool apart(device const char * a, device const char * b) { return a != b; }
kernel void helper(device const char * src0 [[buffer(0)]], device const char * src1 [[buffer(1)]],
                   device float * dst [[buffer(2)]]) {
    dst[0] = apart(src0, src1) ? 1.0f : 2.0f;
}
"""
    path = tmp_path / "helper.metal"
    path.write_text(source)
    with pytest.raises(PointerReinterpretationError, match="the same buffer"):
        crosstl.translate(str(path), backend=target, format_output=False)


# Rust output refuses explicit specializations.
@pytest.mark.parametrize("target", [t for t in VALUE_TARGETS if t != "rust"])
def test_a_declared_template_beside_a_reinterpreted_local(tmp_path, target):
    source = """#include <metal_stdlib>
using namespace metal;
template<typename T> T twice(T x);
template<> inline float twice<float>(float x) { return 2.0f * x; }
kernel void bits(device const float * a [[buffer(0)]], device float * dst [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
    float v = 3.0f;
    uint word = *(thread uint *)&v;
    dst[i] = twice<float>(a[i]) + float(word >> 24);
}
"""
    buffers = [("f", [1.0, 2.0]), ("f", [0.0, 0.0])]
    _read, written = kernel_values(tmp_path, source, target, buffers, 2)
    assert written == [66.0, 68.0]
