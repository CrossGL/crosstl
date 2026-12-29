"""Preserve source integer ranks through HLSL arithmetic and native dispatch."""

import hashlib
import json
import operator
import os
import re
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from crosstl.project import (
    ProjectConfig,
    build_native_loader_abi_descriptor,
    build_native_loader_dispatch_request,
    build_runtime_artifact_manifest,
    build_runtime_loader_manifest,
    build_runtime_package,
    translate_project,
)
from crosstl.project.runtime_verification import RuntimeExecutionState
from crosstl.translator import parse
from crosstl.translator.codegen.directx_codegen import (
    DirectXContextualConversionError,
    HLSLCodeGen,
)
from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen
from tests.ci_helpers import assert_native_step_prerequisites, assert_paths_covered
from tests.test_translator.test_boolean_buffer_runtime import _bound_values
from tests.test_translator.test_metal_builtin_ownership import _compile
from tests.test_translator.test_native_loader_dispatch_integration import _executor
from tests.test_translator.test_software_subgroup_product import _package

REQUIRE_ENV = "CROSTL_REQUIRE_WIDE_INTEGER_ARITHMETIC"
OPERATORS = ["+", "-", "*", "/", "%", "&", "|", "^", "<", "<=", ">", ">=", "==", "!="]


@pytest.mark.parametrize("operator", OPERATORS)
@pytest.mark.parametrize("reverse", [False, True])
def test_signed_wide_and_unsigned_narrow_operands_use_signed_arithmetic(
    operator, reverse
):
    left, right = ("b", "a") if reverse else ("a", "b")
    result = "bool" if operator in {"<", "<=", ">", ">=", "==", "!="} else "int64_t"
    source = f"shader Test {{ {result} combine(int64_t a, uint b) {{ return {left} {operator} {right}; }} }}"
    generated = HLSLCodeGen().generate(parse(source))
    left, right = ("int64_t(b)", "a") if reverse else ("a", "int64_t(b)")
    assert f"({left} {operator} {right})" in generated


@pytest.mark.parametrize(
    "left,right,expected",
    [
        ("int", "uint64_t", "(uint64_t(a) / b)"),
        ("uint64_t", "int64_t", "(a / uint64_t(b))"),
        ("int64_t", "uint64_t", "(uint64_t(a) / b)"),
        ("uint", "int", "(a / b)"),
        ("int64_t2", "uint", "(a / int64_t(b))"),
        ("uint2", "int64_t", "(a / uint(b))"),
        ("uint", "int64_t2", "(int64_t(a) / b)"),
    ],
)
def test_integer_rank_and_vector_scalar_contracts(left, right, expected):
    source = f"shader Test {{ {left} combine({left} a, {right} b) {{ return {left}(a / b); }} }}"
    generated = HLSLCodeGen().generate(parse(source))
    assert expected in generated


@pytest.mark.parametrize("reverse", [False, True])
def test_conditional_result_type_is_preserved_in_nested_arithmetic(reverse):
    branches = "a : b" if reverse else "b : a"
    source = f"shader Test {{ int64_t combine(bool flag, int64_t a, uint b, uint c) {{ return (flag ? {branches}) / c; }} }}"
    generated = HLSLCodeGen().generate(parse(source))
    expected = "a : int64_t(b)" if reverse else "int64_t(b) : a"
    assert f"((flag ? {expected}) / int64_t(c))" in generated


def test_shifts_keep_left_operand_type_in_nested_arithmetic():
    source = "shader Test { uint combine(uint a, int64_t b, uint c) { return (a >> b) / c; } }"
    generated = HLSLCodeGen().generate(parse(source))
    assert "((a >> b) / c)" in generated


@pytest.mark.parametrize("operator", ["<<=", ">>="])
@pytest.mark.parametrize(
    "left", ["uint2", "int3", "int64_t4", "uint64_t2", "uint", "int"]
)
@pytest.mark.parametrize("right", ["int64_t", "uint64_t"])
def test_hlsl_compound_shift_retains_independent_count_type(operator, left, right):
    source = f"""shader Test {{
        void combine({left} values[2], {right} count) {{
            uint index = 0u;
            values[index++] {operator} count++;
        }}
    }}"""
    generated = HLSLCodeGen().generate(parse(source))
    assert generated.count("index++") == 1
    assert generated.count("count++") == 1
    assert f"{operator} count++;" in generated


@pytest.mark.parametrize("left,right", [("uint", "int64_t2"), ("uint2", "int64_t3")])
def test_hlsl_compound_shift_rejects_incompatible_count_shapes(left, right):
    source = f"shader Test {{ void combine({left} a, {right} b) {{ a >>= b; }} }}"
    with pytest.raises(DirectXContextualConversionError, match="vector operands"):
        HLSLCodeGen().generate(parse(source))


@pytest.mark.parametrize("operator", ["<<", ">>"])
@pytest.mark.parametrize("left", ["int", "uint", "int64_t", "uint64_t"])
@pytest.mark.parametrize("right,narrowed", [("int64_t", "int"), ("uint64_t", "uint")])
@pytest.mark.parametrize(
    "width,broadcast",
    [(1, False), (2, False), (3, False), (4, False), (2, True), (3, True), (4, True)],
)
def test_glsl_wide_shift_count_conversion_preserves_left_type(
    operator, left, right, narrowed, width, broadcast
):
    def vector(kind, lanes):
        if lanes == 1:
            return kind
        prefix = {
            "int": "ivec",
            "uint": "uvec",
            "int64_t": "i64vec",
            "uint64_t": "u64vec",
        }[kind]
        return f"{prefix}{lanes}"

    left_type = vector(left, width)
    count_width = 1 if broadcast else width
    right_type = vector(right, count_width)
    conversion = vector(narrowed, count_width)
    source = f"shader Test {{ {left_type} combine({left_type} a, {right_type} b) {{ return a {operator} b; }} }}"
    codegen = GLSLCodeGen()
    generated = codegen.generate(parse(source))
    assert f"return (a {operator} {conversion}(b));" in generated
    plan = codegen.glsl_arithmetic_conversion_plan(left_type, right_type, operator)
    assert plan.right_target_type == right_type
    assert plan.result_type == left_type


@pytest.mark.parametrize("operator", ["<<=", ">>="])
def test_glsl_wide_shift_compound_evaluates_index_and_count_once(operator):
    source = f"""shader Test {{ RWStructuredBuffer<uint> values;
        void combine(int64_t count) {{
            uint index = 0u;
            values[index++] {operator} count++;
        }}
    }}"""
    generated = GLSLCodeGen().generate(parse(source))
    assert generated.count("index++") == 1
    assert generated.count("count++") == 1
    assert f"values[(index++)] {operator} int((count++));" in generated


def test_glsl_wide_shift_retains_nested_unsigned_result():
    source = "shader Test { uint combine(uint a, int64_t b, uint c) { return (a >> b) / c; } }"
    assert "((a >> int(b)) / c)" in GLSLCodeGen().generate(parse(source))


def test_glsl_wide_shift_preserves_constants_and_count_evaluation():
    source = """shader Test {
        const uint shifted = 1u << int64_t(3);
        uint combine(uint a, uint64_t count) { return a >> count++; }
    }"""
    generated = GLSLCodeGen().generate(parse(source))
    assert "const uint shifted = (1u << int(int64_t(3)));" in generated
    assert "return (a >> uint((count++)));" in generated
    assert generated.count("count++") == 1


@pytest.mark.parametrize(
    "left,right", [("uint", "i64vec2"), ("uvec2", "i64vec3"), ("uint", "double")]
)
def test_glsl_shift_rejects_unsupported_operand_shapes(left, right):
    source = (
        f"shader Test {{ {left} combine({left} a, {right} b) {{ return a << b; }} }}"
    )
    with pytest.raises(ValueError, match="arithmetic operator"):
        GLSLCodeGen().generate(parse(source))


def test_webgl_wide_shift_remains_unsupported():
    from crosstl.translator.codegen.webgl_codegen import WebGLCodeGen

    source = "shader Test { uint combine(uint a, int64_t b) { return a >> b; } }"
    with pytest.raises(ValueError):
        WebGLCodeGen().generate(parse(source))


@pytest.mark.parametrize("operator", ["+=", "-=", "*=", "/=", "%=", "&=", "|=", "^="])
def test_compound_assignment_converts_rhs_without_repeating_lvalue(operator):
    source = f"shader Test {{ RWStructuredBuffer<int64_t> values; void combine(uint b) {{ uint index = 0u; values[index++] {operator} b; }} }}"
    generated = HLSLCodeGen().generate(parse(source))
    assert generated.count("index++") == 1
    assert f"{operator} int64_t(b)" in generated


@pytest.mark.parametrize("operator", ["+=", "-=", "*=", "/=", "%=", "&=", "|=", "^="])
def test_compound_assignment_widens_before_narrowing_and_evaluates_lvalue_once(
    operator,
):
    source = f"shader Test {{ RWStructuredBuffer<uint> values; void combine(int64_t b) {{ uint index = 0u; values[index++] {operator} b; }} }}"
    generated = HLSLCodeGen().generate(parse(source))
    assert generated.count("index++") == 1
    assert "inout uint target, int64_t value" in generated
    assert f"target = uint(int64_t(target) {operator[:-1]} value);" in generated
    assert "uint __crossgl_integer_index;" in generated
    assert (
        "(__crossgl_integer_index = index++, __crossgl_integer_compound(values[__crossgl_integer_index], b))"
        in generated
    )


def test_compound_helper_names_do_not_shadow_source_identifiers_and_reset():
    source = """shader Test {
        uint combine(uint a, int64_t b) {
            uint __crossgl_integer_compound = 7u;
            a /= b;
            return a + __crossgl_integer_compound;
        }
    }"""
    codegen = HLSLCodeGen()
    generated = codegen.generate(parse(source))
    assert "__crossgl_integer_compound_(inout uint" in generated
    assert "__crossgl_integer_compound_(a, b)" in generated
    assert generated == codegen.generate(parse(source))
    assert "__crossgl_integer_compound" not in codegen.generate(
        parse("shader Empty {}")
    )


def test_compound_indices_are_scoped_collision_safe_and_expression_local():
    source = """shader Test {
        struct Box { uint values[2][2]; };
        uint combine(bool enabled, int64_t divisor) {
            Box box;
            uint row = 0u, column = 0u;
            uint __crossgl_integer_index = 19u;
            return enabled ? (box.values[row++][column++] /= divisor) : __crossgl_integer_index;
        }
        void other(int64_t divisor) {
            uint values[2];
            int64_t index = 0;
            for (uint step = 0u; step < 1u; values[index++] %= divisor) { ++step; }
        }
    }"""
    codegen = HLSLCodeGen()
    generated = codegen.generate(parse(source))
    assert generated.count("row++") == generated.count("column++") == 1
    assert "uint __crossgl_integer_index_;" in generated
    assert "uint __crossgl_integer_index__;" in generated
    assert "enabled ? (__crossgl_integer_index_ = row++" in generated
    assert "int64_t __crossgl_integer_index_;" in generated
    assert "for (" in generated and "__crossgl_integer_index_ = index++" in generated
    assert generated == codegen.generate(parse(source))
    assert "__crossgl_integer_index" not in codegen.generate(parse("shader Empty {}"))


def test_compound_copy_in_rejects_potential_rhs_alias_modification():
    source = """shader Test {
        uint value;
        int64_t mutate() { value = 2u; return 3; }
        void combine() { value /= mutate(); }
    }"""
    with pytest.raises(DirectXContextualConversionError, match="right operand"):
        HLSLCodeGen().generate(parse(source))


METAL_BUFFER_COMPOUND = """#include <metal_stdlib>
using namespace metal;
kernel void offsets(
    constant const uint64_t* indices [[buffer(0)]],
    device int64_t& offset [[buffer(1)]],
    constant const int64_t* strides [[buffer(2)]],
    constant const int* axes [[buffer(3)]],
    uint index [[thread_position_in_grid]]) {
  int64_t acc = 0;
  for (int i = 0; i < 2; ++i) {
    acc += VALUE;
  }
  offset = acc;
}
"""


def test_compound_copy_in_accepts_buffer_load_operands(tmp_path):
    from crosstl import translate

    # Metal pointer reads import as buffer loads. They write nothing, so the
    # copied-in target cannot change while the right operand is evaluated.
    source = tmp_path / "offsets.metal"
    source.write_text(
        METAL_BUFFER_COMPOUND.replace("VALUE", "indices[i] * strides[axes[i]]")
    )
    generated = translate(str(source), backend="directx", format_output=False)
    assert (
        "int64_t __crossgl_integer_compound(inout int64_t target, uint64_t value)"
        in generated
    )
    assert "target = int64_t(uint64_t(target) + value);" in generated
    assert (
        "__crossgl_integer_compound(acc, (indices[i] * uint64_t(strides[axes[i]])));"
        in generated
    ), generated
    _compile(generated, "directx", tmp_path)


@pytest.mark.parametrize(
    "value", ["indices[acc++] * strides[0]", "indices[0] * strides[axes[acc++]]"]
)
def test_compound_copy_in_checks_buffer_load_arguments(tmp_path, value):
    from crosstl import translate

    source = tmp_path / "offsets.metal"
    source.write_text(METAL_BUFFER_COMPOUND.replace("VALUE", value))
    with pytest.raises(DirectXContextualConversionError, match="right operand"):
        translate(str(source), backend="directx", format_output=False)


@pytest.mark.parametrize(
    "value, written",
    [
        ("indices[i++] * strides[0]", "indices[i++]"),
        ("indices[0] * strides[axes[i++]]", "axes[i++]"),
    ],
)
def test_compound_copy_in_accepts_effects_on_other_variables(tmp_path, value, written):
    from crosstl import translate

    source = tmp_path / "offsets.metal"
    source.write_text(METAL_BUFFER_COMPOUND.replace("VALUE", value))
    generated = translate(str(source), backend="directx", format_output=False)
    assert "__crossgl_integer_compound(acc, " in generated
    assert generated.count(written) == 1, generated
    _compile(generated, "directx", tmp_path)


def test_optimized_dxc_preserves_indexed_copyback_values(tmp_path):
    from crosstl import translate

    if not shutil.which("dxc"):
        if sys.platform == "win32" and os.environ.get(REQUIRE_ENV) == "1":
            pytest.fail("DXC is required for indexed copyback validation")
        pytest.skip("DXC is required to inspect indexed copyback")
    source = tmp_path / "copyback.metal"
    source.write_text("""#include <metal_stdlib>
using namespace metal;
kernel void products(device uint* outputs [[buffer(0)]]) {
    uint values[2] = {128u, 128u};
    uint index = 0u;
    int64_t divisor = -94;
    values[index++] /= divisor;
    values[index++] %= divisor;
    outputs[0] = values[0];
    outputs[1] = values[1];
    outputs[2] = index;
}
""")
    artifact = tmp_path / "copyback.hlsl"
    artifact.write_text(translate(str(source), backend="directx", format_output=False))
    assembly = tmp_path / "copyback.ll"
    result = subprocess.run(
        [
            "dxc",
            "-T",
            "cs_6_6",
            "-E",
            "CSMain",
            "-O3",
            "-WX",
            str(artifact),
            "-Fc",
            str(assembly),
            "-Fo",
            str(tmp_path / "copyback.dxil"),
        ],
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    stores = [
        line
        for line in assembly.read_text().splitlines()
        if "call void @dx.op.rawBufferStore.i32" in line
    ]
    assert len(stores) == 3
    for index, value in enumerate((-1, 34, 2)):
        assert any(
            re.search(rf", i32 {index}, i32 0, i32 {value},", line) for line in stores
        ), stores


@pytest.mark.parametrize("right", ["uint2", "int64_t3"])
def test_incompatible_source_vector_operations_are_diagnostic(right):
    source = (
        f"shader Test {{ int64_t2 combine(int64_t2 a, {right} b) {{ return a / b; }} }}"
    )
    with pytest.raises(DirectXContextualConversionError, match="vector operands"):
        HLSLCodeGen().generate(parse(source))


@pytest.mark.parametrize(
    "kind,mapped",
    [("int", "int"), ("int64_t", "int64_t"), ("int2", "ivec2"), ("i64vec4", "i64vec4")],
)
def test_glsl_signed_remainder_uses_truncating_division(kind, mapped):
    source = f"shader Test {{ {kind} combine({kind} a, {kind} b) {{ a %= b; return a % b; }} }}"
    generated = GLSLCodeGen().generate(parse(source))
    assert (
        f"{mapped} crossgl_signed_remainder_{mapped}({mapped} left, {mapped} right)"
        in generated
    )
    assert "return left - (left / right) * right;" in generated
    assert f"a = crossgl_signed_remainder_{mapped}(a, b)" in generated
    assert f"return crossgl_signed_remainder_{mapped}(a, b);" in generated


def test_glsl_signed_remainder_passes_wide_literal_arguments():
    source = """shader Test {
        int64_t combine(int64_t a) {
            a %= 32;
            return (13 % a) + (a % int64_t(7));
        }
    }"""
    generated = GLSLCodeGen().generate(parse(source))
    helper = "crossgl_signed_remainder_int64_t"
    assert f"a = {helper}(a, int64_t(32));" in generated
    assert f"{helper}(int64_t(13), a)" in generated
    assert f"{helper}(a, int64_t(7))" in generated


def test_glsl_signed_remainder_evaluates_operands_once_and_avoids_collisions():
    source = """shader Test { int combine(int a, int b) {
        int crossgl_signed_remainder_int = 7;
        return a++ % b++ + crossgl_signed_remainder_int;
    } }"""
    codegen = GLSLCodeGen()
    generated = codegen.generate(parse(source))
    assert generated.count("a++") == 1 and generated.count("b++") == 1
    assert "int crossgl_signed_remainder_int_" in generated
    assert generated == codegen.generate(parse(source))
    assert "crossgl_signed_remainder" not in codegen.generate(parse("shader Empty {}"))


def test_glsl_unsigned_remainder_and_constant_initializers_remain_legal():
    source = """shader Test {
        const int value = -94 % 128;
        uint combine(uint a, uint b) { a %= b; return a % b; }
    }"""
    generated = GLSLCodeGen().generate(parse(source))
    assert "crossgl_signed_remainder" not in generated
    assert "a %= b;" in generated and "return (a % b);" in generated
    assert " / 128) * 128)" in generated


def test_glsl_wide_integer_parameters_receive_explicit_literal_arguments():
    # Initializers accept a 32-bit literal for a 64-bit integer, but Mesa
    # resolves calls without an implicit int -> 64-bit integer conversion.
    source = """shader Test {
        uint64_t at(uint64_t offset, int64_t delta) { return offset + uint64_t(delta); }
        uint64_t combine(int index, uint64_t wide) {
            uint64_t start = 0;
            uint64_t total = at(0, 3);
            total += at(index, index);
            total += at(wide, -1);
            total += at(start, int64_t(2));
            return total;
        }
    }"""
    generated = GLSLCodeGen().generate(parse(source))
    assert "uint64_t start = 0;" in generated
    assert "at(uint64_t(0), int64_t(3))" in generated
    assert "at(uint64_t(index), int64_t(index))" in generated
    assert "at(wide, int64_t((-1)))" in generated
    assert "at(start, int64_t(2))" in generated


def test_glsl_remainder_rejects_rhs_that_may_change_indexed_target():
    source = """shader Test { void combine(int a[2], int index) {
        a[index] %= index++;
    } }"""
    with pytest.raises(ValueError, match="right operand may change"):
        GLSLCodeGen().generate(parse(source))


def test_glsl_buffer_subscripts_retain_element_type_for_compound_conversion():
    source = """shader Test { RWStructuredBuffer<uint> values;
        void combine(int64_t a) { values[0] /= a; }
    }"""
    generated = GLSLCodeGen().generate(parse(source))
    assert "values[0] = uint((int64_t(values[0]) / a));" in generated


SOURCE = """#include <metal_stdlib>
using namespace metal;
kernel void products(device int64_t* numerators [[buffer(0)]],
                     device uint* denominators [[buffer(1)]],
                     device int64_t* outputs [[buffer(2)]],
                     uint tid [[thread_position_in_grid]]) {
    int64_t a = numerators[tid];
    uint b = denominators[tid];
    uint base = tid * 15u;
    outputs[base] = a / b;
    outputs[base + 1u] = a % b;
    outputs[base + 2u] = a < b ? 1 : 0;
    outputs[base + 3u] = b / a;
    outputs[base + 4u] = b % a;
    outputs[base + 5u] = b > a ? 1 : 0;
    outputs[base + 6u] = ((tid & 1u) != 0u ? a : b) / b;
    int64_t wide = a;
    wide /= b;
    outputs[base + 7u] = wide;
    uint narrow[2] = {b, b};
    uint index = 2u;
    narrow[0] /= a;
    narrow[1] %= a;
    outputs[base + 8u] = narrow[0];
    outputs[base + 9u] = narrow[1];
    outputs[base + 10u] = index;
    outputs[base + 11u] = a / (b++);
    outputs[base + 12u] = b;
    uint saved = denominators[tid];
    uint resourceIndex = tid;
    denominators[resourceIndex] /= a;
    outputs[base + 13u] = denominators[tid];
    outputs[base + 14u] = resourceIndex;
    denominators[tid] = saved;
}
"""

SIDE_EFFECT_SOURCE = SOURCE.replace(
    "uint index = 2u;\n    narrow[0] /= a;\n    narrow[1] %= a;",
    "uint index = 0u;\n    narrow[index++] /= a;\n    narrow[index++] %= a;",
).replace("denominators[resourceIndex] /= a", "denominators[resourceIndex++] /= a")


def test_optimized_dxc_keeps_signed_division_remainder_and_comparison(tmp_path):
    source, descriptor, package = _package(
        tmp_path,
        "directx",
        "int64_t",
        (1, 1, 1),
        source=SOURCE,
        software_subgroups=False,
    )
    artifacts = list(package.rglob("*.hlsl"))
    assert len(artifacts) == 1
    if not shutil.which("dxc"):
        if os.environ.get(REQUIRE_ENV) == "1" and sys.platform == "win32":
            pytest.fail("DXC is required for mixed-width arithmetic verification")
        pytest.skip("DXC is not installed")
    assembly = tmp_path / "optimized.ll"
    result = subprocess.run(
        [
            "dxc",
            "-T",
            "cs_6_6",
            "-E",
            "CSMain",
            "-O3",
            "-WX",
            str(artifacts[0]),
            "-Fc",
            str(assembly),
            "-Fo",
            str(tmp_path / "optimized.dxil"),
        ],
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    ir = assembly.read_text()
    assert "sdiv i64" in ir and "srem i64" in ir and "icmp slt i64" in ir
    assert "udiv i64" not in ir and "urem i64" not in ir and "icmp ult i64" not in ir


@pytest.mark.parametrize(
    "body,instruction",
    [
        ("outputs[tid.x] = a / b;", "udiv i64"),
        ("outputs[tid.x] = a % b;", "urem i64"),
        ("outputs[tid.x] = a / 3u;", "udiv i64"),
        ("outputs[tid.x] = a / 3ull;", "udiv i64"),
        ("outputs[tid.x] = a < b;", "icmp ult i64"),
        ("outputs[tid.x] = (a / b) / a;", "udiv i64"),
        ("outputs[tid.x] = (tid.x > 0 ? a : b) / a;", "udiv i64"),
        ("a /= b; outputs[tid.x] = a;", "udiv i64"),
        ("int64_t2 v = int64_t2(a, a); v /= b; outputs[tid.x] = v.x;", "udiv i64"),
        ("uint64_t2 v = uint2(b, b) / a; outputs[tid.x] = v.x;", "udiv i64"),
        ("uint64_t2 v = int64_t2(a, a) / b; outputs[tid.x] = v.x;", "udiv i64"),
        ("outputs[tid.x] = numerators[tid.x] / denominators[tid.x];", "udiv i64"),
    ],
)
def test_native_hlsl_integer_rank_survives_roundtrip(tmp_path, body, instruction):
    from crosstl import translate

    if not shutil.which("dxc"):
        if sys.platform == "win32" and os.environ.get(REQUIRE_ENV) == "1":
            pytest.fail("DXC is required for the HLSL compatibility gate")
        pytest.skip("DXC is required to inspect native HLSL integer conversions")
    source = f"""RWStructuredBuffer<int64_t> outputs : register(u0);
StructuredBuffer<int64_t> numerators : register(t0);
StructuredBuffer<uint> denominators : register(t1);
[numthreads(1, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {{
    int64_t a = numerators[tid.x];
    uint b = denominators[tid.x];
    {body}
}}
"""
    original = tmp_path / "original.hlsl"
    original.write_text(source)
    generated = tmp_path / "generated.hlsl"
    generated.write_text(
        translate(str(original), backend="directx", format_output=False)
    )
    intermediate = tmp_path / "intermediate.cgl"
    intermediate.write_text(
        translate(str(original), backend="cgl", format_output=False)
    )
    staged = tmp_path / "staged.hlsl"
    staged.write_text(
        translate(str(intermediate), backend="directx", format_output=False)
    )
    for artifact in (original, generated, staged):
        assembly = artifact.with_suffix(".ll")
        result = subprocess.run(
            [
                "dxc",
                "-T",
                "cs_6_6",
                "-E",
                "CSMain",
                "-O3",
                "-WX",
                str(artifact),
                "-Fc",
                str(assembly),
                "-Fo",
                str(artifact.with_suffix(".dxil")),
            ],
            text=True,
            capture_output=True,
            timeout=60,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert instruction in assembly.read_text(), artifact.name


def _quotient(left, right):
    return (abs(left) // abs(right)) * (-1 if (left < 0) != (right < 0) else 1)


COMPOUND_OPERATIONS = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": _quotient,
    "%": lambda a, b: a - _quotient(a, b) * b,
    "&": operator.and_,
    "|": operator.or_,
    "^": operator.xor,
}


def _indexed_compound_source(storage, context):
    count = 8 if storage == "nested" else 4
    owner = "box.values" if storage == "member" else "values"
    target = f"{owner}[row++][index++]" if storage == "nested" else f"{owner}[index++]"
    declarations = {
        "array": "uint values[4] = {41u, b, b, 43u};",
        "member": (
            "Box box; box.values[0] = 41u; box.values[1] = b; box.values[2] = b; box.values[3] = 43u;"
        ),
        "nested": "uint values[2][4] = {{41u, b, b, 43u}, {41u, b, b, 43u}};",
    }
    blocks = []
    for operation_index, symbol in enumerate(COMPOUND_OPERATIONS):
        expression = f"({target} {symbol}= a)"
        statements = {
            "statement": f"{expression};",
            "expression": f"result = {expression};",
            "conditional": f"result = (tid & 1u) != 0u ? {expression} : b;",
            "loop": (
                f"for (uint step = 0u; step < 2u; result = {expression}) {{ ++step; continue; }}"
            ),
        }
        stores = []
        for index in range(count):
            access = (
                f"[{index // 4}][{index % 4}]" if storage == "nested" else f"[{index}]"
            )
            stores.append(f"outputs[base + {index}u] = {owner}{access};")
        blocks.append(f"""{{
            {declarations[storage]}
            uint index = 1u;
            uint row = 0u;
            uint result = b;
            {statements[context]}
            uint base = (tid * 8u + {operation_index}u) * {count + 3}u;
            {''.join(stores)}
            outputs[base + {count}u] = result;
            outputs[base + {count + 1}u] = index;
            outputs[base + {count + 2}u] = row;
        }}""")
    return """#include <metal_stdlib>
using namespace metal;
struct Box { uint values[4]; };
kernel void products(device int64_t* numerators [[buffer(0)]],
                     device uint* denominators [[buffer(1)]],
                     device int64_t* outputs [[buffer(2)]],
                     uint tid [[thread_position_in_grid]]) {
    int64_t a = numerators[tid];
    uint b = denominators[tid];
""" + "\n".join(blocks) + "\n}\n"


@pytest.mark.parametrize("storage", ["array", "member", "nested"])
@pytest.mark.parametrize("context", ["statement", "expression", "conditional", "loop"])
def test_indexed_compound_copyback_executes_once(tmp_path, storage, context):
    if os.environ.get(REQUIRE_ENV) != "1":
        pytest.skip(f"set {REQUIRE_ENV}=1 for required indexed assignment execution")
    target = {"darwin": "metal", "win32": "directx", "linux": "opengl"}[sys.platform]
    source = _indexed_compound_source(storage, context)
    source, descriptor, package = _package(
        tmp_path, target, "int64_t", (1, 1, 1), source=source, software_subgroups=False
    )
    numerators = [-7, 3, -94, 257]
    denominators = [128, 1, 65537, 2**31]
    wanted = []
    for invocation, (a, b) in enumerate(zip(numerators, denominators)):
        for operation in COMPOUND_OPERATIONS.values():
            values = [41, b, b, 43] * (2 if storage == "nested" else 1)
            times = (
                2
                if context == "loop"
                else int(context != "conditional" or invocation & 1)
            )
            result = b
            for iteration in range(times):
                offset = 1 + iteration + (4 * iteration if storage == "nested" else 0)
                values[offset] = operation(b, a) & 0xFFFFFFFF
                if context != "statement":
                    result = values[offset]
            wanted.extend(
                values + [result, 1 + times, times if storage == "nested" else 0]
            )
    _execute_integer_case(
        tmp_path,
        source,
        descriptor,
        package,
        target,
        numerators,
        denominators,
        wanted,
        "int64",
        "uint32",
    )


@pytest.mark.parametrize("side_effects", [False, True])
def test_mixed_integer_arithmetic_executes_with_source_signedness(
    tmp_path, side_effects
):
    if os.environ.get(REQUIRE_ENV) != "1":
        pytest.skip(f"set {REQUIRE_ENV}=1 for required native integer arithmetic")
    target = {"darwin": "metal", "win32": "directx", "linux": "opengl"}[sys.platform]
    source = SIDE_EFFECT_SOURCE if side_effects else SOURCE
    source, descriptor, package = _package(
        tmp_path, target, "int64_t", (1, 1, 1), source=source, software_subgroups=False
    )
    numerators = [-94, -128, -257, 94, 2**31, -(2**31), 2**32 + 1, -(2**40)]
    denominators = [128, 128, 128, 128, 2**32 - 1, 2**32 - 1, 2**32 - 1, 3]
    wanted = []
    for index, (a, b) in enumerate(zip(numerators, denominators)):
        quotient, inverse = _quotient(a, b), _quotient(b, a)
        remainder, inverse_remainder = a - quotient * b, b - inverse * a
        wanted.extend(
            [
                quotient,
                remainder,
                int(a < b),
                inverse,
                inverse_remainder,
                int(b > a),
                quotient if index & 1 else 1,
                quotient,
                inverse & 0xFFFFFFFF,
                inverse_remainder & 0xFFFFFFFF,
                2,
                quotient,
                (b + 1) & 0xFFFFFFFF,
                inverse & 0xFFFFFFFF,
                index + int(side_effects),
            ]
        )
    _execute_integer_case(
        tmp_path,
        source,
        descriptor,
        package,
        target,
        numerators,
        denominators,
        wanted,
        "int64",
        "uint32",
    )


def _execute_integer_case(
    tmp_path,
    source,
    descriptor,
    package,
    target,
    numerators,
    denominators,
    wanted,
    dtype,
    denominator_dtype,
    *,
    source_backend="metal",
    original_metal_compile_flags=(),
):
    guards = [0x37000000 + index for index in range(8)]

    def payload(values, kind=dtype):
        return {"dtype": kind, "shape": [len(values)], "values": values}

    inputs = {
        "numerators": payload(numerators),
        "denominators": payload(denominators, denominator_dtype),
        "outputs": payload([91] * len(wanted) + guards),
    }
    expected = _bound_values(
        descriptor, {**inputs, "outputs": payload(wanted + guards)}
    )
    request = build_native_loader_dispatch_request(
        descriptor,
        package,
        _bound_values(descriptor, inputs),
        {
            name: {key: value for key, value in data.items() if key != "values"}
            for name, data in expected.items()
        },
        {"workgroupCount": [len(numerators), 1, 1], "workgroupSize": [1, 1, 1]},
        expected_target=target,
    )
    compiled = tmp_path / "compiled"
    compiled.mkdir()
    _, module = _compile(request.artifact_path.read_text(), target, compiled)
    assert module.is_file(), "Native compiler is required"
    executor = _executor(target)
    records = {}
    try:
        assert executor.is_available(request).available
        result = executor.run(request)
        assert result.status == "ok", result
        records["generated"] = {"outputs": result.outputs, "details": result.details}
        if target == source_backend:
            original = tmp_path / "original"
            original.mkdir()
            artifact, original_module = _compile(
                source,
                target,
                original,
                metal_compile_flags=original_metal_compile_flags,
            )
            state, native = _original_request(
                executor, request, artifact, original_module, target
            )
            actual = executor.runtime_adapter.runtime.dispatch(None, state, native)
            records["originalMetal" if target == "metal" else "originalHLSL"] = {
                "outputs": actual,
                "moduleSha256": (
                    hashlib.sha256(original_module.read_bytes()).hexdigest()
                ),
                "metalCompileFlags": list(original_metal_compile_flags),
            }
        (tmp_path / "evidence.json").write_text(
            json.dumps(
                {
                    "target": target,
                    "inputs": inputs,
                    "expected": expected,
                    "descriptor": descriptor,
                    "records": records,
                    "sourceSha256": (
                        hashlib.sha256(request.artifact_path.read_bytes()).hexdigest()
                    ),
                    "validationModuleSha256": (
                        hashlib.sha256(module.read_bytes()).hexdigest()
                    ),
                },
                indent=2,
            )
        )
        for record in records.values():
            assert record["outputs"] == expected
    finally:
        close = getattr(executor.runtime_adapter.runtime, "close", None)
        if close:
            close()


def _original_request(executor, request, artifact, module, target):
    state = RuntimeExecutionState(request=request, plan=request.execution_plan)
    native = executor.runtime_adapter._prepare_dispatch_request(state, artifact, module)
    return state, replace(
        native,
        entry_point={"metal": "products", "directx": "CSMain", "opengl": "main"}[
            target
        ],
    )


@pytest.mark.parametrize("target", ["metal", "directx", "opengl"])
def test_original_integer_control_uses_selected_runtime_adapter(tmp_path, target):
    _, descriptor, package = _package(
        tmp_path, target, "int64_t", (1, 1, 1), source=SOURCE, software_subgroups=False
    )
    inputs = {
        name: {"dtype": dtype, "shape": [1], "values": [1]}
        for name, dtype in [
            ("numerators", "int64"),
            ("denominators", "uint32"),
            ("outputs", "int64"),
        ]
    }
    bound = _bound_values(descriptor, inputs)
    request = build_native_loader_dispatch_request(
        descriptor,
        package,
        bound,
        {
            name: {"dtype": value["dtype"], "shape": value["shape"]}
            for name, value in bound.items()
        },
        {"workgroupCount": [1, 1, 1], "workgroupSize": [1, 1, 1]},
        expected_target=target,
    )
    artifact, module = tmp_path / "original.source", tmp_path / "original.module"
    _, native = _original_request(_executor(target), request, artifact, module, target)
    assert native.target == target
    assert native.artifact_path == artifact and native.module_path == module
    assert (
        native.entry_point
        == {"metal": "products", "directx": "CSMain", "opengl": "main"}[target]
    )


def test_native_hlsl_arithmetic_preserves_source_results_on_each_target(tmp_path):
    if os.environ.get(REQUIRE_ENV) != "1":
        pytest.skip(f"set {REQUIRE_ENV}=1 for required source HLSL arithmetic")
    target = {"darwin": "metal", "win32": "directx", "linux": "opengl"}[sys.platform]
    source = """RWStructuredBuffer<int64_t> numerators : register(u0);
RWStructuredBuffer<uint> denominators : register(u1);
RWStructuredBuffer<int64_t> outputs : register(u2);
[numthreads(1, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    int64_t a = numerators[tid.x];
    uint b = denominators[tid.x];
    uint64_t2 wide = int64_t2(a, a) / b;
    int64_t2 compound = int64_t2(a, a);
    compound /= b;
    outputs[tid.x * 8u] = a / b;
    outputs[tid.x * 8u + 1u] = a % b;
    outputs[tid.x * 8u + 2u] = a < b;
    outputs[tid.x * 8u + 3u] = (tid.x > 0 ? a : b) / b;
    outputs[tid.x * 8u + 4u] = wide.x;
    outputs[tid.x * 8u + 5u] = compound.y;
    outputs[tid.x * 8u + 6u] = a / 3u;
    a /= b;
    outputs[tid.x * 8u + 7u] = a;
}
"""
    (tmp_path / "source.hlsl").write_text(source)
    report = translate_project(
        ProjectConfig(
            root=tmp_path,
            include_patterns=("source.hlsl",),
            targets=(target,),
            output_dir="out",
        ),
        format_output=False,
    )
    report.write_json(tmp_path / "report.json")
    assert report.to_json()["summary"]["failedCount"] == 0, report.to_json()
    manifest = build_runtime_artifact_manifest(tmp_path / "report.json")
    assert manifest["success"], manifest
    (tmp_path / "artifacts.json").write_text(json.dumps(manifest))
    package = tmp_path / "package"
    assert build_runtime_package(tmp_path / "artifacts.json", package)["success"]
    loader = build_runtime_loader_manifest(package / "runtime-package.json")
    assert loader["success"] and len(loader["loadUnits"]) == 1, loader
    descriptor = build_native_loader_abi_descriptor(
        loader, load_unit_id=loader["loadUnits"][0]["id"]
    )
    numerators = [-94, -128, -257, 94, 2**31, -(2**31), 2**32 + 1, -(2**40) + 1]
    denominators = [128, 128, 128, 128, 2**32 - 1, 2**32 - 1, 2**32 - 1, 3]
    wanted = []
    for index, (a, b) in enumerate(zip(numerators, denominators)):
        unsigned = a & (2**64 - 1)
        quotient = unsigned // b
        wanted.extend(
            [
                quotient,
                unsigned % b,
                int(unsigned < b),
                quotient if index else 1,
                quotient,
                quotient,
                unsigned // 3,
                quotient,
            ]
        )
    _execute_integer_case(
        tmp_path,
        source,
        descriptor,
        package,
        target,
        numerators,
        denominators,
        wanted,
        "int64",
        "uint32",
        source_backend="directx",
    )


@pytest.mark.parametrize("kind,dtype", [("int", "int32"), ("long", "int64")])
@pytest.mark.parametrize(
    "width,broadcast",
    [(1, False), (2, False), (3, False), (4, False), (2, True), (3, True), (4, True)],
)
def test_signed_remainder_executes_for_both_operand_signs(
    tmp_path, kind, dtype, width, broadcast
):
    if os.environ.get(REQUIRE_ENV) != "1":
        pytest.skip(f"set {REQUIRE_ENV}=1 for required signed remainder execution")
    target = {"darwin": "metal", "win32": "directx", "linux": "opengl"}[sys.platform]
    vector = kind + (str(width) if width > 1 else "")

    def loads(name):
        return ", ".join(f"{name}[base + {i}u]" for i in range(width))

    right = (
        f"{kind} right = denominators[base];"
        if broadcast
        else f"{vector} right = {vector}({loads('denominators')});"
    )
    stores = "\n".join(
        f"outputs[tid * {2 * width}u + {i}u] = remainder{'.' + 'xyzw'[i] if width > 1 else ''};\n"
        f"outputs[tid * {2 * width}u + {width + i}u] = left{'.' + 'xyzw'[i] if width > 1 else ''};"
        for i in range(width)
    )
    source = f"""#include <metal_stdlib>
using namespace metal;
kernel void products(device {kind}* numerators [[buffer(0)]],
                     device {kind}* denominators [[buffer(1)]],
                     device {kind}* outputs [[buffer(2)]],
                     uint tid [[thread_position_in_grid]]) {{
    if (tid >= {12 // width}u) {{ return; }}
    uint base = tid * {width}u;
    {vector} left = {vector}({loads('numerators')});
    {right}
    {vector} remainder = left % right;
    left %= right;
    {stores}
}}
"""
    source, descriptor, package = _package(
        tmp_path, target, kind, (1, 1, 1), source=source, software_subgroups=False
    )
    minimum = -(2**31) if dtype == "int32" else -(2**63)
    numerators = [
        -94,
        128,
        -257,
        -94,
        0,
        94,
        minimum,
        minimum + 1,
        2**30 + 3,
        -1,
        1,
        127,
    ]
    denominators = [128, -94, 128, -128, -128, -128, 3, -3, -129, 2, -2, -127]
    remainders = []
    for index, a in enumerate(numerators):
        b = denominators[(index // width) * width if broadcast else index]
        remainders.append(a - _quotient(a, b) * b)
    wanted = []
    for start in range(0, len(remainders), width):
        wanted.extend(remainders[start : start + width] * 2)
    _execute_integer_case(
        tmp_path,
        source,
        descriptor,
        package,
        target,
        numerators,
        denominators,
        wanted,
        dtype,
        dtype,
    )


def test_glsl_wide_remainder_with_literal_operands_runs_on_opengl(tmp_path):
    if sys.platform != "linux" or os.environ.get(REQUIRE_ENV) != "1":
        pytest.skip(f"set {REQUIRE_ENV}=1 on Linux for native GLSL execution")
    source = """#include <metal_stdlib>
using namespace metal;
kernel void products(device long* numerators [[buffer(0)]],
                     device long* denominators [[buffer(1)]],
                     device long* outputs [[buffer(2)]],
                     uint tid [[thread_position_in_grid]]) {
    long a = numerators[tid];
    a %= 32;
    outputs[tid * 2u] = a;
    outputs[tid * 2u + 1u] = 13 % denominators[tid];
}
"""
    source, descriptor, package = _package(
        tmp_path, "opengl", "long", (1, 1, 1), source=source, software_subgroups=False
    )
    _execute_integer_case(
        tmp_path,
        source,
        descriptor,
        package,
        "opengl",
        [-(2**40 + 19), 2**40 + 31, 0, -(2**63)],
        [5, -5, 2**34, -13],
        [-19, 3, 31, 3, 0, 13, 0, 0],
        "int64",
        "int64",
    )


def test_vector_scalar_integer_arithmetic_matches_original_metal(tmp_path):
    if os.environ.get(REQUIRE_ENV) != "1":
        pytest.skip(f"set {REQUIRE_ENV}=1 for required vector arithmetic")
    target = {"darwin": "metal", "win32": "directx", "linux": "opengl"}[sys.platform]
    source = """#include <metal_stdlib>
using namespace metal;
kernel void products(device long* numerators [[buffer(0)]],
                     device uint* denominators [[buffer(1)]],
                     device long* outputs [[buffer(2)]],
                     uint tid [[thread_position_in_grid]]) {
    long a = numerators[tid];
    uint b = denominators[tid];
    long2 wide = long2(a, a) / b;
    uint2 narrow = uint2(b, b) / a;
    outputs[tid * 6u] = wide.x;
    outputs[tid * 6u + 1u] = wide.y;
    outputs[tid * 6u + 2u] = narrow.x;
    outputs[tid * 6u + 3u] = narrow.y;
    outputs[tid * 6u + 4u] = a >> 1u;
    outputs[tid * 6u + 5u] = b >> int64_t(1);
}
"""
    source, descriptor, package = _package(
        tmp_path, target, "int64_t", (1, 1, 1), source=source, software_subgroups=False
    )
    numerators = [-94, -128, -257, 94, 2**31, -(2**31), 2**32 + 1, -(2**40) + 1]
    denominators = [128, 128, 128, 128, 2**32 - 1, 2**32 - 1, 2**32 - 1, 3]
    wanted = []
    for a, b in zip(numerators, denominators):
        wanted.extend(
            [_quotient(a, b)] * 2 + [b // (a & 0xFFFFFFFF)] * 2 + [a >> 1, b >> 1]
        )
    _execute_integer_case(
        tmp_path,
        source,
        descriptor,
        package,
        target,
        numerators,
        denominators,
        wanted,
        "int64",
        "uint32",
    )


@pytest.mark.parametrize(
    "kind,dtype,bits",
    [
        ("int", "int32", 32),
        ("uint", "uint32", 32),
        ("long", "int64", 64),
        ("ulong", "uint64", 64),
    ],
)
@pytest.mark.parametrize(
    "count_kind,count_dtype", [("long", "int64"), ("ulong", "uint64")]
)
def test_wide_shift_counts_execute_with_original_metal(
    tmp_path, kind, dtype, bits, count_kind, count_dtype
):
    if os.environ.get(REQUIRE_ENV) != "1":
        pytest.skip(f"set {REQUIRE_ENV}=1 for required wide shift execution")
    target = {"darwin": "metal", "win32": "directx", "linux": "opengl"}[sys.platform]
    signed = dtype.startswith("int")
    statements = []
    expressions = []

    def save(expression):
        statements.append(f"outputs[base + {len(expressions)}u] = {expression};")
        expressions.append(expression)

    # Signed left shifts use nonnegative, representable values only.
    positive = f"(a < 0 ? {kind}(0) : a)" if signed else "a"
    statements.extend(
        [
            f"{kind} positive = {positive};",
            f"{kind} left = positive >> b;" if signed else f"{kind} left = positive;",
        ]
    )
    save("left << b")
    save("a >> b")
    statements.append(f"{count_kind} count = b;")
    save("left << count++")
    save("count")
    statements.append("count = b;")
    save("a >> count++")
    save("count")
    statements.extend(
        [
            f"{kind} pair[2] = {{left, a}};",
            "uint index = 0u;",
            "count = b;",
            "pair[index++] <<= count++;",
        ]
    )
    save("pair[0]")
    save("count")
    statements.extend(["count = b;", "pair[index++] >>= count++;"])
    save("pair[1]")
    save("count")
    save("index")
    resource_offset = len(expressions)
    save("left")
    save("a")
    statements.extend(
        [
            f"uint resourceIndex = base + {resource_offset}u;",
            "count = b;",
            "outputs[resourceIndex++] <<= count++;",
            "count = b;",
            "outputs[resourceIndex++] >>= count++;",
        ]
    )
    save(f"resourceIndex - base - {resource_offset}u")
    for width in (2, 3, 4):
        count_values = [
            "b",
            f"{count_kind}({bits - 1}) - b",
            f"{count_kind}(0)",
            f"{count_kind}({bits - 1})",
        ][:width]
        left_values = [
            f"positive >> ({c})" if signed else "positive" for c in count_values
        ]
        vector = f"{kind}{width}"
        statements.extend(
            [
                f"{count_kind}{width} counts{width} = {count_kind}{width}({', '.join(count_values)});",
                f"{vector} left{width} = {vector}({', '.join(left_values)});",
                f"{vector} right{width} = {vector}(a);",
                f"{vector} shiftedLeft{width} = left{width} << counts{width};",
                f"{vector} shiftedRight{width} = right{width} >> counts{width};",
                f"left{width} <<= counts{width};",
                f"right{width} >>= counts{width}++;",
                f"{vector} broadcastLeft{width} = {vector}(left) << b;",
                f"{vector} broadcastRight{width} = {vector}(a);",
                f"broadcastRight{width} >>= b;",
            ]
        )
        for name in (
            "shiftedLeft",
            "shiftedRight",
            "left",
            "right",
            "broadcastLeft",
            "broadcastRight",
            "counts",
        ):
            for component in "xyzw"[:width]:
                save(f"{name}{width}.{component}")
    source = f"""#include <metal_stdlib>
using namespace metal;
kernel void products(device {kind}* numerators [[buffer(0)]],
                     device {count_kind}* denominators [[buffer(1)]],
                     device {kind}* outputs [[buffer(2)]],
                     uint tid [[thread_position_in_grid]]) {{
    {kind} a = numerators[tid];
    {count_kind} b = denominators[tid];
    uint base = tid * {len(expressions)}u;
    {chr(10).join(statements)}
}}
"""
    source, descriptor, package = _package(
        tmp_path, target, kind, (1, 1, 1), source=source, software_subgroups=False
    )
    mask = (1 << bits) - 1
    maximum = (1 << (bits - int(signed))) - 1
    numerators = [
        0,
        maximum,
        -94 if signed else maximum - 2,
        127,
        -(1 << (bits - 1)) if signed else (1 << (bits - 1)),
        maximum - 1,
        -1 if signed else maximum,
        maximum,
    ]
    denominators = [0, 1, 7, 15, 16, 31, bits - 2, bits - 1]
    wanted = []
    for a, b in zip(numerators, denominators):
        left = max(a, 0) >> b if signed else a
        shifted_left = (left << b) & mask
        shifted_right = a >> b
        wanted.extend(
            [
                shifted_left,
                shifted_right,
                shifted_left,
                b + 1,
                shifted_right,
                b + 1,
                shifted_left,
                b + 1,
                shifted_right,
                b + 1,
                2,
                shifted_left,
                shifted_right,
                2,
            ]
        )
        for width in (2, 3, 4):
            counts = [b, bits - 1 - b, 0, bits - 1][:width]
            lefts = [
                ((max(a, 0) >> count) << count) if signed else ((a << count) & mask)
                for count in counts
            ]
            rights = [a >> count for count in counts]
            wanted.extend(
                lefts
                + rights
                + lefts
                + rights
                + [shifted_left] * width
                + [shifted_right] * width
                + [count + 1 for count in counts]
            )
    _execute_integer_case(
        tmp_path,
        source,
        descriptor,
        package,
        target,
        numerators,
        denominators,
        wanted,
        dtype,
        count_dtype,
    )


def test_wide_integer_native_gate_is_required_on_every_target():
    from tests import workflow_text

    root = Path(__file__).resolve().parents[2]
    workflow = (root / ".github/workflows/demo-project-testing.yml").read_text()
    step = workflow_text.workflow_step_section(
        workflow, "Validate mixed-width integer arithmetic"
    )
    assert f'{REQUIRE_ENV}: "1"' in step
    assert "test_wide_integer_arithmetic.py" in step
    assert_native_step_prerequisites(step, job="portable-host")
    assert "continue-on-error" not in step
    assert "--timeout-seconds 360" in step and "--junitxml" in step
    assert "--durations=20" in step
    for event in ("pull_request", "push"):
        assert_paths_covered(
            workflow_text.workflow_event_path_filters(workflow, event),
            "tests/test_translator/test_wide_integer_arithmetic.py",
        )
