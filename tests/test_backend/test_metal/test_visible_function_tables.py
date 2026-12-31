"""Metal callbacks selected from a host-populated visible function table."""

import struct
import subprocess

import pytest

import crosstl
from crosstl.backend.import_refusals import MetalImportRefused
from crosstl.backend.Metal.MetalCrossGLCodeGen import MetalToCrossGLConverter
from crosstl.backend.Metal.MetalLexer import MetalLexer
from crosstl.backend.Metal.MetalParser import MetalParser
from tests.test_translator.test_device_addresses import _module, _runtime
from tools.coverage import validators

SOURCE = """#include <metal_stdlib>
using namespace metal;
typedef uint Operation(uint, uint);
uint cgl_visible_Operation(uint x) { return x + 2u; }
uint ignored(uint a, uint b) { return a ^ b; }
[[visible]] uint plus(uint a, uint b) { return a + b; }
[[visible]] uint different(float a, uint b) { return b; }
[[visible]] uint minus(uint a, uint b) { return a - b; }
[[visible]] uint times(uint a, uint b) { return a * b; }
uint apply(visible_function_table<Operation> functions, uint slot, uint a, uint b) {
    return functions[slot](a, b);
}
kernel void run(device uint *outData [[buffer(0)]],
                visible_function_table<Operation> dispatch [[buffer(1)]]) {
    uint slot = outData[4];
    uint value = outData[5];
    outData[0] = apply(dispatch, slot, value, 5u);
    outData[1] = dispatch[slot++](value++, 3u);
    outData[2] = slot;
    outData[3] = cgl_visible_Operation(value);
}
"""


def _convert(source):
    ast = MetalParser(MetalLexer(source).tokenize()).parse()
    return MetalToCrossGLConverter().generate(ast)


@pytest.mark.parametrize(
    "alias",
    ["typedef uint Operation(uint, uint);", "using Operation = uint(uint, uint);"],
)
def test_dispatch_only_matching_visible_functions(alias):
    result = _convert(SOURCE.replace("typedef uint Operation(uint, uint);", alias))
    assert "visible_function_table" not in result
    assert "StructuredBuffer<uint> dispatch @buffer(1)" in result
    assert "RWStructuredBuffer<uint> dispatch" not in result
    assert "uint cgl_visible_Operation(uint x)" in result
    assert (
        result.count("plus(") == result.count("minus(") == result.count("times(") == 2
    )
    assert result.count("different(") == result.count("ignored(") == 1


def test_match_pointee_qualifiers_and_forward_the_linked_table():
    result = _convert("""
    using Read = uint(uint, device const uint*);
    [[visible]] uint load_word(uint i, const device uint *x) { return x[i]; }
    [[visible]] uint replace_word(uint i, device uint *x) { return x[i]++; }
    uint apply(visible_function_table<Read> table, uint i, device const uint *src) {
        return table[i](i, src);
    }
    kernel void run(visible_function_table<Read> table [[buffer(0)]],
                    device const uint *src [[buffer(1)]], device uint *dst [[buffer(2)]]) {
        dst[0] = apply(table, 0u, src);
    }
    """)
    assert "visible_function_table" not in result
    assert result.count("load_word(") == 2
    assert result.count("replace_word(") == 1
    assert "apply(const device uint* table" in result


WRITE = """
    using Write = void(thread uint&, uint);
    [[visible]] void add_one(thread uint &dst, uint x) { dst = x + 1u; }
    [[visible]] void double_value(thread uint &dst, uint x) { dst = x * 2u; }
    kernel void run(device uint *outData [[buffer(0)]],
                    visible_function_table<Write> table [[buffer(1)]]) {
        uint value = 7u;
        table[outData[2]](value, outData[1]);
        outData[0] = value;
    }
    """


def test_void_callbacks_write_through_the_original_reference(tmp_path):
    source = tmp_path / "write.metal"
    source.write_text(WRITE)
    text = crosstl.translate(str(source), backend="slang", format_output=False)
    assert ": visible" not in text
    assert "inout uint" in text
    assert text.count("add_one(") >= 2 and text.count("double_value(") >= 2
    module = crosstl.translate(str(source), backend="vulkan", format_output=False)
    # SPIR-V inlines these calls to retain the caller's reference.
    assert "OpBranchConditional" in module
    assert "OpIAdd" in module and "OpIMul" in module


def test_selected_void_callback_updates_the_caller(tmp_path):
    env = _runtime()
    if env is None or not validators.available("spirv"):
        pytest.skip("needs a Vulkan runtime and the SPIR-V assembler")
    binary, entry = _module(tmp_path, WRITE, "vulkan", "metal")
    out, table = tmp_path / "out", tmp_path / "table"
    data = struct.pack("<2I", 1, 0)
    table.write_bytes(data)
    for slot, expected in enumerate((38, 20)):
        out.write_bytes(struct.pack("<4I", 7, 19, slot, 77))
        _dispatch(env, binary, entry, out, table)
        assert struct.unpack("<4I", out.read_bytes()) == (expected, 19, slot, 77)
        assert table.read_bytes() == data


def test_without_visible_definition_preserve_unlinked_table():
    result = _convert(SOURCE.replace("[[visible]]", ""))
    assert "visible_function_table dispatch @buffer(1)" in result
    assert "functions[slot](a, b)" in result


@pytest.mark.parametrize(
    "expression",
    [
        "uint functions = slot; return functions;",
        "auto selected = functions[slot]; return selected(a, b);",
        "return functions[slot](a);",
        "return ignored(functions, b);",
    ],
)
def test_refuse_uses_that_would_leak_the_selector_buffer(expression):
    with pytest.raises(MetalImportRefused, match="functions"):
        _convert(SOURCE.replace("return functions[slot](a, b);", expression))


@pytest.mark.parametrize(
    "target,compiler", [("vulkan", "spirv"), ("opengl", "glsl"), ("slang", "slang")]
)
def test_permuted_tables_and_single_evaluation(tmp_path, target, compiler):
    env = _runtime()
    if env is None or not validators.available(compiler):
        pytest.skip(f"needs a Vulkan runtime and the {compiler} compiler")
    binary, entry = _module(tmp_path, SOURCE, target, "metal")
    out, table = tmp_path / "out", tmp_path / "table"
    for selectors in [(2, 0, 1), (1, 2, 0)]:
        data = struct.pack("<4I", *selectors, 0xBADCAFE)
        table.write_bytes(data)
        for slot, selected in enumerate(selectors):
            out.write_bytes(struct.pack("<7I", 0, 0, 0, 0, slot, 19, 77))
            _dispatch(env, binary, entry, out, table)
            assert struct.unpack("<7I", out.read_bytes()) == (
                (24, 14, 95)[selected],
                (22, 16, 57)[selected],
                slot + 1,
                22,
                slot,
                19,
                77,
            )
            assert table.read_bytes() == data


def _dispatch(env, binary, entry, out, table):
    run = subprocess.run(
        [
            env["CROSSTL_CONFORMANCE_VKRUN"],
            str(binary),
            entry,
            "1",
            "1",
            "1",
            f"0:inout:{out}",
            f"1:inout:{table}",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert run.returncode == 0 and run.stdout.startswith("ok"), run.stdout + run.stderr
