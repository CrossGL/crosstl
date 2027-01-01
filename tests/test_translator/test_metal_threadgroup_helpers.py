"""Metal helper functions reach threadgroup storage through ``threadgroup`` reference parameters.

Metal declares threadgroup memory only in a kernel, object or mesh function (Metal Shading Language Specification
4.4), so a stage-block ``shared`` variable or an HLSL program-scope ``groupshared`` variable that a helper reads is
declared in the entry and passed to every helper that reaches it, directly or through calls.
"""

import re
import shutil
import struct
import subprocess

import pytest

import crosstl
from crosstl.translator import ast as A
from crosstl.translator.codegen import metal_threadgroup_forwarding as forwarding
from crosstl.translator.codegen.metal_codegen import MetalCodeGen
from crosstl.translator.codegen.metal_threadgroup_forwarding import _storage_uses

from .test_byte_address_buffers import _run_metal

STAGE_BLOCK = """shader S {
    compute {
        layout(std430, binding = 0) buffer Seeds { int seed[]; } seeds;
        layout(std430, binding = 1) buffer Out { int values[]; } outBuf;
        layout(local_size_x = 1) in;
        shared int tile[4];
        shared int total;
        int poke(int k) { tile[1] = tile[1] + 1000; return k; }
        int pair(int k, inout int t) { t = t + k; return t; }
        int resetTile(inout int t) { tile[2] = 77; t = t + 1; return t; }
        void addTotal(int k) { total = total + k; }
        int nested(int k) { addTotal(k); return total; }
        int step(inout int idx, inout int slot) { idx = idx + 1; slot = slot + 100; return idx; }
        void main() {
            int base = seeds.seed[0];
            tile[0] = base;
            tile[1] = base;
            tile[2] = 2 * base;
            tile[3] = 0;
            total = 10;
            int r2 = pair(poke(5), tile[1]);
            int r4 = resetTile(tile[2]);
            int r5 = nested(7);
            int q = 0;
            int r6 = step(q, tile[q]);
            outBuf.values[0] = r2;
            outBuf.values[1] = tile[1];
            outBuf.values[2] = r4;
            outBuf.values[3] = tile[2];
            outBuf.values[4] = r5;
            outBuf.values[5] = total;
            outBuf.values[6] = q * 1000 + r6;
            outBuf.values[7] = tile[0];
        }
    }
}
"""

PROGRAM_SCOPE = """StructuredBuffer<int> seeds : register(t0);
RWStructuredBuffer<int> outBuf : register(u0);
groupshared int tile[4];
groupshared int total;
void bump(int k) { tile[k] = tile[k] + 1; }
int sumTile() { int s = 0; for (int i = 0; i < 4; i++) { s += tile[i]; } return s; }
int addTotal(int k) { total += k; return sumTile() + total; }
[numthreads(4, 1, 1)]
void main(uint3 tid : SV_GroupThreadID) {
    tile[tid.x] = seeds[0] * (int)tid.x;
    if (tid.x == 0) { total = 100; }
    GroupMemoryBarrierWithGroupSync();
    if (tid.x == 0) { bump(2); }
    GroupMemoryBarrierWithGroupSync();
    int r = 0;
    if (tid.x == 0) { r = addTotal(5); }
    GroupMemoryBarrierWithGroupSync();
    outBuf[tid.x] = tile[tid.x] * 1000 + r;
}
"""

ATOMIC = """RWStructuredBuffer<uint> outBuf : register(u0);
groupshared uint counter;
uint add(uint k) { uint old; InterlockedAdd(counter, k, old); return old; }
[numthreads(4, 1, 1)]
void main(uint3 tid : SV_GroupThreadID) {
    if (tid.x == 0) { counter = 0; }
    GroupMemoryBarrierWithGroupSync();
    add(tid.x + 1);
    GroupMemoryBarrierWithGroupSync();
    outBuf[tid.x] = counter;
}
"""

SHADOWED = """shader S {
    compute {
        layout(std430, binding = 0) buffer Out { int values[]; } outBuf;
        layout(local_size_x = 1) in;
        shared int tile[4];
        int poke(int k) { tile[1] = 5; return k; }
        int outer(int k) { int tile = 3; return poke(k) + tile; }
        void main() { tile[1] = 0; outBuf.values[0] = outer(1) + tile[1]; }
    }
}
"""

UNRELATED_LOCAL = """shader S {
    compute {
        layout(std430, binding = 0) buffer Out { int values[]; } outBuf;
        layout(local_size_x = 1) in;
        shared int tile[4];
        int peek(int k) { int tile = 3; return tile + k; }
        int poke(int k) { tile[1] = 5; return peek(k); }
        void main() { outBuf.values[0] = poke(1); }
    }
}
"""

SUFFIXES = {"cgl": "shader.cgl", "hlsl": "shader.hlsl"}


def _translate(tmp_path, source, language="cgl"):
    path = tmp_path / SUFFIXES[language]
    path.write_text(source)
    return crosstl.translate(str(path), backend="metal", format_output=False)


def _kernel(code):
    return code[code.index("kernel void") :]


def test_repeated_threadgroup_lookups_skip_only_absent_words(monkeypatch):
    generator = MetalCodeGen()
    body = A.BlockNode(
        [
            A.IdentifierNode("hit"),
            A.VariableNode("local", A.PrimitiveType("int")),
            A.IdentifierNode("local"),
            "raw[i] = record->field;",
        ]
    )
    function = A.FunctionNode("helper", A.PrimitiveType("void"), [], body)
    exact = generator.node_uses_identifier
    scans = []

    def record(node, name):
        if node is body:
            scans.append(name)
        return exact(node, name)

    monkeypatch.setattr(generator, "node_uses_identifier", record)
    names = ("hit", "missing", "raw", "local", "record->field", "field", "absent")
    uses = _storage_uses(generator, names)
    for name in names:
        assert uses(function, name) == exact(body, name)
    # A mention of a local is not a reference to the shared variable.
    assert not exact(body, "local")
    assert scans == ["hit", "raw", "local", "record->field", "field"]

    # A later pass must see edits to the same body.
    body.statements.append(A.IdentifierNode("missing"))
    fresh = _storage_uses(generator, names)
    assert not fresh(function, "absent")
    assert fresh(function, "missing")


def test_a_single_shared_variable_uses_only_the_direct_search(monkeypatch):
    generator = MetalCodeGen()
    function = A.FunctionNode(
        "helper", A.PrimitiveType("void"), [], A.BlockNode([A.IdentifierNode("tile")])
    )
    monkeypatch.setattr(
        "crosstl.translator.codegen.metal_threadgroup_forwarding.mentioned_words",
        pytest.fail,
    )
    assert _storage_uses(generator, ["tile"])(function, "tile")


def test_unused_groupshared_variables_do_not_change_the_kernel(tmp_path):
    extra = "".join(f"groupshared int scratch{i}[8];\n" for i in range(12))
    before = _translate(tmp_path, PROGRAM_SCOPE, "hlsl")
    after = _translate(tmp_path, extra + PROGRAM_SCOPE, "hlsl")
    assert before == after


def test_entries_and_helpers_share_the_threadgroup_name_search(tmp_path, monkeypatch):
    extra = "groupshared int unreadScratch[8];\n"
    original = MetalCodeGen.node_uses_identifier
    mentioned = forwarding.mentioned_words
    searches = []
    indexed = []

    def words(body):
        indexed.append(body)
        return mentioned(body)

    def record(generator, body, name):
        if name == "unreadScratch":
            searches.append(body)
        return original(generator, body, name)

    monkeypatch.setattr(MetalCodeGen, "node_uses_identifier", record)
    monkeypatch.setattr(forwarding, "mentioned_words", words)
    code = _translate(tmp_path, extra + PROGRAM_SCOPE, "hlsl")
    assert "threadgroup int tile[4]" in code
    assert "unreadScratch" not in code
    assert not searches
    assert indexed and len({id(body) for body in indexed}) == len(indexed)


def test_stage_block_shared_storage_is_a_threadgroup_reference_parameter(tmp_path):
    code = _translate(tmp_path, STAGE_BLOCK)
    assert "int poke(int k, threadgroup int (&tile)[4])" in code
    assert "int resetTile(thread int& t, threadgroup int (&tile)[4])" in code
    assert "void addTotal(int k, threadgroup int& total)" in code
    # A helper that reaches the storage only through a call receives it as well.
    assert "int nested(int k, threadgroup int& total)" in code
    assert "addTotal(k, total);" in code
    kernel = _kernel(code)
    assert "threadgroup int tile[4];" in kernel
    assert "threadgroup int total;" in kernel
    assert "nested(7, total)" in kernel
    # Nothing outside the kernel declares threadgroup storage.
    assert not re.search(r"^threadgroup ", code, re.MULTILINE)


def test_program_scope_groupshared_is_declared_in_the_kernel(tmp_path):
    code = _translate(tmp_path, PROGRAM_SCOPE, "hlsl")
    assert "void bump(int k, threadgroup int (&tile)[4])" in code
    assert "int sumTile(threadgroup int (&tile)[4])" in code
    assert (
        "int addTotal(int k, threadgroup int (&tile)[4], threadgroup int& total)"
        in code
    )
    assert "sumTile(tile)" in code
    kernel = _kernel(code)
    assert "threadgroup int tile[4];" in kernel
    assert "bump(2, tile);" in kernel
    assert "addTotal(5, tile, total)" in kernel
    assert not re.search(r"^threadgroup ", code, re.MULTILINE)


@pytest.mark.parametrize(
    "seed,expected",
    [(3, (124, 3000, 7000, 9000)), (-7, (64, -7000, -13000, -21000))],
)
def test_shared_tile_values_on_metal(tmp_path, seed, expected):
    extra = "groupshared int unreadScratch[8];\n"
    code = _translate(tmp_path, extra + PROGRAM_SCOPE, "hlsl")
    guard = struct.pack("<2i", 0x13579BDF, -0x2468ACE)
    seeds = struct.pack("<i", seed) + guard
    buffers = {
        "seeds": seeds,
        "outBuf": struct.pack("<4i", *([0x31415926] * 4)) + guard,
    }
    actual = _run_metal(code, buffers, threads=4)
    # After bump(2), the sum is 6 * seed + 1. Only lane zero adds it and total (105).
    assert actual["seeds"] == seeds
    assert actual["outBuf"] == struct.pack("<4i", *expected) + guard


def test_atomic_on_forwarded_storage_keeps_the_threadgroup_address_space(tmp_path):
    code = _translate(tmp_path, ATOMIC, "hlsl")
    assert "uint add(uint k, threadgroup uint& counter)" in code
    assert "reinterpret_cast<threadgroup atomic_uint*>(&counter)" in code


def test_forwarded_reference_argument_is_copied_after_earlier_arguments(tmp_path):
    kernel = _kernel(_translate(tmp_path, STAGE_BLOCK))
    # poke() writes tile[1] before pair() copies tile[1] in (left-to-right evaluation).
    hoisted = kernel.index("int __crossgl_arg1 = poke(5, tile);")
    copy_in = kernel.index("int __crossgl_ref2 = tile[1];")
    call = kernel.index("int r2 = pair(__crossgl_arg1, __crossgl_ref2);")
    copy_out = kernel.index("tile[1] = __crossgl_ref2;")
    assert hoisted < copy_in < call < copy_out
    # The copy-out of an inout argument follows the callee's own write of the same element.
    assert (
        "int r4 = resetTile(__crossgl_ref3, tile);\n    tile[2] = __crossgl_ref3;"
        in kernel
    )


def test_index_written_by_the_call_is_evaluated_once(tmp_path):
    kernel = _kernel(_translate(tmp_path, STAGE_BLOCK))
    assert "int __crossgl_index4 = q;" in kernel
    assert "int __crossgl_ref5 = tile[__crossgl_index4];" in kernel
    assert "int r6 = step_fn(q, __crossgl_ref5);" in kernel
    assert "tile[__crossgl_index4] = __crossgl_ref5;" in kernel


COMPONENT_INDICES = """shader S {
    compute {
        layout(std430, binding = 0) buffer Out { int values[]; } outBuf;
        layout(local_size_x = 1) in;
        shared int tile[4];
        int stepv(inout ivec2 c, inout int t) { c.y = c.y + 1; t = t + 10; return t; }
        int addTo(inout int t, int k) { t = t + k; return t; }
        void main() {
            ivec2 c = ivec2(0, 1);
            ivec2 d = ivec2(2, 3);
            int r = stepv(c, tile[c.y]);
            int s = addTo(tile[d.x], c.y);
            outBuf.values[0] = r + s;
        }
    }
}
"""


def test_component_index_is_captured_only_when_the_call_writes_its_vector(tmp_path):
    kernel = _kernel(_translate(tmp_path, COMPONENT_INDICES))
    # stepv() writes c, so tile[c.y] is copied back to the element chosen at the call.
    assert "int __crossgl_index1 = c.y;" in kernel
    assert "tile[__crossgl_index1] = __crossgl_ref2;" in kernel
    # Nothing in the second call writes d, so d.x is read where it stands.
    assert "int __crossgl_ref3 = tile[d.x];" in kernel
    assert "tile[d.x] = __crossgl_ref3;" in kernel


def _tile_argument(name):
    return PROGRAM_SCOPE.replace(
        "void bump(int k) { tile[k] = tile[k] + 1; }",
        f"void bump(int {name}) {{ tile[{name}] = tile[{name}] + 1; }}",
    )


@pytest.mark.parametrize("slot", ["groupshared int slot[8];", "static int slot;"])
def test_helper_argument_hides_shared_or_private_storage(tmp_path, slot):
    shared = "groupshared" in slot
    value = "slot[1]" if shared else "slot"
    program = slot + "\n" + _tile_argument("slot")
    code = _translate(
        tmp_path,
        program.replace("total = 100;", f"{value} = 100; total = {value};"),
        "hlsl",
    )
    assert "void bump(int slot, threadgroup int (&tile)[4])" in code
    assert "tile[slot] =" in code
    kernel = _kernel(code)
    assert ("threadgroup int slot[8];" if shared else "int slot = {};") in kernel
    assert f"{value} = 100;" in kernel
    assert f"total = {value};" in kernel
    assert "bump(2, tile);" in kernel


def test_unread_storage_is_not_passed_to_a_helper_with_a_matching_parameter(tmp_path):
    code = _translate(
        tmp_path, "groupshared int slot[8];\n" + _tile_argument("slot"), "hlsl"
    )
    assert "void bump(int slot, threadgroup int (&tile)[4])" in code
    assert "slot" not in _kernel(code)


def test_parameter_in_a_stage_helper_hides_storage_used_by_its_caller(tmp_path):
    source = UNRELATED_LOCAL.replace(
        "int peek(int k) { int tile = 3; return tile + k; }",
        "int peek(int tile) { return tile + 3; }",
    )
    code = _translate(tmp_path, source)
    assert "int peek(int tile) {" in code
    assert "int poke(int k, threadgroup int (&tile)[4])" in code
    assert "return peek(k);" in code


def test_qualified_storage_still_reaches_the_helper(tmp_path):
    source = "groupshared int slot[8];\n" + _tile_argument("slot")
    source = source.replace(
        "tile[slot] = tile[slot] + 1;",
        "::slot[slot] = 1; tile[slot] = tile[slot] + ::slot[slot];",
    )
    code = _translate(tmp_path, source, "hlsl")
    assert (
        "void bump(int slot_local, threadgroup int (&slot)[8], threadgroup int (&tile)[4])"
        in code
    )
    assert "slot[slot_local] = 1;" in code
    assert "bump(2, slot, tile);" in _kernel(code)


@pytest.mark.parametrize(
    "overload, declaration",
    [
        (
            "int bump(uint tile) { int tile_ = int(tile); return tile_; }",
            "int tile_ = int(tile__);",
        ),
        ("int bump(uint k) { int tile = int(k); return tile; }", "int tile_ = int(k);"),
    ],
)
def test_storage_needed_by_a_sibling_overload_keeps_its_name(
    tmp_path, overload, declaration
):
    source = PROGRAM_SCOPE.replace("void bump(", overload + "\nvoid bump(")
    code = _translate(tmp_path, source.replace("bump(2);", "bump(bump(2u));"), "hlsl")
    assert re.search(
        r"int bump\(uint (tile__|k), threadgroup int \(&tile\)\[4\]\)", code
    )
    assert "void bump(int k, threadgroup int (&tile)[4])" in code
    assert declaration in code
    assert "return tile_;" in code
    assert "bump(bump(2u, tile), tile);" in _kernel(code)


def test_a_constant_buffer_member_in_another_overload_keeps_the_argument_name(tmp_path):
    overload = "const int index = 1;\nint bump(uint index) { return int(index); }"
    source = PROGRAM_SCOPE.replace("void bump(", overload + "\nvoid bump(")
    source = source.replace("tile[k] + 1;", "tile[k] + index;")
    code = _translate(tmp_path, source.replace("bump(2);", "bump(bump(2u));"), "hlsl")
    assert "int bump(uint index, constant HlslProgramConstants&" in code
    assert "return int(index);" in code
    assert "hlslProgramConstants.index" in code


def test_helper_local_of_the_same_name_that_does_not_reach_the_storage(tmp_path):
    code = _translate(tmp_path, UNRELATED_LOCAL)
    assert "int peek(int k) {" in code
    assert "int poke(int k, threadgroup int (&tile)[4])" in code


def test_helper_that_shadows_forwarded_storage_renames_its_local(tmp_path):
    code = _translate(tmp_path, SHADOWED)
    assert "int outer(int k, threadgroup int (&tile)[4])" in code
    assert "int tile_ = 3;" in code
    assert "return poke(k, tile) + tile_;" in code


def test_copy_after_an_effectful_argument_inside_an_expression_is_refused(tmp_path):
    source = STAGE_BLOCK.replace(
        "int r2 = pair(poke(5), tile[1]);", "int r2 = 1 + pair(poke(5), tile[1]);"
    )
    with pytest.raises(ValueError, match="after an argument with side effects"):
        _translate(tmp_path, source)


def _metal_compiler():
    if shutil.which("xcrun") is None:
        pytest.skip("the Metal toolchain is not installed")
    found = subprocess.run(
        ["xcrun", "-sdk", "macosx", "--find", "metal"], capture_output=True
    )
    if found.returncode != 0:
        pytest.skip("the Metal toolchain is not installed")


@pytest.mark.parametrize(
    "source, language",
    [
        (STAGE_BLOCK, "cgl"),
        (PROGRAM_SCOPE, "hlsl"),
        (ATOMIC, "hlsl"),
        (UNRELATED_LOCAL, "cgl"),
        (SHADOWED, "cgl"),
    ],
    ids=["stage-block", "program-scope", "atomic", "unrelated-local", "shadowed"],
)
def test_forwarded_storage_compiles(tmp_path, source, language):
    code = _translate(tmp_path, source, language)
    _metal_compiler()
    artifact = tmp_path / "out.metal"
    artifact.write_text(code)
    result = subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal", "-Werror", "-c", str(artifact)]
        + ["-o", str(tmp_path / "out.air")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
