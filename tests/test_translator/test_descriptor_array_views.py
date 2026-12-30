"""A pointer selected from an argument buffer holds its descriptor, even for narrow views."""

import shutil
import struct

import pytest

from crosstl.translator.codegen.pointer_reinterpret import PointerReinterpretationError
from crosstl.translator.semantics.metal_argument_buffers import (
    ArgumentBufferUnsupportedError,
)

from .test_memory_views import _run, _translate, _vulkan_runtime
from .test_metal_argument_buffers import _validate_spirv

KERNEL = """
#include <metal_stdlib>
using namespace metal;
struct Submesh {
    uint flags [[id(0)]];
    constant uint *indices [[id(1)]];
};
kernel void decode(device uint *result [[buffer(0)]], constant Submesh *subs [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
    BODY
}
"""

READ = """
    constant TYPE *p = (constant TYPE *)subs[0].indices;
    result[0] = uint(p[0]);
    result[1] = uint(p[1]);
    result[2] = uint(p[2]);
    result[3] = uint(p[3]);
"""


@pytest.mark.parametrize(
    "kind,fmt", [("ushort", "H"), ("short", "h"), ("uchar", "B"), ("char", "b")]
)
def test_reads_packed_indices_without_touching_other_words(tmp_path, kind, fmt):
    source = KERNEL.replace("BODY", READ.replace("TYPE", kind))
    code = _translate(tmp_path, source, "vulkan")
    assert "OpShiftRightLogical" in code
    if fmt.islower():
        assert "OpShiftRightArithmetic" in code
    env = _vulkan_runtime()
    if not env or not shutil.which("spirv-as"):
        pytest.skip("needs a Vulkan runtime with vkrun and spirv-as")
    guard = bytes.fromhex("deadbeef") * 4
    words = bytes.fromhex("0180ffff7b002f03") + guard
    flags = struct.pack("<I", 1) + guard
    expected = struct.unpack_from("<4" + fmt, words)
    packed = struct.pack("<4I", *(v & 0xFFFFFFFF for v in expected))
    got = _run(tmp_path, env, code, [bytes(16) + guard, flags, words])
    assert got == [packed + guard, flags, words]


@pytest.mark.parametrize(
    "flag,expected", [(0, (0x032F807B, 0x59585756)), (1, (0xFFFF, 0x807B))]
)
@pytest.mark.parametrize("shared", [False, True])
def test_descriptor_array_reads_past_the_first_word(tmp_path, flag, expected, shared):
    # The array of BufferBlock structures takes a storage descriptor. With a uniform
    # descriptor lavapipe could still read the first word through the narrow view.
    body = """
    if (subs[0].flags != 0) {
        constant ushort *small = (constant ushort *)subs[0].indices;
        result[0] = uint(small[1]); result[1] = uint(small[2]);
    } else {
        constant uint *wide = (constant uint *)subs[0].indices;
        result[0] = wide[1]; result[1] = wide[2];
    }
    """
    if shared:
        body = body.replace("small", "indices").replace("wide", "indices")
    code = _translate(tmp_path, KERNEL.replace("BODY", body), "vulkan")
    assert "OpCapability RuntimeDescriptorArray" in code
    _validate_spirv(tmp_path, code)
    env = _vulkan_runtime()
    if not env or not shutil.which("spirv-as"):
        pytest.skip("needs a Vulkan runtime with vkrun and spirv-as")
    guard = bytes.fromhex("deadbeef") * 4
    words = bytes.fromhex("0180ffff7b802f0356575859") + guard
    flags = struct.pack("<I", flag) + guard
    got = _run(tmp_path, env, code, [bytes(8) + guard, flags, words])
    assert got == [struct.pack("<2I", *expected) + guard, flags, words]


def test_index_variable_can_change_after_selecting_the_buffer(tmp_path):
    source = KERNEL.replace(
        "BODY",
        """
        uint selected = i / 2u;
        constant Submesh& submesh = subs[selected];
        constant ushort *p = (constant ushort *)submesh.indices;
        selected = 0;
        result[i] = uint(p[i]);
    """,
    )
    code = _translate(tmp_path, source, "vulkan")
    assert "OpCapability RuntimeDescriptorArray" in code
    assert " NonUniform" in code
    assert "OpShiftRightLogical" in code
    _validate_spirv(tmp_path, code)


@pytest.mark.parametrize(
    "field", ["tile->indices", "(*tile).indices", "tile[0].indices"]
)
def test_pointer_to_an_argument_buffer_element_reads_its_fields(tmp_path, field):
    source = KERNEL.replace(
        "BODY",
        f"""
    constant Submesh* tile = &subs[0];
    constant ushort* indices = (constant ushort*){field};
    result[0] = tile->flags;
    result[1] = uint(indices[1]);
    """,
    )
    code = _translate(tmp_path, source, "vulkan")
    assert "OpShiftRightLogical" in code
    _validate_spirv(tmp_path, code)
    env = _vulkan_runtime()
    if not env or not shutil.which("spirv-as"):
        pytest.skip("needs a Vulkan runtime with vkrun and spirv-as")
    guard = bytes.fromhex("deadbeef") * 4
    words = struct.pack("<I", 0x87654321) + guard
    flags = struct.pack("<I", 0x89AB) + guard
    got = _run(tmp_path, env, code, [bytes(8) + guard, flags, words])
    assert got == [struct.pack("<2I", 0x89AB, 0x8765) + guard, flags, words]


def test_record_pointer_captures_the_selection_once(tmp_path):
    source = KERNEL.replace(
        "BODY",
        """
    uint selected = 0;
    constant Submesh* part = &subs[selected++];
    result[0] = part->flags;
    result[1] = part->flags + selected;
    """,
    )
    code = _translate(tmp_path, source, "vulkan")
    _validate_spirv(tmp_path, code)
    env = _vulkan_runtime()
    if not env or not shutil.which("spirv-as"):
        pytest.skip("needs a Vulkan runtime with vkrun and spirv-as")
    guard = bytes.fromhex("deadbeef") * 4
    flags = struct.pack("<3I", 41, 72, 99) + guard
    got = _run(tmp_path, env, code, [bytes(8) + guard, flags, guard])
    assert got == [struct.pack("<2I", 41, 42) + guard, flags, guard]


@pytest.mark.parametrize(
    "use",
    [
        "part++;",
        "part = &subs[1];",
        "result[1] = part[1].flags;",
        "constant Submesh* escaped = part;",
        "{ uint part = 0; result[1] = part; }",
        "part += 1;",
    ],
)
def test_record_pointer_with_other_uses_still_requires_pointer_support(tmp_path, use):
    body = f"constant Submesh* part = &subs[0]; {use} result[0] = part->flags;"
    with pytest.raises(ArgumentBufferUnsupportedError):
        _translate(tmp_path, KERNEL.replace("BODY", body), "vulkan")


@pytest.mark.parametrize(
    "use",
    [
        "p = (constant ushort *)subs[1].indices; result[i] = p[i];",
        "constant ushort *q = p; result[i] = q[i];",
        "constant ushort *q = &p[2]; result[i] = q[i];",
        "p++; result[i] = uint(p[i]);",
        "result[i] = uint(p[i]); result[i + 1] = uint(*(p + 2));",
    ],
)
def test_a_pointer_that_moves_or_escapes_still_requires_word_lowering(tmp_path, use):
    body = "constant ushort *p = (constant ushort *)subs[0].indices; " + use
    with pytest.raises(
        PointerReinterpretationError, match="cannot follow this pointer"
    ):
        _translate(tmp_path, KERNEL.replace("BODY", body), "vulkan")


@pytest.mark.parametrize("kind", ["half", "ulong"])
def test_array_selection_does_not_make_unsupported_views_readable(tmp_path, kind):
    with pytest.raises(PointerReinterpretationError) as caught:
        _translate(
            tmp_path, KERNEL.replace("BODY", READ.replace("TYPE", kind)), "vulkan"
        )
    assert caught.value.reason == "unsupported-scalar-layout"


@pytest.mark.parametrize("kind", ["ushort", "uint2"])
def test_the_buffer_must_contain_scalar_words(tmp_path, kind):
    source = KERNEL.replace("uint *indices", f"{kind} *indices")
    source = source.replace("BODY", READ.replace("TYPE", "ushort"))
    with pytest.raises(PointerReinterpretationError) as caught:
        _translate(tmp_path, source, "vulkan")
    assert caught.value.reason == "untraced-view"


def test_writable_buffers_cannot_use_the_read_only_view_fallback(tmp_path):
    source = KERNEL.replace("constant uint *indices", "device uint *indices")
    body = "device ushort *p = (device ushort *)subs[0].indices; p[i] = 1; result[i] = uint(p[i]);"
    with pytest.raises(PointerReinterpretationError) as caught:
        _translate(tmp_path, source.replace("BODY", body), "vulkan")
    assert caught.value.reason == "untraced-view"


def test_shadowed_view_leaves_the_outer_selection_intact(tmp_path):
    body = """
    constant uchar *p = (constant uchar*)subs[0].indices;
    result[0] = uint(p[1]);
    if (subs[0].flags != 0) {
        constant short *p = (constant short*)subs[0].indices;
        result[1] = uint(p[2]);
    }
    result[2] = uint(p[2]);
    """
    code = _translate(tmp_path, KERNEL.replace("BODY", body), "vulkan")
    assert "OpShiftRightArithmetic" in code
    _validate_spirv(tmp_path, code)
    env = _vulkan_runtime()
    if not env or not shutil.which("spirv-as"):
        pytest.skip("needs a Vulkan runtime with vkrun and spirv-as")
    guard = bytes.fromhex("deadbeef") * 4
    words = bytes.fromhex("0180ffff7b802f03") + guard
    flags = struct.pack("<I", 1) + guard
    got = _run(tmp_path, env, code, [bytes(12) + guard, flags, words])
    assert got == [struct.pack("<3I", 0x80, 0xFFFF807B, 0xFF) + guard, flags, words]


@pytest.mark.parametrize(
    "branches",
    [
        "FIRST SECOND",
        "if (i == 0) { FIRST } else { SECOND p++; }",
        "if (i == 0) { FIRST } else { SECOND constant uint *q = p; result[1] = q[1]; }",
        "if (i == 0) { FIRST } else { SECOND } result[2] = uint(p[0]);",
    ],
)
def test_branch_views_cannot_move_escape_or_redeclare_in_one_block(tmp_path, branches):
    body = branches.replace(
        "FIRST",
        "constant ushort *p = (constant ushort *)subs[0].indices; result[0] = uint(p[1]);",
    ).replace(
        "SECOND",
        "constant uint *p = (constant uint *)subs[0].indices; result[1] = p[2];",
    )
    with pytest.raises(
        PointerReinterpretationError, match="cannot follow this pointer"
    ):
        _translate(tmp_path, KERNEL.replace("BODY", body), "vulkan")


NESTED = """
#include <metal_stdlib>
using namespace metal;
struct Tile {
    uint flags [[id(0)]];
    constant uint *indices [[id(1)]];
};
struct Mesh { constant Tile *tiles [[id(0)]]; };
kernel void decode(device uint *result [[buffer(0)]], constant Mesh &table [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
    BODY
}
"""


@pytest.mark.parametrize(
    "flag,expected", [(0, (0x3210ABCD, 0xFEDCBA98)), (1, (0x8765, 0xABCD))]
)
def test_pointer_to_argument_records_keeps_data_and_selected_buffers(
    tmp_path, flag, expected
):
    source = NESTED.replace(
        "BODY",
        """
    constant Tile& tile = table.tiles[0];
    if (tile.flags) {
        constant ushort* indices = (constant ushort*)tile.indices;
        result[0] = uint(indices[1]); result[1] = uint(indices[2]);
    } else {
        constant uint* indices = (constant uint*)tile.indices;
        result[0] = indices[1]; result[1] = indices[2];
    }
    """,
    )
    code = _translate(tmp_path, source, "vulkan")
    assert "OpShiftRightLogical" in code
    assert '"table_tiles_indices"' in code
    _validate_spirv(tmp_path, code)
    env = _vulkan_runtime()
    if not env or not shutil.which("spirv-as"):
        pytest.skip("needs a Vulkan runtime with vkrun and spirv-as")
    guard = bytes.fromhex("deadbeef") * 4
    words = struct.pack("<3I", 0x87654321, 0x3210ABCD, 0xFEDCBA98) + guard
    flags = struct.pack("<I", flag) + guard
    got = _run(tmp_path, env, code, [bytes(8) + guard, words, flags])
    assert got == [struct.pack("<2I", *expected) + guard, words, flags]


def test_indirect_argument_view_captures_its_descriptor_index(tmp_path):
    source = NESTED.replace(
        "BODY",
        """
    uint selected = i;
    constant ushort* p = (constant ushort*)table.tiles[selected].indices;
    selected = 0;
    result[i] = uint(p[i]);
    """,
    )
    code = _translate(tmp_path, source, "vulkan")
    assert "OpCapability RuntimeDescriptorArray" in code and " NonUniform" in code
    assert "OpShiftRightLogical" in code
    _validate_spirv(tmp_path, code)
