"""An enumeration takes the bytes of its underlying type in Metal's buffers, and so does each target's copy of it."""

import struct

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
BLOCK_TARGETS = [target for target in VALUE_TARGETS if target != "rust"]
ENUMS = {
    "fixed": "enum Mode : int { off, on };",
    "plain": "enum Mode { off, on };",
    "typedef": "typedef enum { off, on } Mode;",
    "tagged": "enum ModeTag { off, on }; typedef enum ModeTag Mode;",
    "unsigned": "enum Mode : uint { off, on };",
}
LIGHT = "struct Light { float3 direction; float power; Mode mode; float last; };\n"
READ = """{
    o[4 * i] = light%(at)s.power;
    o[4 * i + 1] = float(light%(at)s.mode);
    o[4 * i + 2] = light%(at)s.last;
    o[4 * i + 3] = light%(at)s.mode == on ? light%(at)s.direction.z : 0.0f;
}
"""


def _words(layout, *values):
    data = struct.pack(f"<{layout}", *values)
    return "I", list(struct.unpack(f"<{len(data) // 4}I", data))


def _light(power, mode, last):
    # The bytes of a Light: direction at 0, power at 16, mode at 20, last at 24, and 32 in all.
    return 1.0, 2.0, 3.0, power, mode, last


def _run(tmp_path, source, target, *buffers, groups=1, **options):
    return kernel_values(
        tmp_path,
        HEADER + source,
        target,
        list(buffers),
        groups,
        dx_layout=True,
        **options,
    )


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("spelling", ENUMS)
def test_a_constant_structure_keeps_the_members_behind_an_enumeration(
    tmp_path, spelling, target
):
    source = ENUMS[
        spelling
    ] + LIGHT + "kernel void k(constant Light& light [[buffer(0)]], device float* o [[buffer(1)]]," " uint i [[thread_position_in_grid]]) " + READ % {
        "at": ""
    }
    host = _words("3f4xfif4x", *_light(5.0, 1, 7.0))
    _read, written = _run(tmp_path, source, target, host, ("f", [0.0] * 4))
    assert written == [5.0, 1.0, 7.0, 3.0]


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("space", ("constant", "const device", "device"))
def test_elements_with_an_enumeration_keep_their_distance(tmp_path, space, target):
    source = ENUMS[
        "plain"
    ] + LIGHT + f"kernel void k({space} Light* light [[buffer(0)]], device float* o [[buffer(1)]]," " uint i [[thread_position_in_grid]]) " + READ % {
        "at": "[i]"
    }
    host = _words("3f4xfif4x" * 2, *_light(5.0, 0, 7.0), *_light(8.0, 1, 9.0))
    _read, written = _run(tmp_path, source, target, host, ("f", [0.0] * 8), groups=2)
    assert written == [5.0, 0.0, 7.0, 0.0, 8.0, 1.0, 9.0, 3.0]


# rust-gpu blocks have no arrays with four bytes between elements, and no bytes.
@pytest.mark.parametrize("target", BLOCK_TARGETS)
def test_an_array_of_enumerations_steps_by_their_size(tmp_path, target):
    source = """enum Mode { off, on, both };
struct Modes { Mode modes[3]; float last; };
kernel void k(constant Modes& all [[buffer(0)]], device float* o [[buffer(1)]]) {
    o[0] = float(all.modes[1]);
    o[1] = float(all.modes[2]);
    o[2] = all.last;
    o[3] = all.modes[0] == on ? 1.0f : 0.0f;
}
"""
    host = _words("3if", 1, 2, 0, 7.0)
    _read, written = _run(tmp_path, source, target, host, ("f", [9.0] * 4))
    assert written == [2.0, 0.0, 7.0, 1.0]


@pytest.mark.parametrize("target", BLOCK_TARGETS)
def test_an_enumeration_of_bytes_takes_a_byte(tmp_path, target):
    source = """enum class Mode : uchar { off, on = 200 };
struct Light { float3 direction; Mode first; Mode second; ushort count; float last; };
kernel void k(constant Light& light [[buffer(0)]], device float* o [[buffer(1)]]) {
    o[0] = float(uint(light.first));
    o[1] = light.second == Mode::on ? 1.0f : 0.0f;
    o[2] = float(light.count);
    o[3] = light.last;
}
"""
    host = _words("3f4xBBHf8x", 1.0, 2.0, 3.0, 4, 200, 500, 7.0)
    # GLSL output gives a byte 32 bits, unless the host asks for the source's layout.
    options = {"narrow_buffer_layout": "source"} if target == "opengl" else {}
    _read, written = _run(tmp_path, source, target, host, ("f", [9.0] * 4), **options)
    assert written == [4.0, 1.0, 500.0, 7.0]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_nested_structure_keeps_its_enumeration(tmp_path, target):
    source = """enum Mode { off, on };
struct Inner { float3 color; Mode mode; };
struct Light { float power; Inner inner; float last; };
kernel void k(constant Light& light [[buffer(0)]], device float* o [[buffer(1)]]) {
    Inner inner = light.inner;
    o[0] = light.power;
    o[1] = float(light.inner.mode);
    o[2] = light.last;
    o[3] = inner.mode == on ? inner.color.y : 0.0f;
}
"""
    host = _words("f12x3f4xi12xf12x", 5.0, 1.0, 2.0, 3.0, 1, 7.0)
    _read, written = _run(tmp_path, source, target, host, ("f", [9.0] * 4))
    assert written == [5.0, 1.0, 7.0, 2.0]


UNSIGNED = {
    "named": "enum Mode : uint { off, high = 0x80000002u };",
    # No int holds the enumerator, so the type is unsigned int ([dcl.enum]/7).
    "implied": "enum Mode { off, high = 0x80000002u };",
}


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("spelling", UNSIGNED)
def test_an_unsigned_enumeration_computes_without_a_sign(tmp_path, spelling, target):
    source = UNSIGNED[spelling] + """
kernel void k(const device uint* v [[buffer(0)]], device uint* o [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
    Mode mode = v[i] > 5u ? high : off;
    o[i] = mode > 7 ? uint(mode / 2) : 9u;
}
"""
    _read, written = _run(
        tmp_path, source, target, ("I", [1, 6]), ("I", [0, 0]), groups=2
    )
    assert written == [9, 0x40000001]


def test_metal_output_keeps_the_size_and_the_names_of_an_enumeration(tmp_path):
    path = tmp_path / "kernel.metal"
    path.write_text(HEADER + """enum class Kind : uchar { leaf, branch };
enum Mode { off, on };
struct Node { Kind kind; Kind other; ushort count; Mode mode; };
kernel void k(constant Node& node [[buffer(0)]], device float* o [[buffer(1)]]) {
    o[0] = node.kind == Kind::branch && node.mode == on ? float(node.count) : 0.0f;
}
""")
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "uchar kind;" in code and "uchar other;" in code
    assert "node.mode == Mode_on" in code


def test_the_size_of_an_enumeration_is_known(tmp_path):
    path = tmp_path / "kernel.metal"
    path.write_text(HEADER + """enum class Kind : uchar { leaf, branch };
enum Mode { off, on };
struct Node { Kind kind; float3 at; Mode mode; };
kernel void k(device uint* o [[buffer(0)]]) {
    o[0] = sizeof(Kind);
    o[1] = sizeof(Mode);
    o[2] = sizeof(Node);
}
""")
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "o[0] = 1;" in code and "o[1] = 4;" in code and "o[2] = 48;" in code
