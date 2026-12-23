"""Metal function templates whose body or parameters CrossGL generic functions cannot spell.

Two forms reach a member only once the template's arguments are bound:

* a static member of a dependent type, ``decltype(tag)::bias`` or ``T::bias`` (#2166, #2164);
* a parameter of a struct template instance over the template's own parameters, ``thread Tile<T, 2>&``, whose
  argument the struct-template pass has already materialized as ``Tile_float_2`` (#2265).

Each deduced call is materialized as a concrete function, so every target receives concrete CrossGL.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl
from tests.metal_compute_dispatch import dispatch_word_buffer

REQUIRE_ENV = "CROSSTL_REQUIRE_DEPENDENT_TEMPLATE_MEMBER_EXECUTION"
PREFIX = "#include <metal_stdlib>\nusing namespace metal;\n"

STATIC_MEMBERS = """
struct Tag { static constant constexpr int bias = 7; };
struct Other { static constant constexpr int bias = -3; };
template <typename T>
int shifted(T tag, int value) { return value + decltype(tag)::bias; }
template <typename T>
int scaled(T tag, int value) { return value * T::bias; }
kernel void k(device int* data [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    Tag tag;
    Other other;
    data[0] = shifted(tag, data[0]);
    data[1] = shifted(other, data[1]);
    data[2] = scaled(other, data[2]);
    data[3] = scaled(tag, data[3]);
}
"""

STRUCT_INSTANCE_PARAMETER = """
template <typename T>
struct Limits { static constexpr constant T min = T(-1000); };
template <typename T, int N>
struct Tile {
    typedef T elem_type;
    T values[N];
};
template <typename T>
void fill(thread Tile<T, 2>& tile, T base) {
    for (int i = 0; i < 2; i++) {
        tile.values[i] = base + T(i);
    }
}
template <typename T>
[[kernel]] void lowest(device T* data [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    Tile<T, 2> tile;
    fill(tile, data[0]);
    data[2] = tile.values[1];
    tile.values[1] = Limits<typename decltype(tile)::elem_type>::min;
    data[1] = tile.values[0] + tile.values[1];
}
template [[host_name("lowest_int")]] [[kernel]] void lowest<int>(device int*, uint);
"""

NON_TEMPLATE_KERNEL_STRUCT_PARAMETER = """
template <typename T, int N>
struct Tile { T values[N]; };
template <typename T>
void fill(thread Tile<T, 2>& tile, T base) {
    for (int i = 0; i < 2; i++) {
        tile.values[i] = base * T(i + 2);
    }
}
kernel void k(device int* data [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    Tile<int, 2> tile;
    fill(tile, data[0]);
    data[1] = tile.values[0];
    data[2] = tile.values[1];
}
"""

# The three inputs of #2164: each compiles with -Wall -Wextra -Werror, and so must its translation.
UNUSED_PARAMETER_INPUTS = {
    "receiver": (
        """
struct Offset {
    uint value() const thread { return 7u; }
};
kernel void k(const device uint* inputs [[buffer(0)]], device uint* results [[buffer(1)]],
              uint tid [[thread_position_in_grid]]) {
    Offset offset;
    results[tid] = inputs[tid] + offset.value();
}
"""
    ),
    "static-method": (
        """
struct Op {
    static uint apply(uint value) { return value + 7u; }
};
uint run(const thread Op& op, uint value) { return op.apply(value); }
kernel void k(const device uint* inputs [[buffer(0)]], device uint* results [[buffer(1)]],
              uint tid [[thread_position_in_grid]]) {
    Op op;
    results[tid] = run(op, inputs[tid]);
}
"""
    ),
    "decltype-static-member": (
        """
struct Tag { static constant constexpr uint bias = 7u; };
template <typename T>
uint run(T tag, uint value) { return value + decltype(tag)::bias; }
kernel void k(const device uint* inputs [[buffer(0)]], device uint* results [[buffer(1)]],
              uint tid [[thread_position_in_grid]]) {
    Tag tag;
    results[tid] = run(tag, inputs[tid]);
}
"""
    ),
}

WORDS = [5, 11, 4, 6]


def _write(tmp_path, source, name="unit.metal"):
    path = tmp_path / name
    path.write_text(PREFIX + source, encoding="utf-8")
    return path


def _translate(tmp_path, source, backend):
    return crosstl.translate(str(_write(tmp_path, source)), backend=backend)


def _tool(name):
    path = shutil.which(name)
    if path is None:
        pytest.skip(f"{name} is not installed")
    return path


def _dispatch(source, directory):
    directory.mkdir()
    return dispatch_word_buffer(source, directory, list(WORDS), REQUIRE_ENV)


def _check(command, cwd):
    completed = subprocess.run(command, capture_output=True, text=True, cwd=cwd)
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_dependent_static_members_are_read_from_concrete_instantiations(tmp_path):
    crossgl = _translate(tmp_path, STATIC_MEMBERS, "cgl")

    assert "generic" not in crossgl
    assert "T::" not in crossgl and "decltype" not in crossgl
    assert "shifted_Tag(tag, " in crossgl and "shifted_Other(other, " in crossgl
    assert "scaled_Other(other, " in crossgl and "scaled_Tag(tag, " in crossgl


def test_struct_instance_parameter_is_materialized_for_the_instance(tmp_path):
    crossgl = _translate(tmp_path, STRUCT_INSTANCE_PARAMETER, "cgl")

    assert "generic<T> void fill" not in crossgl
    assert "fill_int(tile, " in crossgl
    assert "Tile_int_2 tile" in crossgl


@pytest.mark.parametrize(
    "source",
    [STATIC_MEMBERS, STRUCT_INSTANCE_PARAMETER, NON_TEMPLATE_KERNEL_STRUCT_PARAMETER],
)
def test_translation_validates_as_glsl_and_spirv(tmp_path, source):
    glsl = _translate(tmp_path, source, "opengl")
    (tmp_path / "unit.comp").write_text(glsl, encoding="utf-8")
    _check([_tool("glslangValidator"), "unit.comp"], tmp_path)

    spirv = _translate(tmp_path, source, "vulkan")
    (tmp_path / "unit.spvasm").write_text(spirv, encoding="utf-8")
    _check([_tool("spirv-as"), "unit.spvasm", "-o", "unit.spv"], tmp_path)
    _check([_tool("spirv-val"), "--target-env", "vulkan1.1", "unit.spv"], tmp_path)


@pytest.mark.parametrize(
    "source",
    [STATIC_MEMBERS, STRUCT_INSTANCE_PARAMETER, NON_TEMPLATE_KERNEL_STRUCT_PARAMETER],
)
def test_translation_compiles_as_hlsl(tmp_path, source):
    dxc = _tool("dxc")
    hlsl = _translate(tmp_path, source, "directx")
    (tmp_path / "unit.hlsl").write_text(hlsl, encoding="utf-8")
    entry = re.search(r"\[numthreads\([^)]*\)\]\s*void\s+(\w+)", hlsl)
    assert entry is not None, hlsl
    _check([dxc, "-T", "cs_6_0", "-E", entry.group(1), "unit.hlsl"], tmp_path)


@pytest.mark.parametrize("name", sorted(UNUSED_PARAMETER_INPUTS))
def test_translation_compiles_with_all_warnings_as_errors(tmp_path, name):
    xcrun = _tool("xcrun")
    source = UNUSED_PARAMETER_INPUTS[name]
    flags = ["-std=metal3.2", "-Wall", "-Wextra", "-Werror", "-fno-fast-math"]
    for label, text in (
        ("native", PREFIX + source),
        ("translated", _translate(tmp_path, source, "metal")),
    ):
        shader = tmp_path / f"{label}.metal"
        shader.write_text(text, encoding="utf-8")
        _check(
            [
                xcrun,
                "-sdk",
                "macosx",
                "metal",
                *flags,
                "-c",
                shader.name,
                "-o",
                "/dev/null",
            ],
            tmp_path,
        )


def test_static_members_compute_what_the_source_computes(tmp_path):
    native = _dispatch(PREFIX + STATIC_MEMBERS, tmp_path / "native")
    translated = _dispatch(
        _translate(tmp_path, STATIC_MEMBERS, "metal"), tmp_path / "translated"
    )

    assert native == [5 + 7, 11 - 3, 4 * -3, 6 * 7]
    assert translated == native


def test_struct_instance_parameters_compute_what_the_source_computes(tmp_path):
    native = _dispatch(
        PREFIX + NON_TEMPLATE_KERNEL_STRUCT_PARAMETER, tmp_path / "native"
    )
    translated = _dispatch(
        _translate(tmp_path, NON_TEMPLATE_KERNEL_STRUCT_PARAMETER, "metal"),
        tmp_path / "translated",
    )

    assert native == [5, 10, 15, 6]
    assert translated == native


def test_explicitly_instantiated_kernel_reads_the_decltype_member(tmp_path):
    # The native kernel is a template, which the one-entry dispatcher cannot name, so the expected words are the
    # source's own arithmetic: tile = {d0, d0 + 1}, then tile[1] = Limits<int>::min.
    translated = _dispatch(
        _translate(tmp_path, STRUCT_INSTANCE_PARAMETER, "metal"),
        tmp_path / "translated",
    )

    assert translated == [5, 5 - 1000, 6, 6]
