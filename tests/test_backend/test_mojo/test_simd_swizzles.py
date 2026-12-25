"""Mojo's ``SIMD.shuffle`` and ``SIMD.slice`` as CrossGL swizzles, and ``Array[T, N](fill=value)`` as a CrossGL array.

``v.shuffle[3, 2, 1, 0]()`` takes the lanes its constant indices name, as ``v.wzyx`` does, and ``v.slice[2]()``
takes the first two lanes, as ``v.xy`` does (crosstl/backend/Mojo/mojo_simd_methods.py). ``Array[T, N](fill=v)``
sets every element to ``v``; CrossGL's ``T[N](v)`` would zero-fill the rest, so the importer writes ``v`` once per
element (crosstl/backend/Mojo/mojo_arrays.py). These are the Mojo probes of the ``swizzle`` and
``expression-swizzle`` coverage features (tools/coverage/templates/mojo.py and statements.py).
"""

from __future__ import annotations

import pytest

import crosstl
from crosstl.backend.import_refusals import MojoImportRefused

_HEADER = """from max.gpu import global_idx

"""


def _import(tmp_path, body):
    path = tmp_path / "kernel.mojo"
    path.write_text(
        _HEADER
        + "def probe(fin: UnsafePointer[Float32, MutAnyOrigin], iin: UnsafePointer[Int32, MutAnyOrigin], "
        + "outp: UnsafePointer[Float32, MutAnyOrigin]):\n"
        + "    var i: Int = global_idx.x\n"
        + "    var v = SIMD[DType.float32, 4](fin[i], 1.0, 2.0, 3.0)\n"
        + "    var w = SIMD[DType.float32, 2](fin[i], 1.0)\n"
        + "".join(f"    {line}\n" for line in body.splitlines())
    )
    return crosstl.translate(str(path), backend="cgl", format_output=False)


def _onward(tmp_path, crossgl, backend):
    path = tmp_path / "imported.cgl"
    path.write_text(crossgl)
    return crosstl.translate(str(path), backend=backend)


@pytest.mark.parametrize(
    ("source", "crossgl"),
    [
        ("v.shuffle[3, 2, 1, 0]()", "v.wzyx"),
        ("v.shuffle[0, 0, 1, 1]()", "v.xxyy"),
        ("v.shuffle[3, 1]()", "v.wy"),
        ("v.shuffle[2]()", "v.z"),
        ("w.shuffle[1, 0]()", "w.yx"),
        ("(v * 2.0).shuffle[3, 1]()", "(v * 2.0).wy"),
        ("(v + v.shuffle[3, 2, 1, 0]()).shuffle[2, 0]()", "(v + v.wzyx).zx"),
        ("v.slice[2]()", "v.xy"),
        ("v.slice[3, offset=1]()", "v.yzw"),
        ("v.slice[1, offset=3]()", "v.w"),
        ("v.slice[2]().shuffle[1, 1]()", "v.xy.yy"),
    ],
)
def test_shuffle_and_slice_are_swizzles(tmp_path, source, crossgl):
    imported = _import(tmp_path, f"var r = {source}\noutp[i] = 1.0")
    assert f"var r = {crossgl};" in imported
    assert "shuffle" not in imported
    assert "slice" not in imported


def test_the_swizzle_probe(tmp_path):
    imported = _import(
        tmp_path, "outp[i] = v.shuffle[3, 2, 1, 0]()[0] + v.slice[2]()[1]"
    )
    assert "outp[i] = (v.wzyx[0] + v.xy[1]);" in imported


def test_a_filled_array_repeats_its_value(tmp_path):
    imported = _import(
        tmp_path,
        "var arr = Array[SIMD[DType.float32, 4], 2](fill=v)\n"
        "arr[1] = v.shuffle[3, 2, 1, 0]()\n"
        "var d = arr[Int(iin[i] & 1)].shuffle[2, 0]()\n"
        "outp[i] = d[0] + d[1] * 16.0",
    )
    assert "vec4[2] arr = vec4[2](v, v);" in imported
    assert "arr[1] = v.wzyx;" in imported
    assert "var d = arr[int((iin[i] & 1))].zx;" in imported

    inline = _import(tmp_path, "var a = InlineArray[Float32, 3](fill=fin[i])\n")
    assert "float[3] a = float[3](fin[i], fin[i], fin[i]);" in inline


@pytest.mark.parametrize("backend", ["opengl", "directx", "metal", "vulkan", "wgsl"])
def test_the_expression_swizzle_probe_reaches_every_target(tmp_path, backend):
    imported = _import(
        tmp_path,
        "var a = (v * 2.0).shuffle[3, 1]()\n"
        "var b = (v + v.shuffle[3, 2, 1, 0]()).shuffle[2, 0]()\n"
        "var arr = Array[SIMD[DType.float32, 4], 2](fill=v)\n"
        "arr[1] = v.shuffle[3, 2, 1, 0]()\n"
        "var d = arr[Int(iin[i] & 1)].shuffle[2, 0]()\n"
        "outp[i] = a[0] + a[1] * 16.0 + b[0] * 256.0 + b[1] * 4096.0 + d[0] * 65536.0 + d[1] * 1048576.0",
    )
    assert _onward(tmp_path, imported, backend)


@pytest.mark.parametrize(
    ("source", "reason"),
    [
        ("v.shuffle[4]()", "out of range for a vector of 4 lanes"),
        ("w.shuffle[0, 2]()", "out of range for a vector of 2 lanes"),
        ("v.shuffle[0, 1, 2, 3, 0]()", "no vector of 5 lanes"),
        ("v.shuffle[0, 1](v)", "two vectors"),
        ("v.slice[2, offset=3]()", "out of range for a vector of 4 lanes"),
        ("v.slice[5]()", "no vector of 5 lanes"),
        ("fin[i].shuffle[0, 0]()", "scalar"),
    ],
)
def test_lanes_without_a_swizzle_are_refused(tmp_path, source, reason):
    with pytest.raises(MojoImportRefused, match=reason):
        _import(tmp_path, f"var r = {source}\noutp[i] = 1.0")


def test_a_fill_value_that_is_a_call_is_refused(tmp_path):
    prelude_body = "var arr = Array[Float32, 2](fill=helper(fin[i]))\noutp[i] = arr[0]"
    path = tmp_path / "kernel.mojo"
    path.write_text(
        _HEADER
        + "def helper(x: Float32) -> Float32:\n    return x\n\n"
        + "def probe(fin: UnsafePointer[Float32, MutAnyOrigin], outp: UnsafePointer[Float32, MutAnyOrigin]):\n"
        + "    var i: Int = global_idx.x\n"
        + "".join(f"    {line}\n" for line in prelude_body.splitlines())
    )
    with pytest.raises(MojoImportRefused, match="repeats the fill value"):
        crosstl.translate(str(path), backend="cgl")
