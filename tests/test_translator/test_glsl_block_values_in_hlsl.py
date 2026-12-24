"""GLSL buffer blocks in HLSL output: doubles, matrices updated from their own value, and float atomics."""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl


def _translate(tmp_path, source, target="directx", suffix=".comp"):
    path = tmp_path / f"program{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def _compile(tmp_path, text, profile="cs_6_6"):
    if shutil.which("dxc") is None:
        return
    path = tmp_path / "out.hlsl"
    path.write_text(text)
    result = subprocess.run(
        ["dxc", "-T", profile, "-E", "CSMain", str(path)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


DOUBLES = """#version 450
layout(local_size_x = 1) in;
layout({layout}, binding = 0) buffer Block {{ float head; {type} one; {type} many[]; }};
void main() {{ many[1] = one; one = many[2]; many[3] += one; head = float(one{component}); }}
"""


@pytest.mark.parametrize("target", ["directx", "slang"])
@pytest.mark.parametrize(
    ("type_name", "layout", "component", "offsets"),
    [
        # The byte offsets of ``one``, ``many[1]`` and, for a matrix, the second column of ``one``.
        ("double", "std430", "", (8, 24)),
        ("double", "std140", "", (8, 32)),
        ("dvec2", "std430", ".y", (16, 48)),
        ("dvec3", "std430", ".z", (32, 96)),
        ("dvec4", "std430", ".w", (32, 96)),
        ("dmat2", "std430", "[1][0]", (16, 80, 32)),
        ("dmat3", "std430", "[1][0]", (32, 224, 64)),
        ("dmat3x2", "std140", "[2][1]", (16, 112, 32)),
        ("dmat2x4", "std140", "[1][3]", (32, 160, 64)),
    ],
)
def test_a_block_of_doubles(tmp_path, target, type_name, layout, component, offsets):
    source = DOUBLES.format(type=type_name, layout=layout, component=component)
    text = _translate(tmp_path, source, target)
    for offset in offsets:
        assert re.search(
            rf"(?:Load<double\d?>|_load3_double)\D*\b{offset}\)", text
        ) or (re.search(rf"(?:Store<double\d?>|_store3_double)\D*\b{offset},", text))
    if target == "directx":
        _compile(tmp_path, text)


@pytest.mark.parametrize("target", ["directx", "slang"])
@pytest.mark.parametrize(
    "statement",
    ["m[0] = transpose(m[0]);", "m[0] = m[1] * m[0];", "m[0] = next(m[0]);"],
)
def test_a_matrix_is_read_once_before_its_columns_are_stored(
    tmp_path, target, statement
):
    source = f"""#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Block {{ mat3 m[]; }};
mat3 next(mat3 value) {{ return transpose(value); }}
void main() {{ {statement} }}
"""
    text = _translate(tmp_path, source, target)
    body = text[text.index("void CSMain" if target == "directx" else "void main") :]
    stores = [match.start() for match in re.finditer(r"[Ss]tore3\w*\(", body)]
    loads = [match.start() for match in re.finditer(r"[Ll]oad3\w*\(", body)]
    assert len(stores) == 3
    assert max(loads) < min(stores)
    if target == "directx":
        _compile(tmp_path, text)


def test_a_loop_update_of_several_statements_runs_after_continue(tmp_path):
    source = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Block { mat2 m; float x[]; };
void main() {
  for (int i = 0; i < 4; i++, m = transpose(m)) {
    if (i == 2) continue;
    x[i] = m[0][1];
  }
}
"""
    text = _translate(tmp_path, source)
    compact = "".join(text.split())
    header = compact.index("for(inti=0;;)")
    guard = compact.index("if(__crossgl_loop_repeated", header)
    condition = compact.index("if(!((i<4)))", header)
    assert header < guard < condition < compact.index("continue;", header)
    _compile(tmp_path, text)


def test_a_component_of_a_64_bit_integer_vector_converts_as_a_scalar(tmp_path):
    source = """shader main {
  RWStructuredBuffer<i64vec2> wide @register(u0);
  RWStructuredBuffer<float> narrow @register(u1);
  compute {
    layout(local_size_x = 1) in;
    void main() { i64vec2 v = wide[0]; narrow[0] = float(v[1]); narrow[1] = float(wide[1][0]); }
  }
}
"""
    text = _translate(tmp_path, source, suffix=".cgl")
    assert "__crossgl_int64_to_float1(v[1])" in text
    assert "__crossgl_int64_to_float1(wide[1][0])" in text
    _compile(tmp_path, text)


ATOMICS = """#version 450
#extension GL_EXT_shader_atomic_float : require
#extension GL_EXT_shader_atomic_float2 : require
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Block {{ float a[]; }};
layout(std430, binding = 1) buffer Result {{ float result[]; }};
shared float s;
void main() {{ {statement} }}
"""


@pytest.mark.parametrize("target", ["a[0]", "s"])
@pytest.mark.parametrize("used", [True, False])
@pytest.mark.parametrize(
    ("call", "update"),
    [
        ("atomicAdd({0}, 2.0)", r"\+ value"),
        ("atomicMin({0}, 2.0)", r"= min\("),
        ("atomicMax({0}, 2.0)", r"= max\("),
        ("atomicExchange({0}, 2.0)", "InterlockedExchange"),
        ("atomicCompSwap({0}, 1.0, 2.0)", "InterlockedCompareExchange"),
    ],
)
def test_float_atomics(tmp_path, target, used, call, update):
    statement = call.format(target) + ";"
    if used:
        statement = f"result[1] = {statement}"
    text = _translate(tmp_path, ATOMICS.format(statement=statement))
    assert re.search(update, text)
    _compile(tmp_path, text)


@pytest.mark.parametrize(
    "call", ["atomicMin(a[0], 2.0)", "atomicMax(a[0], 2.0)", "atomicAdd(s, 2.0)"]
)
def test_float_atomics_on_crossgl_storage(tmp_path, call):
    source = f"""shader main {{
  RWStructuredBuffer<float> a @register(u0);
  groupshared float s;
  compute {{
    layout(local_size_x = 1) in;
    void main() {{ a[1] = {call}; }}
  }}
}}
"""
    text = _translate(tmp_path, source, suffix=".cgl")
    assert "InterlockedCompareExchangeFloatBitwise" in text
    _compile(tmp_path, text)


def test_a_bitwise_atomic_on_a_float_is_refused(tmp_path):
    source = ATOMICS.format(statement="atomicOr(a[0], 1.0);")
    with pytest.raises(Exception, match="atomicOr") as error:
        _translate(tmp_path, source)
    assert error.value.project_diagnostic_code.startswith("project.translate.directx")


@pytest.mark.parametrize(
    "call",
    [
        "atomicAdd(shared_count, 1u)",
        "atomicAdd(counts[0], 1u)",
        "atomicLoad(counts[0])",
        "atomicLoad(shared_count)",
        "atomicCompSwap(counts[0], 1u, 2u)",
        "imageAtomicAdd(image, ivec2(0), 1u)",
    ],
)
def test_a_constant_initialized_by_an_atomic_is_written_once(tmp_path, call):
    source = f"""shader main {{
  RWStructuredBuffer<uint> counts @register(u0);
  uimage2D image @binding(1) @r32ui;
  groupshared uint shared_count;
  compute {{
    layout(local_size_x = 1) in;
    void main() {{ const uint before = {call}; counts[1] = before; }}
  }}
}}
"""
    text = _translate(tmp_path, source, suffix=".cgl")
    assert "const uint before" not in text
    _compile(tmp_path, text)
