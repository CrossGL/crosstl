"""Pointers to arrays, ``device float (*rows)[4]``, become pointers to their elements."""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.backend.Metal.array_pointers import MetalArrayPointerError

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"


def _translate(tmp_path, body, target="metal", *, before=""):
    source = tmp_path / "shader.metal"
    source.write_text(
        f"{HEADER}{before}kernel void run(device float (*o)[4] [[buffer(0)]], "
        "const device float* s [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n"
        f"{body}\n}}\n",
        encoding="utf-8",
    )
    return crosstl.translate(str(source), target, format_output=False)


@pytest.mark.parametrize(
    "statement, expected",
    [
        ("o[i][1] = s[i];", "o[i * 4 + 1] = s[i];"),
        ("(*o)[2] = 1.0f;", "o[2] = 1.0;"),
        ("(*(o + i))[3] = 1.0f;", "o[i * 4 + 3] = 1.0;"),
        ("o[2][i] = 1.0f;", "o[8 + i] = 1.0;"),
        ("device float* p = o[i]; p[1] = 2.0f;", "device float* p = o + i * 4;"),
        ("device float* p = &o[i][2]; p[0] = 2.0f;", "&o[i * 4 + 2]"),
        ("device float (*p)[4] = o + 1; p++; (*p)[0] = 1.0f;", "p += 4;"),
        ("device float (*p)[4] = &o[i]; p[1][0] = 1.0f;", "p = o + i * 4;"),
        ("auto p = o + i; p[1][2] = 1.0f;", "p[4 + 2] = 1.0;"),
        ("device float (&row)[4] = o[i]; row[1] = 1.0f;", "row = o + i * 4;"),
        (
            "const device float (*p)[2][3] = (const device float (*)[2][3])s; o[0][0] = p[i][1][2];",
            "p[i * 6 + (3 + 2)]",
        ),
        (
            "device float (*p)[4] = o; for (uint j = 0; j < 4; j++, p++) { (*p)[j] = 1.0f; }",
            "p += 4",
        ),
    ],
)
def test_rows_become_element_offsets(tmp_path, statement, expected):
    output = _translate(tmp_path, statement)
    assert "device float* o [[buffer(0)]]" in output
    assert expected in output


def test_negative_rows_do_not_wrap_with_an_unsigned_column(tmp_path):
    output = _translate(
        tmp_path,
        "o[0][0] = before(o + 2, i);",
        before="float before(const device float (*r)[4], uint j) { return r[-1][j]; }\n",
    )
    assert "(r + -1 * 4)[j]" in output


def test_arrays_are_passed_as_their_first_element(tmp_path):
    output = _translate(
        tmp_path,
        "o[0][0] = pick(table, i);",
        before="constant float table[2][3] = {{1, 2, 3}, {4, 5, 6}};\n"
        "float pick(constant float (*r)[3], uint i) { return r[i][2]; }\n",
    )
    assert "pick(&table[0][0], i)" in output


@pytest.mark.parametrize(
    "argument, expected",
    [("o + 1", "o + 4"), ("&o[i]", "o + i * 4"), ("&(o + 1)[i]", "o + 4 + i * 4")],
)
def test_moved_arguments_are_scaled_once(tmp_path, argument, expected):
    output = _translate(
        tmp_path,
        f"fill({argument}, i);",
        before="void fill(device float (*r)[4], uint j) { r[j][1] = 1.0f; }\n",
    )
    assert f"fill({expected}, i);" in output


def test_member_pointers_are_refused(tmp_path):
    with pytest.raises(MetalArrayPointerError, match="member 'rows'"):
        _translate(tmp_path, "", before="struct Args { device float (*rows)[4]; };\n")


def test_buffer_parameter_with_several_extents(tmp_path):
    source = tmp_path / "shader.metal"
    source.write_text(
        HEADER + "kernel void run(constant float w[][3][2] [[buffer(0)]], "
        "device float* d [[buffer(1)]], uint i [[thread_position_in_grid]]) { d[i] = w[i][2][1]; }\n",
        encoding="utf-8",
    )
    output = crosstl.translate(str(source), "metal", format_output=False)
    assert "constant float* w [[buffer(0)]]" in output
    assert "w[i * 6 + (4 + 1)]" in output


@pytest.mark.parametrize(
    "statement, reason",
    [
        ("(*o++)[1] = 1.0f;", "the value of '\\+\\+'"),
        ("o[0][0] = float(sizeof(o[0]));", "'sizeof' of an array"),
        ("float m[2][3]; thread float (*p)[4] = m; p[0][0] = 1.0f;", "that size"),
        (
            "{ float o = 1.0f; (void)o; } o[0][0] = 1.0f;",
            "another variable is also named 'o'",
        ),
    ],
)
def test_other_uses_are_refused(tmp_path, statement, reason):
    with pytest.raises(MetalArrayPointerError, match=reason):
        _translate(tmp_path, statement)


@pytest.mark.skipif(shutil.which("dxc") is None, reason="needs DXC")
def test_hlsl_compiles(tmp_path):
    output = _translate(
        tmp_path,
        "device float (*p)[4] = o + i; p++; fill(p, i); p[1][2] = o[i][1];",
        "directx",
        before="void fill(device float (*r)[4], uint j) { r[j][1] += 1.0f; }\n",
    )
    path = tmp_path / "out.hlsl"
    path.write_text(output, encoding="utf-8")
    subprocess.run(
        ["dxc", "-T", "cs_6_2", "-E", "CSMain", str(path), "-Fo", str(tmp_path / "o")],
        check=True,
        capture_output=True,
    )


VECTOR_KERNEL = (
    HEADER
    + "BEFOREkernel void run(device float* d [[buffer(0)]], device packed_float3* t [[buffer(1)]], "
    "uint i [[thread_position_in_grid]]) {\n"
    "device float3* q = (device float3*)d;\n"
    "device packed_float3* p = (device packed_float3*)(d + 1);\nBODY\n}\n"
)


def _vector_translate(tmp_path, body, target="metal", before=""):
    source = tmp_path / "shader.metal"
    source.write_text(
        VECTOR_KERNEL.replace("BODY", body).replace("BEFORE", before), encoding="utf-8"
    )
    output = crosstl.translate(str(source), target, format_output=False)
    return " ".join(output.split())


@pytest.mark.parametrize(
    "statement, expected",
    [
        (
            "float3 v = q[i]; d[0] = v.x;",
            "float3 v = float3(q[i * 4], q[i * 4 + 1], q[i * 4 + 2]);",
        ),
        (
            "float3 v = p[i]; d[0] = v.x;",
            "float3 v = float3(p[i * 3], p[i * 3 + 1], p[i * 3 + 2]);",
        ),
        ("q[i].y += 1.0f;", "q[i * 4 + 1] += 1.0;"),
        ("p->z = q[1].x;", "p[2] = q[4];"),
        ("p[i][2] = 1.0f;", "p[i * 3 + 2] = 1.0;"),
        ("q += 2; p++;", "q += 8; p += 3;"),
        (
            "q[1] = float3(1.0f);",
            "{ float3 stored_components = float3(1.0); q[4] = stored_components.x; "
            "q[4 + 1] = stored_components.y; q[4 + 2] = stored_components.z; }",
        ),
        (
            "*p *= 2.0f;",
            "float3 stored_components = float3(p[0], p[1], p[2]) * 2.0;",
        ),
        ("q->zx = float2(1.0f);", "q[2] = stored_components.x;"),
        ("d[0] = float(p - (device packed_float3*)d);", "/ 3"),
        ("auto r = q + 1; r[1].z = 1.0f;", "r[4 + 2] = 1.0;"),
        ("p = t + i; p[1].x = 1.0f;", "p = reinterpret_cast<device float*>(t + i);"),
        (
            "d[0] = ((const device float3*)d)[i].z;",
            "(reinterpret_cast<const device float*>(d))[i * 4 + 2]",
        ),
        ("d[0] = q[row(i)].x + q[row(i)].y;", "q[row(i) * 4 + 1]"),
    ],
)
def test_vectors_of_a_cast_pointer_are_read_by_component(tmp_path, statement, expected):
    before = "uint row(uint i) { return i / 2; }\\n".replace("\\n", " ")
    assert expected in _vector_translate(tmp_path, statement, before=before)


def test_an_index_with_effects_is_evaluated_once_or_refused(tmp_path):
    assert "q[i++ * 4 + 1]" in _vector_translate(tmp_path, "q[i++].y = 1.0f;").replace(
        "(i++)", "i++"
    )
    with pytest.raises(MetalArrayPointerError, match="effects of its own"):
        _vector_translate(tmp_path, "q[i++] = float3(1.0f);")


def test_pointers_into_a_buffer_of_vectors_keep_their_type(tmp_path):
    source = tmp_path / "shader.metal"
    source.write_text(
        HEADER + "kernel void run(const device float3* s [[buffer(0)]], "
        "device float* d [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n"
        "const device float3* q = s + i; const device float3* w = (const device float3*)s; d[i] = q[1].x + w[0].y; }\n",
        encoding="utf-8",
    )
    output = crosstl.translate(str(source), "metal", format_output=False)
    assert "const device float3* q = s + i;" in output
    assert "const device float3* w = " in output


@pytest.mark.skipif(shutil.which("dxc") is None, reason="needs DXC")
def test_vector_strides_in_hlsl(tmp_path):
    body = "q[i] = float3(1.0f); p[i + 1].y = q[2].x;"
    source = tmp_path / "shader.metal"
    source.write_text(
        VECTOR_KERNEL.replace("BODY", body).replace("BEFORE", ""), encoding="utf-8"
    )
    path = tmp_path / "out.hlsl"
    path.write_text(crosstl.translate(str(source), "directx"), encoding="utf-8")
    subprocess.run(
        ["dxc", "-T", "cs_6_2", "-E", "CSMain", str(path), "-Fo", str(tmp_path / "o")],
        check=True,
        capture_output=True,
    )
    text = path.read_text(encoding="utf-8")
    assert "i * 4" in text and "(i + 1) * 3" in text
