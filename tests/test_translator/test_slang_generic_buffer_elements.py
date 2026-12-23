"""Generic calls on elements of storage buffers in Slang output (#5398).

A call such as ``twice(o[i])`` was collected before the generator knew the type of ``o``, so it was refused, or
called a ``twice_float`` the output never declared when another call had specialized ``twice``.
"""

import re

import pytest

import crosstl

SHADER = """shader GenericBufferElements {{
    struct Pt {{ float a; int b; }};
    {shader_scope}
    generic<T> T twice(T x) {{ return x + x; }}
    compute {{
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        {stage_scope}
        void main() {{
            uint i = gl_GlobalInvocationID.x;
            {body}
        }}
    }}
}}
"""


def _translate(tmp_path, body, *, shader_scope="", stage_scope=""):
    path = tmp_path / "generic.cgl"
    path.write_text(
        SHADER.format(shader_scope=shader_scope, stage_scope=stage_scope, body=body),
        encoding="utf-8",
    )
    return crosstl.translate(str(path), backend="slang")


def _declared_and_called(output):
    declared = set(re.findall(r"^\w+ (twice_\w+)\(", output, re.MULTILINE))
    return declared, set(re.findall(r"\b(twice_\w+)\(", output))


@pytest.mark.parametrize("scope", ["shader_scope", "stage_scope"])
@pytest.mark.parametrize(
    "buffer",
    [
        "buffer float* o;",
        "buffer float o[];",
        "layout(std430, binding = 0) buffer float o[];",
        "RWStructuredBuffer<float> o;",
    ],
    ids=["pointer", "array", "std430-array", "structured"],
)
@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("o[i] = twice(o[i]);", {"twice_float"}),
        (
            "o[i] = twice(o[i]) + float(twice(int(i)));",
            {"twice_float", "twice_int"},
        ),
    ],
    ids=["alone", "beside-int-call"],
)
def test_slang_specializes_generic_calls_on_buffer_elements(
    tmp_path, scope, buffer, body, expected
):
    output = _translate(tmp_path, body, **{scope: buffer})
    assert _declared_and_called(output) == (expected, expected)


def test_slang_specializes_generic_calls_on_struct_buffer_members(tmp_path):
    output = _translate(
        tmp_path,
        "o[i] = twice(pts[i].a) + float(twice(pts[i].b));",
        stage_scope="readonly buffer Pt* pts; buffer float* o;",
    )
    expected = {"twice_float", "twice_int"}
    assert _declared_and_called(output) == (expected, expected)
