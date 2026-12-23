"""CUDA and HIP output of functions that return fixed-size arrays (#3728).

C++ cannot return a built-in array, so ``__device__ float[2] same(float x[2])``
is rejected by both nvcc and hipcc. The generators return a generated
``CrossGLFixedArray`` wrapper struct holding the array instead, hold a local
that takes such a result as the wrapper, and copy element by element where a
plain C array is assigned from a result.
"""

from __future__ import annotations

import re

import pytest

import crosstl

_PROGRAM = """
shader P {{
    struct S {{ float v[2]; float w; }};
    const float K[3] = float[3](1.0, 2.0, 3.0);
    buffer float* outp;
    {functions}
    compute {{
        layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
        void main() {{
            uint i = gl_GlobalInvocationID.x;
            float v = outp[i];
            float a[2];
            a[0] = v;
            a[1] = v + 1.0;
            {body}
        }}
    }}
}}
"""

_GRID = (
    "float g[2][3];"
    " for (int r = 0; r < 2; r++) { for (int k = 0; k < 3; k++) { g[r][k] = v * float(r * 3 + k + 1); } }"
)

# (functions, entry body, regexes the output must match)
_CASES = {
    "parameter": (
        "float[2] same(float x[2]) { return x; }",
        "float c[2] = same(a); outp[i] = c[1];",
        [
            r"struct CrossGLFixedArray_float_2\s*\{[^}]*float value\[2\];",
            r"CrossGLFixedArray_float_2 same\(float x\[2\]\)\s*\{\s*return \{\{x\[0\], x\[1\]\}\};",
            r"CrossGLFixedArray_float_2 c = same\(a\);",
        ],
    ),
    "nested-parameter": (
        "float[2][3] grid(float x[2][3]) { return x; }",
        f"{_GRID} float h[2][3] = grid(g); outp[i] = h[1][2];",
        [
            r"CrossGLFixedArray_float_2_3 grid\(float x\[2\]\[3\]\)",
            r"return \{\{\{x\[0\]\[0\], x\[0\]\[1\], x\[0\]\[2\]\}, \{x\[1\]\[0\], x\[1\]\[1\], x\[1\]\[2\]\}\}\};",
            r"CrossGLFixedArray_float_2_3 h = grid\(g\);",
        ],
    ),
    "structure-member": (
        "float[2] member(S s) { return s.v; }",
        "S s; s.v[0] = v; s.v[1] = v * 2.0; s.w = 0.0; float c[2] = member(s); outp[i] = c[1];",
        [r"return \{\{s\.v\[0\], s\.v\[1\]\}\};"],
    ),
    "program-constant": (
        "float[3] table() { return K; }",
        "float c[3] = table(); outp[i] = c[2] + table()[0];",
        [
            r"CrossGLFixedArray_float_3 table\(\)",
            r"return \{\{K\[0\], K\[1\], K\[2\]\}\};",
        ],
    ),
    "generic": (
        "T pick<T>(T x) { return x; }",
        "float c[2] = pick(a); outp[i] = c[1] + pick(a)[0];",
        [
            r"CrossGLFixedArray_float_2 pick_float_2\(float x\[2\]\)",
            r"CrossGLFixedArray_float_2 c = pick_float_2\(a\);",
        ],
    ),
    "returned-local": (
        "float[2] scaled(float x[2]) { float r[2] = x; r[1] = r[1] * 2.0; return r; }",
        "float c[2] = scaled(a); outp[i] = c[1];",
        [r"return \{\{r\[0\], r\[1\]\}\};"],
    ),
    "value-local-argument": (
        "float[2] same(float x[2]) { return x; }"
        " float[2] twice(float x[2]) { float y[2] = same(x); y[0] = y[0] * 2.0; return same(y); }",
        "float c[2] = twice(a); outp[i] = c[0] + c[1];",
        [r"return same\(y\.value\);"],
    ),
    "value-local-inout-argument": (
        "float[2] same(float x[2]) { return x; } void bump(inout float x[2]) { x[1] = x[1] + 10.0; }",
        "float d[2] = same(a); bump(d); outp[i] = d[1];",
        [r"bump\(d\.value\);"],
    ),
    "assignment-from-result": (
        "float[2] same(float x[2]) { return x; }",
        "float c[2]; c = same(a); outp[i] = c[1];",
        [
            r"auto __crossgl_array_result_\d+ = same\(a\);",
            r"c\[.+\] = __crossgl_array_result_\d+\[.+\];",
        ],
    ),
    "value-assignment": (
        "float[2] same(float x[2]) { return x; }",
        "float d[2] = same(a); d = same(a); outp[i] = d[1];",
        [r"\bd = same\(a\);"],
    ),
    "nested-local-argument": (
        "float[2][3] grid(float x[2][3]) { return x; }"
        " float total(float x[2][3]) { return x[1][2] + x[0][0]; } float first(float x[3]) { return x[0]; }",
        f"{_GRID} float h[2][3] = grid(g); outp[i] = total(h) + first(h[1]);",
        [r"total\(h\.value\)", r"first\(h\.value\[1\]\)"],
    ),
    "nested-literal-local": (
        "float[2][2] make(float s) { float r[2][2] = {{s, 1.0}, {2.0, s * 3.0}}; return r; }",
        "float m[2][2] = make(v); outp[i] = m[1][1];",
        [r"CrossGLFixedArray_float_2_2 make\(float s\)"],
    ),
    "result-argument": (
        "float[2] same(float x[2]) { return x; } float head(float x[2]) { return x[0]; }",
        "outp[i] = head(same(a));",
        [r"head\(same\(a\)\.value\)"],
    ),
    "struct-element": (
        "S[2] pair(float s) { S r[2]; r[0].v[0] = s; r[0].v[1] = s; r[0].w = s;"
        " r[1].v[0] = s; r[1].v[1] = s; r[1].w = s; return r; }",
        "S q[2] = pair(v); outp[i] = q[1].w;",
        [r"struct CrossGLFixedArray_S_2\s*\{[^}]*S value\[2\];"],
    ),
}

_INVALID_RETURN = re.compile(r"\b(?:float|int|uint|double|bool)\[\d+\]\s+\w+\s*\(")


def _translate(tmp_path, source, backend):
    path = tmp_path / "program.cgl"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend)


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize("case", sorted(_CASES))
def test_array_return_is_wrapped(tmp_path, backend, case):
    functions, body, patterns = _CASES[case]
    code = _translate(
        tmp_path, _PROGRAM.format(functions=functions, body=body), backend
    )
    assert not _INVALID_RETURN.search(code), code
    for pattern in patterns:
        assert re.search(pattern, code), f"{pattern} not in:\n{code}"


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_array_result_in_structure_constructor_is_refused(tmp_path, backend):
    source = _PROGRAM.format(
        functions="float[2] same(float x[2]) { return x; }",
        body="S s = S(same(a), 1.0); outp[i] = s.v[1];",
    )
    with pytest.raises(Exception, match="array member initializer"):
        _translate(tmp_path, source, backend)


@pytest.mark.parametrize(
    "element, declaration, read, expected",
    [
        (
            "float",
            "float a[2]; a[0] = v; a[1] = v;",
            "c[1]",
            "float2 c = pick_float_2(a);",
        ),
        (
            "vec3",
            "vec3 a[2]; a[0] = vec3(v); a[1] = vec3(v);",
            "c[1].x",
            "CrossGLFixedArray_float3_2 c = pick_float3_2(a);",
        ),
    ],
)
def test_hlsl_generic_array_result_local_takes_lowered_type(
    tmp_path, element, declaration, read, expected
):
    # The generic specialization returns the lowered vector/struct type, so the
    # local taking its result must be declared with that type, not the array
    # type DXC rejects the initializer for (#3728).
    source = _PROGRAM.format(
        functions="T pick<T>(T x) { return x; }",
        body=f"{declaration} {element} c[2] = pick(a); outp[i] = {read};",
    )
    code = _translate(tmp_path, source, "directx")
    assert expected in code, code
    assert f"{element} c[2] = pick" not in code, code
