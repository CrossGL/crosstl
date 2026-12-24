"""Types whose names are spelled like template parameters, next to a function template.

A template parameter left without an argument is recognised by names such as ``T``, ``Op`` or ``IdxT``. Programs name
ordinary types like that too: ``Ray``, ``Dir``, ``V4``, ``UINT``.
"""

import pytest

import crosstl

SOURCE = """#include <metal_stdlib>
using namespace metal;
%s
template <typename X> X twice(X x) { return x + x; }
%s
"""
KERNEL = """kernel void k(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  %s
  out[i] = twice(r);
}
"""


def _translate(tmp_path, declarations, functions, target):
    path = tmp_path / "k.metal"
    path.write_text(SOURCE % (declarations, functions))
    return crosstl.translate(str(path), target, format_output=False)


@pytest.mark.parametrize("target", ["directx", "opengl"])
@pytest.mark.parametrize(
    "declarations,body",
    [
        ("typedef struct { float d; } Ray;", "Ray v; v.d = 2.0f; float r = v.d;"),
        ("typedef struct _Ray { float d; } Ray;", "Ray v; v.d = 2.0f; float r = v.d;"),
        (
            "typedef struct { float d; } Ray; static float len(thread const Ray &q) { return q.d; }",
            "Ray v; v.d = 2.0f; float r = len(v);",
        ),
        (
            "namespace geo { typedef struct { float d; } Ray; }",
            "geo::Ray v; v.d = 2.0f; float r = v.d;",
        ),
        ("typedef float4 V4;", "V4 v = V4(1.0f); float r = v.x;"),
        ("typedef uint UINT;", "UINT v = i; float r = float(v);"),
        ("using V4 = float4;", "V4 v = V4(1.0f); float r = v.x;"),
        ("", "using V4 = float4; V4 v = V4(1.0f); float r = v.x;"),
        ("", "typedef float4 V4; V4 v = V4(1.0f); float r = v.x;"),
        (
            "struct Mesh { typedef float3 V3; V3 v; };",
            "Mesh m; m.v = float3(2.0f); Mesh::V3 v = m.v; float r = v.x;",
        ),
        (
            "template <typename X> struct Holder { X v; }; typedef struct { float d; } Ray;",
            "Holder<Ray> v; v.v.d = 2.0f; float r = v.v.d;",
        ),
        ("enum Dir { Up, Down };", "Dir v = Up; float r = v == Down ? 1.0f : 2.0f;"),
        (
            "typedef enum : uint { Up, Down } Dir;",
            "Dir v = Up; float r = v == Down ? 1.0f : 2.0f;",
        ),
    ],
)
def test_a_declared_type_needs_no_template_argument(
    tmp_path, declarations, body, target
):
    output = _translate(tmp_path, declarations, KERNEL % body, target)

    assert "twice_float(" in output


@pytest.mark.parametrize(
    "functions,name",
    [
        (KERNEL % "V4 v = V4(1.0f); float r = v.x;", "V4"),
        # Declared in another function, so unknown here.
        (
            "static float first() { using V4 = float4; V4 v = V4(1.0f); return v.x; }\n"
            + KERNEL % "V4 v = V4(1.0f); float r = v.x;",
            "V4",
        ),
        # Only named by a comment.
        (
            "// typedef float4 V4;\n" + KERNEL % "V4 v = V4(1.0f); float r = v.x;",
            "V4",
        ),
    ],
)
def test_an_undeclared_name_is_still_refused(tmp_path, functions, name):
    with pytest.raises(Exception, match=f"k missing {name}"):
        _translate(tmp_path, "", functions, "directx")
