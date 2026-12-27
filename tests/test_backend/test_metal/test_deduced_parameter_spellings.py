"""Template arguments deduced although a call argument spells another parameter's type differently.

``depth2d<float>`` and ``depth2d<float, access::sample>`` name one type (MSL 3.2 section 2.9), as do a type and its
``typedef``, and a parameter without template parameters takes any argument that converts to it ([temp.arg.explicit]/7).
"""

import pytest

import crosstl

SOURCE = """
#include <metal_stdlib>
using namespace metal;
typedef half small;
template <typename Table>
static float lookup(PARAMETER, Table table, uint i) {
    return table[i] + float(READ);
}
kernel void k(constant float* table [[buffer(0)]], device float* o [[buffer(1)]],
              RESOURCE [[texture(0)]], uint i [[thread_position_in_grid]]) {
    float weight = 0.5;
    o[i] = lookup(ARGUMENT, table, i);
}
"""


@pytest.mark.parametrize("target", ["opengl", "directx"])
@pytest.mark.parametrize(
    "parameter, read, resource, argument",
    [
        (
            "depth2d<float, access::sample> t",
            "t.read(uint2(0))",
            "depth2d<float> t",
            "t",
        ),
        (
            "texture2d<float> t",
            "t.read(uint2(0)).x",
            "texture2d<float, access::sample> t",
            "t",
        ),
        (
            "texture2d_ms<float> t",
            "t.read(uint2(0), 0).x",
            "texture2d_ms<float, access::read> t",
            "t",
        ),
        ("small w", "w", "texture2d<float> t", "weight"),
    ],
)
def test_the_table_type_is_deduced(
    tmp_path, parameter, read, resource, argument, target
):
    source = SOURCE.replace("PARAMETER", parameter).replace("READ", read)
    source = source.replace("RESOURCE", resource).replace("ARGUMENT", argument)
    path = tmp_path / "lookup.metal"
    path.write_text(source, encoding="utf-8")
    assert "lookup" in crosstl.translate(str(path), backend=target)


def test_a_texture_of_another_access_is_another_type():
    from crosstl.backend.Metal.texture_type_defaults import (
        without_default_texture_access,
    )

    for kept in (
        "texture2d<float, access::read>",
        "texture2d_ms<float, access::sample>",
        "array<float, 4>",
    ):
        assert without_default_texture_access(kept) == kept


def test_a_template_of_an_imported_file_is_specialized(tmp_path):
    (tmp_path / "lookup.h").write_text(
        "template <typename Table>\n"
        "static float lookup(Table table, uint i) { return table[i]; }\n"
    )
    path = tmp_path / "imported.metal"
    path.write_text(
        '#import <metal_stdlib>\n#import "lookup.h"\nusing namespace metal;\n'
        "kernel void k(constant float* table [[buffer(0)]], device float* o [[buffer(1)]],\n"
        "              uint i [[thread_position_in_grid]]) { o[i] = lookup(table, i); }\n"
    )
    for target in ("opengl", "directx"):
        assert "lookup" in crosstl.translate(str(path), backend=target)
