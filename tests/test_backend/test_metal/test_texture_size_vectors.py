"""Vectors built from the size queries of one texture."""

import pytest

import crosstl
from tests.test_backend.test_metal.test_codegen import (
    generate_code,
    parse_code,
    tokenize_code,
)


def import_metal(texture, statement, tmp_path):
    source = f"""
    #include <metal_stdlib>
    using namespace metal;
    kernel void sizes({texture} source [[texture(0)]],
                      device float4* output [[buffer(0)]]) {{
        {statement}
    }}
    """
    path = tmp_path / "sizes.metal"
    path.write_text(source)
    return path, generate_code(parse_code(tokenize_code(source)))


@pytest.mark.parametrize(
    ("texture", "query"),
    [
        ("texture2d<float>", "textureSize(source, 0)"),
        ("texture3d<float>", "textureSize(source, 0).xy"),
        ("texture2d_array<float>", "textureSize(source, 0).xy"),
        ("texturecube<float>", "textureSize(source, 0)"),
        ("texturecube_array<float>", "textureSize(source, 0).xy"),
        ("depth2d_array<float>", "textureSize(source, 0).xy"),
        ("texture2d<float, access::write>", "imageSize(source)"),
        ("texture3d<float, access::write>", "imageSize(source).xy"),
        ("texture2d_array<float, access::write>", "imageSize(source).xy"),
        ("texture2d_ms<float>", "textureSize(source)"),
    ],
)
@pytest.mark.parametrize(
    ("built", "converted"), [("float2", "vec2"), ("uint2", "uvec2"), ("int2", None)]
)
def test_width_and_height_keep_their_type_and_length(
    texture, query, built, converted, tmp_path
):
    statement = (
        f"{built} size = {built}(source.get_width(), source.get_height());"
        "output[0] = float4(float2(size), 0, 0);"
    )
    _, crossgl = import_metal(texture, statement, tmp_path)

    assert f"size = {f'{converted}({query})' if converted else query};" in crossgl


def test_three_sizes_use_the_whole_query(tmp_path):
    statement = (
        "uint3 size = uint3(source.get_width(1), source.get_height(1), "
        "source.get_depth(1)); output[0] = float4(float3(size), 0);"
    )
    _, crossgl = import_metal("texture3d<float>", statement, tmp_path)

    assert "size = uvec3(textureSize(source, 1));" in crossgl


@pytest.mark.parametrize("target", ["metal", "directx", "opengl"])
def test_sizes_divide_as_floats(target, tmp_path):
    statement = (
        "float2 step = 1.0f; step /= float2(source.get_width(), "
        "source.get_height()); step += float2(source.get_width(), "
        "source.get_height()) / 3; output[0] = float4(step, 0, 0);"
    )
    path, _ = import_metal("texture3d<float>", statement, tmp_path)

    generated = crosstl.translate(str(path), backend=target, format_output=False)
    query = {
        "metal": (
            "float2(int3(source.get_width(uint(0)), "
            "source.get_height(uint(0)), source.get_depth(uint(0))).xy)"
        ),
        "directx": "((float2)(textureSize(source, 0).xy))",
        "opengl": "vec2(textureSize(source, 0).xy)",
    }[target]

    assert f"/= {query};" in generated
    assert f"{query} / 3" in generated
