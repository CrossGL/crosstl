"""A swizzle of a swizzle selects from the vector itself, so a store through it reaches the vector."""

import textwrap

import pytest

import crosstl

TARGETS = [
    "metal",
    "directx",
    "opengl",
    "wgsl",
    "vulkan",
    "slang",
    "cuda",
    "hip",
    "rust",
    "mojo",
]


def translate(tmp_path, body, backend):
    path = tmp_path / "shader.cgl"
    path.write_text(textwrap.dedent("""
            shader P {
                struct S { vec4 xyz; vec4 v[2]; };
                compute {
                    buffer float* outp;
                    void main() {
                        vec4 v = vec4(outp[0]); S s; s.xyz = v; s.v[0] = v; s.v[1] = v; int i = int(outp[1]);
                        %s
                        outp[0] = v.x + v.y + v.z + v.w + s.xyz.y + s.v[1].z;
                    }
                }
            }
            """) % body)
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("backend", TARGETS)
@pytest.mark.parametrize(
    "nested, direct",
    [
        ("v.xyz.yz = vec2(1.0, 2.0);", "v.yz = vec2(1.0, 2.0);"),
        ("v.wzyx.x = 5.0;", "v.w = 5.0;"),
        ("v.xyz.zy.y += 2.0;", "v.y += 2.0;"),
        ("v.bgr.r = 5.0;", "v.b = 5.0;"),
        ("v.zyx[1] = 7.0;", "v.y = 7.0;"),
        ("v.xy.y++;", "v.y++;"),
        ("s.v[1].zw.yx = vec2(4.0, 5.0);", "s.v[1].wz = vec2(4.0, 5.0);"),
        ("v.x = v.zyx.yz.x;", "v.x = v.y;"),
        ("v.zyx[i] = 7.0;", "v[ivec3(2, 1, 0)[i]] = 7.0;"),
    ],
)
def test_nested_swizzle_is_one_swizzle(tmp_path, backend, nested, direct):
    assert translate(tmp_path, nested, backend) == translate(tmp_path, direct, backend)


@pytest.mark.parametrize("backend", ["metal", "directx", "opengl", "slang"])
def test_member_named_like_a_swizzle_is_a_member(tmp_path, backend):
    assert "s.xyz.yz = " in translate(tmp_path, "s.xyz.yz = vec2(3.0);", backend)


def test_element_read_at_a_dynamic_index_keeps_the_swizzle(tmp_path):
    assert "v.zyx[i]" in translate(tmp_path, "v.x = v.zyx[i];", "metal")
