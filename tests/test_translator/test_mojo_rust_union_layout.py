"""Mojo and Rust output of a CrossGL ``@union_layout`` struct.

The CUDA and Metal importers write a C union as a structure marked ``@union_layout(size, alignment, byte_order,
abi)`` with ``@union_member_layout(offset, size, alignment)`` members. Mojo and Rust used to refuse such a
structure outright, and before that wrote one field per member, so a program that writes one member and reads
another read a field that was never written (issue #4774). They now keep one storage word and reinterpret its
bits on each access, as SPIR-V, WGSL and Slang output do
(:mod:`crosstl.translator.codegen.spirv_union_storage`), and refuse a view they cannot express exactly.
"""

import re

import pytest

import crosstl
from crosstl.translator.codegen.spirv_union_storage import UnionLayoutError

UNION_SOURCE = """
shader main {
    @union_layout(4, 4, little_endian, metal)
    struct Bits {
        @union_member_layout(0, 4, 4) float f;
        @union_member_layout(0, 4, 4) uint u;
    }

    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* inp;
        buffer uint* out_;

        void main() {
            uint i = gl_GlobalInvocationID.x;
            Bits b;
            b.f = inp[i];
            out_[i] = b.u;
        }
    }
}
"""

PLAIN_STRUCT_SOURCE = UNION_SOURCE.replace(
    "@union_layout(4, 4, little_endian, metal)\n", ""
).replace("@union_member_layout(0, 4, 4) ", "")

# A nested union, an eight-byte union with vector and word-array views, a constructor, and compound writes.
VIEWS_SOURCE = """
shader main {
    @union_layout(4, 4, little_endian, cuda)
    struct Bits {
        @union_member_layout(0, 4, 4) float f;
        @union_member_layout(0, 4, 4) uint u;
        @union_member_layout(0, 4, 4) int i;
    }
    @union_layout(8, 8, little_endian, cuda)
    struct Pair {
        @union_member_layout(0, 8, 8) vec2 v;
        @union_member_layout(0, 8, 4) uint w[2];
    }
    struct Holder { Bits bits; float scale; };

    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* inp;
        buffer uint* out_;

        void main() {
            uint idx = gl_GlobalInvocationID.x;
            Bits b = Bits(inp[idx]);
            b.f *= 2.0;
            b.u += 1u;
            Holder h;
            h.bits = b;
            h.scale = 1.0;
            Pair p;
            p.v = vec2(inp[idx], 0.5);
            p.w[1] = p.w[1] ^ 1u;
            out_[idx] = h.bits.u + p.w[0] + p.w[1] + uint(h.bits.i < 0);
        }
    }
}
"""

# A member view the storage words cannot express: a 64-bit scalar in eight bytes.
UNLOWERABLE_SOURCE = """
shader main {
    @union_layout(32, 16, little_endian, metal)
    struct Bits {
        @union_member_layout(0, 32, 16) vec4 d[2];
        @union_member_layout(0, 32, 16) uvec4 w[2];
    }

    uint first(Bits b) { return b.w[1].x; }

    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer vec4* inp;
        buffer uint* out_;

        void main() {
            uint i = gl_GlobalInvocationID.x;
            Bits b;
            b.d[1] = inp[i];
            out_[i] = first(b);
        }
    }
}
"""


def translate(tmp_path, source, backend):
    path = tmp_path / "union.cgl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend)


@pytest.mark.parametrize(
    ("backend", "storage_field", "write"),
    [
        ("rust", r"pub CrossGLUnionStorage\s*:\s*u32", ".to_bits()"),
        ("mojo", r"var CrossGLUnionStorage\s*:\s*UInt32", "asuint("),
    ],
)
def test_union_members_share_one_storage_word(tmp_path, backend, storage_field, write):
    code = translate(tmp_path, UNION_SOURCE, backend)
    # translate() formats Rust with clang-format when it is installed, which
    # spaces the colon (``pub CrossGLUnionStorage : u32``), so match the
    # declaration rather than one exact spacing.
    assert re.search(storage_field, code)
    # The float write stores its bits in the word the uint read returns.
    assert "b.CrossGLUnionStorage =" in code
    assert write in code
    assert "b.CrossGLUnionStorage" in code.split("out_")[-1]
    # No separate storage per member.
    assert not re.search(r"\b(?:pub|var) [fu]\s*:", code)
    assert "b.f" not in code and "b.u" not in code


@pytest.mark.parametrize("backend", ["rust", "mojo"])
def test_nested_and_wide_union_views(tmp_path, backend):
    code = translate(tmp_path, VIEWS_SOURCE, backend)
    assert code.count("CrossGLUnionStorage") >= 4
    for access in ("b.f", "b.u", "b.i", "h.bits.u", "h.bits.i", "p.v", "p.w"):
        assert access not in code


@pytest.mark.parametrize("backend", ["rust", "mojo"])
def test_unlowerable_union_view_is_refused_typed(tmp_path, backend):
    with pytest.raises(UnionLayoutError) as error:
        translate(tmp_path, UNLOWERABLE_SOURCE, backend)
    assert error.value.target == backend
    assert (
        error.value.project_diagnostic_code
        == f"project.translate.{backend}-union-layout-unsupported"
    )
    assert error.value.reason


@pytest.mark.parametrize("backend", ["mojo", "rust"])
def test_struct_without_union_layout_is_still_written(tmp_path, backend):
    code = translate(tmp_path, PLAIN_STRUCT_SOURCE, backend)
    assert "struct Bits" in code
