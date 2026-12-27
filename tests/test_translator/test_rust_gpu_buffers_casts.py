"""Byte-address buffers, 64-bit integers, array constructors and debug printing in the rust-gpu output.

A byte-address buffer is the slice of 32-bit words rust-gpu binds it as (spirv-std's ``ByteAddressableBuffer`` views
the same slice): :mod:`crosstl.translator.semantics.byte_address_buffers` turns each byte offset into a word index and
``GetDimensions`` into four times the slice length. ``int64_t`` and ``uint64_t`` are ``i64`` and ``u64``, a GLSL array
constructor ``T[N](...)`` is a Rust array, ``printf`` is ``spirv_std::debug_printf!``
(:mod:`crosstl.translator.codegen.rust_gpu_debug_printf`), and a negative literal cast to an unsigned type is typed
first (:mod:`crosstl.translator.codegen.rust_literal_casts`), since Rust has no negative unsuffixed literal of an
unsigned type (E0600). Each crate compiles with rust-gpu for Vulkan 1.1 when rust-gpu is available.
"""

from __future__ import annotations

import pytest

from crosstl.translator.codegen.rust_refusals import RustLoweringRefused

from .test_codegen.test_rust_codegen import (
    assert_generated_rust_smoke_compiles,
    generate_code,
    parse_code,
    tokenize_code,
)


def _rust(source):
    return generate_code(parse_code(tokenize_code(source)))


def _kernel(declarations, body, helpers=""):
    return f"""
shader Probe {{
    compute {{
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        {declarations}
        {helpers}
        void main() {{
            uint i = gl_GlobalInvocationID.x;
            {body}
        }}
    }}
}}
"""


def test_byte_address_buffer_loads_and_stores_index_words(tmp_path):
    code = _rust(
        _kernel(
            """buffer uint* uin;
        buffer uint* outp;
        uniform ByteAddressBuffer src;
        uniform RWByteAddressBuffer dst;""",
            """uint offset = uin[i] * 4u;
            dst.Store(offset, src.Load(offset) + 1u);
            uint bytes;
            src.GetDimensions(bytes);
            outp[i] = bytes;""",
        )
    )
    assert "src: &[u32]" in code, code
    assert "dst: &mut [u32]" in code, code
    assert (
        "dst[(offset >> 2) as usize] = ((src[(offset >> 2) as usize] + 1) as u32);"
        in code
    ), code
    assert "(src.len() as u32) * 4" in code, code
    assert_generated_rust_smoke_compiles(code, tmp_path)


def test_sixty_four_bit_integers_are_i64_and_u64(tmp_path):
    code = _rust(
        _kernel(
            "buffer int* iin;\n        buffer float* outp;",
            """int64_t s = int64_t(iin[i]);
            uint64_t u = uint64_t(iin[i]);
            outp[i] = float(s * s) + float(u * u);""",
        )
    )
    assert "let s: i64 = (iin[i as usize] as i64);" in code, code
    assert "let u: u64 = ((iin[i as usize] as i64) as u64);" in code, code
    assert_generated_rust_smoke_compiles(code, tmp_path)


def test_array_constructor_is_a_rust_array(tmp_path):
    code = _rust(
        _kernel(
            "buffer float* fin;\n        buffer float* outp;",
            """float a[3] = spread(fin[i]);
            outp[i] = a[0] + a[1] * 16.0 + a[2] * 256.0;""",
            "float[3] spread(float x) { return float[3](x, x * 2.0, x + 1.0); }",
        )
    )
    assert "[x, (x * 2.0), (x + 1.0)]" in code, code
    assert_generated_rust_smoke_compiles(code, tmp_path)


def test_array_constructor_takes_one_operand_per_element():
    with pytest.raises(RustLoweringRefused, match="needs one operand per element"):
        _rust(
            _kernel(
                "buffer float* outp;",
                "float a[3] = float[3](1.0, 2.0);\n            outp[i] = a[0];",
            )
        )


def test_printf_is_the_spirv_std_debug_printf_macro(tmp_path):
    code = _rust(
        _kernel(
            "buffer float* fin;\n        buffer uint* outp;",
            """int k = int(i);
            vec3 v = vec3(fin[i]);
            ivec2 w = ivec2(1, 2);
            printf("i=%u k=%d f=%5.2f v=%v3f w=%v2u x=%x 100%%\\n", i, k, fin[i], v, w, k);
            outp[i] = 0u;""",
        )
    )
    # spirv-std's macro is SPIR-V inline assembly, which needs the crate feature.
    assert "#![feature(asm_experimental_arch)]" in code, code
    # A value of the other signedness converts with ``as``, which keeps the bits the conversion prints.
    assert (
        'spirv_std::debug_printf!("i=%u k=%d f=%5.2f v=%v3f w=%v2u x=%x 100%%\\n", '
        "i, k, fin[i as usize], v, w.as_uvec2(), (k as u32))"
    ) in code, code
    assert_generated_rust_smoke_compiles(code, tmp_path)


@pytest.mark.parametrize(
    "call, message",
    [
        ('printf("%d", fin[i])', "value 1 does not print as i32"),
        ('printf("%s", 1)', "has no conversion '%s'"),
        ('printf("%d %d", k)', "the format has 2 conversions; got 1 values"),
    ],
)
def test_printf_refuses_what_the_macro_rejects(call, message):
    with pytest.raises(RustLoweringRefused, match=message):
        _rust(
            _kernel(
                "buffer float* fin;\n        buffer uint* outp;",
                f"int k = int(i);\n            {call};\n            outp[i] = 0u;",
            )
        )


def test_negative_literal_cast_to_unsigned_is_typed_first(tmp_path):
    code = _rust(
        _kernel(
            "buffer uint* outp;",
            """outp[i] = uint(-3) + uint(-i);
            atomicAdd(outp[i], uint(-3));""",
        )
    )
    assert "((-3i32) as u32)" in code, code
    assert "(-3) as u32" not in code, code
    assert_generated_rust_smoke_compiles(code, tmp_path)
