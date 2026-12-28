"""An empty brace initializer of a plain enumeration is zero on the targets that write it as ``int`` (#3752).

C++ value-initializes ``Mode m = {};`` to zero, and the generators write a variable of a plain enumeration as ``int``
(``i32`` in WGSL). HLSL output copied ``int m = {};`` (DXC rejects it), WGSL output wrote ``array()`` (naga rejects
it) and GLSL output refused it as an aggregate initializer. CUDA output declares ``Mode m`` with the enumeration type,
for which ``{}`` is already zero, and an enumeration whose variants carry data keeps its braces.
"""

import textwrap

import pytest

import crosstl
from crosstl.translator.semantics import EnumInitializerError

SHADER = textwrap.dedent("""
    shader P {
        enum Mode { First, Second }
        compute {
            buffer float* outp;
            void main() {
                Mode m = {};
                outp[0] = float(int(m));
            }
        }
    }
""")

KERNEL = textwrap.dedent("""
    enum Mode { A, B };
    extern "C" __global__ void first(float* out) {
        Mode m = {};
        out[0] = (float)m;
    }
""")

EXPECTED = {
    "directx": "int m = 0;",
    "opengl": "int m = 0;",
    "metal": "int m = 0;",
    "wgsl": "var m: i32 = 0;",
}


# An enumeration that names another type than ``int`` is a number of that type.
UNSIGNED = {
    "cuda": "uint m = 0u;",
    "directx": "uint m = 0;",
    "metal": "uint m = 0;",
    "opengl": "uint m = 0;",
    "rust": "let m: u32 = 0;",
    "wgsl": "var m: u32 = u32(0);",
}


def translate(tmp_path, source, backend, suffix):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("backend", sorted(EXPECTED))
def test_empty_brace_enum_initializer_is_zero(tmp_path, backend):
    output = translate(tmp_path, SHADER, backend, ".cgl")
    assert EXPECTED[backend] in output
    assert "{}" not in output
    assert "array()" not in output


@pytest.mark.parametrize("backend", sorted(EXPECTED))
def test_empty_brace_enum_initializer_from_cuda_is_zero(tmp_path, backend):
    output = translate(tmp_path, KERNEL, backend, ".cu")
    assert EXPECTED[backend] in output
    assert "{}" not in output
    assert "array()" not in output


def test_empty_brace_enum_initializer_translates_to_spirv(tmp_path):
    translate(tmp_path, SHADER, "spirv", ".cgl")


@pytest.mark.parametrize("backend", sorted(UNSIGNED))
def test_empty_brace_initializer_of_an_enum_with_an_underlying_type_is_its_zero(
    tmp_path, backend
):
    source = SHADER.replace("enum Mode {", "enum Mode : uint {")
    output = translate(tmp_path, source, backend, ".cgl")
    assert UNSIGNED[backend] in output


@pytest.mark.parametrize(
    "suffix, source", [(".cgl", SHADER), (".cu", KERNEL)], ids=["crossgl", "cuda"]
)
def test_cuda_output_keeps_the_empty_brace_initializer_of_an_enum(
    tmp_path, suffix, source
):
    # CUDA output declares ``Mode m`` with the enumeration type: ``{}`` is zero there, and ``0`` does not convert.
    output = translate(tmp_path, source, "cuda", suffix)
    assert "Mode m = {};" in output


PAYLOAD_ENUM = textwrap.dedent("""
    shader P {
        enum Mode { First(float), Second }
        compute {
            buffer float* outp;
            void main() {
                Mode m = {};
                outp[0] = 1.0;
            }
        }
    }
""")


@pytest.mark.parametrize("backend", ["metal", "hip", "slang", "cuda"])
def test_empty_brace_initializer_of_an_enum_with_payloads_is_refused(tmp_path, backend):
    # No source language gives ``{}`` a meaning for such an enumeration (#3819).
    with pytest.raises(EnumInitializerError):
        translate(tmp_path, PAYLOAD_ENUM, backend, ".cgl")
