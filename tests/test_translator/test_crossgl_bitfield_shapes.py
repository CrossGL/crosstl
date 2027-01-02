"""Bit fields have one offset and one count shared by all components."""

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic
from tests.kernel_value_helpers import kernel_values

from .test_crossgl_check import program


@pytest.mark.parametrize(
    "call, position, source_type, expected",
    [
        ("bitfieldExtract(i, ivec2(3, 4), 2)", 2, "ivec2", "a scalar"),
        ("bitfieldExtract(uvec2(i), 3, counts.yx)", 3, "ivec2", "a scalar"),
        ("bitfieldInsert(i, i, counts + ivec2(1), 2)", 3, "ivec2", "a scalar"),
        ("bitfieldInsert(uvec2(i), uvec2(i), 3, counts)", 4, "ivec2", "a scalar"),
        ("bitfieldInsert(uvec2(i), uvec3(i), 3, 2)", 2, "uvec3", "2 components"),
        ("bitfieldInsert(uvec3(i), uvec2(i), 3, 2)", 2, "uvec2", "3 components"),
        ("bitfieldInsert(ivec3(i), abs(counts), 1, 2)", 2, "ivec2", "3 components"),
        (
            "bitfieldInsert(min(counts, counts.yx), ivec3(i), 1, 2)",
            2,
            "ivec3",
            "2 components",
        ),
        ("bitfieldInsert(i, i, bitCount(counts), 1)", 3, "ivec2", "a scalar"),
        ("bitfieldInsert(i, i, 1, findLSB(abs(counts)))", 4, "ivec2", "a scalar"),
        (
            "bitfieldInsert(i, i, 1, floatBitsToUint(outp[i].yx))",
            4,
            "uvec2",
            "a scalar",
        ),
        ("bitfieldExtract(i, bitfieldReverse(counts), 2)", 2, "ivec2", "a scalar"),
        ("bitfieldExtract(i, ~findMSB(counts), 2)", 2, "ivec2", "a scalar"),
        ("bitfieldExtract(i, 0, 1 + bitCount(counts))", 3, "ivec2", "a scalar"),
        (
            "bitfieldExtract(i, 0, i == 0u ? abs(counts) : counts)",
            3,
            "ivec2",
            "a scalar",
        ),
        ("bitfieldExtract(i, abs(ivec3(i)).xz, 1)", 2, "ivec2", "a scalar"),
        ("bitfieldExtract(i, 0, mat2(1.0))", 3, "mat2", "a scalar"),
        ("bitfieldExtract(mat2(1.0), 0, 2)", 1, "mat2", "a scalar or vector"),
        ("bitfieldInsert(i, mat2(1.0), 0, 2)", 2, "mat2", "a scalar or vector"),
    ],
)
def test_invalid_bitfield_shape(
    tmp_path, monkeypatch, call, position, source_type, expected
):
    from crosstl import _crosstl

    def unexpected(*args, **kwargs):
        pytest.fail("invalid bit field reached a target generator")

    monkeypatch.setattr(_crosstl, "_generate_target_code", unexpected)
    bad = program(f"ivec2 counts = ivec2(2, 3); {call};")
    path = tmp_path / "fields.cgl"
    path.write_text(bad)
    for target in [None, *crosstl.supported_backends()]:
        with pytest.raises(TranslationDiagnostic) as error:
            if target is None:
                crosstl.check(bad)
            else:
                crosstl.translate(path, target)
        diagnostic = error.value
        assert (
            diagnostic.project_diagnostic_code
            == "project.translate.crossgl-invalid-argument"
        )
        assert diagnostic.function_name == call.partition("(")[0]
        assert diagnostic.argument_position == position
        assert diagnostic.source_type == source_type
        assert f"expected {expected}" in str(diagnostic)
        assert diagnostic.target == (target or "cgl")


def test_bitfield_vector_operands_and_scalar_indices():
    crosstl.check(
        program(
            "ivec2 counts = ivec2(2, 3);"
            "uvec2 v = bitfieldExtract(uvec2(i), counts.x, counts.y);"
            "uvec2 r = bitfieldInsert(v, v.yx, i % 8u, 3);"
            "uvec2 s = bitfieldInsert(r, i, 2, 3);"
        )
    )


def test_bitfield_overload_accepts_vector_offset():
    crosstl.check(
        program(
            "uint x = bitfieldExtract(i, ivec2(1), 2);",
            "uint bitfieldExtract(uint v, ivec2 offsets, int n, int k = 0) { return v; }",
        )
    )


@pytest.mark.parametrize(
    "statement",
    [
        "uint y = bitfieldInsert(i, uvec3(i), 3, 5);",
        "uint y = bitfieldInsert(0, uvec3(i), 3, 5);",
        "uint y = bitfieldExtract(uvec3(i), 3, 5);",
        "let x = bitfieldInsert(i, uvec3(i), 3, 5); uint y = x;",
        "uint y = bitfieldInsert(i, uvec3(i), 3, 5).yx;",
    ],
)
def test_bitfield_result_cannot_implicitly_drop_lanes(statement):
    with pytest.raises(TranslationDiagnostic) as error:
        crosstl.check(program(statement))
    assert (
        error.value.project_diagnostic_code
        == "project.translate.crossgl-invalid-conversion"
    )


def test_bitfield_user_function_can_return_a_scalar():
    crosstl.check(
        program(
            "uint y = bitfieldInsert(i, uvec3(i), 3, 5);",
            "uint bitfieldInsert(uint x, uvec3 v, int a, int b) { return x + v.z; }",
        )
    )


@pytest.mark.parametrize(
    "target", ["vulkan", "opengl", "directx", "wgsl", "slang", "rust"]
)
def test_insert_broadcasts_once_on_either_side(tmp_path, target):
    source = """shader Insert {
        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            buffer uint* values;
            buffer uint* result;
            void main() {
                uint i = gl_GlobalInvocationID.x;
                uint x = values[i];
                uvec3 v = uvec3(9, 124, 503);
                uvec3 a = bitfieldInsert(x++, v, 3, 5);
                uvec3 b = bitfieldInsert(v, x++, 3, 5);
                uvec3 c = bitfieldInsert(0, v, 3, 5);
                result[9u * i] = a.x;
                result[9u * i + 1u] = a.y;
                result[9u * i + 2u] = a.z;
                result[9u * i + 3u] = b.x;
                result[9u * i + 4u] = b.y;
                result[9u * i + 5u] = b.z;
                result[9u * i + 6u] = c.x;
                result[9u * i + 7u] = c.y;
                result[9u * i + 8u] = c.z;
                values[i] = x;
            }
        }
    }"""
    values = [0, 1, 31, 32, 127, 0x80000001, 0xFFFFFFFC]
    guard = 0xDEAD5EED
    expected = []
    for x in values:
        # Five bits at offset three occupy 0xf8. Check all three fields.
        expected.extend((x & ~0xF8) | field for field in (72, 224, 184))
        expected.extend(
            (base & ~0xF8) | (((x + 1) & 31) << 3) for base in (9, 124, 503)
        )
        expected.extend((72, 224, 184))
    actual = kernel_values(
        tmp_path,
        source,
        target,
        [("I", values), ("I", [guard] * (len(expected) + 4))],
        len(values),
        suffix=".cgl",
    )
    assert actual == [[x + 2 for x in values], expected + [guard] * 4]


def test_bitfield_widths_keep_overloads_and_contextual_reads():
    crosstl.check(
        program(
            "uint n = bitfieldExtract(i, abs(ivec2(i)), 3);"
            "ivec2 a = bitfieldInsert(ivec2(0), imageLoad(img, ivec2(0)), 1, 2);"
            "ivec2 b = bitfieldInsert(a, min(imageLoad(img, ivec2(0)), 7), 1, 2);",
            "int abs(ivec2 x, int first = 0) { return x[first]; }",
            globals_="iimage2D img;",
        )
    )


@pytest.mark.parametrize(
    "target", ["vulkan", "opengl", "directx", "wgsl", "slang", "rust"]
)
def test_nested_integer_calls_do_not_lose_bitfield_lanes(tmp_path, target):
    source = """shader BitExpressions {
        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            buffer uint* values;
            buffer uint* result;
            void main() {
                uint i = gl_GlobalInvocationID.x;
                uint x = values[i];
                uvec3 v = uvec3(x ^ 9u, x + 124u, x * 3u + 503u);
                uvec3 a = bitfieldInsert(x++, min(v, uvec3(9, 124, 503)), 3, 5);
                uvec3 b = bitfieldInsert(max(v, uvec3(9, 124, 503)), x++, 3, 5);
                result[6u * i] = a.x;
                result[6u * i + 1u] = a.y;
                result[6u * i + 2u] = a.z;
                result[6u * i + 3u] = b.x;
                result[6u * i + 4u] = b.y;
                result[6u * i + 5u] = b.z;
                values[i] = x;
            }
        }
    }"""
    values = [0, 1, 31, 32, 127, 0x80000001, 0xFFFFFFFC]
    guard = 0xDEAD5EED
    expected = []
    for x in values:
        components = (x ^ 9, (x + 124) & 0xFFFFFFFF, (x * 3 + 503) & 0xFFFFFFFF)
        bounds = (9, 124, 503)
        for v, n in zip(components, bounds):
            expected.append((x & ~0xF8) | ((min(v, n) & 31) << 3))
        for v, n in zip(components, bounds):
            expected.append((max(v, n) & ~0xF8) | (((x + 1) & 31) << 3))
    actual = kernel_values(
        tmp_path,
        source,
        target,
        [("I", values), ("I", [guard] * (len(expected) + 4))],
        len(values),
        suffix=".cgl",
    )
    assert actual == [[x + 2 for x in values], expected + [guard] * 4]
