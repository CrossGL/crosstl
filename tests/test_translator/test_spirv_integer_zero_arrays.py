"""Fixed integer tables initialized with {0} use a recursive zero constant."""

import pytest

import crosstl
from crosstl.translator.codegen.SPIRV_codegen import VulkanSPIRVCodeGen
from tests.kernel_value_helpers import run_code

TABLES = """
static const __device__ uint64_t wide[16] = {0};
static const __device__ uint32_t narrow[8] = {0};
static const __device__ int indices[8] = {0};
static const __device__ int tail[8] = {0, 0, 0, 0, 0, 0, 0, 5};
extern "C" __global__ void lookup(unsigned *out) {
    unsigned i = threadIdx.x;
    out[i] = (unsigned)wide[2 * i + 1] + narrow[i] + (unsigned)indices[i] + (unsigned)tail[i];
}
"""


def _assembly(tmp_path, suffix):
    source = tmp_path / ("lookup" + suffix)
    source.write_text(TABLES)
    return crosstl.translate(
        str(source),
        backend="vulkan",
        format_output=False,
        source_options={"threadgroup_size": [8, 1, 1]},
    )


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_the_nonzero_tail_keeps_its_operands(tmp_path, suffix):
    assembly = _assembly(tmp_path, suffix)
    assert assembly.count(" = OpConstantNull ") == 3
    assert assembly.count(" = OpConstantComposite ") == 1


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_lookup_tables_are_indexable_before_and_after_import(tmp_path, suffix):
    assembly = _assembly(tmp_path, suffix)
    source = tmp_path / "lookup.spvasm"
    source.write_text(assembly)
    imported = crosstl.translate(str(source), backend="vulkan", format_output=False)
    guard = 0x12345678
    for code in (assembly, imported):
        (out,) = run_code(tmp_path, None, code, [("I", [guard] * 11)], 1)
        assert out == [0] * 7 + [5] + [guard] * 3


@pytest.mark.parametrize("kind", ["int", "uint", "i64", "u64"])
def test_only_identical_fixed_integer_zeros_share_one_null(kind):
    generator = VulkanSPIRVCodeGen()
    element = generator.register_primitive_type(kind)
    array = generator.register_array_type(element, 4)
    zero = generator.register_constant(0, element)
    spec = generator.register_specialization_constant(0, element, 7)

    first = generator.register_composite_constant(array, [zero] * 4)
    assert first is generator.register_composite_constant(array, [zero] * 4)
    assert generator.code_lines.count(f"%{first.id} = OpConstantNull %{array.id}") == 1

    one = generator.register_constant(1, element)
    ones = generator.register_composite_constant(array, [one] * 4)
    assert generator.code_lines[-1].startswith(f"%{ones.id} = OpConstantComposite ")

    for components in ([spec] * 4, [zero, zero, zero, spec]):
        value = generator.register_composite_constant(array, components)
        assert generator.is_specialization_constant_value(value)
        assert generator.code_lines[-1].startswith(
            f"%{value.id} = OpSpecConstantComposite "
        )
        assert generator.code_lines[-1].endswith(f" %{spec.id}")


@pytest.mark.parametrize("value", [0.0, -0.0])
def test_float_zero_signs_stay_explicit(value):
    generator = VulkanSPIRVCodeGen()
    element = generator.register_primitive_type("float")
    array = generator.register_array_type(element, 2)
    zero = generator.register_constant(value, element)
    result = generator.register_composite_constant(array, [zero, zero])
    assert generator.code_lines[-1] == (
        f"%{result.id} = OpConstantComposite %{array.id} %{zero.id} %{zero.id}"
    )


@pytest.mark.parametrize("length, count", [(3, 2), (None, 4), (4097, 4097)])
def test_only_use_a_null_for_a_complete_array_the_reader_can_expand(length, count):
    generator = VulkanSPIRVCodeGen()
    element = generator.register_primitive_type("uint")
    array = generator.register_array_type(element, length)
    zero = generator.register_constant(0, element)
    result = generator.register_composite_constant(array, [zero] * count)
    assert generator.code_lines[-1].startswith(f"%{result.id} = OpConstantComposite ")
