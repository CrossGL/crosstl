"""Load the SampleMask input using its declared SPIR-V type."""

from .spirv_values import SpirvId


def load_sample_mask_value(codegen, variable: SpirvId, result_type: SpirvId) -> SpirvId:
    """Expose the first mask word as a scalar or preserve an array parameter's signedness.

    OpLoad must use the pointer's pointee type. Rust passes [u32; 1] while the GLSL built-in
    is an array of signed integers. Bitcast the words individually since OpBitcast cannot
    convert an entire array.
    """
    declared = codegen.pointer_pointee_type(variable)
    loaded = codegen.load_from_variable(variable, declared)
    if declared.id == result_type.id:
        return loaded

    source = codegen.array_type_info_from_type(declared)
    if source is None:
        return codegen.convert_value_to_type(loaded, result_type)

    element, size = source
    target = codegen.array_type_info_from_type(result_type)
    if target is None:
        word = codegen.composite_extract(loaded, element, 0)
        return codegen.convert_value_to_type(word, result_type)

    word_type, count = target
    integer = codegen.is_spirv_integer_scalar_type(word_type.type.base_type)
    if count != size or not integer:
        codegen.refuse_lowering(
            f"SampleMask input expects an array of {size} 32-bit integer words"
        )
        return codegen.register_undefined_value(result_type)

    words = []
    for index in range(int(size)):
        word = codegen.composite_extract(loaded, element, index)
        words.append(codegen.convert_value_to_type(word, word_type))
    return codegen.composite_construct(result_type, words)
