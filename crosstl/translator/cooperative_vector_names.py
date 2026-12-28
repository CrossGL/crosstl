"""The numbers of ``VK_NV_cooperative_vector`` and ``SPV_NV_cooperative_vector``, by CrossGL's names for them."""

__all__ = ["COMPONENT_TYPES", "MATRIX_LAYOUTS", "component_type", "matrix_layout"]

# VkComponentTypeKHR, which GLSL and SPIR-V modules hold as numbers.
COMPONENT_TYPES = {
    0: "Float16",
    1: "Float32",
    2: "Float64",
    3: "SignedInt8",
    4: "SignedInt16",
    5: "SignedInt32",
    6: "SignedInt64",
    7: "UnsignedInt8",
    8: "UnsignedInt16",
    9: "UnsignedInt32",
    10: "UnsignedInt64",
    1000491000: "SignedInt8Packed",
    1000491001: "UnsignedInt8Packed",
    1000491002: "FloatE4M3",
    1000491003: "FloatE5M2",
}
# VkCooperativeVectorMatrixLayoutNV.
MATRIX_LAYOUTS = {
    0: "RowMajor",
    1: "ColumnMajor",
    2: "InferencingOptimal",
    3: "TrainingOptimal",
}


def component_type(number):
    """The CrossGL constant of the component type ``number``, or ``None``."""
    name = COMPONENT_TYPES.get(number)
    return None if name is None else f"CoopVecComponentType.{name}"


def matrix_layout(number):
    """The CrossGL constant of the matrix layout ``number``, or ``None``."""
    name = MATRIX_LAYOUTS.get(number)
    return None if name is None else f"CoopVecMatrixLayout.{name}"
