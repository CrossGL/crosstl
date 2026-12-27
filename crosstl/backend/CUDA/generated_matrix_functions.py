"""The functions that CUDA and HIP output defines for its matrix structures, as the importers see them.

:mod:`crosstl.translator.codegen.cuda_matrix_helpers` writes GLSL's matrix operators and functions into CUDA and HIP
output, since neither language has matrices. CrossGL has them built in, so an importer that reads such a program leaves
their definitions out, as it does for the matrix structures themselves.
"""

from __future__ import annotations

__all__ = ["drop_generated_matrix_functions", "is_generated_matrix_function"]

_FUNCTION_NAMES = frozenset(
    {
        "operator*",
        "transpose",
        "inverse",
        "determinant",
        "outerProduct",
        "matrixCompMult",
    }
)
_QUALIFIERS = frozenset({"__host__", "__device__", "inline"})


def is_generated_matrix_function(codegen, node) -> bool:
    """Whether ``node`` is a function that CrossTL's output defined for the matrix structures of the program."""
    if not codegen.generated_matrix_helper_types or not _QUALIFIERS.issubset(
        getattr(node, "qualifiers", None) or []
    ):
        return False
    return _is_template_of_matrices(node) or (
        getattr(node, "name", None) in _FUNCTION_NAMES
        and codegen.function_references_generated_matrix_helper_type(node)
    )


def drop_generated_matrix_functions(codegen, items) -> None:
    """Take the functions that CrossTL's output defined for its matrices out of ``items``."""
    items[:] = [
        item for item in items if not is_generated_matrix_function(codegen, item)
    ]


def _is_template_of_matrices(node) -> bool:
    """Whether ``node`` is a template of every matrix structure, told by their member type ``CGL_SCALAR``."""
    parameters = getattr(node, "template_parameters", None) or []
    spellings = [getattr(parameter, "default", None) for parameter in parameters]
    for parameter in getattr(node, "params", None) or []:
        # The HIP parser writes a parameter as a mapping.
        spellings.append(
            parameter.get("type")
            if isinstance(parameter, dict)
            else getattr(parameter, "vtype", None)
        )
    members = {f"{parameter.name}::CGL_SCALAR" for parameter in parameters}
    return any(
        str(spelling).removeprefix("typename ") in members for spelling in spellings
    )
