"""Definitions of the CUDA library functions that no other language has, for the ones a program calls.

NVIDIA's headers declare many small functions on packed integers and half-precision values. The importers write the
common ones as CrossGL expressions. The definition of each other one is CUDA source (:mod:`.packed_integers`,
:mod:`.half_functions`, :mod:`.math_functions`, :mod:`.scalar_functions`, :mod:`.complex_functions`,
:mod:`.matrix_instructions`, :mod:`.ptx_instructions`), and :func:`define_library_functions` reads it with the program:
``__vsubss4(a, b)`` calls the function ``cgl_vsubss4``, because GLSL and C++ reserve names with two underscores. A
function that the program defines itself stays the one it calls.
"""

from __future__ import annotations

from ..common_ast import FunctionCallNode, FunctionNode
from .complex_functions import complex_definition
from .half_functions import half_definition
from .keyword_renames import source_identifier_names, unused_identifier_name
from .math_functions import math_definition
from .matrix_instructions import matrix_instruction_definition
from .minifloats import _PROGRAM_LISTS, _walk
from .packed_integers import packed_integer_definition
from .pointer_math_import import is_pure_expression
from .ptx_instructions import (
    assign_ptx_result,
    is_ptx_function,
    ptx_function_name,
    ptx_instruction_definition,
)
from .scalar_functions import scalar_definition
from .value_conversions import PAIR_CONVERSIONS

__all__ = ["define_library_functions", "drop_inlined_instructions"]


def _portable(name):
    return name if name.startswith("cgl_") else "cgl_" + name.lstrip("_")


def _calls(functions):
    for function in functions:
        for node in _walk(function):
            if isinstance(node, FunctionCallNode) and isinstance(node.name, str):
                yield function, node


def drop_inlined_instructions(program, instructions):
    """Drop only generated instructions whose last use disappeared during import.

    A call with several outputs in the same array can become a copy of the
    instruction body. An unused definition would leave a warp operation
    outside the entry point even after every call had been inlined.
    """
    from .unreferenced_functions import _follow_uses, _names_in

    candidates = [(function.name, function) for function in instructions]
    ids = {id(function) for function in instructions}
    live = _follow_uses(candidates, _names_in(program, omit=ids))
    unused = ids - live
    if unused:
        for field in _PROGRAM_LISTS:
            items = getattr(program, field, None)
            if isinstance(items, list):
                items[:] = [item for item in items if id(item) not in unused]


def _definition(name, bfloat):
    return (
        packed_integer_definition(name)
        or half_definition(name, bfloat)
        or math_definition(name)
        or complex_definition(name)
        or scalar_definition(name)
    )


def define_library_functions(program, type_of, parse) -> bool:
    """Add the definitions of the library functions that ``program`` calls, in place.

    ``type_of(expression, function)`` gives the source type of an operand in ``function``, or ``None``, and ``parse(source)`` the functions of a
    source text. Return whether any of the generated functions implements a matrix instruction.
    """
    uses_matrix = False
    items = [
        item for field in _PROGRAM_LISTS for item in getattr(program, field, None) or []
    ]
    defined = {item.name for item in items if isinstance(item, FunctionNode)}
    definitions, made, added, pending = {}, {}, [], items
    pair_helpers = {}
    identifiers = None
    while pending:
        sources = []
        instructions = set()
        for caller, node in _calls(pending):
            name = node.name.removeprefix("::")
            if name in defined:
                continue
            # Conversion to a pair can repeat or rearrange the lanes. Keep
            # side effects in the caller, passing their value to both lanes.
            if (
                name in PAIR_CONVERSIONS
                and len(node.args or []) == 1
                and not is_pure_expression(node.args[0])
            ):
                if name not in pair_helpers:
                    if identifiers is None:
                        identifiers = source_identifier_names(program)
                    helper = unused_identifier_name(_portable(name), identifiers)
                    operand = unused_identifier_name("cgl_pair_operand", identifiers)
                    source, result = PAIR_CONVERSIONS[name]
                    sources.append(
                        f"static __device__ {result} {helper}({source} {operand}) "
                        f"{{ return {name}({operand}); }}\n"
                    )
                    pair_helpers[name] = helper
                node.name = pair_helpers[name]
                continue
            if is_ptx_function(name):
                # Another type of an operand holds the same bits: a function for each.
                result, *types = (type_of(item, caller) for item in node.args)
                key = name, tuple(types)
                if key not in made:
                    count = sum(other == name for other, _ in made)
                    made[key] = ptx_function_name(name, count)
                    sources.append(ptx_instruction_definition(name, made[key], types))
                assign_ptx_result(node, name, made[key], result)
                continue
            matrix = matrix_instruction_definition(name)
            if matrix:
                uses_matrix = True
                types = tuple(type_of(item, caller) for item in node.args)
                key = name, types
                if key not in made:
                    count = sum(other == name for other, _ in made)
                    made[key] = f"{name}_{count}" if count else name
                    instructions.add(made[key])
                    source = matrix_instruction_definition(name, types)
                    sources.append(source.replace(f"{name}(", f"{made[key]}(", 1))
                node.name = made[key]
                continue
            # The operand type selects a spelling, never whether the
            # library defines this name. Skip type lookup for other calls.
            if name not in definitions:
                definitions[name] = _definition(name, False)
            if not definitions[name]:
                continue
            operands = [
                getattr(item, "name", None) if known is None else known
                for item in node.args or []
                for known in [type_of(item, caller)]
            ]
            key = name, any("bfloat16" in str(item) for item in operands)
            if key not in made:
                source = _definition(*key) if key[1] else definitions[name]
                made[key] = _portable(name) + ("_bf16" if key[1] else "")
                sources.append(source.replace(f"{name}(", f"{made[key]}(", 1))
            node.name = made[key]
        pending = parse("".join(sources)) if sources else []
        if instructions:
            for function in pending:
                if function.name in instructions:
                    function.generated_matrix_instruction = True
        added = [*pending, *added]
    if not added:
        return False
    functions = getattr(program, "functions", None)
    if not isinstance(functions, list):
        functions = program.statements
    first = next(
        (i for i, item in enumerate(functions) if isinstance(item, FunctionNode)),
        len(functions),
    )
    functions[first:first] = added
    return uses_matrix
