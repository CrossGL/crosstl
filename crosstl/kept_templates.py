"""Metal function templates in CrossGL and Metal output.

These two outputs keep a function template as a generic function, which can say less than a template: nothing in
CrossGL reads ``IsWide<T>::value``, calls the object ``Op()`` or counts down with ``power<N - 1>(x)``. A program whose
templates do that is read again with the templates instantiated, as it is for every other target.
"""

from __future__ import annotations

from .translator import ast as A
from .translator.semantics.builtin_type_names import BUILTIN_TYPE_NAMES
from .translator.semantics.declared_functions import undeclared_function_calls
from .translator.semantics.declared_identifiers import undeclared_identifier_uses
from .translator.semantics.declared_types import (
    declared_type_names,
    undeclared_type_uses,
)

__all__ = ["KEEPING_TARGETS", "read_with_templates"]

KEEPING_TARGETS = frozenset({"cgl", "crossgl", "metal"})


def _has_an_unknown_default(program) -> bool:
    """Whether a type parameter has a default that nothing declares, as ``typename H = typename Half<F>::type``."""
    declared = None
    for function in program.functions or []:
        parameters = getattr(function, "generic_params", None) or []
        for index, parameter in enumerate(parameters):
            default = getattr(parameter.default_type, "name", None)
            if default is None or default in BUILTIN_TYPE_NAMES:
                continue
            if declared is None:
                declared = declared_type_names(program)
            later = {other.name for other in parameters[index:]}
            if default in later or default not in declared:
                return True
    return False


def _says_too_little(program) -> bool:
    """Whether a generic function of ``program`` names something that only its instances could declare."""
    generics = {
        function.name
        for function in program.functions or []
        if getattr(function, "generic_params", None)
    }
    if not generics:
        return False
    if _has_an_unknown_default(program):
        return True
    if any(name in generics for _, _, name in undeclared_identifier_uses(program)):
        return True
    bodies = [f for f in program.functions if f.name in generics and f.body is not None]
    undeclared = {id(node) for _, node in undeclared_function_calls(program)}
    return any(
        isinstance(node, A.FunctionCallNode)
        and (id(node) in undeclared or isinstance(node.function, A.FunctionCallNode))
        for function in bodies
        for node in function.walk()
    )


def read_with_templates(read, instantiate):
    """``read()``, or ``read(instantiate())`` where templates that stay templates are refused or say too little.

    ``read`` returns a result whose last item is the CrossGL program. ``instantiate`` returns the source with its
    templates instantiated, or ``None`` when it can't.
    """
    try:
        result = read()
    except ValueError as error:
        if getattr(error, "ambiguous", False):
            raise
        refusal = error
    else:
        if not _says_too_little(result[-1]):
            return result
        refusal = None
    try:
        source = instantiate()
        if source is not None:
            instantiated = read(source)
            # An instance can name what its type argument does not have, as `typename float::value_type`.
            if refusal is None or not undeclared_type_uses(instantiated[-1]):
                return instantiated
    except ValueError:
        pass  # The first refusal names the program as it is written.
    if refusal is not None:
        raise refusal
    return result
