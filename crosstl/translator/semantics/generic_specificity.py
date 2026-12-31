"""Which of several generic functions a call names, where more than one accepts it.

C++ compares the conversions of the arguments first ([over.match.best]) and then takes the template that is more
specialized than the others ([temp.func.order]): ``vec<T, 2>`` before ``vec<T, N>``, that before ``T``, and
``(T, T)`` before ``(T, U)``. One function is at least as specialized as another when the other's parameter types
accept the first one's, whose own type parameters stand for types of their own.
"""

from __future__ import annotations

from .. import ast as A
from ..explicit_specializations import explicit_specializations
from .hub_types import type_from_name, type_from_node
from .sizeof_operands import sizes_type_parameters

__all__ = [
    "generics_to_instantiate",
    "most_specialized",
    "sized_vector",
    "type_parameter_names",
]

_DEDUCE_NO_RESOURCES = frozenset({"rust", "wgsl"})


def type_parameter_names(function):
    return [
        str(getattr(parameter, "name", parameter))
        for parameter in function.generic_params or []
    ]


def sized_vector(type_node):
    """The element type and size of ``vec<T, N>``, as nodes, else ``None``."""
    arguments = getattr(type_node, "generic_args", None) or []
    is_vector = isinstance(type_node, A.NamedType) and type_node.name == "vec"
    return tuple(arguments) if is_vector and len(arguments) == 2 else None


def generics_to_instantiate(
    functions, target, required_callees=frozenset(), shared=frozenset()
):
    """The names of generic functions whose calls the generators can't resolve by themselves.

    Several with bodies share the name and take as many arguments, a parameter is a ``vec<T, N>``, the body asks for
    ``sizeof(T)``, a specialization replaces it for some arguments, it writes to an argument, whose type the copies
    around a call need, it takes a buffer or texture of ``T``, whose type arguments the generators don't deduce, it
    names one of the ``shared`` variables, or it calls itself. Rust checks the body before it knows the type
    arguments. A generic function that calls one belongs to them. A target may also need the exact argument types at
    every call to one of the non-generic names in ``required_callees``.
    """
    generics = [
        function
        for function in functions
        if isinstance(function, A.FunctionNode) and function.generic_params
    ]
    counts, wanted = {}, set()
    if generics:
        wanted.update(primary for _, primary, _ in explicit_specializations(functions))
    for function in generics:
        if function.body is not None:
            accepted = _argument_counts(function)
            seen = counts.setdefault(function.name, set())
            if (
                seen & accepted
                or any(
                    _has_sized_vector(item.param_type) for item in function.parameters
                )
                or sizes_type_parameters(function, target)
            ):
                wanted.add(function.name)
            if (
                (target == "rust" and _asks_for_its_type(function))
                or (shared and not shared.isdisjoint(_names_read(function)))
                or any(_callee(node) == function.name for node in _calls(function))
                or any(_is_written(parameter) for parameter in function.parameters)
                or _takes_resources(function, target)
            ):
                wanted.add(function.name)
            seen |= accepted
    called = {
        id(function): {_callee(node) for node in _calls(function)}
        for function in (generics if wanted or required_callees else ())
    }
    if required_callees:
        wanted.update(
            function.name
            for function in generics
            if called[id(function)] & required_callees
        )
    while True:
        callers = {
            function.name
            for function in generics
            if wanted and called[id(function)] & wanted
        }
        if callers <= wanted:
            return wanted
        wanted |= callers


def _asks_for_its_type(function):
    """Whether Rust, which checks a generic function without its type arguments, finds errors in the body.

    It knows neither the members of a ``T`` nor what ``a * 2``, ``T(a)`` or ``uint(a)`` is, and arrays have no generic
    length.
    """
    names = set(type_parameter_names(function))
    if names & _names_read(function):
        return True
    typed = set()
    for node in (*function.parameters, *function.walk()):
        declared = getattr(node, "param_type", None) or getattr(node, "var_type", None)
        if isinstance(declared, A.ArrayType):
            size = getattr(declared.size, "name", None)
            if size in names:
                return True
        elif getattr(declared, "name", None) in names:
            typed.add(node.name)
    for node in function.walk():
        if isinstance(node, A.MemberAccessNode):
            if getattr(node.object_expr, "name", None) in typed:
                return True
        elif isinstance(node, A.BinaryOpNode):
            sides = node.left, node.right
            if any(isinstance(side, A.LiteralNode) for side in sides) and any(
                getattr(side, "name", None) in typed for side in sides
            ):
                return True
        elif isinstance(node, A.FunctionCallNode):
            if _callee(node) in names or (
                type_from_name(_callee(node)) is not None
                and any(getattr(item, "name", None) in typed for item in node.args)
            ):
                return True
    return False


def _names_read(function):
    return {node.name for node in function.walk() if isinstance(node, A.IdentifierNode)}


def _is_written(parameter):
    qualifiers = {str(item) for item in getattr(parameter, "qualifiers", None) or []}
    return not qualifiers.isdisjoint({"out", "inout"})


def _takes_resources(function, target):
    """Whether a parameter is a ``StructuredBuffer<T>``, or a plain ``B`` that the body reads as a buffer or array."""
    names = set(type_parameter_names(function))
    plain = set()
    for parameter in function.parameters:
        declared = parameter.param_type
        name = getattr(declared, "name", None)
        if isinstance(name, str) and ("Buffer" in name or "Texture" in name):
            arguments = getattr(declared, "generic_args", None) or []
            if any(getattr(item, "name", None) in names for item in arguments):
                return True
        if name in names:
            plain.add(parameter.name)
    return target in _DEDUCE_NO_RESOURCES and any(
        isinstance(node, A.ArrayAccessNode)
        and getattr(node.array_expr, "name", None) in plain
        for node in function.walk()
    )


def _calls(function):
    return (node for node in function.walk() if isinstance(node, A.FunctionCallNode))


def _argument_counts(function):
    parameters = function.parameters or []
    required = sum(
        getattr(parameter, "default_value", None) is None for parameter in parameters
    )
    return set(range(required, len(parameters) + 1))


def _has_sized_vector(type_node):
    while type_node is not None and sized_vector(type_node) is None:
        type_node = next(
            (
                getattr(type_node, field)
                for field in ("referenced_type", "pointee_type", "element_type")
                if getattr(type_node, field, None) is not None
            ),
            None,
        )
    return type_node is not None


def _callee(node):
    function = getattr(node, "function", None)
    return str(getattr(function, "name", function)).partition("<")[0].strip()


def most_specialized(functions):
    """The one of ``functions`` that is more specialized than every other, or ``None``."""
    signatures = [_signature(function) for function in functions]
    for index, (function, signature) in enumerate(zip(functions, signatures)):
        others = signatures[:index] + signatures[index + 1 :]
        if all(
            _accepts(other, signature) and not _accepts(signature, other)
            for other in others
        ):
            return function
    return None


def _signature(function):
    names = set(type_parameter_names(function))
    return [_shape(item.param_type, names) for item in function.parameters or []]


class _Parameter(str):
    """A type parameter in the shape of a type."""


def _shape(node, names):
    """``node`` as nested tuples that name its type parameters."""
    if isinstance(node, A.LiteralNode):
        return str(node.value)
    if isinstance(node, A.ReferenceType):
        return _shape(node.referenced_type, names)
    if isinstance(node, A.VectorType):
        return ("vec", _shape(node.element_type, names), str(node.size))
    if isinstance(node, A.ArrayType):
        return ("[]", _shape(node.element_type, names), _shape(node.size, names))
    if isinstance(node, A.PointerType):
        return ("*", _shape(node.pointee_type, names))
    name = getattr(node, "name", None)
    if name in names:
        return _Parameter(name)
    arguments = getattr(node, "generic_args", None)
    if arguments:
        return (str(name), *(_shape(argument, names) for argument in arguments))
    value = type_from_node(node) if isinstance(node, A.TypeNode) else None
    if value is not None and value.lanes > 1:
        return ("vec", value.scalar, str(value.lanes))
    return value if value is not None else str(name if name is not None else node)


def _accepts(parameters, arguments):
    """Whether functions with ``parameters`` take arguments of the types ``arguments``, with one type per parameter."""
    bound = {}
    return len(parameters) == len(arguments) and all(
        _binds(parameter, argument, bound)
        for parameter, argument in zip(parameters, arguments)
    )


def _binds(parameter, argument, bound):
    if isinstance(parameter, _Parameter):
        # The other function's type parameter ``T`` is a type of its own.
        known = ("type", argument) if isinstance(argument, _Parameter) else argument
        return bound.setdefault(str(parameter), known) == known
    if isinstance(parameter, tuple):
        return (
            isinstance(argument, tuple)
            and len(parameter) == len(argument)
            and all(_binds(p, a, bound) for p, a in zip(parameter, argument))
        )
    return not isinstance(argument, _Parameter) and parameter == argument
