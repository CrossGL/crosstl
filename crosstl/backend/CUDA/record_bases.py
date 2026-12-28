"""Base structures of CUDA structures.

CrossGL structures have no bases. :func:`flatten_base_structures` gives a structure the members of its bases, before its
own as C++ lays them out, and the member functions that it inherits. The constructor that a base runs is written into
the initializers of the derived one. What depends on the base being an object of its own is refused: a member name that
both declare, a base whose constructor has a body, and a derived object used where the base is expected (``slices``,
which :mod:`.record_operators` asks for each value it passes).
"""

from __future__ import annotations

import copy

from .CudaAst import FunctionNode, InitializerListNode, VariableNode
from .parameter_defaults import parameter_default
from .record_types import (
    parameter_name,
    parameter_type,
    type_words,
    walk,
)

__all__ = ["flatten_base_structures"]


def flatten_base_structures(program, refuse, language="CUDA") -> dict:
    """Write the bases of the structures of ``program`` into them; return the bases of each derived structure."""
    records, derived = {}, {}
    for struct in getattr(program, "structs", None) or []:
        name = str(getattr(struct, "name", "") or "")
        bases = [
            records[base]
            for base in getattr(struct, "base_classes", None) or []
            if base in records
        ]
        records[name] = struct
        if not bases:
            continue
        reason = _flatten(struct, name, bases)
        if reason:
            refuse(f"{language} structure '{name}' {reason}")
            continue
        derived[name] = {str(base.name) for base in bases}.union(
            *(derived.get(str(base.name), ()) for base in bases)
        )
        struct.flattened_bases, struct.base_classes = bases, []
    if derived:
        _splice_lists(program, records, derived)
    return derived


def _fields(struct):
    return [
        member
        for member in getattr(struct, "members", None) or []
        if isinstance(member, VariableNode)
        and "static" not in (getattr(member, "qualifiers", None) or [])
    ]


def _flatten(struct, name, bases):
    """Give ``struct`` what its ``bases`` have; return why that is not possible, or ``None``."""
    names = [str(field.name) for item in (*bases, struct) for field in _fields(item)]
    repeated = sorted({item for item in names if names.count(item) > 1})
    if repeated:
        return f"has a member '{repeated[0]}' that one of its bases has too, which CrossGL structures cannot"
    constructors = list(getattr(struct, "constructors", None) or [])
    if not constructors and any(getattr(base, "constructors", None) for base in bases):
        constructors = [FunctionNode(name, name, [], [], [], [])]
        constructors[0].member_initializers = []
    for constructor in constructors:
        initializers = list(getattr(constructor, "member_initializers", None) or [])
        first = []
        for base in bases:
            given = [values for item, values in initializers if item == base.name]
            made = _base_initializers(base, list(given[0]) if given else [])
            if isinstance(made, str):
                return made
            first += made
            initializers = [item for item in initializers if item[0] != base.name]
        constructor.member_initializers = [*first, *initializers]
    struct.constructors = constructors
    own = {str(method.name) for method in getattr(struct, "methods", None) or []}
    inherited = [
        copy.deepcopy(method)
        for base in bases
        for method in getattr(base, "methods", None) or []
        if str(method.name) not in own
    ]
    for method in inherited:
        method.struct_method_owner = name
    struct.methods = [*inherited, *(getattr(struct, "methods", None) or [])]
    conversions = list(getattr(struct, "conversions", None) or [])
    declared = {type_words(str(item.return_type)) for item in conversions}
    for item in (item for base in bases for item in getattr(base, "conversions", ())):
        if type_words(str(item.return_type)) not in declared:
            conversions.append(copy.deepcopy(item))
            if hasattr(item, "struct_method_owner"):
                conversions[-1].struct_method_owner = name
    struct.conversions = conversions
    struct.members = [
        *(copy.deepcopy(field) for base in bases for field in _fields(base)),
        *(getattr(struct, "members", None) or []),
    ]
    struct.constructors_kept = getattr(struct, "constructors_kept", True) and all(
        getattr(base, "constructors_kept", True) for base in bases
    )
    return None


def _base_initializers(base, arguments):
    """The member initializers that ``: Base(arguments)`` stands for, or the reason why there are none."""
    constructors = list(getattr(base, "constructors", None) or [])
    if not constructors:
        if arguments:
            return f"initializes its base '{base.name}', which has no constructor, from arguments"
        return []
    fitting = [
        item
        for item in constructors
        if sum(parameter_default(p) is None for p in item.params or [])
        <= len(arguments)
        <= len(item.params or [])
        and not (
            len(arguments) == 1
            and type_words(parameter_type(item.params[0])) == str(base.name)
        )
    ]
    if len(fitting) != 1 or fitting[0].body is None or _has_statements(fitting[0]):
        return f"runs a constructor of its base '{base.name}' that has a body or is one of several"
    parameters = list(fitting[0].params or [])
    values = arguments + [
        parameter_default(item) for item in parameters[len(arguments) :]
    ]
    given = {parameter_name(item): value for item, value in zip(parameters, values)}
    if any(not isinstance(value, str) for value in given.values()) and any(
        _count(fitting[0].member_initializers, name) > 1
        for name, value in given.items()
        if not isinstance(value, str)
    ):
        return (
            f"runs a constructor of its base '{base.name}' that uses an argument twice"
        )
    return [
        (name, [_replaced(value, given) for value in values])
        for name, values in fitting[0].member_initializers or []
    ]


def _has_statements(function):
    body = function.body
    return bool(getattr(body, "statements", body))


def _count(initializers, name):
    return sum(
        [value == name for _field, values in initializers or [] for value in values]
        + [
            vars(node)[field] == name
            for _field, values in initializers or []
            for value in values
            if not isinstance(value, str)
            for node in walk(value)
            for field in vars(node)
            if isinstance(vars(node)[field], str) and field in _OPERANDS
        ]
    )


_OPERANDS = {
    *("left", "right", "operand", "object", "array", "index", "expression"),
    *("condition", "true_expr", "false_expr"),
}


def _replaced(node, given):
    """A copy of ``node`` with the names in ``given`` replaced by their values."""
    if isinstance(node, str):
        return copy.deepcopy(given[node]) if node in given else node
    if isinstance(node, (list, tuple)):
        return type(node)(_replaced(item, given) for item in node)
    if not hasattr(node, "__dict__"):
        return node
    made = copy.copy(node)
    for field, value in vars(node).items():
        if isinstance(value, (list, tuple)) or hasattr(value, "__dict__"):
            setattr(made, field, _replaced(value, given))
        elif isinstance(value, str) and field in _OPERANDS:
            setattr(made, field, _replaced(value, given))
    return made


def _splice_lists(program, records, derived):
    """C++17 nests the values of a base in a list of its own, ``D d = {{1}, 2}``: make them values of ``D``."""
    for node in walk(program):
        value = getattr(node, "value", None)
        if (
            not isinstance(node, VariableNode)
            or not isinstance(value, InitializerListNode)
            or type_words(str(node.vtype)) not in derived
        ):
            continue
        bases = derived[type_words(str(node.vtype))]
        if not value.elements or not isinstance(value.elements[0], InitializerListNode):
            continue
        if len(bases) == 1:
            count = len(_fields(records[next(iter(bases))]))
            inner = list(value.elements[0].elements)
            inner += ["0"] * (count - len(inner))
            value.elements = [*inner, *value.elements[1:]]
