"""Local arrays of textures, samplers and images.

``array<texture2d<float>, 2> layers = {a, b};`` declares no resource: every element is a copy of the handle of one that
the function was given (MSL 4 section 2.12.1). Only Metal and CUDA have such arrays. :func:`split_resource_arrays` makes
a variable of every element, and an index that is not a literal chooses between them, ``i == 0 ? layers_0 : layers_1``.
A function that is given such an array gets a parameter for each element. :mod:`.resource_variables` replaces the
variables.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name, iter_functions
from .opaque_structs import _is_opaque
from .rewrite import child_slot_list, clone, get_child, is_pure, set_child
from .statement_split import StatementSplitter, subtree

__all__ = ["is_resource_array", "split_array_parameters", "split_resource_arrays"]


def is_resource_array(declared):
    """Whether ``declared`` is an array of textures, samplers or images."""
    return isinstance(declared, A.ArrayType) and _is_opaque(declared.element_type)


def split_resource_arrays(program, functions, taken) -> None:
    """Split the local resource arrays of ``functions`` whose elements are all known; ``taken`` has the used names."""
    given = {
        (call_name(node), position)
        for function in functions
        for node, position in _array_arguments(function)
    }
    split_array_parameters(program, given, taken)
    split = {}
    for function in functions:
        for name, node in _arrays(function).items():
            elements = _elements(node)
            if elements is None or not _uses_are_known(
                function.body, name, len(elements)
            ):
                continue
            names = _element_names(name, len(elements), taken)
            split[id(node)] = (names, elements)
            _replace_uses(function.body, name, names)
    if split:
        _Declarations(program, split).run()


def _element_names(name, count, taken):
    names = []
    for position in range(count):
        own = f"{name}_{position}"
        while own in taken:
            own += "_"
        taken.add(own)
        names.append(own)
    return names


def _array_arguments(function):
    """The calls of ``function`` that pass a local array of resources, with the position of the argument."""
    arrays = _arrays(function)
    for node in subtree(function.body):
        for position, argument in enumerate(getattr(node, "arguments", None) or []):
            if isinstance(argument, A.IdentifierNode) and argument.name in arrays:
                yield node, position


def split_array_parameters(program, given, taken) -> None:
    """Replace the parameters ``given``, pairs of a function's name and a position, by one for each element."""
    declared = {}
    for function in iter_functions(program):
        declared.setdefault(function.name, []).append(function)
    for name, position in sorted(given, reverse=True):
        if len(declared.get(name, ())) != 1:
            continue
        (function,) = declared[name]
        parameter = function.parameters[position]
        size = _length(parameter.param_type)
        if (
            is_resource_array(parameter.param_type)
            and size is not None
            and _uses_are_known(function.body, parameter.name, size, is_written=False)
        ):
            names = _element_names(parameter.name, size, taken)
            _replace_uses(function.body, parameter.name, names)
            element = parameter.param_type.element_type
            function.parameters[position : position + 1] = [
                A.ParameterNode(own, clone(element)) for own in names
            ]
            _pass_elements(program, name, position, size)


def _pass_elements(program, name, position, size):
    for function in iter_functions(program):
        for node in subtree(function.body):
            if isinstance(node, A.FunctionCallNode) and call_name(node) == name:
                array = node.arguments[position]
                # ``arguments`` and its ``args`` alias share one list.
                node.arguments[position : position + 1] = [
                    A.ArrayAccessNode(clone(array), _position(element))
                    for element in range(size)
                ]


def _length(declared):
    size = getattr(declared, "size", None)
    size = getattr(size, "value", size)
    return size if isinstance(size, int) else None


def _arrays(function):
    return {
        node.name: node
        for node in subtree(function.body)
        if isinstance(node, A.VariableNode) and is_resource_array(node.var_type)
    }


def _elements(node):
    """What the elements of the array start as, ``None`` for each one that has no value yet; ``None`` if unknown."""
    size = _length(node.var_type)
    if size is None:
        return None
    value = node.initial_value
    if value is None:
        return [None] * size
    if isinstance(value, A.ArrayLiteralNode):
        elements = value.elements
    elif isinstance(value, A.FunctionCallNode):
        # ``array<T, 2>{a, b}``: a call of the array type itself.
        elements = value.arguments if call_name(value).endswith("]") else None
    else:
        elements = [
            A.ArrayAccessNode(clone(value), _position(position))
            for position in range(size)
        ]
    if elements is None or len(elements) != size:
        return None
    return [clone(element) for element in elements]


def _position(value):
    return A.LiteralNode(value, A.PrimitiveType("int"))


def _uses_are_known(body, name, size, is_written=True):
    """Whether ``name`` is only read by element, and written at literal positions, or not at all."""
    accepted = set()
    written = set()
    for node in subtree(body):
        if isinstance(node, A.AssignmentNode):
            written.add(id(node.target))
    for node in subtree(body):
        if not isinstance(node, A.ArrayAccessNode) or not _is(node.array_expr, name):
            continue
        index = node.index_expr
        if id(node) in written and not is_written:
            return False
        if isinstance(index, A.LiteralNode):
            if not isinstance(index.value, int) or not 0 <= index.value < size:
                return False
        elif id(node) in written or not is_pure(index):
            return False
        accepted.add(id(node.array_expr))
    return all(id(node) in accepted for node in subtree(body) if _is(node, name))


def _is(node, name):
    return isinstance(node, A.IdentifierNode) and node.name == name


def _replace_uses(node, name, names):
    for field, key in child_slot_list(node):
        child = get_child(node, field, key)
        _replace_uses(child, name, names)
        if isinstance(child, A.ArrayAccessNode) and _is(child.array_expr, name):
            set_child(node, field, key, _element(child.index_expr, names))


def _element(index, names):
    if call_name(index) == "NonUniformResourceIndex":
        (index,) = index.arguments  # The mark belongs to a subscript.
    if isinstance(index, A.LiteralNode):
        return A.IdentifierNode(names[index.value])
    chosen = A.IdentifierNode(names[-1])
    for position in reversed(range(len(names) - 1)):
        chosen = A.TernaryOpNode(
            A.BinaryOpNode(clone(index), "==", _position(position)),
            A.IdentifierNode(names[position]),
            chosen,
        )
    return chosen


class _Declarations(StatementSplitter):
    """Declares a variable for each element in the place of an array."""

    def __init__(self, program, arrays):
        super().__init__(program)
        self.arrays = arrays

    def parts(self, statement):
        names, elements = self.arrays.get(id(statement), ((), None))
        if elements is None:
            return None
        return [
            A.VariableNode(name, clone(statement.var_type.element_type), element)
            for name, element in zip(names, elements)
        ]
