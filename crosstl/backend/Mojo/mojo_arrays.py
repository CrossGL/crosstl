"""Mojo's fixed-size arrays as CrossGL arrays.

``Array[T, N]`` and ``InlineArray[T, N]`` (the standard library's ``collections.inline_array``) hold ``N`` values of
``T`` in place, as a CrossGL ``T[N]`` does. An array of arrays, ``Array[Array[T, 3], 2]``, is ``T[2][3]``: the outer
size comes first. ``Array[T, N](fill=x)`` holds ``x`` in every element, ``Array[T, N](a, b, ...)`` and a list literal
name each one, and ``Array[T, N](uninitialized=True)`` none. A declaration takes a braced list; elsewhere the value is
the constructor ``T[N](a, b, ...)``. A long array, or one whose fill has an effect, is filled by a loop.
"""

from __future__ import annotations

from .pointer_kernels import split_type_arguments

__all__ = [
    "array_declaration",
    "array_fill_statements",
    "ARRAY_RULES",
    "array_value",
    "is_array_constructor",
    "is_array_type_text",
    "mojo_array_type",
]

_ARRAY_TYPES = ("Array[", "InlineArray[")
# The most elements a fill writes one by one.
_WRITTEN_ELEMENTS = 32


def _array_arguments(mojo_type):
    """``(element type, size)`` of a Mojo array type whose size is a number, else ``None``."""
    if not isinstance(mojo_type, str):
        return None
    text = mojo_type.strip()
    prefix = next((name for name in _ARRAY_TYPES if text.startswith(name)), None)
    if prefix is None or not text.endswith("]"):
        return None
    arguments = split_type_arguments(text[len(prefix) : -1])
    if len(arguments) != 2:
        return None
    size = arguments[1].rpartition("=")[2].strip().replace("_", "")
    return (arguments[0], int(size)) if size.isdigit() else None


def mojo_array_type(generator, mojo_type):
    """The CrossGL ``T[N]`` of a Mojo ``Array[T, N]`` or ``InlineArray[T, N]``, else ``None``."""
    arguments = _array_arguments(mojo_type)
    if arguments is None:
        return None
    element = generator.map_type(arguments[0])
    if not isinstance(element, str):
        return None
    base, bracket, inner = element.partition("[")
    return f"{base}[{arguments[1]}]{bracket}{inner}"


def is_array_type_text(type_text) -> bool:
    """Whether the CrossGL type ``type_text`` is a sized array, such as ``float[3]``."""
    if not isinstance(type_text, str) or not type_text.endswith("]"):
        return False
    return type_text.rpartition("[")[2][:-1].isdigit()


def is_array_constructor(node) -> bool:
    """Whether ``node`` is ``Array[T, N](...)``."""
    return _constructed(node) is not None


def _constructed(node):
    """``(element type, size, arguments)`` of the array constructor ``node``, else ``None``."""
    if type(node).__name__ != "VectorConstructorNode":
        return None
    array = _array_arguments(node.type_name)
    if array is None:
        return None
    positional, named = [], {}
    for argument in node.args or []:
        if type(argument).__name__ == "AssignmentNode":
            named[getattr(argument.left, "name", None)] = argument.right
        else:
            positional.append(argument)
    if len(positional) == 1 and type(positional[0]).__name__ == "ListLiteralNode":
        positional = positional[0].elements
    return array[0], array[1], positional, named


def _leaf_count(node) -> int:
    array = _constructed(node)
    if array is None:
        return 1
    _, size, positional, named = array
    if "fill" in named:
        return size * _leaf_count(named["fill"])
    return sum(map(_leaf_count, positional)) or 1


def _is_repeatable(generator, node) -> bool:
    """Whether the fill ``node`` may be written once for each element."""
    array = _constructed(node)
    if array is not None:
        return all(
            _is_repeatable(generator, value)
            for value in [*array[2], *array[3].values()]
        )
    if type(node).__name__ == "FunctionCallNode" and (
        node.name in generator.structure_members
        and node.name not in generator.structure_methods
    ):
        return all(_is_repeatable(generator, value) for value in node.args or [])
    return generator.repeatable(node)


def _refuse(generator, node, reason):
    return generator.refuse_import(
        f"the Mojo array '{node.type_name}(...)' has no CrossGL form in the importer: {reason}",
        placeholder="0",
    )


def _elements(generator, node, braced):
    """The CrossGL text of each element of the array constructor ``node``; a refusal is a string."""
    _, size, positional, named = _constructed(node)
    if "fill" in named and not positional:
        value = named["fill"]
        if not _is_repeatable(generator, value) or _leaf_count(node) > (
            _WRITTEN_ELEMENTS
        ):
            return _refuse(
                generator, node, "a loop has to fill it, and it is inside an expression"
            )
        return [_element(generator, value, braced)] * size
    if named or len(positional) != size:
        return _refuse(
            generator, node, f"its arguments do not give each of the {size} elements"
        )
    return [_element(generator, value, braced) for value in positional]


def _element(generator, value, braced):
    if braced and _constructed(value) is not None:
        elements = _elements(generator, value, braced)
        return elements if isinstance(elements, str) else f"{{{', '.join(elements)}}}"
    return generator.generate_expression(value)


def array_value(generator, node):
    """The CrossGL value of the array constructor ``node`` inside an expression, or ``None`` for another node."""
    array = _constructed(node)
    if array is None:
        return None
    if set(array[3]) == {"copy"} and not array[2]:
        return generator.generate_expression(array[3]["copy"])
    elements = _elements(generator, node, braced=False)
    if isinstance(elements, str):
        return elements
    return f"{generator.map_type(node.type_name)}({', '.join(elements)})"


def _needs_loop(generator, node) -> bool:
    array = _constructed(node)
    if array is None or array[2] or "fill" not in array[3]:
        return False
    return _leaf_count(node) > _WRITTEN_ELEMENTS or not _is_repeatable(
        generator, array[3]["fill"]
    )


def array_declaration(generator, name, node):
    """The CrossGL declaration of ``var name = Array[T, N](...)``, or ``None`` for another value."""
    array = _constructed(node)
    if array is None:
        return None
    type_text = generator.map_type(node.type_name)
    unset = generator.compile_time_bool(array[3].get("uninitialized"), False)
    if unset or _needs_loop(generator, node):
        return f"{type_text} {name}"
    if set(array[3]) == {"copy"}:
        return f"{type_text} {name} = {generator.generate_expression(array[3]['copy'])}"
    elements = _elements(generator, node, braced=True)
    if isinstance(elements, str):
        return f"{type_text} {name}"
    return f"{type_text} {name} = {{{', '.join(elements)}}}"


def array_fill_statements(generator, target, node, indent, declared):
    """The statements that store the array constructor ``node`` in ``target``, or ``""`` where a declaration's list
    does. ``declared`` says that ``target`` is new, so that the elements cannot read it.
    """
    array = _constructed(node)
    if array is None or set(array[3]) - {"fill"}:
        return ""
    if declared and not _needs_loop(generator, node):
        return ""
    kept = []
    stores = _stores(generator, target, node, indent, declared, kept)
    if stores is None:
        reason = "the type of an element is not known"
        return f"{indent}{_refuse(generator, node, reason)};\n"
    return "".join(f"{indent}{line};\n" for line in kept) + stores


def _stores(generator, target, node, indent, declared, kept):
    """The statements that store ``node`` in ``target``. Each element that reads a variable the statements may
    change, or that has an effect, is evaluated once in front of them, in ``kept``."""
    array = _constructed(node)
    if array is None:
        text = generator.generate_expression(node)
        constant = isinstance(node, (str, int, float))
        if not constant and not (declared and _is_repeatable(generator, node)):
            kind = generator.declared_value_type(node)
            if not kind:
                return None
            name = generator.temporary_name("fill")
            kept.append(f"{kind} {name} = {text}")
            text = name
        return f"{indent}{target} = {text};\n"
    _, size, positional, named = array
    if "fill" not in named:
        if len(positional) != size:
            return None
        stores = [
            _stores(generator, f"{target}[{index}]", value, indent, declared, kept)
            for index, value in enumerate(positional)
        ]
        return None if None in stores else "".join(stores)
    index = generator.temporary_name("element")
    filled = _stores(
        generator,
        f"{target}[{index}]",
        named["fill"],
        f"{indent}    ",
        declared,
        kept,
    )
    if filled is None:
        return None
    return (
        f"{indent}for (int {index} = 0; {index} < {size}; {index}++) {{\n"
        f"{filled}{indent}}}\n"
    )


def _length(generator, call):
    """``len(values)`` of an array, whose size its type gives, or of a vector."""
    if len(call.arguments) != 1 or not generator.repeatable(call.arguments[0]):
        return None
    kind = generator.expression_type(call.arguments[0])
    if is_array_type_text(kind):
        return kind.partition("[")[2].partition("]")[0], "int"
    return None


ARRAY_RULES = {"len": _length}
