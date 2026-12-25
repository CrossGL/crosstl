"""Values of generic interfaces, such as ``IValue<float> v = a;``: each interface with its arguments becomes one.

:func:`name_interface_copies` declares ``IValue_float``, a copy of ``IValue<T>`` in which ``T`` is ``float``, for each
argument list that a variable, a parameter or a result names, and gives those the copy's name. From there on the value
is one of a plain interface (:mod:`.slang_interface_values`). The copy conforms to ``IValue<float>`` itself, and
``ast.interface_copies`` finds it by that spelling, which copies of generic structures have.
"""

from __future__ import annotations

import copy
import re

from .slang_object_nodes import (
    Substitution,
    generic_parameters_of,
    map_texts,
    nodes_below,
    texts,
)
from .slang_type_names import split_arguments, type_identifier

__all__ = ["interface_spelling", "name_interface_copies"]


def interface_spelling(name):
    """``name`` without spaces, the key of ``ast.interface_copies``."""
    return re.sub(r"\s+", "", str(name))


def name_interface_copies(ast) -> None:
    """Declare the copies of generic interfaces whose values ``ast`` uses, in place."""
    ast.interface_copies = {}
    generic = {
        item.name: item
        for item in getattr(ast, "interfaces", None) or []
        if getattr(item, "generic_parameters", None)
    }
    if not generic:
        return
    parameters = {
        item.name
        for node in nodes_below(list(vars(ast).values()))
        if getattr(node, "generic_parameters", None)
        for item in generic_parameters_of(node)
    }
    named = re.compile(rf"(?<![\w.:])({'|'.join(map(re.escape, generic))})\s*<")
    declared = [
        getattr(node, field)
        for node in nodes_below(list(vars(ast).values()))
        for field in ("vtype", "return_type")
        if isinstance(getattr(node, field, None), str)
    ]
    taken = set(texts([vars(ast)], set()))

    def copy_of(name, arguments):
        interface = generic[name]
        own = [item.name for item in generic_parameters_of(interface)]
        words = set(re.findall(r"[A-Za-z_]\w*", " ".join(arguments)))
        if len(own) != len(arguments) or words & parameters:
            return None
        key = interface_spelling(f"{name}<{','.join(arguments)}>")
        if key not in ast.interface_copies:
            made_name = type_identifier(name, arguments)
            while made_name in taken:
                made_name += "_"
            taken.add(made_name)
            ast.interface_copies[key] = made_name
            made = Substitution(dict(zip(own, arguments))).apply(
                copy.deepcopy(interface)
            )
            made.name, made.generic_parameters = made_name, None
            ast.interfaces.append(made)
        return ast.interface_copies[key]

    def replaced(text):
        """``text`` with the names of the copies in place of the interfaces it spells with arguments."""
        found = named.search(text)
        if found is None:
            return text
        depth = 0
        for end in range(found.end() - 1, len(text)):
            depth += (text[end] == "<") - (text[end] == ">")
            if depth == 0:
                break
        inner = text[found.end() : end]
        name = copy_of(found[1], split_arguments(inner))
        rest = replaced(text[end + 1 :])
        if name is None:
            return f"{text[: found.end()]}{replaced(inner)}>{rest}"
        return f"{text[: found.start()]}{name}{rest}"

    for text in declared:
        replaced(text)
    if not ast.interface_copies:
        return
    map_texts([ast], replaced, set())
    declared_interfaces = {item.name: item for item in ast.interfaces}
    for spelling, name in ast.interface_copies.items():
        # ``T : IValue<U>`` accepts a structure that conforms to the copy, and finds ``U``.
        interface = declared_interfaces[name]
        bases = getattr(interface, "conformances", None) or []
        interface.conformances = [*bases, spelling]
