"""The provided items of a trait, as items of each type that implements the trait.

A method with a body in ``trait T`` is one of every type whose ``impl T for S`` does not write it, and so is a constant
with a value (The Rust Reference, "Traits", "Trait Implementations"). The converter reads the methods of ``impl``
blocks, so :func:`provide_trait_items` copies the missing ones there. ``Self`` and the methods they call are then those
of the type. An ``impl`` of a trait with parameters takes the types that it gives them.
"""

from __future__ import annotations

import copy
import re

__all__ = ["provide_trait_items"]

_WORD = re.compile(r"[A-Za-z_]\w*")


def _name(path):
    return re.split(r"<", str(path), maxsplit=1)[0].strip().rsplit("::", 1)[-1]


def _arguments(path):
    """The type arguments of ``Trait<A, B>``."""
    text = str(path)
    if "<" not in text:
        return []
    text, depth, parts = text[text.index("<") + 1 : text.rindex(">")], 0, [""]
    for character in text:
        depth += (character in "<([") - (character in ">)]")
        if character == "," and depth == 0:
            parts.append("")
        else:
            parts[-1] += character
    return [part.strip() for part in parts if part.strip()]


def _with_types(node, types):
    """``node`` with the names in ``types`` replaced in every text it holds."""
    if isinstance(node, str):
        return _WORD.sub(
            lambda match: types[match[0]] if match[0] in types else match[0], node
        )
    if isinstance(node, list):
        return [_with_types(part, types) for part in node]
    if isinstance(node, tuple):
        return tuple(_with_types(part, types) for part in node)
    if hasattr(node, "__dict__"):
        for key, value in vars(node).items():
            setattr(node, key, _with_types(value, types))
    return node


def _parameter_name(generic):
    return re.split(r"[:=\s]", str(getattr(generic, "name", generic)).strip())[0]


def provide_trait_items(program) -> None:
    """Give each ``impl Trait for Type`` of ``program`` the items that only the trait writes."""
    traits = {trait.name: trait for trait in getattr(program, "traits", None) or []}
    if not traits:
        return
    for block in getattr(program, "impl_blocks", None) or []:
        trait = traits.get(_name(block.trait_name)) if block.trait_name else None
        if trait is None or block.is_negative:
            continue
        parameters = [_parameter_name(generic) for generic in trait.generics]
        types = dict(zip(parameters, _arguments(block.trait_name)))
        types = {name: value for name, value in types.items() if name != value}
        written = {method.name for method in block.methods}
        for method in trait.methods:
            if method.body and method.name not in written:
                provided = copy.deepcopy(method)
                block.methods.append(
                    _with_types(provided, types) if types else provided
                )
        constants = {constant.name for constant in block.associated_consts}
        for constant in trait.associated_consts:
            if (
                getattr(constant, "value", None) is not None
                and constant.name not in constants
            ):
                block.associated_consts.append(copy.deepcopy(constant))
