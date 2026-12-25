"""Types that belong to a Slang structure: ``This``, its ``typealias`` members, and structures and enumerations in it.

CrossGL declares types at module level. :func:`lift_member_types` writes ``This`` as the structure's name and a member
alias as the type it stands for, in the structure and as ``S.Element`` outside it, and moves ``struct Node`` of ``S``
out as ``S_Node``. An associated type of an interface, ``T.Element``, gets its type when a copy is made for ``T``
(:meth:`.slang_generic_copies.GenericCopies.lower_type`).
"""

from __future__ import annotations

import re

from .slang_object_nodes import map_texts, nodes_below, texts
from .slang_type_names import substitute
from .SlangAst import EnumNode, MemberAccessNode, StructNode, TypedefNode, VariableNode

__all__ = ["alias_target", "lift_member_types", "member_aliases"]


def member_aliases(struct) -> dict:
    """The names of the type aliases ``struct`` declares, with the types they stand for."""
    found = {}
    for item in getattr(struct, "typedefs", None) or []:
        name = item.new_type if item.new_type != item.name else item.name
        if "<" not in str(name) and not getattr(item, "generic_parameters", None):
            found[str(name)] = item.original_type
    return found


def alias_target(struct, name):
    """The type ``name`` stands for as a member of ``struct``, or ``None``."""
    return member_aliases(struct).get(name)


def _replace(node, values):
    if values:
        word = re.compile(
            r"(?<![\w.:\"])(" + "|".join(map(re.escape, values)) + r")(?!\w)"
        )
        map_texts(
            node,
            lambda text: word.sub(lambda match: values[match[1]], text),
            set(),
        )


def _without_member_names(ast):
    """The declarations of a module whose texts can name a type."""
    return [
        getattr(ast, field, None) or []
        for field in (
            "structs",
            "functions",
            "global_vars",
            "cbuffers",
            "typedefs",
            "exports",
            "extensions",
            "interfaces",
        )
    ]


def lift_member_types(ast) -> None:
    """Rewrite the member types of the structures of ``ast`` in place."""
    parts = _without_member_names(ast)
    structs = [node for node in nodes_below(parts) if isinstance(node, StructNode)]
    unique = list({id(struct): struct for struct in structs}.values())
    outside = {}
    lifted = []
    taken = set()
    for struct in unique:
        nested = [
            item
            for field in ("structs", "enums")
            for item in getattr(struct, field, None) or []
        ]
        generic = getattr(struct, "generic_parameters", None)
        inside = {}
        if nested and not generic and struct in ast.structs:
            taken = taken or set(texts(parts, set()))
            for item in nested:
                name = f"{struct.name}_{item.name}"
                while name in taken:
                    name += "_"
                taken.add(name)
                inside[str(item.name)] = name
                outside[struct.name, str(item.name)] = name
                lifted.append((struct, item, str(item.name), name))
        aliases = member_aliases(struct)
        for name in aliases:
            target = str(aliases[name])
            for _ in aliases:
                target = substitute(target, {**aliases, **inside})
            inside[name] = target
            if not generic:
                outside[struct.name, name] = target
        if any("This" in str(text) for text in texts(struct, set())):
            inside["This"] = struct.name
        if inside:
            kept, struct.typedefs = struct.typedefs, []
            _replace(struct, inside)
            struct.typedefs = kept
            for item in kept or []:
                name = item.new_type if item.new_type != item.name else item.name
                if str(name) in inside:
                    item.original_type = inside[str(name)]
    for struct, item, short, name in lifted:
        # What a copy for ``T`` and an interface's own methods find the type by.
        struct.typedefs.append(TypedefNode(name, short))
        if isinstance(item, EnumNode):
            struct.enums.remove(item)
            ast.enums.append(item)
        else:
            struct.structs.remove(item)
            ast.structs.insert(ast.structs.index(struct), item)
    if outside:
        _name_from_outside(parts, outside)


def _name_from_outside(parts, outside):
    """Write ``S.Element`` and ``S::Element`` as the types they name."""
    path = re.compile(
        r"(?<![\w.:])("
        + "|".join(re.escape(owner) for owner in {owner for owner, _ in outside})
        + r")\s*(?:\.|::)\s*(\w+)"
    )

    def written(text):
        while True:
            made = path.sub(
                lambda match: outside.get((match[1], match[2]), match[0]), text
            )
            if made == text:
                return made
            text = made

    map_texts(parts, written, set())
    for node in nodes_below(parts):
        for field, value in list(vars(node).items()):
            if (
                isinstance(value, MemberAccessNode)
                and isinstance(value.object, VariableNode)
                and (value.object.name, value.member) in outside
            ):
                setattr(
                    node,
                    field,
                    VariableNode("", outside[value.object.name, value.member]),
                )
