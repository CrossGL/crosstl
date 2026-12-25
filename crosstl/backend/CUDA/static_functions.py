"""Static member functions of CUDA and HIP structures.

``static float area(float r)`` in a structure ``S`` takes no object, so it is a function of the program that is named
through the structure ([class.static.mfct]). :func:`hoist_static_functions` declares it as ``S_area`` and names it
where the program calls ``S::area(r)``, ``s.area(r)``, or ``area(r)`` in a member function of ``S`` or of a structure
derived from it.
"""

from __future__ import annotations

import re

from ..common_ast import FunctionCallNode, FunctionNode, MemberAccessNode, StructNode
from .function_templates import template_parameters
from .keyword_renames import source_identifier_names
from .record_types import base_names, walk

__all__ = [
    "hoist_static_functions",
    "hoist_static_functions_of_statements",
    "is_static_function",
]

_FUNCTION_FIELDS = (
    "members",
    "methods",
    "static_methods",
    "constructors",
    "conversions",
    "friends",
)
_QUALIFIED = re.compile(r"(?:::)?(?:\w+::)*?(?P<owner>\w+)::(?P<name>\w+)")


def is_static_function(item) -> bool:
    """Whether ``item`` is a static member function with a body that is no template."""
    return (
        isinstance(item, FunctionNode)
        and item.body is not None
        and not template_parameters(item)
        and "static" in (getattr(item, "qualifiers", None) or [])
    )


def hoist_static_functions(program, builtin=()) -> None:
    """Declare the static member functions of the structures of a CUDA ``program`` as functions of the program."""
    structs = [item for item in program.structs if str(item.name) not in builtin]
    program.functions[:0] = [function for _, function in _hoist(program, structs)]


def hoist_static_functions_of_statements(program) -> None:
    """:func:`hoist_static_functions` for a HIP program, which keeps its declarations in one list."""
    statements = program.statements
    structs = [item for item in statements if isinstance(item, StructNode)]
    made = {}
    for struct, function in _hoist(program, structs):
        made.setdefault(id(struct), []).append(function)
    if made:
        statements[:] = [
            part for item in statements for part in [item, *made.get(id(item), ())]
        ]


def _functions(struct):
    return [
        item
        for field in _FUNCTION_FIELDS
        for item in getattr(struct, field, None) or []
        if isinstance(item, FunctionNode)
    ]


def _hoist(program, structs):
    """Take the static member functions out of ``structs`` and name them in their calls; ``(struct, function)``."""
    own = {id(struct): _functions(struct) for struct in structs}
    if not any(is_static_function(item) for items in own.values() for item in items):
        return []
    taken = set(source_identifier_names(program))
    names, hoisted = {}, []
    for struct in structs:
        known = names.setdefault(str(struct.name), {})
        for base in base_names(struct):
            known.update(names.get(base, {}))
        for item in own[id(struct)]:
            # A member function hides the one of the base structure with its name.
            known.pop(str(item.name), None)
        made = {}
        for item in own[id(struct)]:
            if not is_static_function(item):
                continue
            name = str(item.name)
            if name not in made:
                spelled = f"{struct.name}_{name}"
                while spelled in taken:
                    spelled += "_"
                taken.add(spelled)
                made[name] = spelled
            hoisted.append((struct, item))
        known.update(made)
        for field in _FUNCTION_FIELDS:
            items = getattr(struct, field, None)
            if items:
                setattr(struct, field, [i for i in items if not is_static_function(i)])
    instance_members = {
        str(getattr(item, "name", ""))
        for struct in structs
        for field in _FUNCTION_FIELDS
        for item in getattr(struct, field, None) or []
    }
    selected = {}
    for known in names.values():
        for name, spelled in known.items():
            selected.setdefault(name, set()).add(spelled)
    selected = {
        name: spelled.pop()
        for name, spelled in selected.items()
        if len(spelled) == 1 and name not in instance_members
    }
    for struct in structs:
        for function in own[id(struct)]:
            _name_calls(function, names[str(struct.name)], names, selected)
    _name_calls(program, {}, names, selected)
    for struct, function in hoisted:
        function.name = names[str(struct.name)][str(function.name)]
        function.struct_method_owner = None
        # Like an instance of a template, it is emitted only where the unit uses it.
        function.qualifiers = [
            *(item for item in function.qualifiers if item != "static"),
            "inline",
        ]
    return hoisted


def _name_calls(node, bare, names, selected):
    for call in walk(node):
        if not isinstance(call, FunctionCallNode):
            continue
        name = call.name
        if isinstance(name, MemberAccessNode):
            call.name = selected.get(str(name.member), name)
        elif isinstance(name, str) and "::" in name:
            match = _QUALIFIED.fullmatch(name)
            if match is not None:
                call.name = names.get(match["owner"], {}).get(match["name"], name)
        elif isinstance(name, str):
            if name in bare:
                call.name = bare[name]
