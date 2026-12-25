"""Workgroup memory that a rust-gpu entry point passes to its helper functions.

rust-gpu declares workgroup memory as an entry point's parameter, ``#[spirv(workgroup)] tile: &mut [u32; 8]``, and a
helper function takes a reference to it, so it reads and writes the memory every invocation of the workgroup shares.
A CrossGL ``inout`` parameter is a copy, which hides the other invocations' writes. The importer therefore declares
such memory in the program, ``groupshared uint tile[8];``, and writes one copy of the helper for each set of workgroup
variables its calls pass: the copy names the variables instead of taking them. A helper that passes its reference on
gets copies of the functions it calls in the same way.

:func:`place_workgroup_helpers` rewrites the syntax tree before anything reads its functions. A call it cannot follow,
of a generic function or a method, or one that passes the memory twice, is left as it is and refused when it is
written.
"""

from __future__ import annotations

import copy
import re

from .RustAst import (
    ASTNode,
    AttributeNode,
    DereferenceNode,
    FunctionCallNode,
    ReferenceNode,
    VariableNode,
)

__all__ = ["PROGRAM_WORKGROUP", "RustWorkgroupHelperMixin", "place_workgroup_helpers"]

# The attribute argument that marks a parameter as workgroup memory the program declares.
PROGRAM_WORKGROUP = "crossgl_program_workgroup"
_WORD = re.compile(r"[A-Za-z_]\w*")
# Fields whose text names a member, a type or an attribute, not a variable.
_NOT_VARIABLES = frozenset({"member", "vtype", "return_type", "attributes"})


def _workgroup_parameter(parameter):
    return any(
        isinstance(attribute, AttributeNode)
        and attribute.name == "spirv"
        and "workgroup" in [str(argument) for argument in attribute.args]
        for attribute in parameter.attributes or []
    )


def _texts(value):
    """Every text below ``value`` that may name a variable."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, (list, tuple)):
        for element in value:
            yield from _texts(element)
    elif isinstance(value, ASTNode):
        for field, child in vars(value).items():
            if field not in _NOT_VARIABLES:
                yield from _texts(child)


def _calls(value):
    if isinstance(value, (list, tuple)):
        for element in value:
            yield from _calls(element)
    elif isinstance(value, ASTNode):
        if isinstance(value, FunctionCallNode):
            yield value
        for child in vars(value).values():
            yield from _calls(child)


def _renamed(value, names):
    if isinstance(value, str):
        return names[value] if value in names else value
    if isinstance(value, list):
        return [_renamed(element, names) for element in value]
    if isinstance(value, tuple):
        return tuple(_renamed(element, names) for element in value)
    if isinstance(value, ASTNode):
        for field, child in list(vars(value).items()):
            if field not in _NOT_VARIABLES:
                setattr(value, field, _renamed(child, names))
    return value


def _passed_name(argument):
    """The variable an argument ``tile``, ``&mut *tile`` or ``&tile`` names, else ``None``."""
    while isinstance(argument, (ReferenceNode, DereferenceNode)):
        argument = argument.expression
    name = argument.name if isinstance(argument, VariableNode) else argument
    return name if isinstance(name, str) else None


def _names_only_variables(function, names):
    """Whether every use of ``names`` in ``function`` is a plain variable that no local declaration hides."""
    for text in _texts(function.body):
        if text not in names and names & set(_WORD.findall(text)):
            return False
    return not names & _declared(function.body)


def _declared(value):
    """The names that the patterns of ``let``, ``for``, ``match`` and closures below ``value`` may declare."""
    declared = set()
    if isinstance(value, (list, tuple)):
        for element in value:
            declared |= _declared(element)
    elif isinstance(value, ASTNode):
        kind = type(value).__name__
        for field, child in vars(value).items():
            if (
                field in ("pattern", "patterns", "params")
                or (kind == "LetNode" and field == "name")
                or (kind == "VariableNode" and field == "name" and value.vtype)
            ):
                declared |= {w for text in _texts(child) for w in _WORD.findall(text)}
            declared |= _declared(child)
    return declared


class _Placement:
    def __init__(self, ast):
        self.ast = ast
        self.functions = {function.name: function for function in ast.functions}
        self.words = {
            word
            for text in _texts([*ast.functions, *ast.impl_blocks, *ast.structs])
            for word in _WORD.findall(text)
        } | {_WORD.findall(name)[-1] for name in self.functions if name}
        self.copies = {}
        self.added = []

    def helper(self, call, visible):
        """``(function, {parameter index: variable})`` of a call that passes workgroup memory, else ``None``."""
        function = self.functions.get(call.name) if isinstance(call.name, str) else None
        if (
            function is None
            or function.generics
            or len(call.args) != len(function.params)
        ):
            return None
        passed = {
            index: _passed_name(argument)
            for index, argument in enumerate(call.args)
            if _passed_name(argument) in visible
        }
        if not passed or len(set(passed.values())) != len(passed):
            return None
        bound = {function.params[index].name for index in passed}
        if any(
            not str(function.params[index].vtype or "").startswith("&")
            for index in passed
        ) or not _names_only_variables(function, bound):
            return None
        return function, passed

    def reached(self, function, visible):
        """The variables among ``visible`` that ``function`` passes to a helper."""
        reached = set()
        for call in _calls(function.body):
            found = self.helper(call, visible)
            if found is not None:
                reached |= set(found[1].values())
        return reached

    def unique(self, name):
        if name not in self.words:
            self.words.add(name)
            return name
        number = 2
        while f"{name}{number}" in self.words:
            number += 1
        self.words.add(f"{name}{number}")
        return f"{name}{number}"

    def place_entry(self, entry):
        shared = {p.name: p for p in entry.params if _workgroup_parameter(p)}
        if not shared or not _names_only_variables(entry, set(shared)):
            return
        reached = self.reached(entry, shared)
        if not reached:
            return
        names = {name: self.unique(f"{name}_memory") for name in sorted(reached)}
        for name in reached:
            shared[name].name = names[name]
            shared[name].attributes = [_marked()]
        entry.body = _renamed(entry.body, names)
        self.rewrite_calls(entry, {names[name]: shared[name] for name in reached})

    def rewrite_calls(self, function, variables):
        for call in list(_calls(function.body)):
            found = self.helper(call, variables)
            if found is None:
                continue
            helper, passed = found
            call.name = self.copy_for(helper, passed, variables)
            call.args = [
                argument
                for index, argument in enumerate(call.args)
                if index not in passed
            ]

    def copy_for(self, helper, passed, variables):
        key = (helper.name, tuple(sorted(passed.items())))
        if key in self.copies:
            return self.copies[key]
        clone = copy.deepcopy(helper)
        suffix = "_".join(passed[index] for index in sorted(passed))
        clone.name = self.unique(f"{helper.name.replace('::', '_')}_{suffix}")
        self.copies[key] = clone.name
        clone.body = _renamed(
            clone.body,
            {clone.params[index].name: name for index, name in passed.items()},
        )
        kept = [p for index, p in enumerate(clone.params) if index not in passed]
        memory = {}
        for name in sorted(passed.values()):
            memory[name] = copy.deepcopy(variables[name])
        clone.params = [*kept, *memory.values()]
        self.added.append((helper, clone))
        self.rewrite_calls(clone, memory)
        return clone.name


def _marked():
    return AttributeNode("spirv", [PROGRAM_WORKGROUP])


def _uncalled(functions, copied):
    """The functions named in ``copied`` that only one another call."""
    removed = set()
    while True:
        called = {
            call.name
            for function in functions
            if function.name not in removed
            for call in _calls(function.body)
            if isinstance(call.name, str)
        }
        left = copied - called
        if left == removed:
            return removed
        removed = left


def place_workgroup_helpers(ast, is_entry):
    """Give the helpers that take workgroup memory of ``ast``'s entry points a copy that names it."""
    placement = _Placement(ast)
    for function in list(ast.functions):
        if is_entry(function):
            placement.place_entry(function)
    if not placement.added:
        return
    replaced = _uncalled(
        [*ast.functions, *(clone for _helper, clone in placement.added)],
        {helper.name for helper, _clone in placement.added},
    )
    functions = []
    for function in ast.functions:
        functions += [clone for helper, clone in placement.added if helper is function]
        if function.name not in replaced:
            functions.append(function)
    ast.functions = functions


class RustWorkgroupHelperMixin:
    """Declares the workgroup memory that entry points and helper functions share."""

    def start_program_workgroup(self):
        self.program_workgroup = {}

    def declare_program_workgroup(self, param, param_type, name):
        """The CrossGL name of the workgroup memory ``param`` stands for, else ``None`` for any other parameter."""
        if PROGRAM_WORKGROUP not in self.spirv_attribute_args(param):
            return None
        declared = self.program_workgroup.get(param.name)
        if declared is None:
            declarator = self.format_typed_declarator(param_type, name)
            declared = self.program_workgroup[param.name] = (
                name,
                f"    groupshared {declarator};\n",
            )
        return declared[0]

    def program_workgroup_declarations(self):
        return "".join(text for _name, text in self.program_workgroup.values())
