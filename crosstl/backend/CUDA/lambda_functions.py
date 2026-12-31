"""Lambda expressions in the device code of CUDA and HIP programs, as functions of the program.

A closure holds what its lambda captures ([expr.prim.lambda.capture]), and neither CrossGL nor most of its targets have
a value for one. :func:`lower_lambdas` therefore writes the body of each lambda as a function that takes the captured
variables as further parameters, and passes them in each call: ``auto scale = [=](float x) { return w * x; };
scale(y)`` becomes ``k_scale(y, w)``. A variable captured by reference that the body changes is a reference parameter,
and a copy that the closure keeps of a variable that changes later is a variable of its own.

A function template that takes a lambda gets a copy for it, without the parameter for the lambda and with those for
what it captures, as the instance for its closure type would be ([temp.deduct.call]).

A lambda that this does not follow keeps its form: one of host code, one that a structure or a function outside the
program takes, and one that captures ``this`` or something of an unknown type.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace

from ..common_ast import (
    AssignmentNode,
    BlockNode,
    FunctionCallNode,
    FunctionNode,
    MemberAccessNode,
    PostfixOpNode,
    RangeForNode,
    UnaryOpNode,
    VariableNode,
)
from . import type_spellings
from .array_extents import fold_integer_constant
from .function_templates import TemplateParameter, template_parameters
from .keyword_renames import source_identifier_names, unused_identifier_name
from .local_scopes import lvalue_roots, scoped_nodes
from .parameter_packs import takes_arguments
from .record_types import parameter_name, parameter_type, type_words, walk
from .reference_parameters import _STORAGE_QUALIFIERS

__all__ = ["lower_lambdas"]

_LISTS = ("functions", "kernels", "statements")
_MAX_COPIES = 256
# The fields of a node whose text is not the name of a variable.
_NO_NAMES = frozenset({"member", "op", "operator", "qualifiers"})


@dataclass(frozen=True)
class _Closure:
    """A lambda as the function ``name`` and the variables of its caller that it takes behind its own arguments."""

    name: str
    captured: tuple = ()  # (name in the caller, parameter type)
    explicit: (
        tuple
    ) = ()  # the template arguments that name the caller's own template parameters


@dataclass
class _Scope:
    function: object
    closures: dict = field(default_factory=dict)


def is_lambda(node):
    return (
        isinstance(node, FunctionCallNode)
        and node.name == "lambda"
        and getattr(node, "statements", None) is not None
    )


def _names(node):
    """Every name that ``node`` uses."""
    found = set()
    for item in walk(node):
        for key, value in vars(item).items():
            if key in _NO_NAMES:
                continue
            values = value if isinstance(value, (list, tuple)) else [value]
            found.update(text for text in values if isinstance(text, str))
    return found


def _only_called(name, node):
    """Whether ``node`` uses ``name`` as the function of a call and nowhere else."""
    for item in walk(node):
        for key, value in vars(item).items():
            if key in _NO_NAMES or (
                key == "name" and isinstance(item, FunctionCallNode)
            ):
                continue
            if name in (value if isinstance(value, (list, tuple)) else [value]):
                return False
    return True


def _free_names(statements, own):
    """The names that the ``statements`` of a lambda with the parameters ``own`` use and do not declare."""
    found = set()
    for item, names in scoped_nodes(statements, own, lambda node, _names: node):
        if isinstance(item, str):
            texts = [item]
        else:
            declares = isinstance(item, (VariableNode, RangeForNode))
            texts = [
                value
                for key, value in vars(item).items()
                if isinstance(value, str)
                and key not in _NO_NAMES
                and not (declares and key == "name")
            ]
        found.update(text for text in texts if text not in names)
    return found


def _writable_reference(vtype):
    """A callee can change a pointer through const T*&, even though it cannot write its pointee."""
    if "&" not in vtype:
        return False
    if "const" not in vtype:
        return True
    spelling = type_spellings.type_spelling(vtype)
    if spelling is None:
        return "const" not in vtype.split()
    return bool(spelling.reference) and "const" not in spelling.outer


def _changed(statements, functions):
    """The variables from outside of ``statements`` that these assign to, or give to something that may.

    An element of ``name`` is written ``name[]``.
    """
    found, references = set(), []

    def places(node, names):
        return {
            f"{names[name] if name in names else name}{access}"
            for name, access in lvalue_roots(node)
            if access != "*"
        }

    def bind(node, names):
        # No name of the program has a blank in it.
        made = f"{node.name} {len(references)}"
        bound, element = None, ""
        if "&" in str(node.vtype):
            if isinstance(node, RangeForNode):
                bound, element = node.iterable, "[]"
            else:
                bound = node.value
        references.append((made, places(bound, names), element))
        return made

    for item, names in scoped_nodes(statements, {}, bind):
        if isinstance(item, AssignmentNode):
            found |= places(item.left, names)
        elif isinstance(item, PostfixOpNode) or (
            isinstance(item, UnaryOpNode)
            and any(sign in str(item.op) for sign in ("&", "++", "--"))
        ):
            found |= places(item.operand, names)
        elif isinstance(item, FunctionCallNode):
            if isinstance(item.name, MemberAccessNode):
                found |= places(item.name.object, names)
            for index, argument in enumerate(item.args or []):
                for function in functions.get(str(item.name), ()):
                    parameters = function.params or []
                    vtype = (
                        parameter_type(parameters[index])
                        if index < len(parameters)
                        else ""
                    )
                    if _writable_reference(vtype):
                        found |= places(argument, names)
    # A change of a reference changes what it is bound to, which may be another reference.
    for name, roots, element in reversed(references):
        if not found.isdisjoint((name, f"{name}[]")):
            found |= {f"{root.removesuffix(element)}{element}" for root in roots}
    return found


class _Lambdas:
    def __init__(self, program, types):
        self.program, self.types = program, types
        self.taken = None
        self.copies = {}
        self.lists = [
            items
            for name in _LISTS
            for items in [getattr(program, name, None)]
            if items
        ]

    def run(self):
        waiting = [
            (items, item)
            for items in self.lists
            for item in items
            if isinstance(item, FunctionNode) and item.body
        ]
        waiting = [
            (items, item)
            for items, item in waiting
            if self.on_device(item) and any(map(is_lambda, walk(item.body)))
        ]
        for items, function in waiting:
            self.lower(items, function, {})

    @staticmethod
    def on_device(function):
        return type(function) is not FunctionNode or any(
            "device" in str(word).lower() or "global" in str(word).lower()
            for word in function.qualifiers or []
        )

    def unused(self, name):
        if self.taken is None:
            self.taken = set(source_identifier_names(self.program))
        if name in self.taken:
            name = unused_identifier_name(name, self.taken)
        self.taken.add(name)
        return name

    # Bodies ------------------------------------------------------------------------------------------------------
    def lower(self, items, function, closures):
        """Rewrite the lambdas of ``function``, an item of ``items``, where ``closures`` names those it takes."""
        scope = _Scope(function, dict(closures))
        self.items = items
        self.statements(function.body, scope)

    def statements(self, body, scope):
        """Take the declarations of lambdas out of the statement list ``body`` and rewrite what is left."""
        index = 0
        while index < len(body):
            node = body[index]
            if (
                isinstance(node, VariableNode)
                and is_lambda(node.value)
                and self.uses_are_followed(str(node.name), scope)
            ):
                made = self.closure(
                    node.value, scope, str(node.name), body[index + 1 :]
                )
                if made is not None:
                    closure, kept = made
                    scope.closures[str(node.name)] = closure
                    body[index : index + 1] = kept
                    index += len(kept)
                    self.types.forget(scope.function)
                    continue
            body[index] = self.expression(node, scope)
            index += 1

    def expression(self, node, scope):
        """``node`` with the lambdas in it, and the calls of the closures of ``scope``, rewritten."""
        if isinstance(node, tuple):
            return tuple(self.expression(item, scope) for item in node)
        if isinstance(node, list):
            self.statements(node, scope)
            return node
        if not hasattr(node, "__dict__") or is_lambda(node):
            return node
        for key, value in list(vars(node).items()):
            if isinstance(value, (list, tuple)) or hasattr(value, "__dict__"):
                setattr(node, key, self.expression(value, scope))
        if isinstance(node, FunctionCallNode):
            self.call(node, scope)
        return node

    def call(self, node, scope):
        if is_lambda(node.name):
            made = self.closure(node.name, scope, "call", [])
            if made is not None and not made[1]:
                self.enter(node, made[0])
            return
        if isinstance(node.name, str) and node.name in scope.closures:
            self.enter(node, scope.closures[node.name])
            return
        taken = [
            index
            for index, argument in enumerate(node.args or [])
            if is_lambda(argument)
            or (isinstance(argument, str) and argument in scope.closures)
        ]
        if taken:
            self.specialize(node, taken, scope)

    @staticmethod
    def enter(node, closure):
        node.name = closure.name
        if closure.explicit:
            node.name += f"<{', '.join(closure.explicit)}>"
        node.args = [*(node.args or []), *(name for name, _type in closure.captured)]

    def uses_are_followed(self, name, scope):
        """Whether every use of the closure ``name`` is a call, or an argument of a template of the program."""
        for item in walk(scope.function.body):
            if is_lambda(item) and not _only_called(name, item.statements):
                return False
            for key, value in vars(item).items():
                if key in _NO_NAMES:
                    continue
                values = value if isinstance(value, (list, tuple)) else [value]
                if name not in [text for text in values if isinstance(text, str)]:
                    continue
                if isinstance(item, FunctionCallNode) and key in ("name", "args"):
                    if key == "name" or self.template(item, values.index(name)):
                        continue
                elif key == "name" and isinstance(item, VariableNode):
                    continue
                return False
        return True

    # Closures ----------------------------------------------------------------------------------------------------
    def is_local_array(self, name, function):
        """Whether the array ``name`` is an object of ``function`` itself, not a parameter or shared memory."""
        declaration = self.types.declaration(name, function)
        if declaration is None or any(declaration is p for p in function.params or []):
            return False
        words = {str(item) for item in getattr(declaration, "qualifiers", None) or ()}
        words.update(str(declaration.vtype).split())
        return isinstance(declaration, VariableNode) and words.isdisjoint(
            _STORAGE_QUALIFIERS
        )

    def closure(self, node, scope, name, rest):
        """The closure for the lambda ``node`` and the copies it keeps, or ``None``."""
        function = scope.function
        captures = self.captures(node, function, self.inner_calls(node, scope))
        if captures is None:
            return None
        made_name = self.unused(f"{str(function.name).split('<')[0]}_{name}")
        body, kept, captured, constants = node.statements, [], [], []
        parameters = []
        changed = _changed(body, self.types.functions)
        later = _changed(rest, self.types.functions)
        later |= self.changed_by_closures(rest, scope)
        for item, by_reference, value in captures:
            vtype = self.types.type_of(item if value is None else value, function)
            if vtype is None or vtype == "auto":
                return None
            declaration = self.constant(item, function) if value is None else None
            if declaration is not None:
                constants.append(copy.deepcopy(declaration))
                continue
            plain, given = type_words(vtype), item
            # An element that a pointer leads to is no part of the pointer.
            names = {item} if "*" in vtype else {item, f"{item}[]"}
            head, bracket, extents = plain.partition("[")
            if bracket:
                if not by_reference or "[" in extents:
                    return None
                constant = "const " if "const" in vtype.split() else ""
                if self.is_local_array(item, function):
                    rest = f"&[{extents}"
                else:
                    # The body may change the pointer that an array parameter is.
                    rest = "*&" if item in changed else "*"
                vtype = f"{constant}{head.strip()} {rest}"
            elif by_reference:
                # Without a change in the body, the value at the call is what the reference would read.
                vtype = f"{plain} &" if names & changed else plain
            elif names & changed:
                return None  # a ``mutable`` lambda changes its own copy
            elif value is not None or names & later:
                given = self.unused(f"{made_name}_{item}")
                kept.append(VariableNode(plain, given, value or item))
                vtype = plain
            elif "*" not in vtype:
                vtype = plain
            captured.append((given, vtype))
            parameters.append((item, vtype))
        arguments = []
        templates = list(getattr(node, "template_parameters", None) or [])
        for item in node.args[:-1]:
            vtype = str(item.vtype)
            if not vtype:
                return None
            if "auto" in vtype.replace("&", " ").split():
                template = f"Arg{len(templates)}"
                templates.append(TemplateParameter("typename", template))
                vtype = vtype.replace("auto", template)
            arguments.append((str(item.name), vtype))
        inherited = [
            item for item in template_parameters(function) or [] if not item.pack
        ]
        if {item for item, _type in parameters} & {
            str(item.name) for item in body if isinstance(item, VariableNode)
        }:
            # A variable of the body hides a captured one with its name.
            body = [BlockNode(body)]
        made = FunctionNode(
            getattr(node, "return_type", None) or "auto",
            made_name,
            [self.parameter(*item) for item in (*arguments, *parameters)],
            [*constants, *body],
            ["__device__", "inline"],
        )
        made.template_parameters = [*inherited, *templates] or None
        self.add(function, made)
        # A lambda in the body of this one.
        self.lower(self.items, made, {})
        if made.return_type == "auto" and not made.template_parameters:
            made.return_type = self.types.returned_type(made) or "auto"
        return (
            _Closure(
                made_name, tuple(captured), tuple(item.name for item in inherited)
            ),
            kept,
        )

    @staticmethod
    def changed_by_closures(statements, scope):
        """The variables that the closures of ``scope`` change when ``statements`` call them or pass them on."""
        used = _names(statements) & set(scope.closures)
        return {
            name
            for closure in used
            for name, vtype in scope.closures[closure].captured
            if "&" in vtype
        }

    def add(self, function, made):
        """Put the function ``made`` in front of ``function``."""
        lists = self.lists
        items = next(
            (items for items in lists if any(item is function for item in items)),
            self.items,
        )
        functions = getattr(self.program, "functions", None)
        if functions is not None and items is not functions:
            functions.append(made)
        else:
            index = next(
                (index for index, item in enumerate(items) if item is function),
                len(items),
            )
            items.insert(index, made)
        self.types.functions.setdefault(str(made.name), []).append(made)

    def parameter(self, name, vtype):
        if hasattr(self.program, "kernels"):
            return VariableNode(vtype, name)
        return {"type": vtype, "name": name}  # the form of the HIP parser

    def inner_calls(self, node, scope):
        """Rewrite the calls of closures of ``scope`` in the lambda ``node``, and return what those take.

        A closure that captures another one holds what that one captured.
        """
        used = {
            str(item.name): item
            for item in walk(node.statements)
            if isinstance(item, FunctionCallNode) and str(item.name) in scope.closures
        }
        for item in list(walk(node.statements)) if used else ():
            if isinstance(item, FunctionCallNode) and str(item.name) in used:
                self.enter(item, scope.closures[str(item.name)])
        node.captures = [
            item
            for item in getattr(node, "captures", None) or []
            if item["text"].lstrip("&") not in scope.closures
        ]
        return {
            name: (name, "&" in vtype, None)
            for closure in used
            for name, vtype in scope.closures[closure].captured
        }

    def captures(self, node, function, found):
        """``(name, by reference, value)`` of each variable that ``node`` captures, or ``None``.

        ``found`` holds those that it captures for the closures it calls.
        """
        default = None
        for item in getattr(node, "captures", None) or []:
            text = item["text"]
            if text in ("=", "&"):
                default = text
            elif item.get("value") is not None:
                if text.startswith("&"):
                    return None
                found[text] = (text, False, item["value"])
            elif "this" in text or "..." in text:
                return None
            else:
                found[text.lstrip("&")] = (
                    text.lstrip("&"),
                    text.startswith("&"),
                    None,
                )
        if default is None:
            return list(found.values())
        own = {parameter_name(item): item for item in node.args[:-1]}
        for name in sorted(_free_names(node.statements, own) - set(found)):
            if self.types.declared_type(name, function) is not None:
                found[name] = (name, default == "&", None)
        return list(found.values())

    @staticmethod
    def constant(name, function):
        """The declaration of the constant ``name`` of ``function``, which a lambda reads without capturing it."""
        for item in walk(function.body):
            if (
                isinstance(item, VariableNode)
                and str(item.name) == name
                and {"const", "constexpr"}
                & {*(item.qualifiers or []), *str(item.vtype).split()}
                and isinstance(item.value, str)
                and fold_integer_constant(item.value, None) is not None
            ):
                return item
        return None

    # Templates that take a closure ---------------------------------------------------------------------------------
    def template(self, node, index):
        """The function of the program that the call ``node`` gives a closure as argument ``index``, or ``None``."""
        found = [
            item
            for item in self.types.functions.get(str(node.name), ())
            if item.body
            and takes_arguments(item, len(node.args or []))
            and index < len(item.params)
        ]
        if len(found) != 1:
            return None
        words = type_words(parameter_type(found[0].params[index]))
        names = [
            item.name
            for item in template_parameters(found[0]) or []
            if item.is_type and not item.pack
        ]
        return found[0] if words in names else None

    def specialize(self, node, taken, scope):
        """Call the copy of a template for the closures that the call ``node`` gives it."""
        template = self.template(node, taken[0])
        if template is None or any(
            self.template(node, index) is not template for index in taken
        ):
            return
        closures = {}
        for index in taken:
            argument = node.args[index]
            if isinstance(argument, str):
                closures[index] = scope.closures[argument]
                continue
            made = self.closure(argument, scope, str(template.name), [])
            if made is None or made[1]:
                return
            closures[index] = made[0]
        captured = [
            (index, *item) for index in taken for item in closures[index].captured
        ]
        key = (
            id(template),
            tuple((index, closures[index].name) for index in taken),
        )
        if key not in self.copies:
            if len(self.copies) >= _MAX_COPIES:
                return
            self.copies[key] = self.copy(template, closures, captured, scope)
        node.name = self.copies[key]
        explicit = closures[taken[0]].explicit
        if explicit:
            node.name += f"<{', '.join(explicit)}>"
        node.args = [
            *(item for index, item in enumerate(node.args) if index not in closures),
            *(name for _index, name, _type in captured),
        ]

    def copy(self, template, closures, captured, scope):
        made = copy.deepcopy(template)
        made.name = self.unused(
            "_".join(
                [str(template.name), *(closures[index].name for index in closures)]
            )
        )
        dropped = {
            type_words(parameter_type(template.params[index])) for index in closures
        }
        inherited = [
            item
            for item in template_parameters(scope.function) or []
            if closures[next(iter(closures))].explicit and not item.pack
        ]
        made.template_parameters = [
            *inherited,
            *(item for item in template_parameters(made) if item.name not in dropped),
        ] or None
        inside, parameters = {}, []
        own = _names(made.body) | {parameter_name(item) for item in made.params}
        for index, closure in closures.items():
            names = []
            for name, vtype in closure.captured:
                given = f"{name}_"
                while given in own:
                    given += "_"
                own.add(given)
                names.append((given, vtype))
                parameters.append(self.parameter(given, vtype))
            inside[parameter_name(template.params[index])] = replace(
                closure, captured=tuple(names)
            )
        made.params = [
            *(item for index, item in enumerate(made.params) if index not in closures),
            *parameters,
        ]
        made.qualifiers = [*(made.qualifiers or []), "inline"]
        self.add(template, made)
        self.lower(self.items, made, inside)
        return made.name


def lower_lambdas(program, types):
    """Write the lambdas of the device code of ``program`` as functions; ``types`` is a ``TypeReader`` for it."""
    _Lambdas(program, types).run()
