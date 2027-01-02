"""Functions passed to function pointer parameters.

::

    template <typename T> T combine(T a, T b) { return max(a, b); }
    template <typename T> T apply(T a, T (*op)(T, T)) { return op(a, T(2)); }

    y = apply(x, combine<float>);

CrossGL, like most targets, has no function pointers, but the pointer names one function at every call. Each function with
such a parameter is copied for each function passed to it: ``apply_combine_float(a)`` has no ``op`` and calls
``combine_float`` where ``apply`` calls through the pointer. A copy that passes its own parameter on is resolved the same
way. Both importer stages take part: ``names_function_argument`` finds the function templates a call passes, so that they
are instantiated, and ``bind_function_arguments`` makes the copies in the parsed program.

A call that passes anything else than the name of one function of the source (a value chosen at run time, a library
function, an overloaded name) and a function that uses the pointer other than to call it or pass it on are refused.
"""

from __future__ import annotations

import re
from copy import deepcopy
from functools import lru_cache
from typing import Any

from ..import_refusals import MetalImportRefused
from .external_functions import iterate_nodes
from .MetalAst import CallNode, FunctionCallNode, UnaryOpNode, VariableNode
from .name_patterns import USING_PREFIX
from .template_function_parameters import template_function_pointer_parameter

__all__ = [
    "bind_function_arguments",
    "undeduced_argument_positions",
    "names_function_argument",
    "static_member_function_argument",
]


def names_function_argument(code: str, start: int, end: int) -> bool:
    """Whether the template-id at ``code[start:end]`` is a whole call argument, ``combine<T>`` in ``apply(x, combine<T>)``."""

    if code[end : end + 1] not in {",", ")"}:
        return False
    # In a large library the name can be near the end of the file.
    # Strip nearby whitespace in chunks so each check need only copy
    # a bounded slice when the separator is close.
    if start > len(code):
        start = len(code)
    while start > 1024:
        before = code[start - 1024 : start].rstrip()
        if before:
            return before[-1] in "(,&"
        start -= 1024
    return code[:start].rstrip()[-1:] in {"(", ",", "&"}


@lru_cache(maxsize=8)
def _member_type_aliases(code: str) -> frozenset[str]:
    """The alias templates of ``code`` that name a member type, ``using value_t = typename value<T>::type;``."""

    return frozenset(
        re.findall(
            rf"{USING_PREFIX}\s+(\w+)\s*=\s*typename\b[^;]*>\s*::\s*\w+\s*;", code
        )
    )


# Start once per qualified name and capture its last identifier. Trying each suffix of
# a long name as both a qualifier and an identifier makes a failed search expensive.
_TEMPLATE_NAME = re.compile(r"(?<![\w:])(?:[\w:]*:)?(\w+)\s*<")


def _without_member_types(preprocessor: Any, code: str, parameter: str) -> str:
    """``parameter`` without the types that are members of a template's instance."""

    if "<" not in parameter:
        return parameter
    aliases = _member_type_aliases(code)
    for match in reversed(list(_TEMPLATE_NAME.finditer(parameter))):
        close = preprocessor._find_matching_angle(parameter, match.end() - 1)
        if close is None:
            continue
        member = re.match(r"\s*::\s*\w+", parameter[close + 1 :])
        if member is not None:
            close += member.end()
        elif match.group(1) not in aliases:
            continue
        parameter = parameter[: match.start()] + parameter[close + 1 :]
    return parameter


def undeduced_argument_positions(
    preprocessor: Any, templates: list[Any], call: Any, code: str
) -> set[int]:
    """The arguments of ``call`` that need no type to select one of ``templates`` and deduce its template arguments.

    These are functions, for a parameter that is a function pointer in every template that can take the arguments, and
    ``{x, y}``, which deduces nothing ([temp.deduct.call]/1), when only one template can take them. Such a template needs
    no type either for a parameter whose own type names none of the template's parameters, or only the first ones, whose
    template arguments the call spells: ``get<Zeros, float>(data, x)`` for ``device const T* data``. A member type, as in
    ``typename AtomicType<T>::type* sums``, deduces nothing either ([temp.deduct.type]/5).
    """

    arguments = call.arguments
    written = len(call.template_arguments or ())
    argument_count = len(arguments)
    accepting = 0

    positions: set[int] | None = None
    concrete: set[int] = set()
    for template in templates:
        text = preprocessor._template_function_parameter_text(template) or ""
        if not preprocessor._callable_accepts_argument_count(text, argument_count):
            continue
        parameters = [
            parameter
            for parameter in preprocessor._split_top_level_commas(text)
            if parameter.strip()
        ]
        accepting += 1
        spelled = 0 if template.variadic_template_parameters else written
        dependent = set(template.template_parameters[spelled:])
        concrete = {
            index
            for index, parameter in enumerate(parameters)
            if "..." not in parameter
            and dependent.isdisjoint(
                re.findall(
                    r"[A-Za-z_]\w*",
                    _without_member_types(preprocessor, code, parameter),
                )
            )
        }
        found = {
            index
            for index, parameter in enumerate(parameters)
            if template_function_pointer_parameter(parameter) is not None
        }
        positions = found if positions is None else positions & found
    if accepting != 1:
        return positions or set()
    return positions | {
        index
        for index, argument in enumerate(arguments)
        if argument.lstrip().startswith("{") or index in concrete
    }


# Match on the original source. Copying its whole suffix for each qualified
# name makes a sequence of static member lookups quadratic in file length.
_GAP = re.compile(r"\s*")


def static_member_function_argument(
    preprocessor: Any,
    code: str,
    name_span: tuple[int, int],
    struct: Any,
    member: str,
    template_overloads: list[Any],
    **materialization: Any,
) -> tuple[int, str] | None:
    """The end and the free function name of the static member function that a call passes, or None.

    ``Ops::largest<T>`` in ``apply(x, Ops::largest<float>)`` has the template arguments it is written with: a call through the
    pointer deduces none, so all of them must be there.
    """

    start, end = name_span
    arguments = None
    following = _GAP.match(code, end if end >= 0 else len(code) + end).end()
    if code[following : following + 1] == "<":
        close = preprocessor._find_matching_angle(code, following)
        if close is None:
            return None
        arguments = [
            argument.strip()
            for argument in preprocessor._split_top_level_commas(
                code[following + 1 : close]
            )
        ]
        end = close + 1
        following = _GAP.match(code, end).end()
    if struct is None or not names_function_argument(code, start, following):
        return None
    if arguments is None:
        methods = [
            method
            for method in struct.methods
            if method.name == member and method.is_static
        ]
        return (end, methods[0].free_name) if len(methods) == 1 else None
    if len(template_overloads) != 1:
        return None
    method = template_overloads[0]
    if not method.is_static or len(method.template_parameters) != len(arguments):
        return None
    bindings = dict(zip(method.template_parameters, arguments))
    types = [
        preprocessor._normalize_inferred_type(
            preprocessor._function_parameter_value_type(
                preprocessor._replace_identifiers(parameter, bindings)
            )
            or ""
        )
        for parameter in preprocessor._split_top_level_commas(method.parameters)
        if parameter.strip()
    ]
    name = preprocessor._instantiate_template_member_overload(
        struct,
        template_overloads,
        types,
        f"{struct.name}::{member}<{', '.join(arguments)}>",
        explicit_template_arguments=arguments,
        **materialization,
    )
    return end, name


def _short(name: Any) -> str:
    return str(name).split("<", 1)[0].rsplit("::", 1)[-1]


def _pointer_positions(function: Any) -> tuple[int, ...]:
    return tuple(
        index
        for index, parameter in enumerate(getattr(function, "params", None) or ())
        if getattr(parameter, "is_function_pointer", False)
    )


def _dereferenced(node: Any) -> Any:
    """``f`` for ``&f``, ``*f`` and ``f``, which name one function ([conv.func])."""

    while isinstance(node, UnaryOpNode) and getattr(node, "op", None) in {"&", "*"}:
        node = node.operand
    return node


class _Binder:
    def __init__(self, ast: Any):
        self.ast = ast
        self.functions: dict[str, list[Any]] = {}
        for function in ast.functions:
            self.functions.setdefault(_short(getattr(function, "name", "")), []).append(
                function
            )
        self.copies: dict[tuple[str, int, tuple[str, ...]], str] = {}
        self.pending = [
            function for function in ast.functions if not _pointer_positions(function)
        ]

    def run(self) -> None:
        kept = list(self.pending)
        while self.pending:
            function = self.pending.pop()
            for call in list(iterate_nodes(getattr(function, "body", None))):
                if isinstance(call, FunctionCallNode) and isinstance(call.name, str):
                    kept += self.bind(function, call)
        self.ast.functions = kept

    def bind(self, caller: Any, call: Any) -> list[Any]:
        """Point ``call`` at the copies for the functions it passes; the copies made for it."""

        candidates = [
            function
            for function in self.functions.get(_short(call.name), ())
            if len(getattr(function, "params", None) or ()) == len(call.args)
            and _pointer_positions(function)
        ]
        if not candidates:
            return []
        positions = _pointer_positions(candidates[0])
        if any(_pointer_positions(function) != positions for function in candidates):
            raise MetalImportRefused(
                [
                    f"the call '{call.name}' in '{caller.name}' selects between overloads whose function pointer"
                    " parameters are at different positions"
                ]
            )
        passed = tuple(
            self.passed_function(caller, call, call.args[position])
            for position in positions
        )
        key = (_short(call.name), len(call.args), passed)
        made = []
        if key not in self.copies:
            self.copies[key] = self.unused_name(
                "_".join((_short(call.name), *map(_short, passed)))
            )
            made = [
                self.copy(function, positions, passed, self.copies[key])
                for function in candidates
            ]
            self.functions[self.copies[key]] = made
            self.pending += made
        path, opening, arguments = str(call.name).partition("<")
        scope, separator, _name = path.rpartition("::")
        call.name = f"{scope}{separator}{self.copies[key]}{opening}{arguments}"
        call.args = [
            argument
            for index, argument in enumerate(call.args)
            if index not in positions
        ]
        return made

    def passed_function(self, caller: Any, call: Any, argument: Any) -> str:
        argument = _dereferenced(argument)
        name = argument.name if isinstance(argument, VariableNode) else argument
        found = self.functions.get(_short(name), ()) if isinstance(name, str) else ()
        if len(found) != 1 or _pointer_positions(found[0]):
            raise MetalImportRefused(
                [
                    f"the call '{call.name}' in '{caller.name}' passes a function pointer that does not name exactly one"
                    " function of the source"
                ]
            )
        return name

    def unused_name(self, preferred: str) -> str:
        name = preferred
        while name in self.functions:
            name += "_"
        return name

    def copy(
        self,
        function: Any,
        positions: tuple[int, ...],
        passed: tuple[str, ...],
        name: str,
    ) -> Any:
        copied = deepcopy(function)
        bound = {
            copied.params[position].name: target
            for position, target in zip(positions, passed)
        }
        copied.params = [
            parameter
            for index, parameter in enumerate(copied.params)
            if index not in positions
        ]
        qualified = getattr(copied, "qualified_name", None)
        if qualified:
            copied.qualified_name = "::".join([*str(qualified).split("::")[:-1], name])
        copied.name = name
        for node in list(iterate_nodes(copied.body)):
            self.replace(function, node, bound)
        return copied

    def replace(self, function: Any, node: Any, bound: dict[str, str]) -> None:
        """Name the bound functions where ``node`` names the parameters of ``function``."""

        if isinstance(node, CallNode):
            callee = _dereferenced(node.callee)
            if isinstance(callee, VariableNode) and callee.name in bound:
                # `(*op)(a, b)`
                target = bound[callee.name]
                arguments = node.args
                vars(node).clear()
                node.__class__ = FunctionCallNode
                node.__init__(target, arguments)
            return
        if isinstance(node, FunctionCallNode):
            if isinstance(node.name, str) and node.name in bound:
                node.name = bound[node.name]
            return
        if isinstance(node, VariableNode) and node.name in bound:
            if getattr(node, "vtype", None):
                raise MetalImportRefused(
                    [
                        f"'{function.name}' declares '{node.name}' again, which hides its function pointer parameter"
                    ]
                )
            node.name = bound[node.name]


def bind_function_arguments(ast: Any) -> None:
    """Replace the functions of ``ast`` that have function pointer parameters by a copy per function passed."""

    functions = getattr(ast, "functions", None) or []
    if any(_pointer_positions(function) for function in functions):
        _Binder(ast).run()
