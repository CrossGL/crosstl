"""Arrays as values, enumerations and overloaded functions of the OpenCL C emitter.

C arrays are not values: they cannot be assigned, initialized from another array, or returned, and an array parameter
is the caller's array (OpenCL C 3.0 keeps C99 sections 6.5.16, 6.7.5.3 and 6.7.8). CrossGL arrays are values, so

- an array assigned or declared from another array is copied element by element;
- a function that returns an array writes it through a last parameter, and its call stands where the array is stored;
- a function that writes its own array parameter works on a copy.

OpenCL C functions have no overloads, so each overload is written under a name with its parameter types, and a call
names the one GLSL picks: the exact match, or the only one the arguments convert to. An enumeration is ``int`` (or
its underlying type), and each enumerator is its value.
"""

from __future__ import annotations

from .. import ast as A
from .opencl_names import cl_name
from .opencl_refusals import refuse
from .opencl_types import INT, convert_type, declaration, literal_int, spell

__all__ = ["OpenCLAggregateMixin", "RESULT"]

# The parameter that a returned array is written through.
RESULT = "cgl_result"
_INDENT = "    "


def copy_lines(target, source, t, pad, depth=0):
    """Copy the array ``source`` of type ``t`` into ``target``, one loop per dimension."""
    if t.kind != "array":
        return [f"{pad}{target} = {source};"]
    index = f"cgl_i{depth}"
    return [
        f"{pad}for (int {index} = 0; {index} < {t.size}; ++{index}) {{",
        *copy_lines(
            f"{target}[{index}]",
            f"{source}[{index}]",
            t.element,
            pad + _INDENT,
            depth + 1,
        ),
        f"{pad}}}",
    ]


def type_suffix(t):
    """The part of an overload's name that stands for a parameter of type ``t``."""
    if t.kind == "array":
        return f"{type_suffix(t.element)}x{t.size}"
    if t.kind == "pointer":
        return f"{t.space.strip('_')}_{type_suffix(t.element)}_ptr".lstrip("_")
    return spell(t)


class OpenCLAggregateMixin:
    """Lowers array values, enumerations and overloads."""

    # Enumerations -------------------------------------------------------------------------------------------------
    def collect_enumeration(self, node):
        """Declare the enumerators of ``node`` as constants of its underlying type."""
        if getattr(node, "generic_params", None) or any(
            variant.fields or getattr(variant, "data", None)
            for variant in node.variants or []
        ):
            refuse(
                f"enumeration: '{node.name}' has values that carry data, which OpenCL C output does not lower"
            )
        t = INT
        if node.underlying_type is not None:
            t = convert_type(node.underlying_type, self.structs, self.constant_values)
        self.enums[node.name] = t
        previous = -1
        for variant in node.variants or []:
            number = previous + 1
            if variant.value is not None:
                number = literal_int(variant.value, self.constant_values)
                if number is None:
                    refuse(
                        f"enumeration: '{node.name}::{variant.name}' is not an integer constant"
                    )
            previous = number
            for name in (f"{node.name}::{variant.name}", variant.name):
                if name not in self.enumerators:
                    self.enumerators[name] = (number, t)
            self.constant_values.setdefault(f"{node.name}::{variant.name}", number)

    def enumerator(self, name):
        """The text and type of the enumerator ``name``, or None."""
        found = self.enumerators.get(name)
        if found is None:
            return None
        number, t = found
        if t == INT:
            return (f"({number})" if number < 0 else str(number)), t
        return f"(({spell(t)}){number})", t

    # Overloads ----------------------------------------------------------------------------------------------------
    def name_overloads(self, nodes):
        """Give each function its own name; ``self.overloads`` maps an overloaded name to its functions' names."""
        by_name = {}
        for node in nodes:
            by_name.setdefault(node.name, []).append(node)
        named = {}
        for name, group in by_name.items():
            defined = [node for node in group if node.body is not None] or group[:1]
            if len(defined) == 1:
                named[name] = defined[0]
                continue
            self.overloads[name] = []
            for node in defined:
                suffix = "_".join(
                    type_suffix(
                        convert_type(p.param_type, self.structs, self.constant_values)
                    )
                    for p in node.parameters or []
                )
                unique = f"{name}_{suffix or 'void'}"
                if unique in named or unique in by_name:
                    refuse(f"function: two overloads of '{name}' take the same types")
                named[unique] = node
                self.overloads[name].append(unique)
        return named

    def choose_overload(self, name, arguments):
        """The function that a call of the overloaded ``name`` means."""
        candidates = [
            unique
            for unique in self.overloads[name]
            if len(self.signatures[unique][1]) == len(arguments)
        ]
        types = [self.expression(argument)[1] for argument in arguments]

        def parameters(unique):
            return [t for _, _, t, _ in self.signatures[unique][1]]

        def same(source, target):
            if target.kind == "pointer" and source.kind in ("array", "pointer"):
                return source.element == target.element
            return source == target

        def converts(source, target):
            return same(source, target) or (
                source.is_value and target.is_value and source.lanes == target.lanes
            )

        for accepts in (same, converts):
            found = [u for u in candidates if all(map(accepts, types, parameters(u)))]
            if len(found) == 1:
                return found[0]
            if found:
                # Between conversions, GLSL and C++ prefer the parameter kind of the argument.
                closest = [
                    u
                    for u in found
                    if all(
                        not s.is_value or s.value.kind == t.value.kind
                        for s, t in zip(types, parameters(u))
                    )
                ]
                if len(closest) == 1:
                    return closest[0]
                break
        refuse(f"function: no single overload of '{name}' takes the arguments' types")

    # Arrays -------------------------------------------------------------------------------------------------------
    def is_array_constructor(self, node):
        name = getattr(getattr(node, "function", None), "name", None)
        return isinstance(node, A.ArrayLiteralNode) or (
            isinstance(node, A.FunctionCallNode)
            and isinstance(name, str)
            and name.endswith("]")
        )

    def returns_array(self, node):
        """The function whose array result the call ``node`` stands for, or None."""
        name = getattr(getattr(node, "function", None), "name", None)
        if not isinstance(node, A.FunctionCallNode) or not isinstance(name, str):
            return None
        if name in self.overloads:
            name = self.choose_overload(name, list(node.arguments or []))
        if name in self.signatures and self.signatures[name][0].kind == "array":
            return name
        return None

    def array_value_lines(self, target, t, node, level):
        """Statements that store the array value ``node`` in the array ``target`` of type ``t``."""
        pad = _INDENT * level
        called = self.returns_array(node)
        if called is not None:
            if self.signatures[called][0] != t:
                refuse(f"function: the array that '{called}' returns has another type")
            text = self.call_text(called, list(node.arguments or []), result=target)
            return [f"{pad}{text};"]
        if self.is_array_constructor(node):
            return [
                f"{pad}{{",
                f"{pad}{_INDENT}{declaration(t, 'cgl_value')} = {self.initializer(node, t)};",
                *copy_lines(target, "cgl_value", t, pad + _INDENT),
                f"{pad}}}",
            ]
        text, source, _space = self.lvalue(node)
        if source != t:
            refuse("assignment: an array of another type")
        return copy_lines(target, text, t, pad)

    def array_declaration_lines(self, node, t, level):
        """The declaration of the array local ``node``, whose value is not a list of elements."""
        pad = _INDENT * level
        name = cl_name(node.name)
        lines = self.array_value_lines(name, t, node.initial_value, level)
        self.declare_symbol(node.name, name, t, "")
        return [f"{pad}{declaration(t, name)};", *lines]
