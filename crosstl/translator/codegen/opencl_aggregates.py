"""Arrays as values and enumerations of the OpenCL C emitter.

C arrays are not values: they cannot be assigned, initialized from another array, or returned, and an array parameter
is the caller's array (OpenCL C 3.0 keeps C99 sections 6.5.16, 6.7.5.3 and 6.7.8). CrossGL arrays are values, so

- an array assigned or declared from another array is copied element by element;
- a function that returns an array writes it through a last parameter, and its call stands where the array is stored;
- a function that writes its own array parameter works on a copy.

An enumeration is ``int`` (or its underlying type), and each enumerator is its value.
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


class OpenCLAggregateMixin:
    """Lowers array values and enumerations."""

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

    # Arrays -------------------------------------------------------------------------------------------------------
    def array_copy_helper(self, t, operation):
        """Copy a whole array inside a call expression with one loop per dimension."""

        def build():
            item, sizes = t, []
            while item.kind == "array":
                sizes.append(str(item.size))
                item = item.element
            base = spell(item)
            if item.kind == "pointer":
                # Keep pointer qualifiers separate from the pointee's name.
                *qualifiers, base = base.removesuffix("*").split()
                sizes[:0] = ["ptr", *qualifiers]
            name = f"cgl_{operation}_argument_{'_'.join(sizes)}_{base}"
            dst, src = declaration(t, "dst"), declaration(t, "src")
            prefix = []
            if operation == "store":
                dst = f"__global {dst}"
                # PoCL 6 and 7 can lose the copy back to o[j++].p after a
                # helper writes o[i].p[0], with int j and uint i at the same slot.
                prefix = [
                    "#if defined(POCL_DEVICE_ADDRESS_BITS) && defined(__clang__)",
                    "__attribute__((noinline))",
                    "#endif",
                ]
            elif operation == "load":
                src = f"__global const {src}"
            elif operation == "load_volatile":
                src = f"__global const volatile {src}"
            body = copy_lines("dst", "src", t, _INDENT)
            return name, "\n".join(
                [*prefix, f"void {name}({dst}, {src}) {{", *body, "}"]
            )

        return self.require_built_helper(
            (f"{operation}_argument", declaration(t, "")), build
        )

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
        text, source = self.expression(node)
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
