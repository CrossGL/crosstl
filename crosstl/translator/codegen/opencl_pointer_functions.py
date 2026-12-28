"""OpenCL C address space queries, pointer conversions and prefetch hints."""

from dataclasses import replace

from .opencl_refusals import refuse
from .opencl_types import UINT, VOID

_SPACE = {"to_global": "__global", "to_local": "__local", "to_private": ""}


def lower_pointer_function(gen, name, arguments):
    """Keep the actual conversion, which can yield a null pointer, and the pointee's qualifiers."""
    prefetch = name == "prefetch"
    if len(arguments) != (2 if prefetch else 1):
        expected = "a pointer and an element count" if prefetch else "one pointer"
        refuse(f"function: {name} needs {expected}")
    text, pointer = gen.pointer_value(arguments[0])
    if pointer is None or pointer.kind != "pointer" or pointer.space == "__constant":
        refuse(f"function: {name} needs a global, local or private pointer")
    if prefetch:
        if (
            pointer.space != "__global"
            or pointer.element.kind != "value"
            or pointer.element.is_bool
        ):
            refuse("function: prefetch needs a global pointer to numeric values")
        count = gen._index(arguments[1])
        return f"prefetch({text}, {count})", VOID
    result = UINT if name == "get_fence" else replace(pointer, space=_SPACE[name])
    return f"{name}({text})", result
