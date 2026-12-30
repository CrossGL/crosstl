"""OpenCL C address space queries, pointer conversions and prefetch hints."""

from dataclasses import replace

from .opencl_refusals import refuse
from .opencl_types import EVENT, UINT, VOID, declaration, literal_int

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
    if pointer.volatile and (prefetch or name == "get_fence"):
        # Neither the address-space query nor the cache hint reads a value.
        # Their overloads take a const pointer. Keep any actual access volatile.
        address = replace(pointer, volatile=False, const=True)
        text = f"({declaration(address, '').strip()})({text})"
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


def lower_event_function(gen, name, arguments):
    """Lower a collective transfer between local and global memory, or its completion wait."""
    if name == "event_t":
        if len(arguments) != 1:
            refuse("function: an event_t cast needs one argument")
        return f"((event_t){gen.typed(arguments[0], EVENT)})", EVENT
    if name == "wait_group_events":
        if len(arguments) != 2:
            refuse("function: wait_group_events needs a count and a list of events")
        count = gen._index(arguments[0])
        events, ptr = gen.pointer_value(arguments[1])
        if ptr is None or ptr.kind != "pointer" or ptr.element != EVENT or ptr.space:
            refuse("function: wait_group_events needs a private event_t list")
        return f"wait_group_events({count}, {events})", VOID

    strided = name == "async_work_group_strided_copy"
    if len(arguments) != (5 if strided else 4):
        refuse(f"function: {name} requires {5 if strided else 4} arguments")
    target, dst = gen.pointer_value(arguments[0])
    source, src = gen.pointer_value(arguments[1])
    if (
        dst is None
        or src is None
        or dst.kind != "pointer"
        or src.kind != "pointer"
        or {dst.space, src.space} != {"__local", "__global"}
        or dst.const
        or dst.element != src.element
        or not dst.element.is_value
        or dst.element.is_bool
    ):
        refuse(
            f"function: {name} needs matching numeric local and global buffers and a writable destination"
        )
    if dst.volatile or src.volatile:
        refuse(f"function: {name} would discard volatile memory access")
    args = [target, source, gen._index(arguments[2])]
    if strided:
        if literal_int(arguments[3], gen.constant_values) == 0:
            refuse(f"function: {name} cannot use a zero stride")
        args.append(gen._index(arguments[3]))
    args.append(gen.typed(arguments[-1], EVENT))
    return f"{name}({', '.join(args)})", EVENT
