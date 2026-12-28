"""Type-check OpenCL C pipe operations while preserving the scope of each reservation."""

from .opencl_refusals import refuse
from .opencl_types import BOOL, INT, RESERVE_ID, UINT, VOID


def lower_pipe_function(gen, name, arguments):
    """Render a pipe built-in (OpenCL C 6.15.18), including the reserved packet overloads."""
    if name == "is_valid_reserve_id":
        if len(arguments) != 1:
            refuse("function: is_valid_reserve_id needs a reservation")
        return f"{name}({gen.typed(arguments[0], RESERVE_ID)})", BOOL

    query = name.startswith("get_pipe_")
    transfer = name in ("read_pipe", "write_pipe")
    arities = (1,) if query else (2, 4) if transfer else (2,)
    if len(arguments) not in arities:
        refuse(f"function: {name} has no overload with {len(arguments)} arguments")
    text, pipe = gen.expression(arguments[0])
    if pipe.kind != "pipe":
        refuse(f"function: {name} needs a pipe")
    if query:
        return f"{name}({text})", UINT

    read = name.endswith("read_pipe")
    access = "read_only" if read else "write_only"
    if pipe.space != access:
        refuse(f"function: {name} needs a {access} pipe")
    args = [text]
    if transfer:
        if len(arguments) == 4:
            args.extend((gen.typed(arguments[1], RESERVE_ID), gen._index(arguments[2])))
        packet, ptr = gen.pointer_value(arguments[-1])
        if (
            ptr is None
            or ptr.kind != "pointer"
            or ptr.element != pipe.element
            or ptr.space == "__constant"
        ):
            refuse(f"function: {name} needs a pointer to the pipe's packet type")
        if read and ptr.const:
            refuse("function: read_pipe needs a writable packet")
        args.append(packet)
        result = INT
    elif "reserve_" in name:
        args.append(gen._index(arguments[1]))
        result = RESERVE_ID
    else:
        args.append(gen.typed(arguments[1], RESERVE_ID))
        result = VOID
    return f"{name}({', '.join(args)})", result
