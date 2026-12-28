"""Native OpenCL C child kernels, queues and device events (section 6.15.17)."""

from .. import ast as A
from ..semantics.opencl_intrinsics import ENQUEUE_BLOCKS, ND_RANGE_FUNCTIONS
from .generic_pointer_spaces import is_null_pointer
from .opencl_refusals import refuse
from .opencl_types import (
    BOOL,
    CLK_EVENT,
    INT,
    NDRANGE,
    QUEUE,
    SIZE_T,
    UINT,
    VOID,
    literal_int,
)


def _block(gen, node):
    # Rendering the expressions here keeps them within the child block. Do not
    # treat the marker as a call or evaluate a captured expression in the parent.
    from .opencl_expressions import call_name

    if (
        not isinstance(node, A.FunctionCallNode)
        or call_name(node) != "opencl_block"
        or "opencl_block" in gen.functions
        or getattr(node, "generic_args", None)
    ):
        refuse("function: expected an opencl_block child kernel")
    parent, gen.temporaries = gen.temporaries, {}
    try:
        statements = []
        for expression in node.arguments or []:
            if not (
                isinstance(expression, A.FunctionCallNode)
                or (
                    isinstance(expression, A.AssignmentNode)
                    and isinstance(expression.target, A.ArrayAccessNode)
                )
            ):
                refuse("function: opencl_block accepts calls and array writes")
            statements.append(f"{gen.expression(expression)[0]};")
        declarations = gen.temporary_lines("")
        return "^{" + " ".join([*declarations, *statements]) + "}"
    finally:
        gen.temporaries = parent


def _dimensions(gen, name, arguments):
    dims = int(name[-2])
    if dims == 1:
        return [gen._index(arg) for arg in arguments]
    result = []
    for arg in arguments:
        text, t = gen.expression(arg)
        if not (
            t.kind in ("array", "pointer")
            and t.element == SIZE_T
            and (t.kind != "array" or (t.size is not None and t.size >= dims))
        ):
            refuse(f"function: {name} needs {dims} size_t elements per argument")
        result.append(text)
    return result


def _event_list(gen, count, wait, output, *, marker):
    n = literal_int(count, gen.constant_values)
    args = [gen._index(count)]
    for node, reading in ((wait, True), (output, False)):
        text, t = gen.expression(node)
        if is_null_pointer(node):
            if (reading and n not in (0, None)) or (not reading and marker):
                refuse("function: an event list or result is missing")
            text = "NULL"
        elif t.kind not in ("array", "pointer") or t.element != CLK_EVENT:
            refuse("function: an event list or result requires a clk_event_t pointer")
        elif not reading and t.const:
            refuse("function: the event result must be writable")
        elif (
            reading
            and n is not None
            and (
                (t.kind == "array" and t.size is not None and n > t.size)
                or (
                    isinstance(node, A.UnaryOpNode)
                    and node.operator == "&"
                    and isinstance(node.operand, A.IdentifierNode)
                    and n > 1
                )
            )
        ):
            refuse("function: event count exceeds the wait list length")
        args.append(text)
    return args


def _profiling(gen, arguments):
    event = gen.typed(arguments[0], CLK_EVENT)
    field = gen._index(arguments[1])
    location, ptr = gen.pointer_value(arguments[2])
    if ptr is None or ptr.kind != "pointer" or ptr.space != "__global" or ptr.const:
        refuse("function: profiling data needs a writable global pointer")
    return [event, field, location]


_ARITIES = {
    "get_default_queue": (0,),
    "create_user_event": (0,),
    "is_valid_event": (1,),
    "retain_event": (1,),
    "release_event": (1,),
    "set_user_event_status": (2,),
    "capture_event_profiling_info": (3,),
    "enqueue_marker": (4,),
    "enqueue_kernel": (4, 7),
    "get_kernel_work_group_size": (1,),
    "get_kernel_preferred_work_group_size_multiple": (1,),
    "get_kernel_sub_group_count_for_ndrange": (2,),
    "get_kernel_max_sub_group_size_for_ndrange": (2,),
    **{name: (1, 2, 3) for name in ND_RANGE_FUNCTIONS},
}


def lower_enqueue(gen, name, arguments):
    """Render a device queue operation. A clk_event_t is distinct from a copy's event_t."""
    if len(arguments) not in _ARITIES[name]:
        refuse(f"function: {name} has no overload with {len(arguments)} arguments")
    if name == "get_default_queue":
        return "get_default_queue()", QUEUE
    if name == "create_user_event":
        return "create_user_event()", CLK_EVENT
    if name in ND_RANGE_FUNCTIONS:
        args = _dimensions(gen, name, arguments)
        result = NDRANGE
    elif name in ("enqueue_marker", "enqueue_kernel"):
        marker = name == "enqueue_marker"
        args = [gen.typed(arguments[0], QUEUE)]
        if not marker:
            args += [gen._index(arguments[1]), gen.typed(arguments[2], NDRANGE)]
        if marker or len(arguments) == 7:
            events = arguments[1:] if marker else arguments[3:6]
            args += _event_list(gen, *events, marker=marker)
        if not marker:
            args.append(_block(gen, arguments[-1]))
        result = INT
    elif name in ENQUEUE_BLOCKS:
        args = [gen.typed(arguments[0], NDRANGE)] if len(arguments) == 2 else []
        args.append(_block(gen, arguments[-1]))
        result = UINT
    elif name == "capture_event_profiling_info":
        args = _profiling(gen, arguments)
        result = VOID
    else:
        args = [gen.typed(arguments[0], CLK_EVENT)]
        if name == "set_user_event_status":
            args.append(gen._index(arguments[1]))
        result = BOOL if name == "is_valid_event" else VOID
    return f"{name}({', '.join(args)})", result
