"""OpenCL device-queue probes with bounded children and balanced event lifetimes."""

from __future__ import annotations

import re

from .dialect import Dialect, ProbeError
from .model import VOID, Param, Signature, Type

_EVENT = Type.other("clk_event_t")
_QUEUE = Type.other("queue_t")
_RANGE = Type.other("ndrange_t")
_BLOCK = Param(Type.other("void (^block)(void)"))
_INT, _UINT = Type("int"), Type("uint")
_USER = {
    "create_user_event": Signature(_EVENT, ()),
    "is_valid_event": Signature(Type("bool"), (Param(_EVENT),)),
    "retain_event": Signature(VOID, (Param(_EVENT),)),
    "release_event": Signature(VOID, (Param(_EVENT),)),
    "set_user_event_status": Signature(VOID, (Param(_EVENT), Param(_INT))),
}
_QUERIES = {
    "get_kernel_work_group_size": Signature(_UINT, (_BLOCK,)),
    "get_kernel_preferred_work_group_size_multiple": Signature(_UINT, (_BLOCK,)),
    "get_kernel_sub_group_count_for_ndrange": Signature(_UINT, (Param(_RANGE), _BLOCK)),
    "get_kernel_max_sub_group_size_for_ndrange": Signature(
        _UINT, (Param(_RANGE), _BLOCK)
    ),
}
ENQUEUE_SIGNATURES = {
    **_USER,
    **_QUERIES,
    "get_default_queue": Signature(_QUEUE, ()),
    "ndrange_1D": Signature(_RANGE, (Param(Type("uint64")),)),
    "ndrange_2D": Signature(_RANGE, (Param(Type.other("const size_t[2]")),)),
    "ndrange_3D": Signature(_RANGE, (Param(Type.other("const size_t[3]")),)),
    "enqueue_kernel": Signature(
        _INT,
        (
            Param(_QUEUE),
            Param(Type("uint", opaque="kernel_enqueue_flags_t"), "const"),
            Param(_RANGE),
            _BLOCK,
        ),
    ),
    "enqueue_marker": Signature(
        _INT,
        (
            Param(_QUEUE),
            Param(_UINT),
            Param(Type.other("const clk_event_t*")),
            Param(Type.other("clk_event_t*")),
        ),
    ),
    "capture_event_profiling_info": Signature(
        VOID,
        (
            Param(_EVENT),
            Param(Type("uint", opaque="clk_profiling_info"), "const"),
            Param(Type.other("__global void*")),
        ),
    ),
}


def missing_enqueue_step(name: str, code: str) -> str:
    """Require the operation, child body and matching event operations after lowering."""
    expected = {name}
    if name in _USER or name == "enqueue_marker":
        expected.update(
            {
                "create_user_event",
                "is_valid_event",
                "set_user_event_status",
                "release_event",
            }
        )
    if name in {"enqueue_marker", "enqueue_kernel", "capture_event_profiling_info"}:
        expected.add("get_default_queue")
    if name == "capture_event_profiling_info":
        expected.update({"enqueue_kernel", "release_event"})
    if name.startswith("ndrange_"):
        expected.add("get_kernel_sub_group_count_for_ndrange")
    for step in sorted(expected):
        count = (
            2
            if step == "release_event" and name in ("enqueue_marker", "retain_event")
            else 1
        )
        if len(re.findall(rf"\b{step}\s*\(", code)) < count:
            return step
    if (
        name in _QUERIES
        or name.startswith("ndrange_")
        or name in {"enqueue_kernel", "capture_event_profiling_info"}
    ):
        if not re.search(r"\^\s*\{\s*\(?child_data\[i\]\s*=", code):
            return "child kernel write"
    return ""


def _user_event(retain: bool) -> list[str]:
    body = [
        "int result = 0;",
        "clk_event_t event = create_user_event();",
        "if (is_valid_event(event)) {",
    ]
    if retain:
        body.append("    retain_event(event);")
    body += [
        "    set_user_event_status(event, CL_COMPLETE);",
        "    release_event(event);",
    ]
    if retain:
        body.append("    release_event(event);")
    return [*body, "    result = 1;", "}"]


def _child_query(name: str, block: str) -> list[str]:
    if name in _QUERIES and len(_QUERIES[name].params) == 1:
        return [f"uint result = {name}({block});"]
    constructor = name if name.startswith("ndrange_") else "ndrange_1D"
    query = name if name in _QUERIES else "get_kernel_sub_group_count_for_ndrange"
    dims = int(constructor[-2])
    lines = []
    sizes = "1"
    if dims > 1:
        lines.append(f"size_t sizes[{dims}] = {{{', '.join(['1'] * dims)}}};")
        sizes = "sizes"
    return [
        *lines,
        f"ndrange_t region = {constructor}({sizes});",
        f"uint result = {query}(region, {block});",
    ]


def _enqueue(name: str, block: str) -> list[str]:
    if name == "get_default_queue":
        return ["int result = get_default_queue() != CLK_NULL_QUEUE ? 1 : 0;"]
    commands = [
        "int result = CLK_INVALID_QUEUE;",
        "queue_t q = get_default_queue();",
        "if (q != CLK_NULL_QUEUE) {",
    ]
    if name == "enqueue_marker":
        body = [
            "clk_event_t prior = create_user_event();",
            "if (is_valid_event(prior)) {",
            "    set_user_event_status(prior, CL_COMPLETE);",
            "    clk_event_t done = CLK_NULL_EVENT;",
            "    result = enqueue_marker(q, 1u, &prior, &done);",
            "    if (result == CLK_SUCCESS) { release_event(done); }",
            "    release_event(prior);",
            "}",
        ]
    elif name == "enqueue_kernel":
        body = [
            f"result = enqueue_kernel(q, CLK_ENQUEUE_FLAGS_NO_WAIT, ndrange_1D(1), {block});"
        ]
    else:
        # Only a kernel enqueue returns a valid profiling event. Every command
        # owns two distinct 64-bit slots, written asynchronously by the device.
        body = [
            "clk_event_t done = CLK_NULL_EVENT;",
            f"result = enqueue_kernel(q, CLK_ENQUEUE_FLAGS_NO_WAIT, ndrange_1D(1), 0u, 0, &done, {block});",
            "if (result == CLK_SUCCESS) {",
            "    capture_event_profiling_info(done, CLK_PROFILING_COMMAND_EXEC_TIME, &ticks[2u * i]);",
            "    release_event(done);",
            "}",
        ]
    return [*commands, *(f"    {s}" for s in body), "}"]


def enqueue_kernel(dialect: Dialect, name: str, signature: Signature, baseline: bool):
    """Observe queries, admission results and the child write on separate buffers."""
    if signature != ENQUEUE_SIGNATURES[name]:
        raise ProbeError(f"no device enqueue probe for this {name} overload")
    native = dialect.language == "opencl"
    query = name in _QUERIES or name.startswith("ndrange_")
    child = query or name in ("enqueue_kernel", "capture_event_profiling_info")
    result = "uint" if query else "int"
    buffers = []
    if child:
        buffers.append(("uint", "child_data"))
    if name == "capture_event_profiling_info":
        buffers.append(("ulong" if native else "u64", "ticks"))
    buffers.append((result, "outp"))
    write = "child_data[i] = i + 37u"
    block = "^{" + write + ";}" if native else f"opencl_block({write})"
    if baseline:
        body = [f"{result} result = 0;"]
    elif query:
        body = _child_query(name, block)
    elif name in _USER:
        body = _user_event(name == "retain_event")
    else:
        body = _enqueue(name, block)
    body.append("outp[i] = result;")
    return dialect.kernel(buffers, body), (f"-> {Type(result)!r}",)
