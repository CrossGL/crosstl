"""Import MAX's GPU barriers, wait counters and scheduling hints."""

from crosstl.translator.semantics.mojo_sync import (
    AMD_MASKS,
    AMD_WAIT,
    AMD_WAIT_LIMITS,
    BULK_COMMIT,
    NAMED_BARRIERS,
    NVIDIA_GROUPS,
    amd_sync_error,
    valid_participants,
    valid_pending_groups,
)


def _fits(positional, keywords, names=()):
    """Check both arity and keyword binding before reading the operands."""
    return len(positional) <= len(names) and keywords.keys() <= set(
        names[len(positional) :]
    )


def _sync(converter, call):
    name = call.name
    if name in NAMED_BARRIERS:
        if not _fits(
            call.parameters, call.named_parameters, ("num_threads",)
        ) or not _fits(call.arguments, call.named_arguments, ("id",)):
            return converter.refuse_library_call(
                call, "expected num_threads and an optional id"
            )
        count = converter.compile_time_integer(call.parameter(0, "num_threads"))
        if not valid_participants(count):
            return converter.refuse_library_call(
                call, "num_threads must count whole warps in one block"
            )
        operand = call.argument(0, "id")
        if operand is None:
            return f"{name}({count}, 0)", None
        index = converter.compile_time_integer(operand)
        if index is None and converter.expression_type(operand) not in {"int", "uint"}:
            return converter.refuse_library_call(
                call, "barrier id must be a 32-bit integer"
            )
        if index is not None and not 0 <= index < 16:
            return converter.refuse_library_call(
                call, "barrier id must be between 0 and 15"
            )
        return f"{name}({count}, {converter.generate_expression(operand)})", None

    if call.arguments or call.named_arguments:
        return converter.refuse_library_call(call, "it takes no run-time arguments")
    if name == BULK_COMMIT:
        if call.parameters or call.named_parameters:
            return converter.refuse_library_call(call, "it takes no parameters")
        return f"{name}()", None

    if not _fits(call.parameters, call.named_parameters, ("n", "read")):
        return converter.refuse_library_call(
            call, "expected n and an optional read flag"
        )
    count = converter.compile_time_integer(call.parameter(0, "n"))
    read = converter.compile_time_bool(call.parameter(1, "read"), True)
    if not valid_pending_groups(count) or read is None:
        return converter.refuse_library_call(
            call, "expected a nonnegative Int32 n and a constant Bool read"
        )
    return f"{name}({count}, {str(read).lower()})", None


SYNC_RULES = dict.fromkeys(NVIDIA_GROUPS, _sync)


def _mask(converter, node):
    if type(node).__name__ == "MemberAccessNode":
        owner = getattr(node.object, "name", "")
        if (
            converter.library_imports.get(owner, owner).split(".")[-1]
            == "AMDScheduleBarrierMask"
        ):
            return AMD_MASKS.get(node.member)
    if (
        type(node).__name__ == "FunctionCallNode"
        and node.name == "AMDScheduleBarrierMask"
        and len(node.args) == 1
    ):
        return converter.compile_time_integer(node.args[0])
    return converter.compile_time_integer(node)


def amd_sync_rule(portable, *, idle=None):
    """Preserve CDNA wait counters and scheduling hints for a Mojo-to-Mojo translation."""

    def rule(converter, call):
        if call.name in AMD_WAIT:
            if (
                call.arguments
                or call.named_arguments
                or call.parameters
                or not call.named_parameters.keys() <= AMD_WAIT_LIMITS.keys()
            ):
                return converter.refuse_library_call(
                    call, "expected named vmcnt, expcnt or lgkmcnt parameters"
                )
            values = (
                [
                    converter.compile_time_integer(
                        call.named_parameters.get(key, default)
                    )
                    for key, default in AMD_WAIT_LIMITS.items()
                ]
                if call.named_parameters
                else []
            )
        else:
            group = call.name == "schedule_group_barrier"
            names = ("mask", "size", "sync_id") if group else ("mask",)
            if (
                call.parameters
                or call.named_parameters
                or not _fits(call.arguments, call.named_arguments, names)
            ):
                return converter.refuse_library_call(
                    call, "invalid scheduling arguments"
                )
            mask = call.argument(0, "mask")
            values = [] if mask is None and not group else [_mask(converter, mask)]
            if group:
                values += [
                    converter.compile_time_integer(call.argument(i, name))
                    for i, name in enumerate(names)
                    if i
                ]
        reason = amd_sync_error(call.name, values)
        if reason:
            return converter.refuse_library_call(call, reason)
        if getattr(converter, "target", None) != "mojo":
            if idle and (not values or values == list(AMD_WAIT_LIMITS.values())):
                return idle(converter, call)
            return portable(converter, call)
        return f"{call.name}({', '.join(map(str, values))})", None

    return rule
