"""Import MAX's NVIDIA barriers and bulk-copy groups without reducing them to fences."""

from crosstl.translator.semantics.mojo_sync import (
    BULK_COMMIT,
    MOJO_SYNC_FUNCTIONS,
    NAMED_BARRIERS,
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


SYNC_RULES = dict.fromkeys(MOJO_SYNC_FUNCTIONS, _sync)
