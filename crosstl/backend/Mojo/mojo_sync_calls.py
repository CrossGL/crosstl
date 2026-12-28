"""Import MAX's GPU barriers, wait counters and scheduling hints."""

from crosstl.translator.semantics.mojo_sync import (
    AMD_MASKS,
    AMD_WAIT,
    AMD_WAIT_LIMITS,
    BARRIER_RESULTS,
    BULK_COMMIT,
    MEMORY_BARRIERS,
    NAMED_BARRIERS,
    NVIDIA_GROUPS,
    amd_sync_error,
    valid_participants,
    valid_pending_groups,
)

from .mojo_atomics import pointed_memory
from .mojo_library_calls import library_call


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


def uses_barrier_tokens(converter, ast):
    """A token returned by mbarrier.arrive can cross a helper boundary before test_wait."""
    for node in converter.iter_ast_nodes(ast.functions):
        if type(node).__name__ not in {
            "FunctionCallNode",
            "MethodCallNode",
            "CallNode",
        }:
            continue
        call = library_call(converter, node)
        if call and call.name in {"mbarrier_arrive", "mbarrier_test_wait"}:
            return True
    return False


def _memory_barrier(converter, call):
    name = call.name
    names = MEMORY_BARRIERS[name]
    if not _fits(call.arguments, call.named_arguments, names) or len(
        call.arguments
    ) + len(call.named_arguments) != len(names):
        return converter.refuse_library_call(call, "expected " + ", ".join(names))
    pointer = call.argument(0, names[0])
    kind = converter.expression_type(pointer)
    memory = pointed_memory(converter, pointer)
    if memory is None or kind not in {"threadgroup uint64_t*", "threadgroup int64_t*"}:
        return converter.refuse_library_call(
            call, "expected a shared 64-bit barrier address"
        )
    args = [f"&{memory[0]}"]
    for i, key in enumerate(names[1:], 1):
        node = call.argument(i, key)
        expected = "int64_t" if key == "state" else "int"
        if converter.expression_type(node) not in {expected, "int literal"}:
            return converter.refuse_library_call(call, f"expected {expected} for {key}")
        args.append(converter.generate_expression(node))
    if call.parameters or call.named_parameters:
        if (
            name != "async_copy_arrive"
            or call.parameters
            or set(call.named_parameters) != {"noinc"}
        ):
            return converter.refuse_library_call(call, "unsupported barrier parameters")
        noinc = converter.compile_time_bool(call.named_parameters["noinc"], False)
        if noinc is None:
            return converter.refuse_library_call(call, "expected a constant noinc flag")
        args.append(str(noinc).lower())
    return f"{name}({', '.join(args)})", BARRIER_RESULTS.get(name)


SYNC_RULES = {
    **dict.fromkeys(NVIDIA_GROUPS, _sync),
    **dict.fromkeys(MEMORY_BARRIERS, _memory_barrier),
}


def _is_amd_mask(converter, name):
    """Resolve explicit aliases and the unqualified type from a wildcard import."""
    if not isinstance(name, str) or converter.is_user_defined_function(name):
        return False
    imported = converter.library_imports.get(name)
    if imported is not None:
        return imported == "max.gpu.sync.AMDScheduleBarrierMask"
    return name == "AMDScheduleBarrierMask"


def _mask(converter, node):
    if type(node).__name__ == "MemberAccessNode":
        if _is_amd_mask(converter, getattr(node.object, "name", None)):
            return AMD_MASKS.get(node.member)
    if (
        type(node).__name__ == "FunctionCallNode"
        and _is_amd_mask(converter, node.name)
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
