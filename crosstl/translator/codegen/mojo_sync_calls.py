"""Render MAX synchronization calls with their compile-time operands."""

from ..refusals import MojoRefusal
from ..semantics.mojo_sync import (
    AMD_MASKS,
    AMD_SCHEDULE,
    AMD_WAIT,
    AMD_WAIT_LIMITS,
    BULK_COMMIT,
    MEMORY_BARRIERS,
    NAMED_BARRIERS,
    amd_sync_error,
    valid_participants,
    valid_pending_groups,
)
from .mojo_shared_memory import (
    MOJO_SHARED_ADDRESS_SPACES,
    pointee_type_text,
    split_pointee_address_space,
)


def _memory_arguments(generator, name, args):
    names = MEMORY_BARRIERS[name]
    params = ""
    if name == "async_copy_arrive" and len(args) == 2:
        flag = generator.literal_int_value(args[1])
        if generator.expression_result_type(args[1]) != "bool" or flag not in (0, 1):
            raise MojoRefusal(f"{name} requires a constant boolean noinc flag")
        params = f"[noinc={bool(flag)}]"
        args = args[:1]
    if len(args) != len(names):
        raise MojoRefusal(f"{name} expects " + ", ".join(names))
    pointer = generator.expression_result_type(args[0])
    space, element = split_pointee_address_space(pointee_type_text(pointer) or "")
    if space not in MOJO_SHARED_ADDRESS_SPACES or generator.map_type(element) not in {
        "Int64",
        "UInt64",
    }:
        raise MojoRefusal(f"{name} requires a shared 64-bit barrier address")
    operands = [generator.generate_expression(args[0])]
    for field, arg in zip(names[1:], args[1:]):
        value = generator.literal_int_value(arg)
        expected = "Int64" if field == "state" else "Int32"
        kind = generator.map_type(generator.expression_result_type(arg))
        if kind != expected and (value is None or kind not in {"Int32", "Int64"}):
            raise MojoRefusal(f"{name} requires {expected} for {field}")
        if value is not None:
            if field == "num_threads" and value < 1:
                raise MojoRefusal(f"{name} requires a positive arrival count")
            if field == "phase" and value not in (0, 1):
                raise MojoRefusal(f"{name} requires a phase of zero or one")
            if field != "state" and not 0 <= value < 2**31:
                raise MojoRefusal(f"{name} requires a nonnegative Int32 for {field}")
        text = generator.generate_expression(arg)
        cast = "Int" if field == "state" else "Int32"
        operands.append(f"{cast}({text})")
    return f"{params}({', '.join(operands)})"


def _amd_arguments(generator, name, args):
    values = [
        (
            generator.literal_int_value(arg)
            if generator.expression_result_type(arg) != "bool"
            else None
        )
        for arg in args
    ]
    reason = amd_sync_error(name, values)
    if reason:
        raise MojoRefusal(f"{name}: {reason}")
    if not values:
        return "()"
    if name in AMD_WAIT:
        counts = ", ".join(f"{key}={n}" for key, n in zip(AMD_WAIT_LIMITS, values))
        return f"[{counts}]()"
    generator.required_sync_imports.add("AMDScheduleBarrierMask")
    mask = next(
        (
            f"AMDScheduleBarrierMask.{key}"
            for key, n in AMD_MASKS.items()
            if n == values[0]
        ),
        f"AMDScheduleBarrierMask({values[0]})",
    )
    return f"({', '.join([mask, *map(str, values[1:])])})"


def generate_mojo_sync_call(generator, name, args):
    """Emit one target-specific synchronization operation, preserving its scope."""
    if name in MEMORY_BARRIERS:
        parameters = _memory_arguments(generator, name, args)
    elif name in AMD_WAIT or name in AMD_SCHEDULE:
        parameters = _amd_arguments(generator, name, args)
    elif name in NAMED_BARRIERS:
        if len(args) not in (1, 2):
            raise MojoRefusal(f"{name} expects a thread count and optional barrier id")
        count = generator.literal_int_value(args[0])
        if not valid_participants(count):
            raise MojoRefusal(
                f"{name} needs a constant thread count in whole warps from 32 to 1024"
            )
        index = ""
        if len(args) == 2:
            value = generator.literal_int_value(args[1])
            if value is not None and not 0 <= value < 16:
                raise MojoRefusal(f"{name} needs a barrier id from 0 to 15")
            if generator.expression_result_type(args[1]) not in {
                "int",
                "uint",
                "i32",
                "u32",
                "Int32",
                "UInt32",
            }:
                raise MojoRefusal(f"{name} needs a 32-bit integer barrier id")
            index = (
                str(value)
                if value is not None
                else f"Int32({generator.generate_expression(args[1])})"
            )
        parameters = f"[num_threads={count}]({index})"
    elif name == BULK_COMMIT:
        if args:
            raise MojoRefusal(f"{name} takes no arguments")
        parameters = "()"
    else:
        if len(args) not in (1, 2):
            raise MojoRefusal(
                f"{name} expects a pending group count and optional read flag"
            )
        count = generator.literal_int_value(args[0])
        if (
            not valid_pending_groups(count)
            or generator.expression_result_type(args[0]) == "bool"
        ):
            raise MojoRefusal(f"{name} needs a constant nonnegative Int32 group count")
        read = True
        if len(args) == 2:
            value = generator.literal_int_value(args[1])
            if (
                value not in (0, 1)
                or generator.expression_result_type(args[1]) != "bool"
            ):
                raise MojoRefusal(f"{name} needs a constant boolean read flag")
            read = bool(value)
        parameters = f"[n={count}, read={read}]()"
    generator.required_sync_imports.add(name)
    call = f"{name}{parameters}"
    # MAX returns the phase token as a native Int, CrossGL as a signed 64-bit word.
    return f"Int64({call})" if name == "mbarrier_arrive" else call
