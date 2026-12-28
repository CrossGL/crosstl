"""Render MAX synchronization calls with their compile-time operands."""

from ..refusals import MojoRefusal
from ..semantics.mojo_sync import (
    AMD_MASKS,
    AMD_SCHEDULE,
    AMD_WAIT,
    AMD_WAIT_LIMITS,
    BULK_COMMIT,
    NAMED_BARRIERS,
    amd_sync_error,
    valid_participants,
    valid_pending_groups,
)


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
    if name in AMD_WAIT or name in AMD_SCHEDULE:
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
    return f"{name}{parameters}"
