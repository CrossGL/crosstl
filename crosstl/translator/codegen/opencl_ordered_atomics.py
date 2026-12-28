"""Keep the non-explicit C11 atomics on OpenCL C round trips.

OpenCL C 6.15.12 specifies sequential consistency for the default operations.
atomic_init instead initializes the object without an atomic store.
"""

from ..semantics.opencl_intrinsics import DEFAULT_ATOMICS
from .opencl_refusals import refuse
from .opencl_types import BOOL, INT, CLType, spell


def lower_default_atomic(gen, name, arguments):
    operation = name.removeprefix("opencl_")
    arity = DEFAULT_ATOMICS[operation]
    if len(arguments) != arity:
        refuse(f"function: {name} takes {arity} arguments, not {len(arguments)}")
    target, t, space = gen.lvalue(arguments[0])
    if space not in ("__global", "__local"):
        refuse(f"function: {name} requires a buffer or workgroup variable")
    flag = operation.startswith("atomic_flag_")
    fetch = operation.startswith("atomic_fetch_")
    if flag:
        if t != INT:
            refuse(f"function: {name} requires an int for atomic_flag")
        object_type = "atomic_flag"
    else:
        integer = t.is_integer and t.value.bits in (32, 64)
        floating = not fetch and t.is_float and t.value.bits == 32
        if not (t.is_scalar and (integer or floating)):
            refuse(f"function: {name} has no atomic overload for this type")
        object_type = "atomic_" + spell(t)
    values = [f"(volatile {space} {object_type}*)&{target}"]
    if arity == 3:
        expected, expected_type, expected_space = gen.lvalue(arguments[1])
        if expected_type != t or expected_space:
            refuse(
                f"function: {name} requires a private expected value of the same type"
            )
        values.append(f"&{expected}")
    if arity >= 2:
        values.append(gen.typed(arguments[-1], t))
    result = t
    if operation in {"atomic_store", "atomic_init", "atomic_flag_clear"}:
        result = CLType("void")
    elif arity == 3 or flag:
        result = BOOL
    return f"{operation}({', '.join(values)})", result
