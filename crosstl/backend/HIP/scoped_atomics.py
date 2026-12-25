"""Clang's atomic built-ins with a memory order and a scope, ``__hip_atomic_fetch_add(p, v, __ATOMIC_RELAXED, scope)``.

A CrossGL atomic is relaxed and holds for the whole device, which includes each smaller scope. One with a stronger order
also orders the accesses around it, and one for the system also holds for the host: CrossGL has neither.
"""

__all__ = ["scoped_atomic_call"]

_OPERATIONS = {
    "fetch_add": "atomicAdd",
    "fetch_sub": "atomicSub",
    "fetch_and": "atomicAnd",
    "fetch_or": "atomicOr",
    "fetch_xor": "atomicXor",
    "fetch_min": "atomicMin",
    "fetch_max": "atomicMax",
    "exchange": "atomicExchange",
    "load": "atomicLoad",
    "store": "atomicStore",
}
_PREFIX = "__hip_atomic_"
_RELAXED = frozenset({"__ATOMIC_RELAXED", "0"})
_SYSTEM = frozenset({"__HIP_MEMORY_SCOPE_SYSTEM", "5"})


def _word(argument):
    text = getattr(argument, "name", getattr(argument, "value", argument))
    return str(text)


def scoped_atomic_call(converter, name, arguments):
    """The CrossGL call for the built-in ``name``, or ``None`` when it is not such a built-in."""
    if not isinstance(name, str) or not name.startswith(_PREFIX):
        return None
    operation = _OPERATIONS.get(name[len(_PREFIX) :])
    count = 1 if operation == "atomicLoad" else 2
    if operation is None or len(arguments) != count + 2:
        return converter.refuse_import(
            f"HIP {name}: CrossGL has no atomic function of this form", "0"
        )
    order, scope = map(_word, arguments[count:])
    if order not in _RELAXED:
        return converter.refuse_import(
            f"HIP {name} with the memory order {order}: CrossGL atomics are relaxed",
            "0",
        )
    if scope in _SYSTEM:
        return converter.refuse_import(
            f"HIP {name} for the whole system: CrossGL atomics hold for one device",
            "0",
        )
    operands = [
        converter.format_atomic_argument(argument, index)
        for index, argument in enumerate(arguments[:count])
    ]
    return f"{operation}({', '.join(operands)})"
