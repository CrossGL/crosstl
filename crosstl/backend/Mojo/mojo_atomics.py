"""Mojo's ``Atomic`` operations in CrossGL.

``Atomic`` (``std.atomic``) has static methods that take a pointer and methods of an ``Atomic`` value, which a program
reaches through ``pointer.bitcast[Atomic[T]]()[]``::

    old = Atomic.fetch_add[ordering=Ordering.RELAXED](outp + i, 1)
    old = Atomic.fetch_sub((outp + i).bitcast[Atomic[Int32]]()[], 1)

CrossGL's atomic functions take the memory itself, ``atomicAdd(outp[i], 1)``, and return its old value. They name no
memory order: a CrossGL atomic is relaxed, so an operation that also orders other memory is written with memory
barriers around it, as strong as Mojo's sequentially consistent default asks. No other thread can learn of an operation
whose memory is never read atomically, so a program that only counts, and drops every old value, needs no barriers.

``compare_exchange`` stores the memory's old value in its ``expected`` argument and returns whether it exchanged, so
it is a statement of its own: the old value is kept, compared, and assigned.
"""

from __future__ import annotations

from .mojo_value_types import scalar_and_width

__all__ = [
    "ATOMIC_RULES",
    "POINTER_RULES",
    "atomic_statement",
    "atomic_values_are_read",
    "pointed_memory",
]

_RETURNING = {"fetch_add": "atomicAdd", "fetch_sub": "atomicSub", "load": "atomicLoad"}
_VOID = {"max": "atomicMax", "min": "atomicMin", "store": "atomicStore"}


def pointed_memory(converter, node):
    """``(text, type)`` of the memory the pointer expression ``node`` addresses, ``p[i]`` for ``p + i``."""
    offsets = []
    while type(node).__name__ == "BinaryOpNode" and node.op == "+":
        if str(converter.expression_type(node.left)).startswith("ptr<"):
            offsets.insert(0, node.right)
            node = node.left
        else:
            offsets.insert(0, node.left)
            node = node.right
    if type(node).__name__ not in {"VariableNode", "MemberAccessNode"}:
        return None
    kind = converter.expression_type(node)
    if not isinstance(kind, str) or not kind.startswith("ptr<"):
        return None
    index = " + ".join(converter.generate_expression(offset) for offset in offsets)
    return f"{converter.generate_expression(node)}[{index or '0'}]", kind[4:-1]


def _address(converter, call):
    """``UnsafePointer(to=x)``, the address of the variable, member or element ``x``."""
    target = call.named_arguments.get("to")
    if target is None or call.arguments or len(call.named_arguments) != 1:
        return None
    kind = converter.expression_type(target)
    if type(target).__name__ not in {
        "VariableNode",
        "MemberAccessNode",
        "ArrayAccessNode",
    } or not isinstance(kind, str):
        return converter.refuse_library_call(
            call, "it does not take the address of a value whose type is known"
        )
    return f"(&{converter.generate_expression(target)})", f"ptr<{kind}>"


def _atomic_view(converter, node):
    """The pointer ``p`` of ``p.bitcast[Atomic[T]]()[]`` over memory of type ``T``, else ``None``."""
    if not converter.is_empty_array_access(node):
        return None
    call = node.array
    callee = getattr(call, "callee", None)
    if (
        type(callee).__name__ != "ArrayAccessNode"
        or getattr(callee.array, "member", None) not in {"bitcast", "unsafe_bitcast"}
        or getattr(call, "args", None)
    ):
        return None
    view = callee.index
    if (
        type(view).__name__ != "ArrayAccessNode"
        or getattr(view.array, "name", None) != "Atomic"
    ):
        return None
    pointer = callee.array.object
    element = getattr(view.index, "name", None)
    memory = pointed_memory(converter, pointer)
    if memory is None or element is None or converter.map_type(element) != memory[1]:
        return None
    return memory


def _memory(converter, call):
    if not converter.pointer_kernel_program:
        return None
    node = call.argument(0, "ptr")
    return pointed_memory(converter, node) or _atomic_view(converter, node)


def _order(call, name="ordering"):
    node = call.named_parameters.get(name)
    return "SEQUENTIAL" if node is None else getattr(node, "member", None)


def _refuse_memory(converter, call):
    return converter.refuse_library_call(
        call, "its operand is not an element of a buffer or of shared memory"
    )


def _operation(method, function):
    def rule(converter, call):
        memory = _memory(converter, call)
        if memory is None:
            return _refuse_memory(converter, call)
        if _order(call) != "RELAXED":
            return converter.refuse_library_call(
                call,
                "only a RELAXED one is a single CrossGL call, and this one is part of an expression",
            )
        return _call_text(converter, call, function, memory), (
            memory[1] if method in _RETURNING else None
        )

    return rule


def _call_text(converter, call, function, memory):
    operands = [converter.generate_expression(node) for node in call.arguments[1:]]
    return f"{function}({', '.join([memory[0], *operands])})"


def _compare_exchange(converter, call):
    return converter.refuse_library_call(
        call,
        "it assigns its 'expected' argument, so it is imported only as a statement or as the value of a declaration",
    )


POINTER_RULES = {"UnsafePointer": _address}

ATOMIC_RULES = {
    **{
        f"Atomic.{method}": _operation(method, function)
        for method, function in {**_RETURNING, **_VOID}.items()
    },
    "Atomic.compare_exchange": _compare_exchange,
}


def _called_member(node):
    """The node that names the method ``node`` calls, or ``None``."""
    kind = type(node).__name__
    if kind == "MethodCallNode":
        return node
    if kind != "CallNode":
        return None
    callee = node.callee
    return callee.array if type(callee).__name__ == "ArrayAccessNode" else callee


def atomic_values_are_read(program):
    """Whether ``program`` may use what an atomic operation returns.

    Every method with the name of a returning operation counts, whatever it is called on, unless its call is a
    statement that drops the value.
    """
    observing = {*_RETURNING, "compare_exchange", "compare_exchange_weak"}
    dropped, found, seen, pending = set(), set(), set(), [program]
    while pending:
        node = pending.pop()
        if isinstance(node, (list, tuple)):
            pending.extend(node)
            continue
        if not hasattr(node, "__dict__") or id(node) in seen:
            continue
        seen.add(id(node))
        if (
            getattr(node, "member", None) in observing
            or getattr(node, "method", None) in observing
        ):
            found.add(id(node))
        for name, value in vars(node).items():
            pending.append(value)
            if name.endswith("body") and isinstance(value, list):
                for statement in value:
                    if (
                        type(statement).__name__ == "AssignmentNode"
                        and statement.operator == "="
                        and getattr(statement.left, "name", None) == "_"
                    ):
                        statement = statement.right
                    dropped.add(id(_called_member(statement)))
    return bool(found - dropped)


def atomic_statement(converter, statement):
    """The CrossGL statements of an atomic operation needing fences, an explicit type or an exchange, else ``None``.

    ``statement`` is a bare call, ``_ = call``, ``x = call`` or ``var x = call``.
    """
    kind = type(statement).__name__
    target = None
    value = statement
    if kind == "AssignmentNode" and statement.operator == "=":
        value = statement.right
        if getattr(statement.left, "name", None) != "_":
            target = converter.generate_expression(statement.left)
            if converter.is_implicit_assignment_declaration(statement):
                target = f"var {target}"
    elif kind == "VariableDeclarationNode":
        value = getattr(statement, "initial_value", None)
        if type(statement.name).__name__ == "TupleNode":
            return None
        target = f"var {converter.map_identifier_name(statement.name)}"
        if statement.vtype:
            target = f"{converter.map_type(statement.vtype)} {target[4:]}"
    call = converter.library_call(value)
    if call is None or call.name not in ATOMIC_RULES:
        return None
    method = call.name.split(".")[1]
    exchange = method == "compare_exchange"
    # An unannotated local takes the pointee type, including on a relaxed
    # load or fetch. The CrossGL call alone can lose that type downstream.
    infer_result = target and target.startswith("var ") and method in _RETURNING
    orders = (
        {_order(call, "success_ordering"), _order(call, "failure_ordering")}
        if exchange
        else {_order(call)}
    )
    if not exchange and orders == {"RELAXED"} and not infer_result:
        return None
    memory = _memory(converter, call)
    if memory is None:
        _refuse_memory(converter, call)
        return []
    ordered = converter.atomic_values_read and not orders <= {"RELAXED"}
    fences = ["memoryBarrier()"] if ordered else []
    if not exchange:
        function = {**_RETURNING, **_VOID}[method]
        text = _call_text(converter, call, function, memory)
        if infer_result:
            target = f"{memory[1]} {target[4:]}"
        return [*fences, f"{target} = {text}" if target else text, *fences]
    return _exchange_statements(converter, call, memory, target, fences)


def _exchange_statements(converter, call, memory, target, fences):
    expected, desired = call.argument(1, "expected"), call.argument(2, "desired")
    if type(expected).__name__ != "VariableNode" or scalar_and_width(memory[1]) not in {
        ("int", 1),
        ("uint", 1),
        ("int64_t", 1),
        ("uint64_t", 1),
    }:
        converter.refuse_library_call(
            call, "its 'expected' argument is not a local integer variable"
        )
        return []
    name = converter.generate_expression(expected)
    exchanged = (
        f"atomicCompareExchange({memory[0]}, {name}, "
        f"{converter.generate_expression(desired)})"
    )
    if target is None:
        return [*fences, f"{name} = {exchanged}", *fences]
    if target.startswith("var "):
        target = f"bool {target[4:]}"
    old = converter.temporary_name("exchanged")
    return [
        *fences,
        f"{memory[1]} {old} = {exchanged}",
        *fences,
        f"{target} = ({old} == {name})",
        f"{name} = {old}",
    ]
