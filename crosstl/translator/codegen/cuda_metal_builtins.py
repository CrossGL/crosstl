"""CUDA and HIP output of the CrossGL built-ins that come from Metal: fences, weak compare-exchange, ``max3``.

The Metal importer carries three Metal Shading Language functions into CrossGL that CUDA and HIP do not declare, so
the generators wrote them as they stand and refused the program:

- ``atomicThreadFence(flags, order, scope)`` is MSL's ``atomic_thread_fence`` (MSL 3.2 section 6.15.2). The importer
  also writes one before and after each atomic function that is sequentially consistent over all memory, so every
  Metal ``atomic_fetch_add``, ``atomic_exchange`` and so on reached CUDA with two of them. CUDA's memory fences
  (CUDA C++ Programming Guide, "Memory Fence Functions"), which HIP declares as well, are sequentially consistent
  fences over all of the thread's memory accesses for the threads of one scope: ``__threadfence_block()`` for the
  block, ``__threadfence()`` for the device and ``__threadfence_system()`` for the host and peer devices. Each is at
  least as strong as an acquire, release, acquire-release or sequentially consistent fence over any memory flags, so
  the fence becomes the one for its scope: ``thread_scope_thread``, ``thread_scope_simdgroup`` and
  ``thread_scope_threadgroup`` take the block fence, ``thread_scope_device`` the device fence and
  ``thread_scope_system`` the system fence. A relaxed fence orders nothing ([atomics.fences]), so it is written as
  ``(void)0``. Surface memory has the device fence, as ``memoryBarrierImage`` already has.
- ``atomicCompareExchangeWeak(object, expected, desired)`` is MSL's ``atomic_compare_exchange_weak_explicit``: it
  stores ``desired`` when ``object`` holds ``expected`` and returns ``true``, and otherwise writes the value it found
  to ``expected`` and returns ``false``. CUDA's ``atomicCAS`` returns the old value, so a ``__device__`` helper per
  scalar type compares it with ``expected``, writes it back and returns the result. ``atomicCAS`` never fails
  spuriously, which a weak exchange allows but does not require. A ``float`` compares its bits, as C++ compares the
  object representation ([atomics.types.operations]); a ``long long`` runs on the ``unsigned long long`` overload.
  CrossGL's ``atomicCompSwap`` on a ``float`` compares bits as well (it is HLSL's
  ``InterlockedCompareExchangeFloatBitwise``), so :func:`float_compare_swap` gives the generators' ``atomicCAS`` a
  helper that runs it on the ``int`` overload.
- ``max3(x, y, z)`` and ``min3(x, y, z)`` are ``max(x, max(y, z))`` and ``min(x, min(y, z))`` (MSL section 6.2 and
  6.5), and are generated as those calls, so every operand is evaluated once and each type keeps its ``min`` and
  ``max`` lowering.

An operand the call cannot take (an unknown fence flag, order or scope, a compare-exchange object of a type CUDA has
no ``atomicCAS`` for, or an ``expected`` of another type or one that is not
assignable) is refused rather than written as a call that does not compile.
"""

from __future__ import annotations

import re

from ..ast import (
    ArrayAccessNode,
    BinaryOpNode,
    FunctionCallNode,
    IdentifierNode,
    MemberAccessNode,
    UnaryOpNode,
    VariableNode,
)

__all__ = [
    "METAL_BUILTIN_FUNCTIONS",
    "float_compare_swap",
    "wide_atomic_pointer",
    "generate_metal_builtin_call",
]

METAL_BUILTIN_FUNCTIONS = frozenset(
    {"atomicThreadFence", "atomicCompareExchangeWeak", "max3", "min3"}
)

_MEMORY_FLAGS = frozenset(
    {
        "mem_none",
        "mem_device",
        "mem_threadgroup",
        "mem_texture",
        "mem_threadgroup_imageblock",
        "mem_object_data",
    }
)
_MEMORY_ORDERS = frozenset(
    {
        "memory_order_relaxed",
        "memory_order_acquire",
        "memory_order_release",
        "memory_order_acq_rel",
        "memory_order_seq_cst",
    }
)
_SCOPE_FENCES = {
    "thread_scope_thread": "__threadfence_block()",
    "thread_scope_simdgroup": "__threadfence_block()",
    "thread_scope_threadgroup": "__threadfence_block()",
    "thread_scope_device": "__threadfence()",
    "thread_scope_system": "__threadfence_system()",
}

# Scalar kind -> (C type, atomicCAS operand type, operand of a value, value of an operand).
_COMPARE_EXCHANGE_TYPES = {
    "int": ("int", "int", "{}", "{}"),
    "uint": ("unsigned int", "unsigned int", "{}", "{}"),
    "uint64": ("unsigned long long", "unsigned long long", "{}", "{}"),
    "int64": (
        "long long",
        "unsigned long long",
        "static_cast<unsigned long long>({})",
        "static_cast<long long>({})",
    ),
    "float": ("float", "int", "__float_as_int({})", "__int_as_float({})"),
}
_INT64_NAMES = frozenset({"int64", "int64_t", "i64", "long long", "long long int"})


def _identifier(node):
    name = (
        getattr(node, "name", None)
        if isinstance(node, (IdentifierNode, VariableNode))
        else None
    )
    if name is None and isinstance(node, str):
        name = node
    if not isinstance(name, str):
        return None
    return name.lstrip(":").rsplit("::", 1)[-1]


def _memory_flags(node):
    """The set of memory flag names ``node`` ORs together, or ``None`` for any other operand."""
    if isinstance(node, BinaryOpNode) and getattr(node, "op", None) == "|":
        left, right = _memory_flags(node.left), _memory_flags(node.right)
        return None if left is None or right is None else left | right
    name = _identifier(node)
    return frozenset({name}) if name in _MEMORY_FLAGS else None


def _fence(raw_args, refusal):
    if len(raw_args) != 3:
        raise refusal([f"atomicThreadFence: it takes 3 operands, got {len(raw_args)}"])
    flags = _memory_flags(raw_args[0])
    order = _identifier(raw_args[1])
    scope = _identifier(raw_args[2])
    if flags is None:
        raise refusal(["atomicThreadFence: the memory flags are not mem_* constants"])
    if order not in _MEMORY_ORDERS:
        raise refusal(
            ["atomicThreadFence: the memory order is not a memory_order_* constant"]
        )
    if scope not in _SCOPE_FENCES:
        raise refusal(
            ["atomicThreadFence: the thread scope is not a thread_scope_* constant"]
        )
    if order == "memory_order_relaxed":
        return "(void)0"
    return _SCOPE_FENCES[scope]


def _assignable(codegen, node):
    """Whether ``node`` names one value a C++ reference can bind to."""
    if isinstance(node, (IdentifierNode, VariableNode, ArrayAccessNode)):
        return True
    if isinstance(node, MemberAccessNode):
        owner = getattr(node, "object", None) or getattr(node, "object_expr", None)
        if owner is None or not _assignable(codegen, owner):
            return False
        # A swizzle of several components is a temporary in CUDA and HIP, not an lvalue.
        owner_is_vector = (
            codegen.vector_type_info(codegen.expression_result_type(owner)) is not None
        )
        return not owner_is_vector or len(str(getattr(node, "member", ""))) == 1
    return False


def _type_text(codegen, node):
    found = codegen.expression_result_type(node)
    if found is None:
        return ""
    if not isinstance(found, str):
        found = codegen.type_name_string(found)
    return " ".join(str(found).split())


def _scalar_kind(codegen, node, atomic_kind):
    text = _type_text(codegen, node).rstrip("*& ").strip()
    if text.startswith("atomic<") and text.endswith(">"):
        text = text[len("atomic<") : -1].strip()
    if text in _INT64_NAMES or codegen.map_type(text) in _INT64_NAMES:
        return "int64"
    return atomic_kind(text)


def _compare_exchange_helper(codegen, kind):
    c_type, operand_type, to_operand, to_value = _COMPARE_EXCHANGE_TYPES[kind]
    name = f"cgl_atomic_compare_exchange_weak_{kind}"
    if name in codegen.helper_functions:
        return name
    object_operand = (
        "object"
        if operand_type == c_type
        else f"reinterpret_cast<{operand_type}*>(object)"
    )
    expected = to_operand.format("expected")
    codegen.helper_functions[name] = (
        f"__device__ inline bool {name}({c_type}* object, {c_type}& expected, {c_type} desired)\n"
        "{\n"
        f"    {operand_type} observed = atomicCAS({object_operand}, {expected}, "
        f"{to_operand.format('desired')});\n"
        f"    bool matched = observed == {expected};\n"
        f"    expected = {to_value.format('observed')};\n"
        "    return matched;\n"
        "}"
    )
    return name


def _compare_exchange(codegen, raw_args, args, refusal, atomic_kind):
    if len(raw_args) != 3:
        raise refusal(
            [f"atomicCompareExchangeWeak: it takes 3 operands, got {len(raw_args)}"]
        )
    target = raw_args[0]
    address_taken = (
        isinstance(target, UnaryOpNode)
        and getattr(target, "op", None) == "&"
        and not getattr(target, "is_postfix", False)
    )
    if address_taken:
        target = target.operand
    pointer = not address_taken and _type_text(codegen, target).endswith("*")
    if not address_taken and not pointer and not _assignable(codegen, target):
        raise refusal(
            ["atomicCompareExchangeWeak: the atomic object is not an assignable value"]
        )
    kind = _scalar_kind(codegen, target, atomic_kind)
    if kind not in _COMPARE_EXCHANGE_TYPES:
        raise refusal(
            [
                "atomicCompareExchangeWeak: the atomic object is not an int, uint, int64, uint64 or float "
                "scalar"
            ]
        )
    if not _assignable(codegen, raw_args[1]):
        raise refusal(
            ["atomicCompareExchangeWeak: the expected value is not an assignable value"]
        )
    if _scalar_kind(codegen, raw_args[1], atomic_kind) != kind:
        raise refusal(
            [
                "atomicCompareExchangeWeak: the expected value does not have the atomic object's type"
            ]
        )
    helper = _compare_exchange_helper(codegen, kind)
    address = args[0] if address_taken or pointer else f"&({args[0]})"
    return f"{helper}({address}, {args[1]}, {args[2]})"


def _signed_wide_atomic(codegen, intrinsic):
    name = f"cgl_{intrinsic}_int64"
    if name not in codegen.helper_functions:
        names = ["compare", "value"] if intrinsic.startswith("atomicCAS") else ["value"]
        parameters = ", ".join(f"long long {value}" for value in names)
        values = ", ".join(
            f"static_cast<unsigned long long>({value})" for value in names
        )
        codegen.helper_functions[name] = (
            f"__device__ inline long long {name}(long long* object, {parameters})\n"
            "{\n"
            f"    return static_cast<long long>({intrinsic}("
            f"reinterpret_cast<unsigned long long*>(object), {values}));\n"
            "}"
        )
    return name


def float_compare_swap(codegen, intrinsic, kind):
    """The function a ``kind`` atomic ``intrinsic`` call goes through: a bitwise helper for a ``float`` ``atomicCAS``.

    CrossGL's ``atomicCompSwap`` on a ``float`` compares the bits of the values, as HLSL's
    ``InterlockedCompareExchangeFloatBitwise`` does, and CUDA and HIP declare ``atomicCAS`` (with its ``_block`` and
    ``_system`` forms) for integers only, so the helper runs it on the ``int`` overload. Any other call keeps
    ``intrinsic``.

    The atomics that do the same to the bits of a signed and an unsigned integer take 64 bits as ``unsigned long
    long`` only, so an ``int64`` one goes through a helper that converts.

    CUDA has no ``atomicMin``, ``atomicMax`` or ``atomicSub`` of ``float``. The first two become a loop that exchanges
    the word with ``fminf`` or ``fmaxf`` of its value until no other thread changed it, the third the ``atomicAdd`` of
    the negated operand, which is the same operation.
    """
    if kind == "int64" and not str(intrinsic).startswith(("atomicMin", "atomicMax")):
        return _signed_wide_atomic(codegen, intrinsic)
    if kind != "float":
        return intrinsic
    step = re.fullmatch(r"atomic(Min|Max|Sub)(_\w+)?", str(intrinsic))
    if step is not None:
        return _float_step(codegen, step[1], step[2] or "")
    if not str(intrinsic).startswith("atomicCAS"):
        return intrinsic
    name = f"cgl_{intrinsic}_float"
    if name not in codegen.helper_functions:
        codegen.helper_functions[name] = (
            f"__device__ inline float {name}(float* object, float compare, float value)\n"
            "{\n"
            f"    return __int_as_float({intrinsic}(reinterpret_cast<int*>(object), "
            "__float_as_int(compare), __float_as_int(value)));\n"
            "}"
        )
    return name


def _float_step(codegen, operation, scope):
    """The helper that performs ``atomicMin``, ``atomicMax`` or ``atomicSub`` on a ``float`` in ``scope``."""
    name = f"cgl_atomic{operation}{scope}_float"
    if operation == "Sub":
        body = f"    return atomicAdd{scope}(object, -value);\n"
    else:
        body = (
            "    int* word = reinterpret_cast<int*>(object);\n"
            f"    int seen = atomicCAS{scope}(word, 0, 0);\n"
            "    while (true)\n"
            "    {\n"
            "        float held = __int_as_float(seen);\n"
            f"        int stored = __float_as_int(f{operation.lower()}f(held, value));\n"
            f"        int found = atomicCAS{scope}(word, seen, stored);\n"
            "        if (found == seen) return held;\n"
            "        seen = found;\n"
            "    }\n"
        )
    codegen.helper_functions.setdefault(
        name,
        f"__device__ inline float {name}(float* object, float value)\n{{\n{body}}}",
    )
    return name


def wide_atomic_pointer(target_pointer, target_type, kind):
    """``target_pointer`` cast to the 64-bit pointer type CUDA and HIP declare their atomics for.

    CUDA and HIP declare the 64-bit ``atomicAdd``, ``atomicMin``, ``atomicMax``, ``atomicAnd``, ``atomicOr``,
    ``atomicXor``, ``atomicExch`` and ``atomicCAS`` for ``long long*`` and ``unsigned long long*`` (CUDA C++
    Programming Guide, "Atomic Functions"). ``int64_t`` and ``uint64_t`` are ``long`` and ``unsigned long`` on
    64-bit Linux, the same width but distinct types, so a pointer to either is cast. ``target_type`` is the
    target's spelling in the generated source; any other ``kind`` keeps ``target_pointer``.
    """
    wide = {"int64": "long long", "uint64": "unsigned long long"}.get(kind)
    if wide is None or target_type in {wide, f"{wide} int"}:
        return target_pointer
    return f"reinterpret_cast<{wide}*>({target_pointer})"


def _three_operand(codegen, func_name, raw_args, refusal):
    if len(raw_args) != 3:
        raise refusal([f"{func_name}: it takes 3 operands, got {len(raw_args)}"])
    pairwise = func_name[:3]
    inner = FunctionCallNode(IdentifierNode(pairwise), [raw_args[1], raw_args[2]])
    return codegen.visit(
        FunctionCallNode(IdentifierNode(pairwise), [raw_args[0], inner])
    )


def generate_metal_builtin_call(codegen, func_name, raw_args, refusal, atomic_kind):
    """The CUDA or HIP spelling of a call to one of :data:`METAL_BUILTIN_FUNCTIONS`; ``None`` for any other call.

    ``refusal`` is the target's refusal class, raised with the reason when the call has no faithful lowering, and
    ``atomic_kind`` the generator's map from a scalar type name to its atomic kind (``"int"``, ``"uint"``,
    ``"uint64"``, ``"float"`` or ``None``).
    """
    if func_name not in METAL_BUILTIN_FUNCTIONS:
        return None
    if func_name == "atomicThreadFence":
        return _fence(raw_args, refusal)
    if func_name in {"max3", "min3"}:
        return _three_operand(codegen, func_name, raw_args, refusal)
    args = [codegen.visit(arg) for arg in raw_args]
    return _compare_exchange(codegen, raw_args, args, refusal, atomic_kind)
