"""Read complete runs of scalar SPIR-V array stores as a single OpCopyMemory.

A producer can expand an array passed by value to two access chains, a load and
a store for every element. Reconstruct the copy before the control-flow and
target passes walk all those expressions. Only a fresh Function variable can
receive it. No pointer supplied by the caller can refer to that variable.
"""

from collections import Counter
from typing import NamedTuple

_MIN_ELEMENTS = 8


class _Array(NamedTuple):
    type_id: str
    storage: str
    element: str
    size: int
    local: bool


def _numbers(instructions):
    """Ordinary, non-negative integer constants. Never use a specialization default."""
    integers = {
        result
        for result, op, args, _ in instructions
        if op == "OpTypeInt" and len(args) == 2 and args[0] == "32"
    }
    return {
        result: int(args[1])
        for result, op, args, _ in instructions
        if op == "OpConstant"
        and len(args) == 2
        and args[0] in integers
        and len(args[1]) <= 10
        and args[1].isascii()
        and args[1].isdigit()
    }


def _arrays(instructions, numbers):
    """The eligible array pointers, indexed by the variable or parameter ID."""
    decorated = set()
    scalars = set()
    arrays = {}
    pointers = {}
    for result, op, args, _ in instructions:
        if op.startswith("OpDecorate"):
            decorated.update(args[:1])
        elif op == "OpGroupDecorate":
            decorated.update(args[1:])
        elif op in ("OpTypeInt", "OpTypeFloat"):
            scalars.add(result)
        elif op == "OpTypeArray" and len(args) == 2:
            element, length = args
            count = numbers.get(length, 0)
            if element in scalars and count >= _MIN_ELEMENTS:
                arrays[result] = element, count
        elif op == "OpTypePointer" and len(args) == 2:
            pointers[result] = tuple(args)

    roots = {}
    for result, op, args, _ in instructions:
        if op not in ("OpVariable", "OpFunctionParameter") or not args:
            continue
        storage, array = pointers.get(args[0], (None, None))
        if array not in arrays or storage not in ("Function", "Workgroup"):
            continue
        element, size = arrays[array]
        if not decorated.isdisjoint((result, args[0], array, element)):
            continue
        local = op == "OpVariable" and storage == "Function"
        roots[result] = _Array(array, storage, element, size, local)
    return roots, pointers


def _match(code, start, roots, pointers, numbers, uses):
    """The store must consume the load directly and no removed ID may escape."""
    _, _, first, line = code[start]
    if len(first) != 3 or numbers.get(first[2]) != 0 or first[1] not in roots:
        return None
    source = first[1]
    info = roots[source]
    end = start + 4 * info.size
    if end > len(code):
        return None
    second = code[start + 1][2]
    if len(second) != 3 or second[1] not in roots:
        return None
    dest = second[1]
    if dest == source or roots[dest].type_id != info.type_id or not roots[dest].local:
        return None
    if pointers.get(first[0]) != (info.storage, info.element):
        return None
    if pointers.get(second[0]) != ("Function", info.element):
        return None

    for i in range(info.size):
        pos = start + 4 * i
        read, op, src, _ = code[pos]
        write, write_op, dst, _ = code[pos + 1]
        value, load, args, _ = code[pos + 2]
        _, store, into, _ = code[pos + 3]
        if (
            op != "OpAccessChain"
            or write_op != "OpAccessChain"
            or load != "OpLoad"
            or store != "OpStore"
            or len(src) != 3
            or numbers.get(src[2]) != i
            or src[:2] != first[:2]
            or dst != [second[0], dest, src[2]]
            or args != [info.element, read]
            or into != [write, value]
            or uses[read] != 1
            or uses[write] != 1
            or uses[value] != 1
        ):
            return None
    return end, (None, "OpCopyMemory", [dest, source], line)


def recover_array_copies(instructions):
    """Leave partial, reordered, decorated or externally used transfers alone."""
    if len(instructions) < 4 * _MIN_ELEMENTS or not any(
        op == "OpTypeArray" for _, op, _, _ in instructions
    ):
        return instructions
    numbers = _numbers(instructions)
    roots, pointers = _arrays(instructions, numbers)
    if len(roots) < 2 or not any(root.local for root in roots.values()):
        return instructions
    uses = Counter(
        arg for _, _, args, _ in instructions for arg in args if arg.startswith("%")
    )
    kept = []
    start = 0
    for pos, (_, op, _, _) in enumerate(instructions):
        if pos < start or op != "OpAccessChain":
            continue
        match = _match(instructions, pos, roots, pointers, numbers, uses)
        if match is not None:
            end, copy = match
            kept.extend(instructions[start:pos])
            kept.append(copy)
            start = end
    if not start:
        return instructions
    kept.extend(instructions[start:])
    return kept
