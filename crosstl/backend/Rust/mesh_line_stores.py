"""Import a rust-gpu store of both primitive line indices together.

rust-gpu can split an ordinary UVec2 assignment into two scalar stores.
Shaders can use an explicit vector load and store to keep the pair intact.
Recognize only the complete copy from a typed local to a known output slot.
"""

from __future__ import annotations

import re
from copy import copy

from .RustAst import (
    ArrayAccessNode,
    AssignmentNode,
    BlockNode,
    FunctionCallNode,
    LetNode,
    UnsafeBlockNode,
    UseNode,
)

_COPY = re.compile(
    r'"(%\w+)\s*=\s*OpLoad\s+_\s+\{(\w+)\}"\s*,\s*'
    r'"OpStore\s+\{(\w+)\}\s+\1"\s*,\s*'
    r"\2\s*=\s*in\s*\(reg\)\s*&\s*(\w+)\s*,\s*"
    r"\3\s*=\s*in\s*\(reg\)\s*&\s*mut\s+(\w+)\[([0-9]{1,10})\]\s*,?"
)


def _store(local, statement, outputs, *, last):
    if not (
        isinstance(local, LetNode)
        and local.vtype == "UVec2"
        and local.value is not None
        and not local.is_mutable
        and local.else_body is None
        and isinstance(statement, UnsafeBlockNode)
    ):
        return None
    block = statement.block
    if not block.statements:
        call = block.returns_value
    elif len(block.statements) == 1 and block.returns_value is None:
        call = block.statements[0]
    else:
        return None
    if not (
        isinstance(call, FunctionCallNode)
        and call.name == "asm!"
        and len(call.args) == 1
        and isinstance(call.args[0], str)
    ):
        return None
    match = _COPY.fullmatch(call.args[0].strip())
    if not match:
        return None
    _, src, dst, value, array, index = match.groups()
    if (
        src == dst
        or value != local.name
        or array == value
        or int(index) >= outputs.get(array, 0)
    ):
        return None
    # In a terminal pair the local has exactly one use. Keep the initializer
    # in the store so downstream compilers can see literal endpoint indices.
    return AssignmentNode(
        ArrayAccessNode(array, str(int(index))), local.value if last else value
    )


def _core_asm(program, func):
    found = False
    for use in program.use_statements:
        if use.path == "core::arch::asm" and not use.alias and not use.attributes:
            found = True
            continue
        names = (
            (item.get("alias") or item["path"].split("::")[-1] for item in use.items)
            if use.items
            else (use.alias or use.path.split("::")[-1],)
        )
        if any(name in ("asm", "core") for name in names):
            return False
    return found and not any(isinstance(node, UseNode) for node in func.body)


def import_line_stores(program, func):
    """Recover the explicit store in a mesh body or a discarded assignment block."""
    outputs = {}
    for param in func.params:
        if (
            isinstance(param.vtype, str)
            and param.attributes
            and len(param.attributes) == 1
            and param.attributes[0].name == "spirv"
            and param.attributes[0].args == ["primitive_line_indices_ext"]
        ):
            count = re.fullmatch(r"&mut UVec2\[([0-9]{1,10})\]", param.vtype)
            if count:
                outputs[param.name] = int(count[1])
    if not outputs or not _core_asm(program, func):
        return func

    body = []
    for i, statement in enumerate(func.body):
        if isinstance(statement, LetNode) and isinstance(statement.name, str):
            outputs.pop(statement.name, None)
        elif isinstance(statement, BlockNode) and len(statement.statements) == 2:
            # Generated assignments yield their local. Only discard the
            # value when the block itself is a statement.
            local, write = statement.statements
            store = _store(local, write, outputs, last=True)
            if store is not None and statement.returns_value == local.name:
                statement = store
        elif i and isinstance(statement, UnsafeBlockNode):
            last = i == len(func.body) - 1
            store = _store(body[-1], statement, outputs, last=last)
            if store is not None:
                if last:
                    body.pop()
                statement = store
        body.append(statement)

    result = copy(func)
    result.body = body
    return result
