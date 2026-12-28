"""Recover the Patch-decorated tessellation level interface of rust-gpu.

Only the leading, complete declarations are interface information. Keep any
other assembly for the ordinary inline-assembly diagnostic. Work on a copy so
rendering a program twice sees the same Rust entry point.
"""

from __future__ import annotations

import re
from copy import copy

from .RustAst import (
    ArrayNode,
    AttributeNode,
    FunctionCallNode,
    LetNode,
    UnsafeBlockNode,
    VariableNode,
)

_LEVELS = {
    "tess_level_outer": ("TessLevelOuter", "4"),
    "tess_level_inner": ("TessLevelInner", "2"),
}


def _assembly(call):
    if (
        not isinstance(call, FunctionCallNode)
        or call.name != "asm!"
        or len(call.args) != 1
        or not isinstance(call.args[0], str)
    ):
        return ()
    return tuple(
        part.strip() for part in call.args[0].strip().removesuffix(",").split(",")
    )


def _control_output(node, params):
    if (
        not isinstance(node, UnsafeBlockNode)
        or node.block.returns_value is not None
        or len(node.block.statements) != 1
    ):
        return None
    parts = _assembly(node.block.statements[0])
    if len(parts) != 2 or parts[0] != '"OpDecorate {level} Patch"':
        return None
    target = re.fullmatch(r"level\s*=\s*in\s*\(reg\)\s*([A-Za-z_]\w*)", parts[1])
    if not target:
        return None
    for param in params:
        if param.name != target[1] or len(param.attributes) != 1:
            continue
        attr = param.attributes[0]
        for level, (_, size) in _LEVELS.items():
            if (
                attr.name == "spirv"
                and attr.args == [level]
                and param.vtype == f"&mut f32[{size}]"
            ):
                return level
    return None


def _local(node):
    return (
        isinstance(node, LetNode)
        and isinstance(node.name, str)
        and node.else_body is None
        and node.vtype is None
    )


def _evaluation_input(node):
    if (
        not _local(node)
        or node.is_mutable
        or not isinstance(node.value, UnsafeBlockNode)
    ):
        return None
    block = node.value.block
    if len(block.statements) != 2 or block.returns_value != "levels":
        return None
    array, call = block.statements
    if (
        not _local(array)
        or array.name != "levels"
        or not array.is_mutable
        or not isinstance(array.value, ArrayNode)
        or array.value.elements != ["0.0f32"]
    ):
        return None
    parts = _assembly(call)
    if len(parts) != 6 or not re.fullmatch(
        r"ptr\s*=\s*in\s*\(reg\)\s*&\s*mut\s+levels", parts[5]
    ):
        return None
    for level, (builtin, size) in _LEVELS.items():
        if array.value.size == size and parts[:5] == (
            '"%var = OpVariable typeof{ptr} Input"',
            f'"OpDecorate %var BuiltIn {builtin}"',
            '"OpDecorate %var Patch"',
            '"%value = OpLoad _ %var"',
            '"OpStore {ptr} %value"',
        ):
            return level
    return None


def import_patch_levels(program, func, stage):
    """Map tessellation evaluation loads back to immutable built-in inputs."""
    if stage not in ("tessellation_control", "tessellation_evaluation"):
        return func
    if not any(
        use.path == "core::arch::asm" and not use.alias
        for use in program.use_statements
    ):
        return func
    if any(use.alias in ("asm", "core") for use in program.use_statements):
        return func

    params = list(func.params)
    seen = set()
    control = stage == "tessellation_control"
    for statement in func.body:
        level = (
            _control_output(statement, params)
            if control
            else _evaluation_input(statement)
        )
        if level is None:
            break
        if level in seen:
            return func
        seen.add(level)
        if control:
            continue
        if any(
            param.name == statement.name
            or any(
                attr.name == "spirv" and level in attr.args for attr in param.attributes
            )
            for param in params
        ):
            return func
        param = VariableNode(f"f32[{_LEVELS[level][1]}]", statement.name)
        param.attributes = [AttributeNode("spirv", [level])]
        params.append(param)
    if not seen:
        return func
    entry = copy(func)
    entry.params = params
    entry.body = func.body[len(seen) :]
    return entry
