"""Scalar sums of one CUDA thread block, in increasing local invocation order."""

import re

from ..common_ast import (
    AssignmentNode,
    BinaryOpNode,
    FunctionCallNode,
    IfNode,
    MemberAccessNode,
    ReturnNode,
    StructNode,
    TypeAliasNode,
    VariableNode,
)
from .CudaAst import CudaAsmNode, CudaBuiltinNode, SharedMemoryNode
from .keyword_renames import source_identifier_names
from .record_types import walk

__all__ = ["lower_block_scans"]

_HEADERS = {"<cub/cub.cuh>", "<cub/block/block_scan.cuh>"}
_SUMS = {
    "ExclusiveSum": "workgroupExclusiveAdd",
    "InclusiveSum": "workgroupInclusiveAdd",
}
_SCAN = re.compile(r"(?:::)?cub::BlockScan\s*<\s*([^,>]+?)\s*,\s*([1-9]\d{0,3})\s*>")
_INTS = {
    "int": "int",
    "int32_t": "int",
    "unsigned": "uint",
    "unsigned int": "uint",
    "uint32_t": "uint",
}


def _uniform(value):
    """Only constants and immutable block-wide CUDA built-ins."""
    if isinstance(value, CudaBuiltinNode):
        return value.builtin_name in ("blockIdx", "blockDim", "gridDim")
    if isinstance(value, BinaryOpNode):
        return _uniform(value.left) and _uniform(value.right)
    return isinstance(value, str) and value.isdecimal()


def _before_scan(function, index):
    """A previous return must retire the entire block, including in a caller."""
    for parameter in function.params:
        if getattr(parameter, "name", None) in ("blockIdx", "blockDim", "gridDim"):
            return False
    for statement in function.body[:index]:
        uniform_returns = ()
        if isinstance(statement, IfNode) and _uniform(statement.condition):
            arm = statement.if_body
            uniform_returns = arm if isinstance(arm, list) else (arm,)
        for item in walk(statement):
            if isinstance(item, VariableNode) and item.name in (
                "blockIdx",
                "blockDim",
                "gridDim",
            ):
                return False
            if isinstance(item, ReturnNode) and item not in uniform_returns:
                return False
            if isinstance(item, CudaAsmNode) or (
                isinstance(item, FunctionCallNode)
                and item.name in ("__trap", "__assertfail", "abort", "exit")
            ):
                return False
    return True


def _called_by_block(program, function):
    """Prove every use of a scanning helper is a direct, converged kernel call."""
    if function in program.kernels:
        return True
    found = False
    other = list(program.global_variables or [])
    for caller in [*program.kernels, *program.functions]:
        for index, statement in enumerate(caller.body or []):
            if (
                caller in program.kernels
                and isinstance(statement, FunctionCallNode)
                and statement.name == function.name
            ):
                if not _before_scan(caller, index):
                    return False
                found = True
                other.extend(statement.args)
            else:
                other.append(statement)
    return found and function.name not in source_identifier_names(other)


def _storage(node, alias):
    """One shared CUB TempStorage object."""
    return (
        isinstance(node, SharedMemoryNode)
        and str(node.vtype).removeprefix("typename ") == f"{alias}::TempStorage"
        and node.qualifiers == ["__shared__"]
        and not node.is_extern_shared_memory
        and not node.is_dynamic_shared_memory
        and node.size is None
        and node.value is None
        and not node.attributes
    )


def _sum(node, alias, storage):
    if not isinstance(node, FunctionCallNode) or len(node.args) != 2:
        return None
    method = node.name
    if not isinstance(method, MemberAccessNode) or method.is_pointer:
        return None
    scan = method.object
    if (
        isinstance(scan, FunctionCallNode)
        and scan.name == alias
        and scan.args == [storage]
    ):
        return _SUMS.get(method.member)
    return None


def _local(declarations, name, kind, *, output=False):
    """Select the scalar input/output overload, never CUB's array overload."""
    if not isinstance(name, str):
        return False
    local = declarations.get(name)
    if local is None or local.qualifiers or (output and local.is_const):
        return False
    spelling = str(local.vtype)
    return _INTS.get(spelling if output else spelling.removeprefix("const ")) == kind


def _lower(converter, program, function, alias):
    def refuse(reason):
        converter.refuse_import(f"CUDA cub::BlockScan in '{function.name}': {reason}")

    scan = _SCAN.fullmatch(str(alias.alias_type))
    if (
        not scan
        or scan[1] not in _INTS
        or int(scan[2]) > 1024
        or alias.qualifiers
        or alias.array_sizes
        or alias.declarator_type_suffix
    ):
        return refuse("expected a one-dimensional block scan of 32-bit integers")
    # The host still supplies the block size where the source options omit it.
    size = converter.threadgroup_size
    mismatch = size is not None and tuple(size) != (int(scan[2]), 1, 1)
    required = f"the scan requires a block of ({scan[2]}, 1, 1) threads"
    if mismatch and len(program.kernels) == 1:
        return refuse(required)

    body = function.body
    declared = body.index(alias)
    storage = None
    locals_by_name = {}
    for index, node in enumerate(body):
        if type(node) is VariableNode:
            locals_by_name[node.name] = node
        if index <= declared:
            continue
        if storage is None:
            if _storage(node, alias.name):
                storage = node
            continue
        operation = _sum(node, alias.name, storage.name)
        if not operation:
            continue
        if not _before_scan(function, index) or not _called_by_block(program, function):
            return refuse("every thread of a block must reach the scan together")
        if operation in converter.source_identifier_names:
            return refuse(f"the source can hide '{operation}'")
        if "cub" in converter.namespace_aliases or any(
            isinstance(item, (TypeAliasNode, StructNode))
            and item is not alias
            and item.name in ("int32_t", "uint32_t", "cub", "BlockScan")
            for item in walk([*program.typedefs, *program.structs, *body])
        ):
            return refuse("a program declaration can hide a CUDA type")
        operand, result = node.args
        kind = _INTS[scan[1]]
        if not _local(locals_by_name, operand, kind) or not _local(
            locals_by_name, result, kind, output=True
        ):
            return refuse("expected matching local input and output scalars")
        # Erase only the alias and storage whose only use is this one call.
        rest = [
            s for s in body if s is not alias and s is not storage and s is not node
        ]
        names = source_identifier_names([*function.params, *rest])
        if alias.name in names or storage.name in names:
            return refuse("the scan type or its temporary storage has another use")
        body[index] = AssignmentNode(result, FunctionCallNode(operation, [operand]))
        if mismatch:
            # The importer sees all kernels before entry selection. An unrelated
            # kernel may legitimately need a different block size. Keep this
            # check with the scan until unused entries have been removed.
            message = f'"CUDA cub::BlockScan: {required}"'
            body.insert(index, FunctionCallNode("static_assert", ["false", message]))
        body.remove(storage)
        body.remove(alias)
        return
    refuse("expected shared TempStorage and one scalar ExclusiveSum or InclusiveSum")


def lower_block_scans(converter, program):
    """Lower only complete blocks using a workgroup-wide integer prefix sum."""
    if not any(
        getattr(header, "content", None) in _HEADERS
        for header in program.includes or []
    ):
        return
    for function in [*program.functions, *program.kernels]:
        scans = [
            node
            for node in function.body or []
            if isinstance(node, TypeAliasNode)
            and str(node.alias_type).removeprefix("::").startswith("cub::BlockScan<")
        ]
        if len(scans) == 1:
            _lower(converter, program, function, scans[0])
        elif scans:
            converter.refuse_import(
                f"CUDA cub::BlockScan in '{function.name}': expected a single local scan type"
            )
