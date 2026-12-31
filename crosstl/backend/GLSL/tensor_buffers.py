"""Import GL_ARM_tensors using a dense buffer at the tensor's descriptor.

The first rank words are the extents, outermost first. Element words
immediately follow, with the last coordinate varying fastest. An array
transfer walks that innermost dimension (SPV_ARM_tensors, OpTensorReadARM
and OpTensorWriteARM). The host supplies in-bounds coordinates.
"""

from __future__ import annotations

import re

from .OpenglAst import (
    ArrayAccessNode,
    AssignmentNode,
    ASTNode,
    BinaryOpNode,
    BlockNode,
    ForNode,
    FunctionCallNode,
    NumberNode,
    VariableNode,
)
from .unsupported_types import GLSLTypeUnsupportedError

_TENSOR = re.compile(r"tensorARM<\s*(float|int|uint)\s*,\s*([1-9][0-9]?)[uU]?\s*>")
_READ = "tensorReadARM"
_WRITE = "tensorWriteARM"
_SIZE = "tensorSizeARM"


def _refuse(name, reason):
    raise GLSLTypeUnsupportedError(name, "tensorARM", reason)


def _children(value):
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _children(item)
    elif isinstance(value, ASTNode):
        yield value


def _nodes(root):
    # Branches can be reachable both as a chain and as an individual body.
    seen = set()
    pending = [(root, None)]
    while pending:
        node, slot = pending.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        yield node, slot
        for key, value in vars(node).items():
            if key not in {"parent", "source_location"}:
                pending.extend((child, key) for child in _children(value))


def _name(value):
    return value.name if isinstance(value, VariableNode) else value


def _reference(name):
    return VariableNode("", name)


def _uint(i):
    return NumberNode(f"{i}u")


def _length(var):
    dims = getattr(var, "array_sizes", None) or []
    if not dims:
        return None
    if len(dims) == 1:
        value = str(getattr(dims[0], "value", dims[0])).rstrip("uU")
        if re.fullmatch(r"[1-9][0-9]{0,9}", value) and int(value) <= 0xFFFFFFFF:
            return int(value)
    return 0


def _fresh(used, prefix):
    index = 0
    name = prefix
    while name in used:
        index += 1
        name = f"{prefix}_{index}"
    used.add(name)
    return name


def _load(buffer, offset):
    return FunctionCallNode("buffer_load", [_reference(buffer), offset])


def _transfer(name, coords, value, rank, scalar, count, write, used):
    # Only the index of the first element needs a multidimensional address.
    # Keep the calculation in one local even when the destination aliases
    # the coordinate array.
    def coordinate(i):
        return ArrayAccessNode(_reference(coords), _uint(i))

    offset = coordinate(0)
    for dim in range(1, rank):
        product = BinaryOpNode(offset, "*", _load(name, _uint(dim)))
        offset = BinaryOpNode(product, "+", coordinate(dim))
    base = _fresh(used, "cgl_tensor_offset")
    statements = [VariableNode("uint", base, BinaryOpNode(_uint(rank), "+", offset))]

    def element(i):
        position = _reference(base)
        if i is not None:
            position = BinaryOpNode(position, "+", i)
        item = _reference(value)
        if count is not None:
            item = ArrayAccessNode(item, i if i is not None else _uint(0))
        if write:
            if scalar != "uint":
                item = FunctionCallNode(
                    "floatBitsToUint" if scalar == "float" else "uint", [item]
                )
            return FunctionCallNode("buffer_store", [_reference(name), position, item])
        word = _load(name, position)
        if scalar != "uint":
            word = FunctionCallNode(
                "uintBitsToFloat" if scalar == "float" else "int", [word]
            )
        return AssignmentNode(item, word)

    if count is None or count <= 4:
        statements.append(element(None))
        for i in range(1, count or 1):
            statements.append(element(_uint(i)))
    else:
        index = _fresh(used, "cgl_tensor_element")
        statements.append(
            ForNode(
                VariableNode("uint", index, _uint(0)),
                BinaryOpNode(_reference(index), "<", _uint(count)),
                AssignmentNode(_reference(index), _uint(1), "+="),
                [element(_reference(index))],
            )
        )
    return BlockNode(statements)


def _variable(arg, declarations, name):
    choices = declarations.get(_name(arg), []) if isinstance(arg, VariableNode) else []
    if len(choices) != 1:
        _refuse(
            name,
            "use a distinct named variable for the coordinates and transferred data",
        )
    return choices[0]


def _lower_call(call, slot, tensors, declarations, writes, used):
    op = _name(call.name)
    name = call.args[0].name
    scalar, rank, decl = tensors[name]
    if op == _SIZE and len(call.args) == 2:
        dim = call.args[1]
        if isinstance(dim, NumberNode):
            text = str(dim.value).rstrip("uU")
            if text.isdecimal() and (len(text) > 10 or int(text) >= rank):
                _refuse(name, "dimension exceeds the tensor rank")
        return _load(name, dim)
    if op not in (_READ, _WRITE) or len(call.args) != 3:
        _refuse(name, "use tensorSizeARM or a three-argument tensor read or write")
    if slot not in {"body", "statements", "if_body", "else_body"}:
        _refuse(name, "use each tensor transfer as a standalone statement")
    write = op == _WRITE
    if ("readonly" if write else "writeonly") in decl.qualifiers:
        _refuse(name, "the transfer conflicts with the tensor's memory qualifier")
    coords = _variable(call.args[1], declarations, name)
    value = _variable(call.args[2], declarations, name)
    if coords.vtype != "uint" or _length(coords) != rank:
        _refuse(name, "use a uint coordinate array with one element per dimension")
    count = _length(value)
    if value.vtype != scalar or count == 0 or (not write and value.is_const):
        _refuse(
            name, "use the tensor element type or a fixed one-dimensional array of it"
        )
    if write:
        writes.add(name)
    return _transfer(name, coords.name, value.name, rank, scalar, count, write, used)


def _rewrite(value, replacements, seen):
    if isinstance(value, list):
        return [_rewrite(n, replacements, seen) for n in value]
    if isinstance(value, tuple):
        return tuple(_rewrite(n, replacements, seen) for n in value)
    if isinstance(value, ASTNode):
        value = replacements.get(id(value), value)
        if id(value) not in seen:
            seen.add(id(value))
            for key, child in vars(value).items():
                if key not in ("parent", "source_location"):
                    setattr(value, key, _rewrite(child, replacements, seen))
    return value


def _resources(shader):
    tensors = {}
    for decl in shader.uniforms:
        match = _TENSOR.fullmatch(str(decl.vtype))
        if match is None:
            continue
        qualifiers = set(decl.qualifiers) - {"uniform"}
        if (
            getattr(decl, "is_array", False)
            or decl.name in tensors
            or qualifiers not in (set(), {"readonly"}, {"writeonly"})
        ):
            _refuse(
                decl.name,
                "use one unqualified, readonly or writeonly tensor per binding",
            )
        scalar, rank = match.groups()
        if int(rank) > 8:
            _refuse(decl.name, "the dense buffer importer supports ranks 1 through 8")
        tensors[decl.name] = (scalar, int(rank), decl)
    return tensors


def import_tensor_buffers(shader):
    tensors = _resources(shader)
    if not tensors:
        return
    used = {
        n.name for n, _ in _nodes(shader) if isinstance(getattr(n, "name", None), str)
    }
    replacements = {}
    writes = set()
    consumed = set()
    for fn in shader.functions:
        declarations = {}
        calls = []
        for n, slot in _nodes(fn):
            if isinstance(n, VariableNode) and n.vtype:
                declarations.setdefault(n.name, []).append(n)
            if (
                isinstance(n, FunctionCallNode)
                and n.args
                and isinstance(n.args[0], VariableNode)
                and n.args[0].name in tensors
            ):
                calls.append((n, slot))
        for call, slot in reversed(calls):
            consumed.add(id(call.args[0]))
            replacements[id(call)] = _lower_call(
                call, slot, tensors, declarations, writes, used
            )
    for n, _ in _nodes(shader):
        if not isinstance(n, VariableNode):
            continue
        if n.name in tensors:
            if n is not tensors[n.name][2] and id(n) not in consumed:
                _refuse(
                    n.name, "use the tensor directly in a read, write or size query"
                )
        elif str(n.vtype).startswith("tensorARM"):
            _refuse(
                n.name,
                "use a uniform 32-bit float, int or uint tensor with a literal rank",
            )
    _rewrite(shader.functions, replacements, set())
    # A required input extension would otherwise make the buffer-only
    # GLSL unusable on drivers without native tensors.
    shader.preprocessor = [
        line
        for line in getattr(shader, "preprocessor", ()) or ()
        if not re.match(r"^#\s*extension\s+GL_ARM_tensors\s*:", line)
    ]
    for name, (_, _, decl) in tensors.items():
        decl.vtype = (
            "RWStructuredBuffer<uint>" if name in writes else "StructuredBuffer<uint>"
        )
        # A write-only tensor still needs the extent words from its header.
        decl.qualifiers = ["uniform"]
