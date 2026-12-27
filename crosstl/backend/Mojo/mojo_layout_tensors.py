"""Mojo's ``LayoutTensor``, a pointer with a layout, as the pointer and the element numbers it computes.

``LayoutTensor[DType.float32, Layout.row_major(2, 3), MutAnyOrigin]`` (the ``layout`` package) addresses the memory
behind its pointer with one index for each dimension: ``tile[i, j]`` is the element ``i * 3 + j``. The number is known
from the type, so :func:`lower_layout_tensors` rewrites the program before anything else reads it::

    tile: LayoutTensor[DType.float32, layout, MutAnyOrigin]   tile: UnsafePointer[Float32, MutAnyOrigin]
    LayoutTensor[..., address_space=AddressSpace.SHARED]      stack_allocation[6, Float32,
        .stack_allocation()                                       address_space=AddressSpace.SHARED]()
    LayoutTensor[...](pointer)                                pointer
    tile[i, j][0]                                             tile[i * 3 + j]
    tile.ptr, tile.dim[0](), tile.dim(0), tile.size()         tile, 2, 2, 6

An element is a ``SIMD`` value of one lane, so ``tile[i, j]`` and its lane ``tile[i, j][0]`` are the same number. The
sizes and strides must be known at compile time. A tensor with elements of several lanes, a part of a tensor and the
other methods are refused.
"""

from __future__ import annotations

import re

from ..common_ast import ArrayAccessNode, BinaryOpNode, VectorConstructorNode
from .mojo_compile_time import compile_time_integer, compile_time_text
from .pointer_kernels import split_type_arguments

__all__ = ["lower_layout_tensors"]

_ELEMENTS = {
    "DType.bool": "Bool",
    "DType.int8": "Int8",
    "DType.uint8": "UInt8",
    "DType.int16": "Int16",
    "DType.uint16": "UInt16",
    "DType.int32": "Int32",
    "DType.uint32": "UInt32",
    "DType.int64": "Int64",
    "DType.uint64": "UInt64",
    "DType.float16": "Float16",
    "DType.bfloat16": "BFloat16",
    "DType.float32": "Float32",
    "DType.float64": "Float64",
}
_TYPE_FIELDS = ("vtype", "return_type")
_LAYOUT = re.compile(r"Layout\.(row_major|col_major)\((.*)\)", re.S)
_SPACE = "address_space"
_SHARED = "AddressSpace.SHARED"


class _Tensor:
    """The type of a tensor: its element type, sizes, strides and the arguments of its pointer after the element."""

    def __init__(self, element, sizes, strides, origin, space):
        self.element, self.sizes, self.strides = element, sizes, strides
        self.origin, self.space = origin, space

    @property
    def count(self):
        return (
            sum((size - 1) * stride for size, stride in zip(self.sizes, self.strides))
            + 1
        )

    @property
    def pointer(self):
        space = f", {_SPACE}={self.space}" if self.space else ""
        return f"UnsafePointer[{self.element}, {self.origin}{space}]"


def _kind(node):
    return type(node).__name__


def _is_node(value):
    return hasattr(value, "__dict__")


def lower_layout_tensors(program, refuse):
    """Rewrite the ``LayoutTensor`` values of ``program``; ``refuse(reason)`` reports one without a CrossGL form."""
    if not any(
        getattr(item, "name", item) == "LayoutTensor"
        for node in getattr(program, "includes", None) or []
        for item in getattr(node, "items", None) or []
    ):
        return
    module = _Lowering(refuse)
    aliases = [
        node
        for node in getattr(program, "global_variables", None) or []
        if module.declare(node)
    ]
    for field in ("functions", "global_variables", "global_vars"):
        nodes = getattr(program, field, None)
        if nodes:
            kept = [node for node in nodes if not any(node is a for a in aliases)]
            setattr(program, field, kept)
    for node in program.functions:
        if _kind(node) == "FunctionNode":
            _Lowering(refuse, module).function(node)


class _Lowering:
    """The names of layouts, tensor types, sizes and tensors that are visible in the module or in a function."""

    def __init__(self, refuse, outer=None):
        self.refuse = refuse
        self.texts = dict(outer.texts) if outer else {}
        self.integers = dict(outer.integers) if outer else {}
        self.elements = dict(outer.elements) if outer else {}
        self.tensors = {}

    # Types and layouts ----------------------------------------------------------------------------------------------
    def declare(self, node):
        """Record a compile-time name; ``True`` when it names a layout or a tensor type, which leaves the program."""
        if _kind(node) != "VariableDeclarationNode" or not (
            getattr(node, "is_comptime", False) or getattr(node, "is_alias", False)
        ):
            return False
        text = self.layout_text(node.initial_value)
        if text is None:
            return False
        if self.layout(text) is not None or text.startswith("LayoutTensor["):
            self.texts[node.name] = text
            return True
        if text in _ELEMENTS:
            self.elements[node.name] = text
            return False
        value = compile_time_integer(text, self.integers)
        if value is not None:
            self.integers[node.name] = value
        return False

    def layout_text(self, node):
        """The source text of ``node``, also when it holds a call such as ``Layout.row_major(2, 3)``."""
        if _kind(node) == "MethodCallNode" and compile_time_text(node.object):
            arguments = [self.layout_text(argument) for argument in node.args or []]
            if None in arguments:
                return None
            receiver = compile_time_text(node.object)
            return f"{receiver}.{node.method}({', '.join(arguments)})"
        if _kind(node) == "AssignmentNode" and node.operator == "=":
            sides = self.layout_text(node.left), self.layout_text(node.right)
            return None if None in sides else f"{sides[0]}={sides[1]}"
        if _kind(node) == "ArrayAccessNode":
            index = node.index
            parts = index.elements if _kind(index) == "TupleNode" else [index]
            texts = [self.layout_text(part) for part in [node.array, *parts]]
            return None if None in texts else f"{texts[0]}[{', '.join(texts[1:])}]"
        return compile_time_text(node)

    def layout(self, text):
        """``(sizes, strides)`` of a layout, or ``None``."""
        match = _LAYOUT.fullmatch(self.texts.get(text.strip()) or text.strip())
        if match is None:
            return None
        sizes = [
            compile_time_integer(size, self.integers)
            for size in split_type_arguments(match.group(2))
        ]
        if not sizes or None in sizes or min(sizes) < 1:
            return None
        strides, stride = [], 1
        row_major = match.group(1) == "row_major"
        for size in reversed(sizes) if row_major else sizes:
            strides.append(stride)
            stride *= size
        return sizes, strides[::-1] if row_major else strides

    def tensor(self, text):
        """The :class:`_Tensor` of a type text, ``None`` for another type; a tensor it cannot model is refused."""
        text = str(text or "").strip()
        if text in self.texts:
            text = self.texts[text]
        if not (text.startswith("LayoutTensor[") and text.endswith("]")):
            return None
        positional, named = [], {}
        for argument in split_type_arguments(text[len("LayoutTensor[") : -1]):
            name = re.match(r"([A-Za-z_]\w*)\s*=\s*(?!=)", argument)
            if name:
                named[name[1]] = argument[name.end() :].strip()
            else:
                positional.append(argument)
        positional = [*positional, "", "MutAnyOrigin"][: max(len(positional), 3)]
        element = named.pop("dtype", positional[0])
        if element in self.elements:
            element = self.elements[element]
        element = _ELEMENTS.get(element)
        layout = self.layout(named.pop("layout", positional[1]))
        origin = named.pop("origin", positional[2] or "MutAnyOrigin")
        space = named.pop(_SPACE, None)
        if element is None or layout is None or named or len(positional) > 3:
            self.refuse(
                f"the Mojo tensor type '{text}' has no CrossGL form: only a tensor of numbers whose row-major or "
                "column-major sizes are known at compile time has one"
            )
            return None
        return _Tensor(element, *layout, origin, space)

    # Functions ------------------------------------------------------------------------------------------------------
    def function(self, node):
        for parameter in node.params or []:
            self.hide(parameter.name)
            tensor = self.typed(parameter)
            if tensor is not None:
                self.tensors[parameter.name] = tensor
        self.typed(node)
        node.body = self.statements(node.body)

    def hide(self, name):
        for names in (self.texts, self.integers, self.elements, self.tensors):
            names.pop(name, None)

    def typed(self, node):
        """Give a declaration of a tensor its pointer type, and return the tensor."""
        found = None
        for field in _TYPE_FIELDS:
            tensor = self.tensor(getattr(node, field, None))
            if tensor is not None:
                setattr(node, field, tensor.pointer)
                found = tensor
        return found

    def statements(self, body):
        return [node for node in map(self.visit, body or []) if node is not None]

    def visit(self, node):
        if isinstance(node, (list, tuple)):
            visited = [item for item in map(self.visit, node) if item is not None]
            return type(node)(visited)
        if not _is_node(node):
            return node
        if self.declare(node):
            return None
        replaced = self.replacement(node)
        if replaced is not None:
            return replaced
        seen = {}
        for field, value in list(vars(node).items()):
            # Two fields of a declaration name the same initial value.
            if field == "parent" or not (
                _is_node(value) or isinstance(value, (list, tuple))
            ):
                continue
            if id(value) not in seen:
                seen[id(value)] = self.visit(value)
            setattr(node, field, seen[id(value)])
        if _kind(node) == "VariableDeclarationNode" and isinstance(node.name, str):
            self.declared(node)
        return node

    def declared(self, node):
        tensor = self.typed(node) or getattr(node.initial_value, "layout_tensor", None)
        if tensor is None and _kind(node.initial_value) == "VariableNode":
            tensor = self.tensors.get(node.initial_value.name)
        self.hide(node.name)
        if tensor is not None:
            self.tensors[node.name] = tensor

    # Expressions ----------------------------------------------------------------------------------------------------
    def value(self, node):
        """The tensor that ``node`` names, or ``None``."""
        return self.tensors.get(node.name) if _kind(node) == "VariableNode" else None

    def replacement(self, node):
        """What the tensor expression ``node`` becomes, or ``None``."""
        kind = _kind(node)
        if kind == "ArrayAccessNode":
            if self.element(node.array) and str(node.index) == "0":
                return self.visit(node.array)
            tensor = self.value(node.array)
            return None if tensor is None else self.access(node, tensor)
        if kind == "MemberAccessNode" and self.value(node.object) is not None:
            if node.member == "ptr":
                return node.object
            return self.member(node.object, node.member)
        if kind == "VectorConstructorNode":
            tensor = self.tensor(node.type_name)
            if tensor is not None and len(node.args or []) == 1:
                pointer = self.visit(node.args[0])
                if _is_node(pointer):
                    pointer.layout_tensor = tensor
                return pointer
        if kind == "MethodCallNode":
            tensor = self.value(node.object)
            if tensor is not None:
                return self.query(node, tensor, node.method, node.args or [])
            if node.method == "stack_allocation" and not node.args:
                return self.allocation(self.layout_text(node.object))
        callee = getattr(node, "callee", None)
        if kind == "CallNode" and _kind(callee) == "ArrayAccessNode":
            member = callee.array
            if _kind(member) == "MemberAccessNode":
                tensor = self.value(member.object)
                if tensor is not None:
                    arguments = [callee.index, *(node.args or [])]
                    return self.query(node, tensor, member.member, arguments)
        return None

    def element(self, node):
        """Whether ``node`` is one element of a tensor, ``tile[i, j]``."""
        return _kind(node) == "ArrayAccessNode" and self.value(node.array) is not None

    def access(self, node, tensor):
        index = node.index
        parts = index.elements if _kind(index) == "TupleNode" else [index]
        if len(parts) != len(tensor.sizes):
            self.refuse(
                f"the Mojo tensor '{node.array.name}' has {len(tensor.sizes)} dimensions and is read with {len(parts)} "
                "indices; a part of a tensor has no CrossGL form"
            )
            return None
        number, constant = None, 0
        for part, stride in zip(map(self.visit, parts), tensor.strides):
            value = None if _is_node(part) else compile_time_integer(str(part), {})
            if value is not None:
                constant += value * stride
                continue
            term = part if stride == 1 else BinaryOpNode(part, "*", str(stride))
            number = term if number is None else BinaryOpNode(number, "+", term)
        if number is None:
            number = str(constant)
        elif constant:
            number = BinaryOpNode(number, "+", str(constant))
        return ArrayAccessNode(node.array, number)

    def query(self, node, tensor, name, arguments):
        if name == "size" and not arguments:
            return str(_product(tensor.sizes))
        if name == "dim" and len(arguments) == 1:
            number = self.layout_text(arguments[0])
            number = number and compile_time_integer(number, self.integers)
            if number is not None and 0 <= number < len(tensor.sizes):
                return str(tensor.sizes[number])
        return self.member(node, name)

    def member(self, node, name):
        self.refuse(
            f"the Mojo tensor member '{name}' has no CrossGL form in the importer: a tensor has its elements, 'ptr', "
            "'dim' and 'size'"
        )
        return node

    def allocation(self, text):
        tensor = self.tensor(text)
        if tensor is None:
            return None
        if tensor.space == _SHARED:
            type_text = f"stack_allocation[{tensor.count}, {tensor.element}, {_SPACE}={_SHARED}]"
            value = VectorConstructorNode(type_text, [])
        else:
            value = VectorConstructorNode(
                f"InlineArray[{tensor.element}, {tensor.count}]", ["0"]
            )
        value.layout_tensor = tensor
        return value


def _product(sizes):
    total = 1
    for size in sizes:
        total *= size
    return total
