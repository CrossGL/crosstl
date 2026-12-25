"""rust-gpu byte buffers made from storage buffers of words, ``ByteAddressableBuffer::from_slice(words)``.

spirv-std's ``ByteAddressableBuffer`` wraps a ``&[u32]`` or ``&mut [u32]`` and loads or stores a value of any type at a
byte offset that is a multiple of 4. CrossGL makes no byte buffer from another buffer, so the importer reads and
writes the words of the slice instead: ``load::<Vec2>(at)`` is ``vec2(uintBitsToFloat(words[at / 4u]),
uintBitsToFloat(words[at / 4u + 1u]))``. The type a load has no name for is the one its declaration, call or return
gives. A local that holds the byte buffer is a name for the slice.

Values of 32-bit scalars and vectors of them have one word for each component. Other types are refused, and so is an
operand of a vector, which is written once for each component, when it calls a function of the program.
"""

from __future__ import annotations

import re

from .RustAst import (
    ASTNode,
    BlockNode,
    FunctionCallNode,
    MemberAccessNode,
    ReferenceNode,
    UnsafeBlockNode,
)

__all__ = ["RustSliceByteBufferMixin"]

_CONSTRUCTOR = re.compile(r"(?:^|::)ByteAddressableBuffer::from_(?:mut_)?slice$")
_LOADS = frozenset({"load", "load_unchecked"})
_STORES = frozenset({"store", "store_unchecked"})
_NAME = re.compile(r"[A-Za-z_]\w*")
_VALUE = re.compile(r"(u|i|b|)vec([234])")
_FROM_WORD = {"uint": "{}", "int": "int({})", "float": "uintBitsToFloat({})"}
_TO_WORD = {"uint": "{}", "int": "uint({})", "float": "floatBitsToUint({})"}


class RustSliceByteBufferMixin:
    """Members of ``RustToCrossGLConverter`` for byte buffers over slices of words."""

    def byte_slice(self, node):
        """The CrossGL name of the ``u32`` slice the byte buffer ``node`` wraps, or ``None`` for another value."""
        while isinstance(node, ReferenceNode):
            node = node.expression
        if isinstance(node, UnsafeBlockNode):
            return self.byte_slice(node.block)
        if isinstance(node, BlockNode) and len(node.statements) == 1:
            return self.byte_slice(node.statements[0])
        if isinstance(node, str):
            for scope in reversed(self.name_alias_scopes):
                if node in scope:
                    return scope.get(("byte slice", node))
            return None
        if not isinstance(node, FunctionCallNode):
            return None
        if isinstance(node.name, MemberAccessNode):
            if node.name.member != "as_ref" or node.args:
                return None
            return self.byte_slice(node.name.object)
        path = self.resolve_imported_module_path(str(node.name))
        if not _CONSTRUCTOR.search(path) or len(node.args) != 1:
            return None
        words = node.args[0]
        while isinstance(words, ReferenceNode):
            words = words.expression
        if not isinstance(words, str) or _NAME.fullmatch(words) is None:
            return self.refuse_import(
                "ByteAddressableBuffer::from_slice of a value that is not a variable",
                placeholder=None,
            )
        return self.generate_expression(words)

    def bind_byte_slice(self, stmt):
        """Whether ``let buffer = ByteAddressableBuffer::from_slice(words);`` made ``buffer`` a name for the slice."""
        if (
            not isinstance(stmt.name, str)
            or _NAME.fullmatch(stmt.name) is None
            or not isinstance(stmt.value, (FunctionCallNode, UnsafeBlockNode))
        ):
            return False
        words = self.byte_slice(stmt.value)
        if words is None:
            return False
        scope = self.current_name_alias_scope()
        scope[stmt.name] = words
        scope[("byte slice", stmt.name)] = words
        return True

    def byte_slice_access(self, call):
        """``(method, words, type argument)`` of a load or store of a byte buffer over a slice, else ``None``."""
        if not isinstance(call, FunctionCallNode) or not isinstance(
            call.name, MemberAccessNode
        ):
            return None
        method, type_arguments = self.split_function_type_arguments(
            str(call.name.member)
        )
        if (method, len(call.args)) not in {
            *((load, 1) for load in _LOADS),
            *((store, 2) for store in _STORES),
        }:
            return None
        words = self.byte_slice(call.name.object)
        if words is None:
            return None
        return method, words, type_arguments[0] if type_arguments else None

    def note_byte_load_type(self, value, type_name):
        """Remember the type the context of a load gives it."""
        if isinstance(value, FunctionCallNode) and isinstance(type_name, str):
            value.byte_load_type = type_name

    def byte_load_type(self, call):
        access = self.byte_slice_access(call)
        if access is None or access[0] not in _LOADS:
            return None
        return access[2] or getattr(call, "byte_load_type", None)

    def format_byte_slice_access(self, call):
        """The reads or writes of the words of a slice that ``call`` loads or stores, else ``None``."""
        access = self.byte_slice_access(call)
        if access is None:
            return None
        method, words, type_argument = access
        value_type = (
            self.byte_load_type(call)
            if method in _LOADS
            else type_argument or self.infer_value_type(call.args[1])
        )
        parts = self._word_parts(value_type)
        if parts is None:
            return self.refuse_import(
                f"ByteAddressableBuffer::{method} of {value_type or 'a type the call does not name'}; only 32-bit "
                "scalars and vectors of them are read and written word by word",
                placeholder="0",
            )
        component, lanes = parts
        if lanes > 1 and self.may_have_effects(call.args):
            return self.refuse_import(
                f"ByteAddressableBuffer::{method} of a vector with an operand that calls a function of the program",
                placeholder="0",
            )
        first = f"({self.generate_expression(call.args[0])}) / 4u"
        places = [
            f"{words}[{first}{f' + {lane}u' if lane else ''}]" for lane in range(lanes)
        ]
        if method in _LOADS:
            values = [_FROM_WORD[component].format(place) for place in places]
            if lanes == 1:
                return values[0]
            return f"{self.map_type(value_type)}({', '.join(values)})"
        value = f"({self.generate_expression(call.args[1])})"
        return "; ".join(
            f"{place} = "
            + _TO_WORD[component].format(
                value if lanes == 1 else f"{value}.{'xyzw'[lane]}"
            )
            for lane, place in enumerate(places)
        )

    def may_have_effects(self, node):
        """Whether ``node`` calls a function of the program, or an instruction such as an atomic operation."""
        if isinstance(node, (list, tuple)):
            return any(map(self.may_have_effects, node))
        if not isinstance(node, ASTNode):
            return False
        if isinstance(node, FunctionCallNode):
            method = isinstance(node.name, MemberAccessNode)
            name = str(node.name.member if method else node.name)
            path = self.resolve_imported_module_path(name)
            if (
                name.rsplit("::", 1)[-1] in self.user_function_names
                or path in self.user_function_names
                or "arch::" in path
                or "atomic" in path
            ):
                return True
        return any(map(self.may_have_effects, vars(node).values()))

    def _word_parts(self, value_type):
        """``(component type, lanes)`` of a value made of 32-bit components, else ``None``."""
        if not isinstance(value_type, str):
            return None
        mapped = str(self.map_type(value_type)).strip()
        if mapped in _FROM_WORD:
            return mapped, 1
        vector = _VALUE.fullmatch(mapped)
        if vector is None or vector.group(1) == "b":
            return None
        component = {"u": "uint", "i": "int", "": "float"}[vector.group(1)]
        return component, int(vector.group(2))
