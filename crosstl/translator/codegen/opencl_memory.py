"""Memory of the OpenCL C emitter: pointers, private program variables and workgroup variables of a kernel body.

An OpenCL C pointer names the address space it points into (OpenCL C 3.0 section 6.7), so a pointer local takes the
space its qualifiers name or, without one, the space of the memory it is initialized with. ``ptr<T>`` parameters
have no space of their own and are written ``T*``, the generic address space, which takes private, ``__local`` and
``__global`` addresses.

OpenCL C has no program-scope variable that each work-item has its own copy of. Such a variable becomes a local
variable of every kernel that reaches it, and a function that names it takes its address, as it takes the kernel's
buffers. A ``__local`` variable may only be declared in the outermost scope of a kernel (section 6.11), so the ones a
kernel body declares are declared there, whatever block names them.
"""

from __future__ import annotations

from dataclasses import replace

from ..ast import ArrayAccessNode, IdentifierNode, MemberAccessNode, TernaryOpNode
from .opencl_names import cl_name
from .opencl_refusals import refuse
from .opencl_types import CLType, convert_type, declaration, value
from .pointer_reinterpret import (
    PointerReinterpretationError,
    addresses_one_variable,
)

BLOCK_ADDRESS = "pointer: the address of the constant block's"

__all__ = ["ADDRESS_SPACES", "OpenCLMemoryMixin", "WORKGROUP_QUALIFIERS"]

ADDRESS_SPACES = {
    "buffer": "__global",
    "storage": "__global",
    "device": "__global",
    "shared": "__local",
    "workgroup": "__local",
    "threadgroup": "__local",
    "groupshared": "__local",
    "constant": "__constant",
}
WORKGROUP_QUALIFIERS = frozenset(
    name for name, space in ADDRESS_SPACES.items() if space == "__local"
)
_LONG = value("i", 64)


class OpenCLMemoryMixin:
    """Lowers pointers and the variables that a kernel shares with the functions it calls."""

    # Pointers -----------------------------------------------------------------------------------------------------
    def address_of(self, node):
        """The pointer ``&node`` and its type."""
        self.refuse_block_address(node)
        qualifiers = {}
        text, t, space = self.lvalue(node, qualifiers)
        pointer = CLType("pointer", element=t, space=space, **qualifiers)
        if t.kind in ("pointer", "array"):
            refuse(f"pointer: the address of a {t.kind} has no OpenCL C lowering")
        if self._is_vector_lane(node):
            refuse("pointer: the address of a vector component")
        if text.startswith("(*") and text.endswith(")"):
            return text[2:-1], pointer
        return f"(&{text})", pointer

    def refuse_block_address(self, node):
        """Refuse a pointer into a constant block, which is a private copy that pads the elements of its arrays."""
        while isinstance(node, (ArrayAccessNode, MemberAccessNode)):
            node = (
                node.array_expr
                if isinstance(node, ArrayAccessNode)
                else node.object_expr
            )
        symbol = self.lookup(node.name) if isinstance(node, IdentifierNode) else None
        if symbol is not None and symbol.kind == "uniform":
            refuse(f"{BLOCK_ADDRESS} '{node.name}'")

    @staticmethod
    def reach_pointer(pointer, qualifiers, reason):
        """Record qualifiers of the addressed object, never of an index expression."""
        if qualifiers is not None:
            qualifiers.update(const=pointer.const, volatile=pointer.volatile)
        elif pointer.const:
            refuse(f"assignment: {reason}")

    def dereference(self, node):
        """The text and type of ``*node`` and the pointer through which it is accessed."""
        text, t = self.pointer_value(node)
        if t is None or t.kind == "null":
            refuse("pointer: a dereference of a value that is not a pointer")
        return f"(*{text})", t.element, t

    def _expr_PointerReinterpretNode(self, node):
        """``(T*)p``, a pointer into the memory of ``p``, where both elements are numbers or vectors of two or four.

        A variable may be a vector of three, because no other follows it.
        """
        text, source = self.pointer_value(node.expression)
        target = convert_type(node.target_type, self.structs, self.constant_values)
        plain = source is not None and source.kind == "pointer"
        single = addresses_one_variable(node.expression)
        if not plain or not all(
            t.kind == "value"
            and (t.value.lanes != 3 or (t is source.element and single))
            and not t.is_bool
            for t in (source.element, target.element)
        ):
            raise PointerReinterpretationError(
                "opencl does not implement storage-backed pointer reinterpretation",
                target_backend="opencl",
                reason="target-lowering-unavailable",
                source_location=getattr(node, "source_location", None),
            )
        view = replace(
            target,
            space=source.space,
            const=source.const or target.const,
            volatile=source.volatile or target.volatile,
        )
        return f"(({declaration(view, '').strip()})({text}))", view

    def pointer_value(self, node):
        """``node`` as a pointer, an array as the address of its first element; the type is None for a value."""
        text, t = self.expression(node)
        if t.kind in ("pointer", "null"):
            return text, t
        if t.kind == "array":
            if isinstance(node, TernaryOpNode):
                return self.either_pointer(self.truth(node.condition), node)
            self.refuse_block_address(node)
            qualifiers = {}
            space = self.lvalue(node, qualifiers)[2]
            return text, CLType("pointer", element=t.element, space=space, **qualifiers)
        return text, None

    def array_as_pointer(self, node, text, t):
        """``node``, rendered as ``text``, as a pointer where it is an array."""
        return self.pointer_value(node) if t.kind == "array" else (text, t)

    def pointer_arithmetic(self, op, left, lt, right, rt):
        """``p + i``, ``i + p``, ``p - i``, ``p - q`` and comparisons of pointers."""
        if op in ("+", "-") and lt.kind == "pointer" and rt.is_integer:
            return f"({left} {op} {right})", lt
        if op == "+" and rt.kind == "pointer" and lt.is_integer:
            return f"({left} + {right})", rt
        if op in ("==", "!=") and "null" in (lt.kind, rt.kind):
            other = rt if lt.kind == "null" else lt
            if other.kind in ("pointer", "null"):
                return f"({left} {op} {right})", value("b", 1)
        if lt.kind == rt.kind == "pointer" and lt.element == rt.element:
            if op == "-":
                return f"({left} - {right})", _LONG
            if op in ("==", "!=", "<", ">", "<=", ">="):
                return f"({left} {op} {right})", value("b", 1)
        refuse(f"operator: {op} on {lt.kind} and {rt.kind} operands")

    def either_pointer(self, condition, node):
        """``condition ? p : q``, whose pointers have one element type and address space, or are null."""
        first, ft = self.pointer_value(node.true_expr)
        second, st = self.pointer_value(node.false_expr)
        kinds = [t for t in (ft, st) if t is not None and t.kind == "pointer"]
        if ft is None or st is None or len({(t.element, t.space) for t in kinds}) != 1:
            refuse(
                "operator: ?: of pointers to different memory, which OpenCL C has no type for"
            )
        t = replace(
            kinds[0],
            const=any(t.const for t in kinds),
            volatile=any(t.volatile for t in kinds),
        )
        return f"({condition} ? {first} : {second})", t

    def pointer_as(self, node, target, what="a value", reads=False):
        """``node`` where a pointer of type ``target`` is expected, which is only read through with ``reads``."""
        text, source = self.pointer_value(node)
        if source is not None and source.kind == "null":
            return text
        if (
            source is None
            or source.element != target.element
            or (source.space != target.space and target.space != "")
            or source.space == "__constant" != target.space
            or (source.const and not target.const and not reads)
        ):
            refuse(
                f"pointer: {what} does not point to {declaration(target, '').strip()} memory"
            )
        if source.volatile and not target.volatile:
            refuse(f"pointer: {what} would discard volatile memory access")
        if source.const and not target.const:
            # CrossGL's ``ptr<T>`` does not say that the function only reads through it.
            return f"({declaration(target, '').strip()}){text}"
        return text

    def pointer_local(self, node, t):
        """The type of a pointer local: its qualifiers or else its initializer name the space."""
        spaces = {
            ADDRESS_SPACES[q]
            for q in getattr(node, "qualifiers", None) or []
            if q in ADDRESS_SPACES
        }
        if len(spaces) > 1:
            refuse(f"declaration: the pointer '{node.name}' names two address spaces")
        const = t.const
        source = None
        if node.initial_value is not None:
            source = self.pointer_value(node.initial_value)[1]
        if source is not None:
            # A read-only initializer makes the pointer read-only, which CrossGL's ``ptr<T>`` does not say.
            const = const or source.const
            if source.volatile:
                t = replace(t, volatile=True)
        elif node.initial_value is None:
            sources = map(self.lookup, self.pointer_sources.get(node.name, ()))
            const = const or any(s is not None and s.type.const for s in sources)
        if spaces:
            t = replace(t, space=spaces.pop())
        elif t.space == "" and source is not None and source.kind == "pointer":
            t = replace(t, space=source.space)
        return replace(t, const=const or t.space == "__constant")

    # Workgroup variables of a kernel body ---------------------------------------------------------------------------
    def workgroup_local(self, node):
        """Declare a ``__local`` variable that the kernel body declares at the start of the kernel."""
        if self.kernel_locals is None:
            refuse(
                f"declaration: the workgroup variable '{node.name}' is declared inside a function, and OpenCL C "
                "allows it only in a kernel"
            )
        if node.initial_value is not None:
            refuse(
                f"declaration: the workgroup variable '{node.name}' has an initializer"
            )
        t = convert_type(node.var_type, self.structs, self.constant_values)
        if t.kind not in ("value", "struct", "array"):
            refuse(f"declaration: the workgroup variable '{node.name}' is a {t.kind}")
        self.note_declared(t)
        name = base = cl_name(node.name)
        count = 1
        while name in self.kernel_locals or self._names_resource(name):
            count += 1
            name = f"{base}_{count}"
        self.kernel_locals[name] = f"__local {declaration(t, name)};"
        self.declare_symbol(node.name, name, t, "__local")

    def _names_resource(self, name):
        return any(resource.cl == name for resource in self.resources.values())
