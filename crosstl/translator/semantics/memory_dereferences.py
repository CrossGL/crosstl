"""C's pointer notation on buffers and arrays, written as indexing for the targets without pointers.

C kernels read their buffers as pointers: ``*(out + i) = x``, ``params->count``, ``*hist``, ``(data + n)[i]``. In
CrossGL those names are buffers and arrays, not pointers, and a language without pointer arithmetic can only index
them. SPIR-V output refused such expressions, and HLSL, Rust, Slang and WGSL output wrote some or all of them as they
were, which their compilers reject. :func:`index_memory_dereferences` writes each as the element it designates:

.. code-block:: c

    *p          p[0]            p->m         p[0].m
    *(p + n)    p[n]            (p + n)->m   p[n].m
    (p + n)[i]  p[n + i]        *&x          x

``p`` is an array or a storage buffer, or a member or an element that is one. An offset that is not an integer, and a
constant one before the first element, designate no element: the expression stays as it is and the generator refuses
it. An expression that starts from a pointer variable is left to :mod:`.memory_pointers` and to the generators, which know the memory it points into.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.generic_pointer_deduction import STRUCTURED_BUFFER_TYPE_NAMES
from .hub_types import element_type_node
from .memory_places import literal_int, storage_buffer
from .rewrite import child_slot_list, get_child, set_child
from .scoped_walk import ScopedWalker
from .structured_layouts import declared_layout

__all__ = [
    "TARGETS",
    "dereference_vector_pointers",
    "index_buffer_dereferences",
    "index_memory_dereferences",
]

TARGETS = frozenset(
    {"directx", "hlsl", "opengl", "glsl", "rust", "slang", "spirv", "vulkan", "wgsl"}
)


def _is_memory(declared):
    """Whether a value of type ``declared`` is an array or a structured buffer, which C uses as a pointer."""
    if isinstance(declared, A.ReferenceType):
        return _is_memory(declared.referenced_type)
    if isinstance(declared, A.ArrayType):
        return True
    return (
        isinstance(declared, A.NamedType)
        and declared.name in STRUCTURED_BUFFER_TYPE_NAMES
        and element_type_node(declared) is not None
    )


def _constant(node):
    """The value of an integer constant written with literals, signs and sums, or ``None``."""
    if isinstance(node, A.UnaryOpNode) and node.operator in ("-", "+"):
        value = _constant(node.operand)
        return value if value is None or node.operator == "+" else -value
    if isinstance(node, A.BinaryOpNode) and node.operator in ("+", "-"):
        left, right = _constant(node.left), _constant(node.right)
        if left is None or right is None:
            return None
        return left + right if node.operator == "+" else left - right
    return literal_int(node) if isinstance(node, A.LiteralNode) else None


def _sum(left, operator, right):
    """``left operator right``, where a ``left`` of ``None`` is zero."""
    if left is None:
        return right if operator == "+" else A.UnaryOpNode("-", right)
    return A.BinaryOpNode(left, operator, right)


class _Dereferences(ScopedWalker):
    count = 0
    # HLSL output reads a pointer to structures of another language's layout as a buffer of words, by element
    # (:mod:`.structured_layouts`).
    indexes_laid_out_pointers = False
    _entry_parameters: tuple = ()

    def run(self, function, stage):
        is_entry = function is getattr(stage, "entry_point", None)
        self._entry_parameters = tuple(function.parameters or ()) if is_entry else ()
        super().run(function, stage)

    def declared_type(self, declaration):
        """The declared type, with ``buffer T* p`` as the buffer it is and not as the pointer it is spelled as."""
        declared = super().declared_type(declaration)
        if isinstance(declared, A.PointerType):
            type_field = (
                "param_type" if hasattr(declaration, "param_type") else "var_type"
            )
            is_entry = any(declaration is item for item in self._entry_parameters)
            buffer = storage_buffer(declaration, type_field, entry_parameter=is_entry)
            if buffer is not None:
                return A.NamedType(buffer.spelling, [buffer.element])
            if self.indexes_laid_out_pointers and declared_layout(declaration):
                return A.NamedType("StructuredBuffer", [declared.pointee_type])
        return declared

    def _walk(self, node):
        if node is None or isinstance(node, (A.FunctionNode, A.StructNode)):
            return
        scoped = isinstance(node, (A.BlockNode, A.ForNode))
        if scoped:
            self.scope.push()
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            self._walk(child)
            element = self._element(child)
            if element is not None:
                element.source_location = getattr(child, "source_location", None)
                set_child(node, field, key, element)
                self.count += 1
        if isinstance(node, A.VariableNode):
            self.scope.declare(node.name, node.var_type)
        if scoped:
            self.scope.pop()

    def _element(self, node):
        """What the dereference ``node`` designates, or ``None`` for anything else."""
        if isinstance(node, A.PointerAccessNode):
            target = self._pointed(node.pointer_expr)
            return target and A.MemberAccessNode(target, node.member)
        if isinstance(node, A.UnaryOpNode) and node.operator == "*":
            return self._pointed(node.operand)
        if isinstance(node, A.ArrayAccessNode) and isinstance(
            node.array_expr, (A.BinaryOpNode, A.UnaryOpNode)
        ):
            return self._pointed(node.array_expr, node.index_expr)
        return None

    def _pointed(self, pointer, index=None):
        """The element ``pointer[index]``, or ``None`` when ``pointer`` does not start from an array or a buffer."""
        if (
            index is None
            and isinstance(pointer, A.UnaryOpNode)
            and pointer.operator == "&"
        ):
            return pointer.operand
        place = self._place(pointer)
        if place is None:
            return None
        memory, offset = place
        if index is not None:
            offset = _sum(offset, "+", index)
        if offset is None:
            offset = A.LiteralNode(0, A.PrimitiveType("int"))
        offset_type = self.scope.infer(offset)
        if offset_type is not None and offset_type.kind not in "iu":
            return None
        if (_constant(offset) or 0) < 0:
            return None
        return A.ArrayAccessNode(memory, offset)

    def _place(self, pointer):
        """``(memory, offset)`` that ``pointer`` designates, the offset ``None`` for the start of the memory."""
        if isinstance(pointer, A.UnaryOpNode) and pointer.operator == "&":
            element = pointer.operand
            if isinstance(element, A.ArrayAccessNode) and _is_memory(
                self.scope.node_type(element.array_expr)
            ):
                return element.array_expr, element.index_expr
            return None
        if isinstance(pointer, A.BinaryOpNode) and pointer.operator in ("+", "-"):
            place = self._place(pointer.left)
            if place is not None:
                return place[0], _sum(place[1], pointer.operator, pointer.right)
            place = self._place(pointer.right) if pointer.operator == "+" else None
            if place is None:
                return None
            # The offset written first is evaluated first.
            offset = _sum(pointer.left, "+", place[1]) if place[1] else pointer.left
            return place[0], offset
        if _is_memory(self.scope.node_type(pointer)):
            return pointer, None
        return None


class _BufferDereferences(_Dereferences):
    """The dereferences of the buffers in ``names`` alone."""

    def __init__(self, program, names):
        super().__init__(program)
        self.names = names

    def _place(self, pointer):
        place = super()._place(pointer)
        if place is None or getattr(place[0], "name", None) not in self.names:
            return None
        return place


class _VectorPointers(_Dereferences):
    """The components read or written through a pointer to a vector."""

    def _element(self, node):
        if not isinstance(node, A.PointerAccessNode):
            return None
        pointer = node.pointer_expr
        while isinstance(pointer, A.UnaryOpNode) and pointer.operator in ("++", "--"):
            pointer = pointer.operand
        pointed = self.scope.node_type(A.UnaryOpNode("*", pointer))
        if not isinstance(pointed, A.VectorType):
            return None
        vector = A.UnaryOpNode("*", node.pointer_expr)
        return A.MemberAccessNode(vector, node.member)


def dereference_vector_pointers(program, target) -> None:
    """Write ``p->yx`` as ``(*p).yx`` for CUDA and HIP, whose vectors have no swizzles that ``->`` could name."""
    if target in ("cuda", "hip"):
        _VectorPointers(program).run_program()


def index_buffer_dereferences(program, names) -> int:
    """Write the dereferences of the buffers in ``names`` as indexing, on any target; returns how many there were."""
    walker = _BufferDereferences(program, names)
    walker.run_program()
    return walker.count


def index_memory_dereferences(program, target) -> int:
    """Write the dereferences of buffers and arrays in ``program`` as indexing; returns how many there were."""
    if str(target or "").lower() not in TARGETS:
        return 0
    walker = _Dereferences(program)
    walker.indexes_laid_out_pointers = str(target).lower() in ("directx", "hlsl")
    walker.run_program()
    return walker.count
