"""OpenCL C vector and half-precision loads and stores (OpenCL C 3.0 section 6.15.7), written element by element.

``vloadn(offset, p)`` reads the ``n`` consecutive elements at ``p + offset * n`` as a vector, and ``vstoren(data,
offset, p)`` writes one there; ``p`` needs the alignment of its element only, so no CrossGL vector access stands for
them. ``vload_half`` and ``vstore_half`` read and write one ``half`` as a ``float`` or ``double``, ``vload_halfn`` and
``vstore_halfn`` do so for ``n`` of them, and the ``vloada_`` and ``vstorea_`` forms for a vector aligned to its size,
which is four elements for ``n`` of 3. The importer indexes the elements the function names::

    float4 v = vload4(i, p);          var v: vec4<f32> = vec4<f32>(p[i * 4], p[i * 4 + 1], p[i * 4 + 2], p[i * 4 + 3]);
    vstore2(v.xy, i, q + 1);          var cl_stored_value_0: vec2<f32> = v.xy;
                                      q[i * 2 + 1] = cl_stored_value_0.x;
                                      q[i * 2 + 2] = cl_stored_value_0.y;
    vstore_half_rtz(x, i, h);         h[i] = <the half convert_half_rtz(x) gives>;

A store converts with the function's rounding mode, round to nearest even without one, as ``convert_half`` does.

``&x`` of a variable that is no array is a pointer to one element, and an access through it is defined for element 0
only (section 6.3), so ``vload_half(i, &h)`` is ``f32(h)``.

Raised as :class:`OpenCLVectorMemoryUnsupportedError`: an offset or pointer with side effects, which the lowering
would evaluate once per element; more elements than the object a pointer names has; a pointer cast to another element
type; a pointer whose element type the importer cannot find; and a store that is not a statement of its own. Vectors
of 8 and 16 lanes, which CrossGL does not have, leave the call to the undeclared-function refusal.
"""

from __future__ import annotations

import re

from crosstl.backend.HIP.HipAst import (
    ArrayAccessNode,
    AssignmentNode,
    ASTNode,
    BinaryOpNode,
    CastNode,
    FunctionCallNode,
    MemberAccessNode,
    UnaryOpNode,
)
from crosstl.translator.diagnostics import CODE_PREFIX, TranslationDiagnostic

__all__ = [
    "OpenCLVectorMemoryMixin",
    "OpenCLVectorMemoryUnsupportedError",
]

_LOAD = re.compile(
    r"vload(?:(?P<vector>2|3|4|8|16)|_half(?P<half>2|3|4|8|16)?|a_half(?P<aligned>2|3|4|8|16))"
)
_STORE = re.compile(
    r"vstore(?:(?P<vector>2|3|4|8|16)|(?:_half(?P<half>2|3|4|8|16)?|a_half(?P<aligned>2|3|4|8|16))"
    r"(?P<mode>_rt[enpz])?)"
)
_COMPONENTS = ("x", "y", "z", "w")
_PLAIN_NAME = re.compile(r"[A-Za-z_]\w*")
# The OpenCL C name of each CrossGL scalar a pointer may address.
_SCALAR_NAMES = {
    "i8": "char",
    "u8": "uchar",
    "i16": "short",
    "u16": "ushort",
    "i32": "int",
    "u32": "uint",
    "i64": "long",
    "u64": "ulong",
    "f16": "half",
    "f32": "float",
    "f64": "double",
}


class OpenCLVectorMemoryUnsupportedError(TranslationDiagnostic):
    """An OpenCL C vector load or store whose elements the importer cannot index."""

    code = CODE_PREFIX + "opencl-vector-memory-unsupported"


class _Access:
    """The elements one ``vload`` or ``vstore`` function names."""

    def __init__(self, match):
        groups = match.groupdict()
        width = groups["vector"] or groups["half"] or groups["aligned"]
        self.lanes = int(width or 1)
        self.half = groups["vector"] is None
        # A three-component vector aligned to its size takes the space of four components (section 6.3.5).
        self.stride = 4 if groups["aligned"] == "3" else self.lanes
        self.mode = groups.get("mode") or ""


def _literal(node):
    """The value of a decimal integer literal, or ``None``."""
    text = str(node).strip() if isinstance(node, (str, int)) else ""
    return int(text) if text.isdigit() else None


def _reads_memory(node):
    """Whether evaluating ``node`` reads an array element or a value through a pointer."""
    if isinstance(node, (ArrayAccessNode, MemberAccessNode)):
        return True
    if isinstance(node, UnaryOpNode) and node.op == "*":
        return True
    children = vars(node).values() if isinstance(node, ASTNode) else ()
    return any(
        _reads_memory(item)
        for child in children
        for item in (child if isinstance(child, list) else [child])
    )


class OpenCLVectorMemoryMixin:
    """Lower OpenCL C vector and half-precision loads and stores to element accesses."""

    def reset_opencl_vector_memory(self):
        self.opencl_stored_vector_count = 0

    def opencl_vector_load_type(self, call):
        """The OpenCL C type of a ``vload`` call, or ``None`` for any other call or an unknown element type."""
        name, args = call.name, getattr(call, "args", None) or []
        match = _LOAD.fullmatch(name) if isinstance(name, str) else None
        if match is None or len(args) != 2 or self.is_user_defined_function(name):
            return None
        access = _Access(match)
        pointer = args[1]
        while isinstance(pointer, CastNode):
            pointer = pointer.expression
        element = (
            "float"
            if access.half
            else _SCALAR_NAMES.get(self.opencl_pointed_scalar(pointer))
        )
        if element is None:
            return None
        return element if access.lanes == 1 else f"{element}{access.lanes}"

    def opencl_pointed_scalar(self, pointer):
        """The CrossGL scalar ``pointer`` addresses, or ``None`` when it is not one the importer knows."""
        pointee = self.opencl_pointee_type(pointer)
        if not pointee:
            return None
        crossgl_type = self.convert_hip_type_to_crossgl(
            self.strip_type_qualifiers(pointee)
        )
        return crossgl_type if crossgl_type in _SCALAR_NAMES else None

    def format_opencl_vector_load(self, func_name, args):
        """The CrossGL value of a ``vload`` call, or ``None`` for any other function or an 8- or 16-lane vector."""
        match = _LOAD.fullmatch(func_name)
        if match is None or len(args) != 2 or self.is_user_defined_function(func_name):
            return None
        access = _Access(match)
        if access.lanes > 4:
            return None
        scalar, elements = self.opencl_accessed_elements(func_name, access, *args)
        values = [self.visit(element) for element in elements]
        if access.half:
            scalar = "f32"
            values = [f"f32({value})" for value in values]
        if access.lanes == 1:
            return values[0]
        return f"vec{access.lanes}<{scalar}>({', '.join(values)})"

    def refuse_opencl_vector_store_value(self, func_name):
        """Refuse a ``vstore`` call the importer reaches inside an expression, where it cannot write statements."""
        if (
            _STORE.fullmatch(func_name)
            and not self.is_user_defined_function(func_name)
            and _Access(_STORE.fullmatch(func_name)).lanes <= 4
        ):
            raise OpenCLVectorMemoryUnsupportedError(
                f"{func_name} is written inside another expression, and the importer writes it as one statement "
                "per element"
            )

    def emit_opencl_vector_store(self, stmt):
        """Write a ``vstore`` statement as one assignment per element; ``False`` for any other statement."""
        if not isinstance(stmt, FunctionCallNode) or not isinstance(stmt.name, str):
            return False
        match = _STORE.fullmatch(stmt.name)
        args = getattr(stmt, "args", None) or []
        if match is None or len(args) != 3 or self.is_user_defined_function(stmt.name):
            return False
        access = _Access(match)
        if access.lanes > 4:
            return False
        data, offset, pointer = args
        scalar, elements = self.opencl_accessed_elements(
            stmt.name, access, offset, pointer, stored=access.lanes > 1
        )
        if access.half:
            width = "" if access.lanes == 1 else access.lanes
            data = FunctionCallNode(f"convert_half{width}{access.mode}", [data])
        if access.lanes == 1:
            self.emit_statement(AssignmentNode(elements[0], data, "="))
            return True
        value = self.visit(data)
        if not _PLAIN_NAME.fullmatch(value):
            name = self.opencl_stored_name("value")
            self.emit(f"var {name}: vec{access.lanes}<{scalar}> = {value};")
            value = name
        for element, component in zip(elements, _COMPONENTS):
            self.emit(f"{self.visit(element)} = {value}.{component};")
        return True

    def opencl_accessed_elements(
        self, func_name, access, offset, pointer, stored=False
    ):
        """The CrossGL element type ``pointer`` addresses, and the AST of each element the access names.

        ``stored`` elements are written one after the other, so an index read from memory is read before them.
        """
        for operand in (offset, pointer):
            if not self.opencl_expression_is_side_effect_free(operand):
                raise OpenCLVectorMemoryUnsupportedError(
                    f"{func_name}: its offset or pointer has side effects, which writing it element by element "
                    "would repeat"
                )
        pointer = self.opencl_uncast_pointer(func_name, pointer)
        scalar = self.opencl_pointed_scalar(pointer)
        if scalar is None:
            raise OpenCLVectorMemoryUnsupportedError(
                f"{func_name}: the scalar type its pointer argument addresses is not known"
            )
        if access.half and scalar != "f16":
            raise OpenCLVectorMemoryUnsupportedError(
                f"{func_name} takes a pointer to half, and its argument addresses {scalar}"
            )
        base, start = self.opencl_element_position(pointer)
        if base is None:
            if access.lanes > 1:
                raise OpenCLVectorMemoryUnsupportedError(
                    f"{func_name} accesses {access.lanes} elements through the address of one {scalar} variable"
                )
            return scalar, [start]
        if stored:
            start, offset = (
                self.opencl_saved_index(func_name, term) for term in (start, offset)
            )
        terms = [term for term in (start, self.opencl_scaled(offset, access)) if term]
        return scalar, [
            ArrayAccessNode(base, self.opencl_element_index(terms, lane))
            for lane in range(access.lanes)
        ]

    def opencl_saved_index(self, func_name, index):
        """``index``, held in a local first when it reads memory a store may write."""
        if index is None or not _reads_memory(index):
            return index
        lanes, index_type = self.opencl_argument_shape(index) or (0, "")
        if lanes != 1 or not re.fullmatch(r"[iu]\d+", index_type):
            raise OpenCLVectorMemoryUnsupportedError(
                f"{func_name}: the type of its index, which it reads from memory, is not known"
            )
        name = self.opencl_stored_name("index")
        self.emit(f"var {name}: {index_type} = {self.visit(index)};")
        return name

    def opencl_stored_name(self, role):
        """A fresh name for a value one store reads before it writes."""
        name = self.opencl_unused_helper_name(
            f"cl_stored_{role}_{self.opencl_stored_vector_count}"
        )
        self.opencl_stored_vector_count += 1
        return name

    def opencl_uncast_pointer(self, func_name, pointer):
        """``pointer`` without a cast that keeps its element type, refusing one that changes it."""
        while isinstance(pointer, CastNode):
            target = str(pointer.target_type).replace("*", " ")
            operand = pointer.expression
            pointee = self.opencl_pointee_type(operand)
            names = [
                self.convert_hip_type_to_crossgl(
                    " ".join(self.strip_type_qualifiers(name).split())
                )
                for name in (target, pointee or "")
            ]
            if pointee is None or names[0] != names[1]:
                raise OpenCLVectorMemoryUnsupportedError(
                    f"{func_name} accesses {' '.join(target.split())} elements through a pointer cast from "
                    f"{pointee or 'another type'}, and CrossGL buffers keep their declared element type"
                )
            pointer = operand
        return pointer

    def opencl_element_position(self, pointer):
        """``(array, index)`` of the element ``pointer`` addresses, ``(None, variable)`` for the address of a
        variable that is no array element."""
        base, start = self.opencl_pointer_base_and_offset(pointer)
        if isinstance(base, UnaryOpNode) and base.op == "&":
            target = base.operand
            if not isinstance(target, ArrayAccessNode):
                return (None, target) if start is None else (base, start)
            index = target.index
            base = target.array
            start = index if start is None else BinaryOpNode(index, "+", start)
        return base, start

    @staticmethod
    def opencl_scaled(offset, access):
        """``offset`` vectors as a count of elements."""
        if access.stride == 1:
            return offset
        value = _literal(offset)
        if value is not None:
            return str(value * access.stride)
        return BinaryOpNode(offset, "*", str(access.stride))

    @staticmethod
    def opencl_element_index(terms, lane):
        """The sum of the index expressions ``terms`` and ``lane``, with its integer literals added up."""
        constant = lane + sum(_literal(term) or 0 for term in terms)
        index = None
        for term in terms:
            if _literal(term) is None:
                index = term if index is None else BinaryOpNode(index, "+", term)
        if index is None:
            return str(constant)
        return index if constant == 0 else BinaryOpNode(index, "+", str(constant))
