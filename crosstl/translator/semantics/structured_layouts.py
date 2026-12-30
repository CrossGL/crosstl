"""Declared buffer layouts on targets with other buffer rules: buffers of 32-bit words with explicit offsets.

A structured buffer's element layout belongs to the language that declared it, and the generators declared the
element type unchanged, so a translated program read and wrote other bytes than the host's:

* an HLSL structured buffer packs its elements tightly: every 32-bit scalar sits at a multiple of four bytes, a
  ``float3`` takes 12 bytes, ``struct { float a; float3 b; }`` puts ``b`` at byte 4 and takes 16 bytes, and an
  array member's elements follow each other without padding (D3D11.3 functional specification, section 5.3.7;
  DXC's ``-fvk-use-dx-layout``). CrossGL marks such buffers ``@buffer_layout(hlsl_structured)``;
* an MSL ``device`` buffer uses the natural layout of its element type: ``float2`` is 8-byte and ``float3`` and
  ``float4`` 16-byte sized and aligned, so ``device float3*`` has a 16-byte stride and ``struct { float3 a;
  float b; }`` puts ``b`` at byte 16 and takes 32 bytes (MSL 3.2 section 2.2 and table 2.4). A packed vector member
  (``packed_float3``, ``@ packed vec3`` in CrossGL) is aligned to its scalar and takes 12 bytes (section 2.2.3).
  CrossGL marks such buffers ``@buffer_layout(metal)`` where that differs from the HLSL or std430 layout;
* GLSL's std430 rules, which OpenGL storage blocks and the SPIR-V emitter use, align a three- or four-component
  vector to 16 bytes and a two-component one to 8, size a ``vec3`` 12 bytes and align a struct to its widest member
  (GLSL 4.60 section 7.6.2.2), so ``vec3 v[]`` has a 16-byte stride and the two structs above take 16 bytes;
* CUDA and HIP lay a struct out by C++ rules with their built-in vector types: a two- or four-component vector is
  aligned to its size, up to 16 bytes, and a three-component one to its scalar (CUDA C++ Programming Guide, "Built-in
  Vector Types"). ``bool`` takes one byte, and the matrix types the generators declare hold a plain scalar array;
* Mojo's ``SIMD[dtype, N]`` is aligned to its size and N is a power of two, so the output holds a three-component
  vector in four lanes. That is MSL's natural layout, without its packed vectors and ``alignas`` members;
* OpenCL C aligns every vector to its size and stores a 3-lane one in four lanes, as MSL does (OpenCL C 3.0 section
  6.3.5). The OpenCL C output holds a 3-lane structure member as three scalars (:mod:`..codegen.opencl_layouts`), so
  only elements of arrays and buffers and matrix columns take the space of four;
* rust-gpu gives a structure its ``repr(C)`` offsets, and glam aligns ``Vec4``, ``Mat2`` and ``Mat4`` to 16 bytes and
  its other types to their component, so ``struct { vec3 a; vec3 b; }`` has ``b`` at byte 12.

:func:`legalize_structured_layouts` rewrites, for OpenGL, SPIR-V and WGSL (std430), for HLSL and Slang
(structured-buffer rules), for CUDA and HIP, for Mojo and for Rust, every marked buffer whose element type the target
lays out differently into a buffer of ``uint`` words, and every access to it into word accesses at the declared offsets.
WGSL lays out a ``var<storage>`` struct of 32-bit scalars, vectors, matrices and arrays as std430 does (only the uniform
address space rounds to 16 bytes), so its rules are std430's.

An element of more than the 2,048 bytes that Direct3D allows is stored as words for HLSL whatever its layout is
(``D3D12_REQ_MULTI_ELEMENT_STRUCTURE_SIZE_IN_BYTES``; DXC: "structured buffer elements cannot be larger than
2048 bytes"). The accesses take these forms:

* a scalar read becomes ``asfloat(b[k])`` (``asint`` for ``int``, the word itself for ``uint``), a scalar write
  ``b[k] = asuint(value)``; a compound assignment, ``++`` or ``--`` statement reads and writes the word;
* a vector, struct or multi-component swizzle is read and written through generated helper functions that take the
  element's first word, so the index is evaluated once;
* an atomic on an ``int`` or ``uint`` scalar operates on its word;
* an element passed to an ``out`` or ``inout`` parameter is copied into a local and back
  (:mod:`.structured_layout_arguments`);
* ``buffer_dimensions`` reports elements and the declared stride, and so do the method forms ``b.length()`` (an
  ``int``) and ``b.GetDimensions(count, stride)``, which become ``buffer_dimensions``.

An append or consume buffer cannot be indexed, and its hidden counter counts elements, so it keeps its kind and
holds a struct of the element's words instead (``struct __cgl_words3 { uint w[3]; }``, which every rule set lays
out as 12 tightly packed bytes): ``buffer_append(b, v)`` appends ``__cgl_pack_hlsl_vec3(v)`` and
``buffer_consume(b)`` becomes ``__cgl_unpack_hlsl_vec3(buffer_consume(b))``.

An array of buffers (``RWStructuredBuffer<T> b[N]``) becomes an array of word buffers; an access ``b[k][i]`` reads
the words of ``b[k]``, and a helper function takes ``k`` before the first word.

The element type may be built from 32-bit ``float``, ``int`` and ``uint`` scalars, vectors, matrices, structs and
arrays of those. Any other element type the target lays out differently (MSL's one-byte booleans, 16- or 64-bit
values), and any access the rewrite cannot carry (the buffer passed to a function, a compound assignment whose index
has effects, a ``min``/``max`` atomic on an ``int``, a float atomic), raises
:class:`StructuredLayoutUnsupportedError` instead of reading the wrong bytes. Padding words of an MSL layout are
never written.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache

from .. import ast as A
from ..codegen.buffer_member_layout import member_is_packed, member_is_row_major
from ..codegen.union_layout import union_alignment, union_size, union_storage_field
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .declaration_scopes import FreshNames
from .hub_types import (
    buffer_value_type,
    call_name,
    iter_functions,
    iter_structs,
    type_from_node,
)
from .lane_atomics import element_name, lane_atomic_elements
from .member_placements import refuse_unplaced_storage_member_offsets
from .rewrite import (
    call,
    child_slot_list,
    child_slots,
    child_values,
    clone,
    get_child,
    is_pure,
    set_child,
)
from .sizeof_values import bfloat_lanes
from .stored_value_types import declared_types, stored_value_types, word_value
from .structured_layout_arguments import ElementArgumentCopies
from .type_aliases import resolve_program_alias_types
from .written_entry_buffers import declare_written_entry_buffers

__all__ = [
    "TARGETS",
    "StructuredLayoutUnsupportedError",
    "declared_layout",
    "element_stride",
    "holds_boolean",
    "layouts_agree",
    "legalize_structured_layouts",
    "metal_alignment",
]

HLSL_TARGETS = frozenset({"directx", "hlsl", "dx11", "dx12", "d3d11", "d3d12"})
# D3D12_REQ_MULTI_ELEMENT_STRUCTURE_SIZE_IN_BYTES
DIRECT3D_ELEMENT_LIMIT = 2048
# Slang declares HLSL's structured buffers and keeps their element layout, see :func:`keeps_layout`.
_HLSL_RULE_TARGETS = HLSL_TARGETS | {"slang"}
CUDA_TARGETS = frozenset({"cuda", "hip"})
OPENCL_TARGETS = frozenset({"opencl"})
MOJO_TARGETS = frozenset({"mojo"})
RUST_TARGETS = frozenset({"rust"})
# WGSL storage buffers follow std430 for every value this pass splits into words.
WGSL_TARGETS = frozenset({"wgsl", "webgpu"})
TARGETS = (
    frozenset({"opengl", "glsl", "vulkan", "spirv"})
    | _HLSL_RULE_TARGETS
    | WGSL_TARGETS
    | CUDA_TARGETS
    | OPENCL_TARGETS
    | MOJO_TARGETS
    | RUST_TARGETS
)
# ``@buffer_layout`` values this pass reproduces, and the rules they name.
_SOURCE_RULES = {"hlsl_structured": "hlsl", "metal": "metal", "std430": "std430"}
_RULE_NAMES = {
    "hlsl": "HLSL structured buffers",
    "std430": "std430",
    "metal": "MSL",
    "cuda": "CUDA and HIP",
    "opencl": "OpenCL C",
    "mojo": "Mojo",
    "rust": "rust-gpu",
    "slang": "Slang's scalar layout",
}
# The OpenGL generator stores the struct elements of global buffers as scalarized struct copies itself
# (glsl_hlsl_structured); buffer parameters are lowered here.
_GENERATOR_LOWERS_STRUCTS = frozenset({"opengl", "glsl"})
_WRAPPERS = frozenset({"StructuredBuffer", "RWStructuredBuffer"})
# Buffers reached only through buffer_append, buffer_consume and buffer_dimensions, whose counter counts elements.
_QUEUES = frozenset({"AppendStructuredBuffer", "ConsumeStructuredBuffer"})
_QUEUE_CALLS = {
    "buffer_append": "AppendStructuredBuffer",
    "buffer_consume": "ConsumeStructuredBuffer",
}
# An array read or written whole takes one expression for each word.
_MAX_ARRAY_WORDS = 256
_KINDS = {"f": "float", "i": "int", "u": "uint", "b": "bool"}
_VECTOR_PREFIX = {"f": "vec", "i": "ivec", "u": "uvec", "b": "bvec"}
# The scalar and vector spellings of the other widths, by kind and bits.
_SIZED_NAMES = {
    ("u", 8): ("uint8", "u8vec"),
    ("u", 16): ("uint16", "u16vec"),
    ("i", 8): ("int8", "i8vec"),
    ("i", 16): ("int16", "i16vec"),
    ("f", 16): ("float16", "f16vec"),
    ("u", 64): ("uint64_t", "u64vec"),
    ("i", 64): ("int64_t", "i64vec"),
    ("f", 64): ("double", "dvec"),
}
_READ = {"f": "asfloat", "i": "asint"}
_COMPONENTS = {"x": 0, "y": 1, "z": 2, "w": 3, "r": 0, "g": 1, "b": 2, "a": 3}
_ATOMICS = frozenset(
    {
        "atomicAdd",
        "atomicMin",
        "atomicMax",
        "atomicAnd",
        "atomicOr",
        "atomicXor",
        "atomicExchange",
        "atomicCompSwap",
    }
)
_SIGNED_ORDER_ATOMICS = frozenset({"atomicMin", "atomicMax"})
# Methods of a buffer that report its size: GLSL's runtime-array length() and HLSL's GetDimensions(count, stride).
_DIMENSION_METHODS = frozenset({"length", "GetDimensions"})
# The children of a statement whose value it uses.
_VALUE_SLOTS = frozenset({"condition", "expression", "value"})
# Fields that hold a statement, where a block may replace it (the slot of a loop header holds an expression).
_STATEMENT_SLOTS = frozenset(
    {
        "statements",
        "then_branch",
        "else_branch",
        "if_body",
        "else_body",
        "else_if_bodies",
        "body",
    }
)


class StructuredLayoutUnsupportedError(TranslationDiagnostic):
    """A buffer with a declared layout whose layout or access the target cannot reproduce."""

    code = f"{CODE_PREFIX}structured-layout-unsupported"


# -- shapes ----------------------------------------------------------------------------


@dataclass(frozen=True)
class _Shape:
    """A value in words: ``scalar`` (kind), ``vector`` (kind, lanes), ``matrix`` (float columns: ``count`` columns
    of ``lanes`` rows), ``struct`` (name, members), ``array`` or ``union`` (``lanes`` words, ``kind`` the name its
    structure gives them, and as members the views that are whole 32-bit values).

    ``source`` names the rules (``hlsl`` or ``metal``) the member word offsets and :attr:`words` follow.
    """

    form: str
    kind: str = ""
    lanes: int = 1
    name: str = ""
    members: tuple = ()  # (member name, shape, word offset)
    element: _Shape | None = None
    count: int = 0  # For a union, its bytes where they are not whole words.
    # An ``opaque`` value has no word lowering: (kind, bits, rows, columns), columns 0 for a scalar or vector.
    opaque: tuple = ()
    source: str = "hlsl"
    # A vector stored in MSL's packed form (a ``@ packed`` member): aligned to its scalar under the MSL rules.
    packed: bool = False
    # A struct's ``@metal_alignas(N)`` alignment (0 for none), which raises its alignment under the MSL rules only.
    alignment: int = 0
    # The storage bits of a scalar or of a vector's lanes. Only :mod:`.narrow_storage` splits other widths than 32.
    bits: int = 32
    # The least distance in bytes of this value's elements or columns, and of itself in an array: 16 under std140.
    spacing: int = 1
    # The bytes between the lanes of a column that a row-major matrix holds, and of that matrix's rows; 0 for others.
    step: int = 0

    @property
    def lowerable(self) -> bool:
        if self.form == "opaque":
            return False
        if self.form == "array":
            return self.element.lowerable
        return all(member.lowerable for _name, member, _offset in self.members)

    @property
    def stride(self) -> int:
        """The element stride of an array of this value under its source rules, in bytes."""
        if self.step and self.form == "vector":
            return (
                self.bits // 8
            )  # The next column of a row-major matrix starts one scalar later.
        size, alignment, _leaves = _layout(self, self.source)
        return _round(_round(size, alignment), self.spacing)

    @property
    def column(self) -> _Shape:
        """The shape of one column of this matrix."""
        return _Shape(
            "vector",
            kind=self.kind,
            lanes=self.lanes,
            source=self.source,
            bits=self.bits,
            spacing=self.spacing,
            step=self.step,
        )

    @property
    def lane_stride(self) -> int:
        """The bytes from one lane of this vector to the next."""
        return self.step or self.bits // 8

    @property
    def words(self) -> int:
        """The element stride of an array of this value under its source rules, in 32-bit words."""
        return self.stride // 4

    def type_text(self) -> str:
        if self.form in ("scalar", "vector") and self.kind != "b" and self.bits != 32:
            scalar, vector = _SIZED_NAMES[self.kind, self.bits]
            return scalar if self.form == "scalar" else f"{vector}{self.lanes}"
        if self.form == "scalar":
            return _KINDS[self.kind]
        if self.form == "vector":
            return f"{_VECTOR_PREFIX[self.kind]}{self.lanes}"
        if self.form in ("struct", "union"):
            return self.name
        if self.form == "matrix":
            shape = f"{self.count}" if self.count == self.lanes else ""
            shape = shape or f"{self.count}x{self.lanes}"
            return f"{'f16mat' if self.bits == 16 else 'mat'}{shape}"
        if self.words <= _MAX_ARRAY_WORDS:
            return self.array_text()
        raise StructuredLayoutUnsupportedError(
            "an array value of a structured-buffer element cannot be read or written whole"
        )

    def array_text(self) -> str:
        """An array type, whose first dimension is the outermost: ``float[2][3]`` holds two ``float[3]``."""
        sizes, element = f"[{self.count}]", self.element
        while element.form == "array":
            sizes, element = f"{sizes}[{element.count}]", element.element
        return f"{element.type_text()}{sizes}"

    def key(self) -> str:
        if self.form in ("scalar", "vector", "matrix"):
            return self.type_text() + (f"_rows{self.step}" if self.step else "")
        if self.form in ("struct", "union"):
            return self.name
        return f"{self.element.key()}_{self.count}"


def _round(value, alignment):
    return -(-value // alignment) * alignment


def _vector_layout(scalar, lanes, rules, packed=False):
    """``(size, alignment, leaves)`` of a vector of ``lanes`` scalars of ``scalar`` bytes under ``rules``.

    HLSL structured buffers align a vector to its scalar (D3D11.3 section 5.3.7); std430 aligns a two-component
    vector to twice and a three- or four-component one to four times its scalar (GLSL 4.60 section 7.6.2.2); MSL
    sizes and aligns ``T3`` like ``T4`` (MSL 3.2 table 2.4), and a ``packed`` vector like its scalars; CUDA aligns a
    two- or four-component vector to its size, up to 16 bytes, and a three-component one to its scalar; Mojo output
    declares the vectors MSL's plain ones have. A target declares a packed vector as a plain one, so only the MSL rules read ``packed``.
    """
    leaves = tuple((scalar * lane, scalar) for lane in range(lanes))
    if rules == "hlsl" or lanes == 1 or (packed and rules in ("metal", "opencl")):
        return scalar * lanes, scalar, leaves
    if rules in ("metal", "mojo", "opencl"):
        size = scalar * (4 if lanes == 3 else lanes)
        return size, size, leaves
    if rules == "cuda":
        size = scalar * lanes
        return size, scalar if lanes == 3 else min(size, 16), leaves
    if rules == "rust":
        # glam aligns Vec4, Mat2 and Mat4 to 16 bytes and its other types to their component.
        return scalar * lanes, 16 if lanes == 4 else scalar, leaves
    return scalar * lanes, scalar * (2 if lanes == 2 else 4), leaves


def _opaque_layout(opaque, rules):
    kind, bits, rows, columns = opaque
    # MSL, CUDA, HIP and Mojo bool is one byte; HLSL and GLSL store it in 32 bits.
    scalar = (
        (1 if rules in ("metal", "cuda", "mojo") else 4) if kind == "b" else bits // 8
    )
    if rules == "rust" and (kind, bits) != ("f", 32):
        rules = "hlsl"
    if not columns:
        return _vector_layout(scalar, rows, rules)
    # The matrix structs of CUDA and HIP output hold a scalar array, not vectors.
    column_rules = "hlsl" if rules == "cuda" else rules
    size, alignment, leaves = _vector_layout(scalar, rows, column_rules)
    stride = _round(size, alignment)
    if rules == "rust" and rows == columns == 2:
        alignment = 16
    return (
        stride * columns,
        alignment,
        tuple(
            (column * stride + offset, width)
            for column in range(columns)
            for offset, width in leaves
        ),
    )


@lru_cache(maxsize=None)
def _layout(shape: _Shape, rules: str) -> tuple[int, int, tuple]:
    """``(size, alignment, leaves)`` of ``shape`` under ``rules`` (``hlsl``, ``std430``, ``metal``,
    ``cuda``, ``mojo``, ``rust`` or ``slang``); leaves are ``(offset, size)`` pairs of its scalars.

    ``slang`` is Slang's ``ScalarDataLayout`` in SPIR-V. It is HLSL's, except that the member behind a structure or an
    array of structures starts in the padding at its end: ``y`` of ``struct { struct { uint64_t a; float b; } x;
    float y; }`` is at byte 12.
    """
    if rules == "slang" and shape.form not in ("array", "struct"):
        rules = "hlsl"
    if shape.form == "union":
        # HLSL, GLSL and SPIR-V output stores a union as a vector of its words, whose size is its alignment in the
        # source; a C++ target keeps the union.
        size = shape.count or 4 * shape.lanes
        if rules in ("hlsl", "std430") and size == shape.alignment <= 16:
            return _vector_layout(4, shape.lanes, rules)
        leaves = tuple((offset, min(4, size - offset)) for offset in range(0, size, 4))
        return size, shape.alignment, leaves
    if shape.form in ("scalar", "vector"):
        scalar = (
            1 if rules in ("cuda", "mojo") and shape.kind == "b" else shape.bits // 8
        )
        if rules == "rust" and shape.kind != "f":
            rules = "hlsl"  # glam aligns its integer vectors to their component.
        return _vector_layout(scalar, shape.lanes, rules, shape.packed)
    if shape.form == "matrix" and shape.step:
        rows = replace(shape, lanes=shape.count, count=shape.lanes, step=0)
        return _layout(rows, rules)
    if shape.form == "opaque":
        packed = shape.packed and rules == "metal"
        return _opaque_layout(shape.opaque, "hlsl" if packed else rules)
    if shape.form == "matrix" and shape.spacing == 1:
        return _opaque_layout(("f", shape.bits, shape.lanes, shape.count), rules)
    if shape.form in ("array", "matrix"):
        element = shape.element or shape.column
        size, alignment, leaves = _layout(element, rules)
        stride = _round(_round(size, alignment), element.spacing)
        end = stride - size if rules == "slang" else 0
        return (
            stride * shape.count - end,
            max(alignment, shape.spacing),
            tuple(
                (index * stride + offset, width)
                for index in range(shape.count)
                for offset, width in leaves
            ),
        )
    offset, alignment, leaves = 0, 1, []
    for _name, member, _word in shape.members:
        if rules == "opencl" and member.form == "vector" and member.lanes == 3:
            member = replace(member, packed=True)
        size, member_alignment, member_leaves = _layout(member, rules)
        offset = _round(offset, member_alignment)
        leaves.extend((offset + start, width) for start, width in member_leaves)
        offset += size
        alignment = max(alignment, member_alignment)
    if rules == "metal":
        alignment = max(alignment, shape.alignment)
    alignment = max(alignment, shape.spacing)
    if rules != "slang":
        offset = _round(offset, alignment)
    return offset, alignment, tuple(leaves)


def metal_alignment(struct, context) -> int:
    """The ``@metal_alignas(N)`` alignment of ``struct``, 0 without one.

    MSL raises a struct's alignment to its ``alignas`` and rounds its size to it (C++14 [dcl.align], which MSL 3.2
    section 1.4 builds on), so ``struct alignas(16) R { float a; float b; }`` is a 16-byte element. Raises
    :class:`StructuredLayoutUnsupportedError` unless there is at most one attribute with one positive power-of-two
    literal.
    """
    attributes = [
        attribute
        for attribute in getattr(struct, "attributes", None) or []
        if str(getattr(attribute, "name", "")).lower() == "metal_alignas"
    ]
    if not attributes:
        return 0
    arguments = list(getattr(attributes[0], "arguments", None) or [])
    value = getattr(arguments[0], "value", None) if len(arguments) == 1 else None
    if isinstance(value, str):
        try:
            value = int(value, 0)
        except ValueError:
            value = None
    if (
        len(attributes) != 1
        or isinstance(value, bool)
        or not isinstance(value, int)
        or value <= 0
        or value & (value - 1)
    ):
        raise StructuredLayoutUnsupportedError(
            f"{context}: the Metal alignment of struct {struct.name} is not one @metal_alignas with a positive "
            "power-of-two literal"
        )
    return value


def _rust_slice_reads(shape: _Shape) -> bool:
    """Whether a rust-gpu slice of ``shape`` reads the layout of its source rules.

    The generator binds a buffer of three-component vectors 16 bytes apart as a slice of four-component ones. Vulkan
    accepts any other layout than std430's only where no vector crosses a 16-byte boundary and arrays, matrices,
    structures and the elements keep their std430 alignment (Vulkan specification, "Offset and Stride Assignment").
    """
    if shape.form == "vector" and shape.lanes == 3 and shape.source != "hlsl":
        return True
    return _same_layout(shape, "rust") and (
        _same_layout(shape, "std430") or _is_relaxed_block(shape)
    )


def _is_relaxed_block(shape, offset=0, element=True):
    size, alignment, _leaves = _layout(shape, shape.source)
    required = _layout(shape, "std430")[1]
    if element and _round(size, alignment) % required:
        return False
    if shape.form in ("scalar", "vector"):
        return offset // 16 == (offset + 4 * shape.lanes - 1) // 16
    if offset % required:
        return False
    if shape.form == "array":
        size, alignment, _leaves = _layout(shape.element, shape.source)
        stride = _round(size, alignment)
        # The offsets repeat modulo 16 bytes, which is all a vector's position depends on, after at most four.
        return all(
            _is_relaxed_block(shape.element, offset + index * stride)
            for index in range(min(shape.count, 4))
        )
    if shape.form == "struct":
        return all(
            _is_relaxed_block(member, offset + 4 * word, False)
            for _name, member, word in shape.members
        )
    return _same_layout(shape, "std430")


def _same_layout(shape: _Shape, target_rules: str) -> bool:
    """Whether a runtime array of ``shape`` has the same element stride and leaf offsets under its source rules
    and ``target_rules``."""
    source_size, source_alignment, source_leaves = _layout(shape, shape.source)
    target_size, target_alignment, target_leaves = _layout(shape, target_rules)
    return (
        _round(source_size, source_alignment) == _round(target_size, target_alignment)
        and source_leaves == target_leaves
    )


def keeps_layout(shape: _Shape, target) -> bool:
    """Whether the storage buffers of ``target`` hold elements of ``shape`` in the layout of its source.

    A structured buffer of Slang has HLSL's layout in Direct3D. In SPIR-V it has std430's or, by declaration, Slang's
    scalar layout (:func:`_mark_scalar_elements`).
    """
    if target == "slang" and not (
        _same_layout(shape, "std430") or _same_layout(shape, "slang")
    ):
        return False
    return _same_layout(shape, layout_rules_of(target))


class _Shapes:
    """The shapes of element types under one source layout (``hlsl`` or ``metal``)."""

    # The bytes a struct's member offsets count in.
    unit = 4

    def __init__(self, program, source):
        self.source = source
        self.structs = {}
        for struct in iter_structs(program):
            if isinstance(struct, A.StructNode) and getattr(struct, "members", None):
                self.structs.setdefault(struct.name, struct)
        # The aliases that the MSL, HLSL and GLSL generators declare themselves.
        self.aliases = resolve_program_alias_types(program)
        # A target with C's enums declares one as its number, whose size `sized_enums` has checked.
        self.aliases |= {
            enum.name: enum.underlying_type or A.PrimitiveType("int")
            for enum in iter_structs(program)
            if isinstance(enum, A.EnumNode)
        }
        self.cache = {}

    def opaque(self, type_node, kind, bits, rows, columns=0):
        return _Shape(
            "opaque",
            name=str(type_node),
            opaque=(kind, bits, rows, columns),
            source=self.source,
        )

    def matrix(self, type_node, bits, rows, columns):
        # Every rule set stores a matrix as an array of column vectors, the columns CrossGL indexes, so its words can
        # be addressed. HLSL's are column-major too unless they are declared row_major, which :func:`_row_major_shape`
        # handles.
        if bits == 32:
            return _Shape(
                "matrix", kind="f", lanes=rows, count=columns, source=self.source
            )
        return self.opaque(type_node, "f", bits, rows, columns)

    def row_major(self, shape):
        """The shape of a ``@row_major`` member whose shape by columns is ``shape``."""
        return _row_major_shape(shape)

    def value(self, type_node):
        """The shape of a scalar or vector type, or ``None`` for another type."""
        value = buffer_value_type(type_node)
        if value is None:
            lanes = bfloat_lanes(type_node)
            return lanes and self.opaque(type_node, "bf", 16, lanes)
        if (
            value.kind not in _KINDS
            or (value.bits != 32 and value.kind != "b")
            or (value.kind == "b" and self.source == "metal")
        ):
            return self.opaque(type_node, value.kind, value.bits, value.lanes)
        if value.lanes == 1:
            return _Shape("scalar", kind=value.kind, source=self.source)
        return _Shape("vector", kind=value.kind, lanes=value.lanes, source=self.source)

    def union(self, struct, context) -> _Shape:
        """The words of a ``@union_layout`` structure (:mod:`..codegen.union_layout`)."""
        size = union_size(struct)
        if size % 4:
            return self.opaque(struct.name, "u", 8 * size, 1)
        members = []
        for member in struct.members:
            try:
                shape = self.of(member.member_type, f"{context}, member {member.name}")
            except StructuredLayoutUnsupportedError:
                continue  # bytes and flags have no shape of their own
            element = shape.element if shape.form == "array" else shape
            # Its other views hold several values in one word and are read from a copy of the union.
            if element.form in ("scalar", "vector") and element.kind != "b":
                members.append((member.name, shape, 0))
        return _Shape(
            "union",
            kind=union_storage_field(struct),
            lanes=size // 4,
            name=struct.name,
            members=tuple(members),
            source=self.source,
            alignment=union_alignment(struct),
        )

    def of(self, type_node, context) -> _Shape:
        if isinstance(type_node, A.ArrayType):
            size = type_node.size
            count = size.value if isinstance(size, A.LiteralNode) else size
            if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
                raise StructuredLayoutUnsupportedError(
                    f"{context}: an array without a constant element count has no structured-buffer layout"
                )
            return _Shape(
                "array",
                element=self.of(type_node.element_type, context),
                count=count,
                source=self.source,
            )
        value = self.value(type_node)
        if value is not None:
            return value
        if isinstance(type_node, A.MatrixType):
            element = type_from_node(type_node.element_type)
            if (
                element is not None
                and element.kind == "f"
                and str(type_node.rows).isdigit()
            ):
                return self.matrix(
                    type_node, element.bits, int(type_node.rows), int(type_node.cols)
                )
        name = (
            getattr(type_node, "name", None)
            if not isinstance(type_node, str)
            else type_node
        )
        matrix = _matrix_spelling(name)
        if matrix is not None:
            columns, rows, bits = matrix
            return self.matrix(type_node, bits, rows, columns)
        if name in self.aliases and name not in self.structs:
            return self.of(self.aliases[name], context)
        struct = self.structs.get(name)
        if struct is None:
            raise StructuredLayoutUnsupportedError(
                f"{context}: the element type {name or type_node!r} has no word layout"
            )
        if name not in self.cache and union_size(struct):
            self.cache[name] = self.union(struct, context)
        if name not in self.cache:
            members, offset = [], 0
            for member in struct.members:
                member_context = f"{context}, member {member.name}"
                shape = self.of(member.member_type, member_context)
                if member_is_row_major(member):
                    shape = self.row_major(shape)
                if member_is_packed(member):
                    shape = _packed_shape(shape, member_context)
                size, alignment, _leaves = _layout(shape, self.source)
                offset = _round(offset, alignment)
                members.append((member.name, shape, offset // self.unit))
                offset += size
            self.cache[name] = _Shape(
                "struct",
                name=name,
                members=tuple(members),
                source=self.source,
                alignment=metal_alignment(struct, context),
            )
        return self.cache[name]


def _row_major_shape(shape):
    """The shape of a ``@row_major`` member: a matrix stored as its rows.

    A row-major matrix of C columns and R rows is R vectors of C lanes under every rule set (GLSL 4.60 section
    7.6.2.2 rule 7; HLSL ``row_major``), so it is laid out as such and kept whole: the word helpers index columns.
    """
    if shape.form == "array":
        return replace(shape, element=_row_major_shape(shape.element))
    if shape.form == "matrix":
        return _Shape(
            "opaque",
            name=shape.type_text(),
            opaque=("f", 32, shape.count, shape.lanes),
            source=shape.source,
        )
    if shape.form == "opaque" and shape.opaque[3]:
        kind, bits, rows, columns = shape.opaque
        return replace(shape, opaque=(kind, bits, columns, rows))
    return shape


def element_stride(program, type_node, rules, context, cache=None) -> int:
    """The array stride in bytes of ``type_node`` under ``rules`` (``hlsl``, ``std430`` or ``metal``).

    ``cache`` maps rules to the :class:`_Shapes` of ``program`` already built for them. Raises
    :class:`StructuredLayoutUnsupportedError` for a type without a layout (an unsized array member, an unknown
    struct).
    """
    cache = {} if cache is None else cache
    source = "metal" if rules == "metal" else "hlsl"
    if source not in cache:
        cache[source] = _Shapes(program, source)
    size, alignment, _leaves = _layout(cache[source].of(type_node, context), rules)
    return _round(size, alignment)


def _cached_shape(program, type_node, source, rules, context, cache):
    cache = {} if cache is None else cache
    shapes = "metal" if {"metal", "mojo"} & {source, rules} else "hlsl"
    if shapes not in cache:
        cache[shapes] = _Shapes(program, shapes)
    return cache[shapes].of(type_node, context)


def holds_boolean(program, type_node, context, cache=None) -> bool:
    """Whether ``type_node`` holds a ``bool``, whose storage size every rule set chooses for itself."""

    def holds(shape):
        if shape.form == "opaque":
            return shape.opaque[0] == "b"
        if shape.form == "array":
            return holds(shape.element)
        return shape.kind == "b" or any(
            holds(member) for _n, member, _o in shape.members
        )

    return holds(_cached_shape(program, type_node, "metal", "metal", context, cache))


def layouts_agree(program, type_node, source, rules, context, cache=None) -> bool:
    """Whether a runtime array of ``type_node`` has the same stride and scalar offsets under ``rules`` as under
    the rules of ``source`` (``hlsl``, ``std430`` or ``metal``); ``rules`` may also be a target's (``mojo``
    or ``rust``).

    ``cache`` is as for :func:`element_stride`. Raises :class:`StructuredLayoutUnsupportedError` for a type without
    a layout.
    """
    shape = _cached_shape(program, type_node, source, rules, context, cache)
    size, alignment, leaves = _layout(shape, source)
    other_size, other_alignment, other_leaves = _layout(shape, rules)
    return (
        _round(size, alignment) == _round(other_size, other_alignment)
        and leaves == other_leaves
    )


def _packed_shape(shape, context):
    """``shape`` stored as MSL packed vectors: a vector, or an array of vectors, of a ``@ packed`` member."""
    if shape.form == "array":
        return replace(shape, element=_packed_shape(shape.element, context))
    if shape.form == "vector" or shape.opaque[2:] in ((2, 0), (3, 0), (4, 0)):
        return replace(shape, packed=True)
    raise StructuredLayoutUnsupportedError(
        f"{context}: only vectors and arrays of vectors have a packed form"
    )


def _matrix_spelling(name):
    """``(columns, rows, bits)`` of a float matrix spelling (``float3x4`` is 3 rows of 4, ``mat3x4`` 3 columns)."""
    import re

    text = str(name or "")
    match = re.fullmatch(r"(?:float|half|double)([234])x([234])", text)
    if match:
        bits = {"f": 32, "h": 16, "d": 64}[text[0]]
        # HLSL matrices are column_major by default in buffers: rows x columns spelled, stored by column.
        return int(match.group(2)), int(match.group(1)), bits
    match = re.fullmatch(r"(d|f16)?mat([234])(?:x([234]))?", text)
    if match:
        columns = int(match.group(2))
        rows = int(match.group(3) or match.group(2))
        return columns, rows, {"d": 64, "f16": 16}.get(match.group(1), 32)
    return None


# -- accesses ----------------------------------------------------------------------------


@dataclass
class _Buffer:
    name: str
    shape: _Shape
    readonly: bool
    inline: bool = False  # a parameter, which generated helper functions cannot name
    queue: str = ""  # AppendStructuredBuffer or ConsumeStructuredBuffer: elements are word structs
    array: bool = False  # an array of buffers, whose elements are selected before they are indexed
    stage: object = field(
        default=None, compare=False
    )  # the declaring stage, which receives the helpers

    @property
    def prefix(self):
        """The helper-name prefix: a stage's own buffer names its stage, so stages never share a helper."""
        stage = getattr(self.stage, "stage", None)
        return f"__cgl_{getattr(stage, 'value', stage)}_" if stage else "__cgl_"


@dataclass
class _Access:
    """A place inside a lowered buffer: its shape, constant word offset, dynamic terms and swizzle words.

    ``rest`` holds the steps that select from a copy of a union, for a member whose values are parts of words.
    """

    buffer: _Buffer
    index: object
    shape: _Shape
    offset: int = 0
    terms: list = field(default_factory=list)  # (expression, words per step)
    swizzle: tuple | None = None  # word offsets of a multi-component swizzle
    selector: object = None  # the index of the buffer in an array of buffers
    rewritten_selector: object = None
    rest: tuple = ()  # (step, value) pairs selected from a copy of a union

    def dynamic(self):
        selector = [] if self.selector is None else [self.selector]
        return [
            *selector,
            self.index,
            *(expression for expression, _words in self.terms),
        ]


def _component(shape):
    """The shape of one lane of the vector ``shape``."""
    return replace(shape, form="scalar", lanes=1, packed=False, spacing=1, step=0)


def _uint(expression):
    return call("uint", [expression])


def _literal(value):
    return A.LiteralNode(int(value), A.PrimitiveType("uint"))


def _sum(left, right):
    return A.BinaryOpNode(left, "+", right)


def _product(left, right):
    return A.BinaryOpNode(left, "*", right)


# Calls without side effects that :func:`.rewrite.is_pure` doesn't know: buffer reads and narrow vectors.
_PURE_CALLS = frozenset(
    ["buffer_load"]
    + [
        f"{kind}vec{lanes}"
        for kind in ("i8", "u8", "i16", "u16")
        for lanes in (2, 3, 4)
    ]
)


class _Rewriter:
    # Whether functions without a lowered buffer are visited too, for the arguments of their calls.
    checks_calls = False

    def __init__(self, program, buffers, target, parameter_plans=None):
        self.program = program
        self.buffers = buffers
        self.target = target
        # Function name -> the plan of each parameter of each overload (a :class:`_Buffer` where lowered).
        self.parameter_plans = parameter_plans or {}
        self.value_types = {}  # id of an assigned value -> it and its type
        self.helpers = {}
        self.unions = {}  # name -> the function that returns a union from its words
        self.owners = {}  # helper name -> the stage that declares its buffer, or None
        self.element_arguments = ElementArgumentCopies(
            program, self.access, _type_node, self.refuse
        )

    def refuse(self, reason):
        raise StructuredLayoutUnsupportedError(reason, target=self.target)

    # Access chains ---------------------------------------------------------------------

    def access(self, node, part=None):
        """The :class:`_Access` ``node`` denotes, or ``None`` when it is not inside a lowered buffer.

        A part of a word in a union is a place for a ``part`` of ``"read"``, or of ``"write"`` where the union is one
        word.
        """
        steps = []
        while True:
            if isinstance(node, A.MemberAccessNode):
                steps.append(("member", node.member))
                node = node.object_expr
            elif isinstance(node, A.SwizzleNode):
                steps.append(("member", node.components))
                node = node.vector_expr
            elif isinstance(node, A.ArrayAccessNode):
                selected = self.selected_buffer(node.array_expr)
                if selected is not None:
                    buffer, selector = selected
                    break
                if (
                    isinstance(node.array_expr, A.IdentifierNode)
                    and node.array_expr.name in self.buffers
                ):
                    buffer, selector = self.buffers[node.array_expr.name], None
                    if buffer.array:
                        # One buffer of an array of buffers, not an element.
                        return None
                    break
                steps.append(("index", node.index_expr))
                node = node.array_expr
            else:
                return None
        if buffer.queue:
            self.refuse(f"the {buffer.queue} {buffer.name} cannot be indexed")
        place = _Access(buffer, node.index_expr, buffer.shape, selector=selector)
        steps.reverse()
        for position, (step, value) in enumerate(steps):
            if place.shape.form == "union" and all(
                name != value for name, _shape, _offset in place.shape.members
            ):
                if part is None or (part == "write" and place.shape.lanes > 1):
                    self.refuse(
                        f"{value!r} of the union {place.shape.name} in {buffer.name} holds several values in one "
                        "32-bit word, so it cannot be written alone or updated in place"
                    )
                place.rest = tuple(steps[position:])
                break
            self.step(place, step, value)
        return place

    def selected_buffer(self, node):
        """``(buffer, selector)`` when ``node`` is ``b[k]`` for a lowered array of buffers ``b``, else ``None``."""
        if (
            isinstance(node, A.ArrayAccessNode)
            and isinstance(node.array_expr, A.IdentifierNode)
            and node.array_expr.name in self.buffers
            and self.buffers[node.array_expr.name].array
        ):
            return self.buffers[node.array_expr.name], node.index_expr
        return None

    def place_selector(self, place):
        """The rewritten selector of ``place``'s buffer, or ``None`` outside an array of buffers."""
        if place.selector is None:
            return None
        if place.rewritten_selector is None:
            place.rewritten_selector = self.expression(place.selector)
            return place.rewritten_selector
        return clone(place.rewritten_selector)

    def buffer_reference(self, place):
        name = A.IdentifierNode(place.buffer.name)
        selector = self.place_selector(place)
        return name if selector is None else A.ArrayAccessNode(name, selector)

    def helper_arguments(self, place, base, *rest):
        selector = self.place_selector(place)
        leading = [] if selector is None else [_uint(selector)]
        return [*leading, base, *rest]

    @staticmethod
    def size(shape):
        """The step from one array element of ``shape`` to the next, in the unit offsets count in."""
        return shape.words

    def lane_size(self, vector):
        """The step from one lane of ``vector`` to the next, in the unit offsets count in."""
        return self.size(_component(vector))

    def step(self, place, step, value):
        shape = place.shape
        if place.swizzle is not None:
            self.refuse(
                f"a swizzle of a swizzle of {place.buffer.name} is not supported"
            )
        if step == "member" and shape.form in ("struct", "union"):
            for name, member, offset in shape.members:
                if name == value:
                    place.offset += offset
                    place.shape = member
                    return
            self.refuse(f"{shape.name} has no member {value!r}")
        if step == "member" and shape.form == "vector":
            words = [_COMPONENTS.get(character) for character in str(value)]
            if not words or None in words or max(words) >= shape.lanes:
                self.refuse(f"{value!r} is not a swizzle of a {shape.type_text()}")
            if len(words) == 1:
                place.shape = _component(shape)
                place.offset += words[0] * self.lane_size(shape)
            else:
                place.swizzle = tuple(words)
                place.shape = replace(shape, lanes=len(words), packed=False)
            return
        if step == "index" and shape.form in ("array", "vector", "matrix"):
            if shape.form == "array":
                element = shape.element
            elif shape.form == "matrix":
                element = shape.column
            else:
                element = _component(shape)
            size = (
                self.lane_size(shape) if shape.form == "vector" else self.size(element)
            )
            if (
                isinstance(value, A.LiteralNode)
                and str(value.value).rstrip("uU").isdigit()
            ):
                place.offset += int(str(value.value).rstrip("uU")) * size
            else:
                place.terms.append((value, size))
            place.shape = element
            return
        self.refuse(
            f"an access to {place.buffer.name} that the word layout cannot follow"
        )

    def base(self, place, rewritten_index, rewritten_terms):
        """The word index of ``place``'s first word."""
        expression = _product(
            _uint(rewritten_index), _literal(place.buffer.shape.words)
        )
        for term, (_original, words) in zip(rewritten_terms, place.terms):
            expression = _sum(expression, _product(_uint(term), _literal(words)))
        if place.offset:
            expression = _sum(expression, _literal(place.offset))
        return expression

    def place_base(self, place):
        index = self.expression(place.index)
        terms = [self.expression(term) for term, _words in place.terms]
        return self.base(place, index, terms)

    # Reads and writes ------------------------------------------------------------------

    def word(self, place, base, offset=0):
        index = base if not offset else _sum(base, _literal(offset))
        return A.ArrayAccessNode(self.buffer_reference(place), index)

    def read(self, place):
        return self.select(self.whole_read(place), place)

    def select(self, value, place):
        for step, selected in place.rest:
            if step == "member":
                value = A.MemberAccessNode(value, selected)
            else:
                value = A.ArrayAccessNode(value, self.expression(selected))
        return value

    def whole_read(self, place):
        base = self.place_base(place)
        if place.shape.form == "scalar" and place.swizzle is None:
            return _from_word(place.shape.kind, self.word(place, base))
        if place.buffer.inline:
            return self.inline_read(place, base)
        return call(self.load_helper(place), self.helper_arguments(place, base))

    def write(self, place, value, value_type=None, operand=False):
        """The assignment, helper call or (for a parameter) block statement that stores ``value``.

        ``value_type`` and ``operand`` are those of :func:`.stored_value_types.word_value`.
        """
        if place.rest:
            return self.part_write(place, value)
        base = self.place_base(place)
        if place.shape.form == "scalar" and place.swizzle is None:
            if place.buffer.readonly:
                self.refuse(f"{place.buffer.name} is a read-only structured buffer")
            value = word_value(place.shape.kind, value, value_type, operand)
            return A.AssignmentNode(
                self.word(place, base), _to_word(place.shape.kind, value)
            )
        if place.buffer.inline:
            return self.inline_write(place, base, value)
        return call(self.store_helper(place), self.helper_arguments(place, base, value))

    # A helper function cannot name a buffer parameter, so parameter accesses are expanded in place: a read repeats
    # its (side-effect free) first-word index, and a write becomes a block that evaluates the index and the value
    # once into reserved temporaries.

    def inline_read(self, place, base):
        buffer, _selector = _helper_buffer(place.buffer)
        replacements = {"base": base}
        if place.buffer.array:
            replacements["selector"] = self.place_selector(place)
        if not all(map(is_pure, replacements.values())):
            self.refuse(
                f"a read of a vector or struct from the buffer parameter {place.buffer.name} at an index with side "
                "effects is not supported"
            )
        if place.swizzle is not None:
            words = _word_reads(buffer, place.shape.kind, place.swizzle)
            text = f"{place.shape.type_text()}({words})"
        else:
            text = self.value_text(buffer, place.shape)
        function = _parse_helpers(
            [f"{place.shape.type_text()} __cgl_inline(uint base) {{ return {text}; }}"]
        )[0]
        statement = function.body.statements[0]
        return _substitute(statement.value, replacements)

    def part_write(self, place, value):
        """The block that stores ``value`` in a part of a union of one word: the union is copied, changed and stored."""
        union, rest = place.shape, place.rest
        if not all(
            is_pure(expression, _PURE_CALLS)
            for expression in [
                value,
                *place.dynamic(),
                *(selected for step, selected in rest if step == "index"),
            ]
        ):
            self.refuse(
                f"a store to a part of the union {union.name} in {place.buffer.name} whose index or value has side "
                "effects is not supported"
            )
        if place.buffer.readonly:
            self.refuse(f"{place.buffer.name} is a read-only structured buffer")
        function = _parse_helpers(
            [
                f"void __cgl_part() {{ {{ {union.name} __cgl_value = __cgl_value_in; "
                f"__cgl_part = 0; __cgl_word = __cgl_value.{union.kind}; }} }}"
            ]
        )[0]
        block = function.body.statements[0]
        source = replace(
            place,
            index=clone(place.index),
            terms=[(clone(term), words) for term, words in place.terms],
        )
        store = _substitute(block, {"__cgl_value_in": self.whole_read(source)})
        part, word = (
            getattr(statement, "expression", statement)
            for statement in store.statements[1:]
        )
        target = self.select(A.IdentifierNode("__cgl_value"), place)
        set_child(part, "target", None, target)
        set_child(part, "value", None, value)
        set_child(word, "target", None, self.word(place, self.place_base(place)))
        return store

    def inline_write(self, place, base, value):
        if place.buffer.readonly:
            self.refuse(f"{place.buffer.name} is a read-only structured buffer")
        buffer, selector = place.buffer.name, ""
        replacements = {"__cgl_base_in": base, "__cgl_value_in": value}
        if place.buffer.array:
            buffer = f"{buffer}[__cgl_selector]"
            selector = "uint __cgl_selector = __cgl_selector_in; "
            chosen = self.place_selector(place)
            if isinstance(chosen, A.LiteralNode):
                buffer = f"{place.buffer.name}[{chosen.value}]"
                selector = ""
            else:
                replacements["__cgl_selector_in"] = _uint(chosen)
        if place.swizzle is not None:
            lines = [
                f"{buffer}[__cgl_base + {offset}u] = "
                f"{_word_write(place.shape.kind, f'__cgl_value[{lane}]')};"
                for lane, offset in enumerate(place.swizzle)
            ]
        else:
            lines = _store_lines(buffer, place.shape, 0, "__cgl_value", "__cgl_base")
        type_text = place.shape.type_text()
        function = _parse_helpers(
            [
                f"void __cgl_inline() {{ {{ {selector}uint __cgl_base = __cgl_base_in; {type_text} __cgl_value = "
                f"__cgl_value_in; {' '.join(lines)} }} }}"
            ]
        )[0]
        block = function.body.statements[0]
        return _substitute(block, replacements)

    def value_text(self, buffer, shape, base="base"):
        """The value of ``shape`` whose words start at ``base``; declares the functions its unions need."""
        for union in _unions(shape):
            self.unions[_union_name(union)] = _union_function(union)
        return _value_text(buffer, shape, 0, base)

    def helper_name(self, verb, place):
        if place.swizzle is not None:
            suffix = f"{place.shape.kind}_{'_'.join(map(str, place.swizzle))}"
        else:
            suffix = place.shape.key()
        name = f"{place.buffer.prefix}{place.buffer.name}_{verb}_{suffix}"
        self.owners[name] = place.buffer.stage
        return name

    def load_helper(self, place):
        name = self.helper_name("load", place)
        if name not in self.helpers:
            buffer, selector = _helper_buffer(place.buffer)
            self.helpers[name] = (
                f"{place.shape.type_text()} {name}({selector}uint base) "
                f"{{ return {self.load_text(place, buffer)}; }}"
            )
        return name

    def load_text(self, place, buffer):
        """The value of ``place`` whose words start at ``base``."""
        if place.swizzle is None:
            return self.value_text(buffer, place.shape)
        words = _word_reads(buffer, place.shape.kind, place.swizzle)
        return f"{place.shape.type_text()}({words})"

    @staticmethod
    def store_lines(place, buffer):
        """The statements that store ``value`` in ``place`` whose words start at ``base``."""
        if place.swizzle is None:
            return _store_lines(buffer, place.shape, 0, "value")
        return [
            f"{buffer}[base + {offset}u] = {_word_write(place.shape.kind, f'value[{lane}]')};"
            for lane, offset in enumerate(place.swizzle)
        ]

    def store_helper(self, place):
        if place.buffer.readonly:
            self.refuse(f"{place.buffer.name} is a read-only structured buffer")
        name = self.helper_name("store", place)
        if name not in self.helpers:
            buffer, selector = _helper_buffer(place.buffer)
            lines = self.store_lines(place, buffer)
            self.helpers[name] = f"void {name}({selector}uint base, {place.shape.type_text()} value) {{ {' '.join(lines)} }}"
        return name

    # Traversal ---------------------------------------------------------------------------

    def expression(self, node):
        """Rewrite ``node`` read as a value; returns its replacement."""
        if isinstance(node, A.IdentifierNode) and node.name in self.buffers:
            self.refuse(
                f"the structured buffer {node.name} is used other than through an element"
            )
        place = (
            self.access(node, "read")
            if isinstance(node, (A.MemberAccessNode, A.SwizzleNode, A.ArrayAccessNode))
            else None
        )
        if place is not None:
            return self.read(place)
        if isinstance(node, A.FunctionCallNode):
            result = self.function_call(node)
            if isinstance(result, A.BlockNode):
                self.refuse(
                    "buffer_dimensions with count and stride outputs on a buffer parameter is supported only as "
                    "a statement"
                )
            return result
        if isinstance(node, A.AssignmentNode):
            place = self.access(node.target, "write")
            if place is not None:
                return self.assigned_value(place, node)
        if isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--"):
            place = self.access(node.operand)
            if place is not None:
                return self.stepped_value(place, node)
        self.children(node)
        return node

    def children(self, node):
        for slot_field, key in list(child_slots(node)):
            child = get_child(node, slot_field, key)
            if isinstance(child, A.AssignmentNode) or not isinstance(
                child, (A.StatementNode, A.VariableNode)
            ):
                set_child(node, slot_field, key, self.expression(child))
            else:
                self.statement(child)

    def statement(self, node):
        if isinstance(node, A.ExpressionStatementNode):
            replacement = self.statement_expression(node.expression)
            if isinstance(replacement, A.BlockNode):
                self.refuse(
                    "a store to a buffer parameter in a statement position that cannot hold a block is not "
                    "supported"
                )
            set_child(node, "expression", None, replacement)
            return
        if isinstance(node, A.VariableNode):
            if node.initial_value is not None:
                node.initial_value = self.expression(node.initial_value)
            return
        if not isinstance(node, A.ASTNode):
            return
        for slot_field, key in list(child_slots(node)):
            child = get_child(node, slot_field, key)
            holds_statements = isinstance(node, A.BlockNode) or (
                slot_field in _STATEMENT_SLOTS
            )
            if isinstance(child, A.ExpressionStatementNode) and holds_statements:
                replacement = self.statement_expression(child.expression)
                if isinstance(replacement, A.BlockNode):
                    set_child(node, slot_field, key, replacement)
                else:
                    set_child(child, "expression", None, replacement)
            elif isinstance(child, A.AssignmentNode) and slot_field not in _VALUE_SLOTS:
                replacement = self.statement_expression(child)
                if isinstance(replacement, A.BlockNode) and not holds_statements:
                    self.refuse(
                        "a store to a buffer parameter in a loop header or other expression position is not "
                        "supported"
                    )
                set_child(node, slot_field, key, replacement)
            elif isinstance(child, A.VariableNode) or (
                isinstance(child, A.StatementNode)
                and not isinstance(child, A.AssignmentNode)
            ):
                self.statement(child)
            elif isinstance(child, A.ASTNode):
                set_child(node, slot_field, key, self.expression(child))

    def statement_expression(self, node):
        if isinstance(node, A.AssignmentNode):
            place = self.access(node.target, "write")
            if place is None:
                self.children(node)
                return node
            _value, value_type = self.value_types.get(id(node.value), (None, None))
            value = self.expression(node.value)
            if node.operator == "=":
                return self.write(place, value, value_type)
            return self.update(place, node.operator[:-1], value, value_type)
        if isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--"):
            place = self.access(node.operand)
            if place is not None:
                if not (place.buffer.inline or all(map(is_pure, place.dynamic()))):
                    return self.stepped_value(place, node)
                return self.update(place, node.operator[0], _one(place.shape))
        if isinstance(node, A.FunctionCallNode):
            result = self.function_call(node)
            if call_name(node) in _ATOMICS and call_name(result) == "int":
                # The previous value is not used. HLSL reads ``int(previous);`` as a declaration.
                return result.arguments[0]
            return result
        return self.expression(node)

    def update(self, place, operator, value, value_type=None):
        result = self.updated(place, operator, value)
        return self.write(place, result, value_type, operand=True)

    def updated(self, place, operator, value):
        """The value of ``place`` after the compound assignment ``operator`` of ``value``."""
        if not all(is_pure(expression) for expression in place.dynamic()):
            self.refuse(
                f"a compound assignment to {place.buffer.name} whose index has side effects is not supported"
            )
        return A.BinaryOpNode(self.read(place), operator, value)

    # An assignment used as a value, ``if ((s[i].n -= 1) > 0)``, is the same assignment of a word. One of a vector or a
    # structure, ``o[0] = s[i].pos = p``, and a step, ``o[s[0].n++] = x``, call a function that stores the value and
    # returns one, which any expression can hold.

    def assigned_value(self, place, node):
        """The value of the assignment ``node`` to ``place``, which it also stores."""
        _value, value_type = self.value_types.get(id(node.value), (None, None))
        value = self.expression(node.value)
        operand = node.operator != "="
        if operand:
            value = self.updated(place, node.operator[:-1], value)
        shape = place.shape
        if shape.form != "scalar" or place.swizzle is not None:
            return self.value_call(place, "assign", "value", "value", value)
        if place.rest or place.buffer.readonly:
            self.refuse(f"an assignment to this member of {place.buffer.name}")
        value = word_value(shape.kind, value, value_type, operand)
        word = self.word(place, self.place_base(place))
        return _from_word(
            shape.kind, A.AssignmentNode(word, _to_word(shape.kind, value))
        )

    def stepped_value(self, place, node):
        """The value of ``++`` or ``--`` on ``place``, which it also changes."""
        shape, operator = place.shape, node.operator[0]
        if shape.form not in ("scalar", "vector") or shape.kind == "b":
            self.refuse(f"{node.operator} on this member of {place.buffer.name}")
        verb = "increment" if operator == "+" else "decrement"
        stored = f"old {operator} {shape.type_text()}({_one(shape).value})"
        if node.is_postfix:
            return self.value_call(place, f"post_{verb}", stored, "old")
        return self.value_call(place, verb, stored, "value")

    def value_call(self, place, verb, stored, returned, *value):
        """The call of a function that stores ``stored`` in ``place`` and returns ``returned``.

        Both name the ``value`` that it is given, or the ``old`` one of ``place`` and the ``value`` that it stores.
        """
        buffer = place.buffer
        if (
            place.rest
            or buffer.readonly
            or buffer.inline
            and (buffer.array or self.target in MOJO_TARGETS)
        ):
            self.refuse(
                f"an assignment to this member of {buffer.name} used as a value is not supported"
            )
        name = self.helper_name(verb, place)
        if name not in self.helpers:
            words, selector = _helper_buffer(buffer)
            if buffer.inline:
                words, selector = "words", "RWStructuredBuffer<uint> words, "
            type_text = place.shape.type_text()
            parameter, lines = f", {type_text} value", []
            if not value:
                parameter = ""
                old = self.load_text(place, words)
                lines = [f"{type_text} old = {old};", f"{type_text} value = {stored};"]
            lines += [*self.store_lines(place, words), f"return {returned};"]
            self.helpers[name] = f"{type_text} {name}({selector}uint base{parameter}) {{ {' '.join(lines)} }}"
        arguments = self.helper_arguments(place, self.place_base(place), *value)
        if buffer.inline:
            arguments.insert(0, A.IdentifierNode(buffer.name))
        return call(name, arguments)

    def function_call(self, node):
        name = call_name(node)
        arguments = list(node.arguments or [])
        if (
            name in _QUEUE_CALLS
            and arguments
            and isinstance(arguments[0], A.IdentifierNode)
            and arguments[0].name in self.buffers
        ):
            return self.queue_call(node, name, self.buffers[arguments[0].name])
        method = self.dimension_method(node, arguments)
        if method is not None:
            return method
        if name == "buffer_dimensions" and arguments:
            selected = self.selected_buffer(arguments[0])
            if selected is not None:
                buffer, selector = selected
                return self.dimensions(buffer, arguments, self.expression(selector))
            if isinstance(arguments[0], A.IdentifierNode):
                buffer = self.buffers.get(arguments[0].name)
                if buffer is not None and not buffer.array:
                    return self.dimensions(buffer, arguments)
        if name in _ATOMICS and arguments:
            place = self.access(arguments[0])
            if place is not None:
                return self.atomic(node, name, place, arguments)
        written = self.element_arguments.positions(name, len(arguments))
        for index, argument in enumerate(arguments):
            passed = self.passed_buffer(name, index, argument)
            if passed is not None:
                arguments[index] = passed
                continue
            if index in written and self.access(argument) is not None:
                self.refuse(
                    f"a structured-buffer element passed to an out parameter of {name}"
                )
            arguments[index] = self.expression(argument)
        node.arguments[:] = arguments
        return node

    def dimension_method(self, node, arguments):
        """``b.length()`` or ``b.GetDimensions(count, stride)`` on a lowered buffer, rewritten as
        ``buffer_dimensions`` so it counts elements rather than words; ``None`` for any other call.
        """
        callee = node.name
        if not (
            isinstance(callee, A.MemberAccessNode)
            and callee.member in _DIMENSION_METHODS
        ):
            return None
        target, selector = callee.object_expr, None
        selected = self.selected_buffer(target)
        if selected is not None:
            buffer, selector = selected
            selector = self.expression(selector)
        elif isinstance(target, A.IdentifierNode) and target.name in self.buffers:
            buffer = self.buffers[target.name]
            if buffer.array:
                # The length of an array of buffers counts buffers, not words.
                return None
        else:
            return None
        if callee.member == "length":
            if arguments:
                self.refuse(f"{buffer.name}.length() takes no arguments")
            return call("int", [self.dimensions(buffer, [target], selector)])
        if len(arguments) != 2:
            self.refuse(
                f"{buffer.name}.GetDimensions takes an element count and a stride output"
            )
        return self.dimensions(buffer, [target, *arguments], selector)

    def passed_buffer(self, name, index, argument):
        """The argument that passes a lowered buffer, or a pointer into it, to buffer parameter ``index`` of the
        function ``name``, or ``None`` when ``argument`` is not such a buffer.

        The parameter must have been lowered to the same words, so the function reads the caller's words; an
        element offset becomes a word offset.
        """
        base, offset = argument, None
        if isinstance(argument, A.BinaryOpNode) and argument.operator in ("+", "-"):
            base, offset = argument.left, argument.right
        selected = self.selected_buffer(base)
        if selected is not None:
            buffer, selector = selected
            base = A.ArrayAccessNode(base.array_expr, self.expression(selector))
        elif isinstance(base, A.IdentifierNode) and base.name in self.buffers:
            buffer = self.buffers[base.name]
        else:
            return None
        is_array = buffer.array and selected is None
        plans = [
            parameters[index] if index < len(parameters) else None
            for parameters in self.parameter_plans.get(name, [])
        ]
        if not plans or not all(
            isinstance(plan, _Buffer)
            and plan.shape == buffer.shape
            and plan.array == is_array
            for plan in plans
        ):
            self.refuse(
                f"the structured buffer {buffer.name} is passed to {name}, whose parameter does not take its "
                "layout"
            )
        if any(buffer.readonly and not plan.readonly for plan in plans):
            self.refuse(
                f"the read-only structured buffer {buffer.name} is passed to a writable parameter of {name}"
            )
        if offset is None:
            return base
        words = self.passed_words(buffer, _uint(self.expression(offset)))
        return A.BinaryOpNode(base, argument.operator, words)

    def passed_words(self, buffer, offset):
        """The words ``offset`` elements of ``buffer`` take."""
        return _product(offset, _literal(buffer.shape.words))

    def atomic(self, node, name, place, arguments):
        kind = place.shape.kind
        if (
            place.shape.form != "scalar"
            or place.swizzle is not None
            or kind not in ("i", "u")
        ):
            self.refuse(f"{name} on {place.buffer.name} needs an int or uint scalar")
        if kind == "i" and name in _SIGNED_ORDER_ATOMICS:
            self.refuse(
                f"{name} on an int member of {place.buffer.name} would compare the words unsigned"
            )
        if place.buffer.readonly:
            self.refuse(f"{place.buffer.name} is a read-only structured buffer")
        target = self.word(place, self.place_base(place))
        values = [self.expression(argument) for argument in arguments[1:]]
        if kind == "i":
            values = [_uint(value) for value in values]
        result = call(name, [target, *values])
        return call("int", [result]) if kind == "i" else result

    def queue_call(self, node, name, buffer):
        """``buffer_append(b, v)`` with ``v`` packed into words, or ``buffer_consume(b)`` unpacked from words."""
        arguments = node.arguments
        if buffer.queue != _QUEUE_CALLS[name]:
            self.refuse(
                f"{name} cannot take {buffer.name}, which is declared as {buffer.queue}"
            )
        if len(arguments) != (2 if name == "buffer_append" else 1):
            self.refuse(f"{name} on {buffer.name} takes the wrong number of arguments")
        words = _words_struct_name(buffer.shape.words)
        type_text = buffer.shape.type_text()
        suffix = f"{buffer.shape.source}_{buffer.shape.key()}"
        if name == "buffer_append":
            helper = f"__cgl_pack_{suffix}"
            if helper not in self.helpers:
                lines = _store_lines("words.w", buffer.shape, 0, "value", "0u")
                if len(lines) != buffer.shape.words:
                    # Padding words are stored as zero rather than left undefined.
                    lines[0:0] = [
                        f"words.w[{word}] = 0u;" for word in range(buffer.shape.words)
                    ]
                self.helpers[helper] = f"{words} {helper}({type_text} value) {{ {words} words; {' '.join(lines)} return words; }}"
            node.arguments[1] = call(helper, [self.expression(arguments[1])])
            return node
        helper = f"__cgl_unpack_{suffix}"
        if helper not in self.helpers:
            value = self.value_text("words.w", buffer.shape, "0u")
            self.helpers[helper] = (
                f"{type_text} {helper}({words} words) {{ return {value}; }}"
            )
        return call(helper, [node])

    def element_count(self, buffer, words):
        """How many elements of ``buffer`` are in ``words`` words."""
        return A.BinaryOpNode(words, "/", _literal(buffer.shape.words))

    def dimensions(self, buffer, arguments, selector=None):
        reference = A.IdentifierNode(buffer.name)
        if selector is not None:
            reference = A.ArrayAccessNode(reference, selector)
        count = _uint(call("buffer_dimensions", [reference]))
        if not buffer.queue:
            # A queue's elements are word structs, so its length already counts elements.
            count = self.element_count(buffer, count)
        if len(arguments) == 1:
            return count
        if len(arguments) == 3 and buffer.inline:
            stride = _literal(buffer.shape.stride)
            return A.BlockNode(
                [
                    A.AssignmentNode(arguments[1], count),
                    A.AssignmentNode(arguments[2], stride),
                ]
            )
        name = f"{buffer.prefix}{buffer.name}_dimensions"
        self.owners[name] = buffer.stage
        if name not in self.helpers:
            text, leading = _helper_buffer(buffer)
            stride, per_element = buffer.shape.stride, ""
            if not buffer.queue:
                whole = stride % 4 == 0
                per_element = f" / {stride // 4}u" if whole else f" * 4u / {stride}u"
            self.helpers[name] = (
                f"void {name}({leading}out uint count, out uint stride) {{ count = uint(buffer_dimensions({text}))"
                f"{per_element}; stride = {stride}u; }}"
            )
        if len(arguments) == 3:
            leading = [] if selector is None else [_uint(clone(selector))]
            return call(name, [*leading, *arguments[1:]])
        if len(arguments) == 2:
            return A.AssignmentNode(arguments[1], count)
        self.refuse("buffer_dimensions takes one to three arguments")


def _words_struct_name(words):
    return f"__cgl_words{words}"


def _helper_buffer(buffer):
    """How a helper function names ``buffer``'s words, and the parameter that selects them in an array of buffers."""
    if buffer.array:
        return f"{buffer.name}[selector]", "uint selector, "
    return buffer.name, ""


def _one(shape):
    """The number that ``++`` adds to an element of ``shape``."""
    return A.LiteralNode(
        1.0 if shape.kind == "f" else 1,
        A.PrimitiveType(_KINDS.get(shape.kind, "int")),
    )


def _from_word(kind, word):
    if kind == "b":
        return A.BinaryOpNode(word, "!=", _literal(0))
    return call(_READ[kind], [word]) if kind in _READ else word


def _to_word(kind, value):
    # HLSL stores bool as a 32-bit 0 or 1, which uint(bool) produces.
    return call("asuint", [value]) if kind in _READ else _uint(value)


def _word_read(buffer, kind, offset, base="base"):
    word = f"{buffer}[{base} + {offset}u]"
    if kind == "b":
        return f"({word} != 0u)"
    return f"{_READ[kind]}({word})" if kind in _READ else word


def _word_write(kind, value):
    return f"asuint({value})" if kind in _READ else f"uint({value})"


def _word_reads(buffer, kind, offsets, base="base"):
    return ", ".join(_word_read(buffer, kind, offset, base) for offset in offsets)


def _value_text(buffer, shape, offset, base="base"):
    if shape.form == "scalar":
        return _word_read(buffer, shape.kind, offset, base)
    if shape.form == "vector":
        offsets = range(offset, offset + shape.lanes)
        return f"{shape.type_text()}({_word_reads(buffer, shape.kind, offsets, base)})"
    if shape.form == "union":
        words = _word_reads(buffer, "u", range(offset, offset + shape.lanes), base)
        return f"{_union_name(shape)}({words})"
    if shape.form == "struct":
        members = [
            _value_text(buffer, member, offset + start, base)
            for _name, member, start in shape.members
        ]
        return f"{shape.name}({', '.join(members)})"
    if shape.form == "matrix":
        column = shape.column
        columns = [
            _value_text(buffer, column, offset + index * column.words, base)
            for index in range(shape.count)
        ]
        return f"{shape.type_text()}({', '.join(columns)})"
    element = shape.element
    elements = [
        _value_text(buffer, element, offset + index * element.words, base)
        for index in range(shape.count)
    ]
    return f"{shape.array_text()}({', '.join(elements)})"


def _unions(shape):
    """The union shapes ``shape`` holds."""
    if shape.form == "array":
        yield from _unions(shape.element)
    elif shape.form == "union":
        yield shape
    else:
        for _name, member, _offset in shape.members:
            yield from _unions(member)


def _union_name(shape):
    return f"__cgl_union_{shape.name}"


def _union_function(shape):
    """The function that returns a union from its words, which no constructor takes."""
    names = [f"w{word}" for word in range(shape.lanes)]
    words = ", ".join(names)
    if shape.lanes > 1:
        words = f"uvec{shape.lanes}({words})"
    parameters = ", ".join(f"uint {name}" for name in names)
    return (
        f"{shape.name} {_union_name(shape)}({parameters}) "
        f"{{ {shape.name} value; value.{shape.kind} = {words}; return value; }}"
    )


def _store_lines(buffer, shape, offset, value, base="base"):
    if shape.form == "scalar":
        return [f"{buffer}[{base} + {offset}u] = {_word_write(shape.kind, value)};"]
    if shape.form == "vector":
        return [
            f"{buffer}[{base} + {offset + lane}u] = {_word_write(shape.kind, f'{value}[{lane}]')};"
            for lane in range(shape.lanes)
        ]
    if shape.form == "union":
        words = f"{value}.{shape.kind}"
        return [
            f"{buffer}[{base} + {offset + lane}u] = {words if shape.lanes == 1 else f'{words}[{lane}]'};"
            for lane in range(shape.lanes)
        ]
    if shape.form == "struct":
        lines = []
        for name, member, start in shape.members:
            lines.extend(
                _store_lines(buffer, member, offset + start, f"{value}.{name}", base)
            )
        return lines
    element = shape.element
    if shape.form == "matrix":
        element = shape.column
    lines = []
    for index in range(shape.count):
        lines.extend(
            _store_lines(
                buffer,
                element,
                offset + index * element.words,
                f"{value}[{index}]",
                base,
            )
        )
    return lines


# -- entry point -------------------------------------------------------------------------


def declared_layout(declaration):
    """The value of the ``@buffer_layout`` of ``declaration``, or ``None``."""
    for attribute in getattr(declaration, "attributes", None) or []:
        if str(getattr(attribute, "name", "")).lower() != "buffer_layout":
            continue
        for argument in getattr(attribute, "arguments", None) or []:
            value = getattr(argument, "name", getattr(argument, "value", argument))
            return str(value).strip().strip('"').lower()
    return None


def _buffer_type(declaration):
    """The ``(type slot, type, element type, source rules)`` of a structured-buffer declaration, buffer parameter,
    buffer pointer parameter or bound runtime-array parameter (``var<storage> x: array<T>``) with a layout.
    """
    slot = "param_type" if isinstance(declaration, A.ParameterNode) else "var_type"
    var_type = getattr(declaration, slot, None)
    source = _SOURCE_RULES.get(declared_layout(declaration))
    if source is None:
        return None
    if isinstance(var_type, A.PointerType):
        return slot, var_type, var_type.pointee_type, source
    if (
        slot == "param_type"
        and isinstance(var_type, A.ArrayType)
        and var_type.size is None
    ):
        return slot, var_type, var_type.element_type, source
    if _is_buffer_array(slot, var_type):
        return slot, var_type, var_type.element_type.generic_args[0], source
    if (
        not isinstance(var_type, A.NamedType)
        or var_type.name not in _WRAPPERS | _QUEUES
        or len(var_type.generic_args) != 1
    ):
        return None
    return slot, var_type, var_type.generic_args[0], source


def _queue_name(var_type):
    """The name of the append or consume buffer type ``var_type``, or an empty string."""
    if isinstance(var_type, A.NamedType) and var_type.name in _QUEUES:
        return var_type.name
    return ""


def _is_buffer_array(slot, var_type):
    """Whether a declaration of ``var_type`` declares an array of structured buffers."""
    element = getattr(var_type, "element_type", None)
    return (
        slot in ("var_type", "param_type")
        and isinstance(var_type, A.ArrayType)
        and isinstance(element, A.NamedType)
        and element.name in _WRAPPERS
        and len(element.generic_args) == 1
    )


def _word_type(var_type):
    """``var_type`` with ``uint`` elements, and whether it is read-only."""
    if _is_buffer_array("var_type", var_type):
        word, readonly = _word_type(var_type.element_type)
        return A.ArrayType(word, var_type.size), readonly
    if isinstance(var_type, A.PointerType):
        word = A.PointerType(
            A.PrimitiveType("uint"),
            var_type.is_mutable,
            var_type.address_space,
            var_type.access_mode,
            list(var_type.resource_qualifiers),
        )
        return word, var_type.address_space == "constant"
    if isinstance(var_type, A.ArrayType):
        return A.ArrayType(A.PrimitiveType("uint"), None), False
    word = A.NamedType(var_type.name, [A.PrimitiveType("uint")])
    return word, var_type.name == "StructuredBuffer"


def _mark_scalar_elements(declaration, element_type, shapes):
    """Mark a Slang buffer whose element layout is an HLSL structured buffer's and not std430's.

    slangc uses the layout of its own target, which is std430 for SPIR-V and GLSL, unless the declaration names the
    scalar layout (:mod:`..codegen.slang_scalar_buffers`).
    """
    try:
        shape = shapes.of(element_type, f"structured buffer {declaration.name}")
        marked = _same_layout(shape, "hlsl") and not _same_layout(shape, "std430")
    except StructuredLayoutUnsupportedError:
        return
    if marked:
        declaration.attributes = [
            *(getattr(declaration, "attributes", None) or []),
            A.AttributeNode("scalar_buffer_elements"),
        ]


def exceeds_direct3d_element(stride) -> bool:
    """Whether a structured buffer of Direct3D cannot hold elements of ``stride`` bytes, which DXC rejects."""
    return stride > DIRECT3D_ELEMENT_LIMIT


def layout_rules_of(target) -> str:
    """The rules by which ``target`` lays out the elements of its storage buffers."""
    for targets, rules in (
        (CUDA_TARGETS, "cuda"),
        (OPENCL_TARGETS, "opencl"),
        (MOJO_TARGETS, "mojo"),
        (RUST_TARGETS, "rust"),
        (_HLSL_RULE_TARGETS, "hlsl"),
    ):
        if target in targets:
            return rules
    return "std430"


def _word_reason(source, target_rules, oversized):
    if oversized:
        return f"takes more than the {DIRECT3D_ELEMENT_LIMIT} bytes of a Direct3D structured buffer element"
    return f"is laid out differently by {_RULE_NAMES[source]} and {_RULE_NAMES[target_rules]}"


def _plan_buffer(declaration, shapes, target, inline, passed=False, split=frozenset()):
    """A :class:`_Buffer` for a declaration whose layout must change, ``False`` when the generator keeps it, or
    ``None`` when the target's buffer rules already have the declared layout.

    A global buffer ``passed`` to a function is lowered here even where the generator keeps others, so that the
    function's buffer parameter and its argument have the same words. Buffers of the element types ``split`` are
    lowered in any case.
    """
    found = _buffer_type(declaration)
    if found is None:
        return None
    slot, var_type, element_type, source = found
    target_rules = layout_rules_of(target)
    if target == "slang":
        _mark_scalar_elements(declaration, element_type, shapes[source])
    kind = "buffer parameter" if inline else "structured buffer"
    context = f"{kind} {declaration.name}"
    forced = bool(split) and element_name(element_type) in split
    if source == target_rules and target not in _HLSL_RULE_TARGETS and not forced:
        return None
    try:
        shape = shapes[source].of(element_type, context)
    except StructuredLayoutUnsupportedError:
        if source == target_rules and target not in HLSL_TARGETS:
            return None
        raise
    oversized = target in HLSL_TARGETS and exceeds_direct3d_element(shape.stride)
    if target_rules == "rust":
        keeps = _rust_slice_reads(shape) or not shape.lowerable
    else:
        keeps = keeps_layout(shape, target) and not (
            target_rules == "std430" and _holds_bool(shape)
        )
    if keeps and not oversized and not forced:
        return None
    if target == "slang" and _same_layout(shape, target_rules):
        target_rules = "slang"
    queue = _queue_name(var_type)
    array = _is_buffer_array(slot, var_type)
    # The generator's own struct copies cover single indexed buffers of structs of scalars and vectors only, so
    # queues, arrays of buffers and elements holding arrays, matrices or 16- and 64-bit values are lowered here.
    if (
        source == "hlsl"
        and shape.form == "struct"
        and _generator_copies(shape)
        and target in _GENERATOR_LOWERS_STRUCTS
        and not inline
        and not passed
        and not queue
        and not array
    ):
        return False
    if not shape.lowerable:
        raise StructuredLayoutUnsupportedError(
            f"{context}: its element type {_word_reason(source, target_rules, oversized)}, and holds a half or double "
            "matrix, boolean, 16-bit or 64-bit value that cannot be split into 32-bit words",
            target=target,
        )
    if queue and oversized:
        raise StructuredLayoutUnsupportedError(
            f"{context}: an element of a Direct3D append or consume buffer takes at most {DIRECT3D_ELEMENT_LIMIT} bytes, "
            f"not {shape.stride}",
            target=target,
        )
    return _store_as_words(declaration, slot, var_type, shape, inline, queue, array)


def _store_as_words(declaration, slot, var_type, shape, inline, queue="", array=False):
    """The :class:`_Buffer` of ``declaration``, which holds elements of ``shape`` as ``uint`` words from now on."""
    if queue:
        new_type = A.NamedType(queue, [A.NamedType(_words_struct_name(shape.words))])
        readonly = False
    else:
        new_type, readonly = _word_type(var_type)
    qualifiers = {str(q) for q in getattr(declaration, "qualifiers", None) or []}
    buffer = _Buffer(
        declaration.name,
        shape,
        readonly or "const" in qualifiers,
        inline,
        queue=queue,
        array=array,
    )
    setattr(declaration, slot, new_type)
    if slot == "var_type":
        declaration.vtype = new_type
    # 32-bit words have one layout under every rule set, so the declaration keeps no layout to reproduce.
    declaration.attributes = [
        attribute
        for attribute in getattr(declaration, "attributes", None) or []
        if str(getattr(attribute, "name", "")).lower() != "buffer_layout"
    ]
    return buffer


def _passed_names(node, functions, names):
    """Add to ``names`` the identifiers passed to one of ``functions``, alone or offset by ``+`` or ``-``."""
    if isinstance(node, A.FunctionCallNode) and call_name(node) in functions:
        for argument in node.arguments or []:
            if isinstance(argument, A.BinaryOpNode) and argument.operator in ("+", "-"):
                argument = argument.left
            if isinstance(argument, A.IdentifierNode):
                names.add(argument.name)
    for child in child_values(node):
        if isinstance(child, A.ASTNode):
            _passed_names(child, functions, names)
    return names


def _lowered_buffers(program, plan_buffer):
    """The lowered buffers and the buffers whose element calls are spelled as indexing, each keyed by ``None`` for
    the program's and by ``id(stage)`` for a stage's own, and each function's buffer parameters, parameter names and
    stage key.

    ``plan_buffer(declaration, inline)`` plans one declaration, as :func:`_plan_buffer` does. A parameter
    maps to its :class:`_Buffer`, or to ``False`` when the generator keeps its layout itself.
    """
    buffers, canonical = {}, {}
    functions = list(iter_functions(program))
    declarations = [(None, item) for item in program.global_variables or []]
    stage_of, stages_by_key = {}, {}
    stages = getattr(program, "stages", None) or {}
    for stage in stages.values() if isinstance(stages, dict) else stages:
        stages_by_key[id(stage)] = stage
        declarations.extend(
            (id(stage), item) for item in getattr(stage, "local_variables", None) or []
        )
        stage_functions = list(getattr(stage, "local_functions", None) or [])
        stage_functions.append(getattr(stage, "entry_point", None))
        stage_of.update((id(item), id(stage)) for item in stage_functions if item)
    for key, declaration in declarations:
        plan = plan_buffer(declaration, False)
        if plan is not None:
            canonical.setdefault(key, set()).add(declaration.name)
        if plan:
            plan.stage = stages_by_key.get(key)
            buffers.setdefault(key, {})[declaration.name] = plan
    scopes = {}
    for function in functions:
        parameters, names = {}, set()
        for parameter in getattr(function, "parameters", None) or []:
            name = getattr(parameter, "name", None)
            if not isinstance(name, str):
                continue
            names.add(name)
            plan = plan_buffer(parameter, True)
            if plan is not None:
                parameters[name] = plan
        scopes[id(function)] = (parameters, names, stage_of.get(id(function)))
    return buffers, scopes, canonical


def _buffer_call(node, name, count, names):
    """Whether ``node`` is ``name(buffer, ...)`` with ``count`` arguments on one of ``names``."""
    arguments = getattr(node, "arguments", None) or []
    return (
        isinstance(node, A.FunctionCallNode)
        and call_name(node) == name
        and len(arguments) == count
        and isinstance(arguments[0], A.IdentifierNode)
        and arguments[0].name in names
    )


def _canonicalize_buffer_calls(node, names):
    """Spell ``buffer_load(b, i)`` as ``b[i]`` and ``buffer_store(b, i, v)`` as ``b[i] = v``."""
    if not names:
        return
    for slot_field, key in child_slot_list(node):
        child = get_child(node, slot_field, key)
        if _buffer_call(child, "buffer_store", 3, names):
            buffer, index, value = child.arguments
            child = A.AssignmentNode(A.ArrayAccessNode(buffer, index), value)
            set_child(node, slot_field, key, child)
        elif _buffer_call(child, "buffer_load", 2, names):
            child = A.ArrayAccessNode(*child.arguments)
            set_child(node, slot_field, key, child)
        if isinstance(child, A.ASTNode):
            _canonicalize_buffer_calls(child, names)


def _generator_copies(shape):
    """Whether the OpenGL generator's struct copies (``glsl_hlsl_structured``) can hold ``shape``: 32-bit scalars,
    vectors and structs of them. It keeps any other struct as declared, under std430."""
    if shape.form in ("scalar", "vector"):
        return True
    if shape.form != "struct":
        return False
    return all(_generator_copies(member) for _name, member, _offset in shape.members)


def _holds_bool(shape):
    if shape.form in ("scalar", "vector"):
        return shape.kind == "b"
    if shape.form == "array":
        return _holds_bool(shape.element)
    return any(_holds_bool(member) for _name, member, _offset in shape.members)


def _substitute(node, replacements):
    """``node`` with each identifier named in ``replacements`` replaced by a copy of its expression."""
    if isinstance(node, A.IdentifierNode) and node.name in replacements:
        return clone(replacements[node.name])
    for slot_field, key in list(child_slots(node)):
        child = get_child(node, slot_field, key)
        set_child(node, slot_field, key, _substitute(child, replacements))
    return node


def _parse(texts):
    from ..source_registry import SOURCE_REGISTRY, register_default_sources

    register_default_sources()
    source = "shader __cgl_structured_layouts {\n" + "\n".join(texts) + "\n}\n"
    return SOURCE_REGISTRY.get("cgl").parse(source)


def _parse_helpers(texts):
    return list(_parse(texts).functions)


def _type_node(shape):
    return _parse_helpers([f"{shape.type_text()} __cgl_type() {{ }}"])[0].return_type


def _add_words_structs(program, buffers, scopes, target):
    """Declare the word struct of every lowered append or consume buffer and buffer parameter."""
    plans = [plan for group in buffers.values() for plan in group.values()]
    for parameters, _names, _stage in scopes.values():
        plans.extend(plan for plan in parameters.values() if plan)
    counts = sorted({plan.shape.words for plan in plans if plan.queue})
    if not counts:
        return
    structs = getattr(program, "structs", None)
    if not isinstance(structs, list):
        raise StructuredLayoutUnsupportedError(
            "the program has no struct list to receive the append and consume buffer elements",
            target=target,
        )
    texts = [
        f"struct {_words_struct_name(count)} {{ uint w[{count}]; }}" for count in counts
    ]
    structs[0:0] = list(_parse(texts).structs)


def legalize_structured_layouts(program, target) -> int:
    """Rewrite marked buffers whose layout ``target`` changes into word buffers; returns how many."""
    target = str(target or "")
    if target not in TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    # The word offsets below come from the buffers' rules alone, without member placements.
    refuse_unplaced_storage_member_offsets(program, target)
    shapes = {
        source: _Shapes(program, source)
        for source in sorted(set(_SOURCE_RULES.values()))
    }

    # Only the GLSL generator's own struct copies depend on whether a
    # global buffer is passed as an argument. The other plans, including
    # the narrow and texture plans, need no walk over call sites.
    passed = set()
    if target in _GENERATOR_LOWERS_STRUCTS:
        functions = list(iter_functions(program))
        names = {getattr(function, "name", None) for function in functions}
        for function in functions:
            if getattr(function, "body", None) is not None:
                _passed_names(function.body, names, passed)

    split = lane_atomic_elements(program, target)

    def plan_buffer(declaration, inline):
        argument = not inline and getattr(declaration, "name", None) in passed
        return _plan_buffer(declaration, shapes, target, inline, argument, split)

    if target in WGSL_TARGETS:
        # Planning a declaration changes it, so this plans a copy.
        declare_written_entry_buffers(
            program, lambda parameter: bool(plan_buffer(clone(parameter), True))
        )
    return rewrite_buffers(program, target, plan_buffer, _Rewriter)


def _rename_hiding_locals(program, function, buffers, fresh):
    """Rename the locals of ``function`` that hide one of ``buffers``, since the rewriter follows names alone."""
    hiding = {
        node.name
        for node in function.body.walk()
        if isinstance(node, A.VariableNode) and node.name in buffers
    }
    if hiding:
        fresh = fresh or FreshNames(program)
        fresh.hide(function.body, *hiding)
    return fresh


def rewrite_buffers(program, target, plan_buffer, rewriter_type) -> int:
    """Rewrite the buffers ``plan_buffer`` plans and every access to them; returns how many."""
    from .buffer_steps import split_buffer_steps
    from .memory_dereferences import index_buffer_dereferences

    declared = declared_types(program)
    buffers, scopes, canonical = _lowered_buffers(program, plan_buffer)
    if not canonical and not any(entry[0] for entry in scopes.values()):
        return 0
    parameter_plans = {}
    for function in iter_functions(program):
        parameters = scopes.get(id(function), ({},))[0]
        parameter_plans.setdefault(getattr(function, "name", None), []).append(
            [
                parameters.get(getattr(parameter, "name", None))
                for parameter in getattr(function, "parameters", None) or []
            ]
        )
    lowered = {name for group in buffers.values() for name in group}
    lowered.update(
        name
        for parameters, _names, _stage in scopes.values()
        for name, buffer in parameters.items()
        if buffer
    )
    # Targets with pointers kept ``params->count``, which the words have to index.
    index_buffer_dereferences(program, lowered)
    _add_words_structs(program, buffers, scopes, target)
    rewriter = rewriter_type(program, {}, target, parameter_plans)
    rewriter.value_types = stored_value_types(program, declared)
    count = sum(len(group) for group in buffers.values())
    fresh, work = None, []
    for function in list(iter_functions(program)):
        parameters, names, stage = scopes.get(id(function), ({}, set(), None))
        scope = buffers.get(None, {}).copy()
        if stage is not None:
            scope.update(buffers.get(stage, {}))
        for name in names:
            scope.pop(name, None)
        scope.update((name, buffer) for name, buffer in parameters.items() if buffer)
        count += sum(1 for buffer in parameters.values() if buffer)
        if getattr(function, "body", None) is None:
            continue
        # The canonical names include every rewritten buffer in scope
        # and any others whose layout the generator keeps.
        kept = canonical.get(None, set()).copy()
        if stage is not None:
            kept.update(canonical.get(stage, ()))
        kept.difference_update(names)
        kept.update(parameters)
        if kept:
            fresh = _rename_hiding_locals(program, function, kept, fresh)
            _canonicalize_buffer_calls(function.body, kept)
        if scope or rewriter.checks_calls and parameter_plans:
            work.append((function, scope))
    if split_buffer_steps(program, declared):
        # The assignments it wrote have values of their own.
        rewriter.value_types.update(stored_value_types(program, declared))
    for function, scope in work:
        rewriter.buffers = scope
        rewriter.element_arguments.rewrite(function)
        rewriter.statement(function.body)
    groups = {}
    for name in sorted(rewriter.helpers):
        stage = rewriter.owners.get(name)
        groups.setdefault(id(stage), (stage, []))[1].append(rewriter.helpers[name])
    for stage, texts in groups.values():
        owner = program if stage is None else stage
        functions = getattr(
            owner, "functions" if stage is None else "local_functions", None
        )
        if not isinstance(functions, list):
            raise StructuredLayoutUnsupportedError(
                "the program has no function list to receive the structured-buffer helpers",
                target=target,
            )
        functions[0:0] = _parse_helpers(texts)
    if rewriter.unions:
        unions = _parse_helpers(
            [text for _name, text in sorted(rewriter.unions.items())]
        )
        for function in unions:
            # HLSL output evaluates the fields of a constructor in any order, so it asks for calls without effects.
            function.resource_aggregate_nonmutating = True
        program.functions[0:0] = unions
    return count
