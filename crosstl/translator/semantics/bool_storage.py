"""``bool`` values of storage buffers and uniforms, which WGSL, SPIR-V, rust-gpu and OpenCL C cannot share with the host.

A ``bool`` is not host-shareable in WGSL (section 6.4.1, "Host-shareable Types"), so ``var<storage> a: array<bool>`` is
an error. GLSL, SPIR-V and Slang give a ``bool`` in a buffer 32 bits, and so does this pass: each one becomes a
``uint``, each vector of them a ``uvec``, a read compares with zero, and a write converts:

.. code-block:: c

    a[i] = b[i] && flags.on;     ->   a[i] = uint(b[i] != 0u && flags.on != 0u);

An array of them that the program reads or writes whole is a list of its converted elements:
``bool local[2] = b.flags`` becomes ``{b.flags[0] != 0u, b.flags[1] != 0u}``. Where evaluating the array twice would not
be the same, and in a branch of ``?:``, a function makes the list. One that is an ``out`` or ``inout`` argument is copied
around the call, as is a single value.

A structure that a buffer holds is changed everywhere, so its locals keep matching. Metal passes a single flag as
``constant bool&``, of which the host fills one byte, so only that byte is compared.

SPIR-V's ``OpTypeBool`` has no size either. Its generator declares such a member as ``uint``, but it compared and
converted the word itself, so a flag the host set to 2 differed from one set to 1.

rust-gpu builds SPIR-V, so its storage buffers follow the same rule. OpenCL C leaves the size of ``bool`` to the
implementation (section 6.3.1). Both have bytes, so a value is a ``uchar`` there where the source's ``bool`` takes one
byte and a ``uint`` otherwise. Both generators write the flags of their constant blocks themselves.

HLSL's structured buffers are words before this pass (:mod:`.structured_layouts`). The constant blocks of WGSL output
take their declared layout in the generator, which converts their members; those of SPIR-V output are converted here.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

from .. import ast as A
from ..codegen.array_utils import (
    collect_literal_int_constants,
    evaluate_literal_int_expression,
)
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .compute_entry_values import _global_names, _unique
from .constant_buffers import constant_buffer_element
from .hub_types import (
    BOOL,
    call_name,
    element_type_node,
    iter_functions,
    iter_structs,
    type_from_node,
)
from .match_values import type_node
from .rewrite import call, child_slot_list, clone, get_child, is_pure, set_child
from .scoped_walk import ScopedWalker, program_stages
from .structured_layout_arguments import ElementArgumentCopies

__all__ = ["BoolStorageError", "legalize_bool_storage"]

_SPIRV = frozenset({"spirv", "vulkan"})
# Targets whose generators convert the ``bool`` values of uniforms themselves.
_BUFFERS_ONLY = frozenset({"rust", "opencl"})
_TARGETS = frozenset({"wgsl", "webgpu"}) | _SPIRV | _BUFFERS_ONLY
_NAMES = {"wgsl": "WGSL", "webgpu": "WGSL", "rust": "rust-gpu", "opencl": "OpenCL C"}
# Languages whose ``bool`` takes one byte in memory.
_BYTE_BOOL_SOURCES = frozenset({"metal", "cuda", "hip", "opencl", "mojo"})
_BUFFERS = frozenset(
    {
        "StructuredBuffer",
        "RWStructuredBuffer",
        "AppendStructuredBuffer",
        "ConsumeStructuredBuffer",
    }
)
_BUFFER_ATTRIBUTES = frozenset({"glsl_buffer_block"})
_STORAGE = frozenset({"buffer", "device", "storage"})


# The most elements that a list of converted values may have.
_MOST_ELEMENTS = 256


class BoolStorageError(TranslationDiagnostic):
    """A use of the ``bool`` values of a buffer that cannot be written with words."""

    code = f"{CODE_PREFIX}bool-storage-unsupported"


def _slot(declaration):
    if isinstance(declaration, A.StructMemberNode):
        return "member_type"
    return "param_type" if isinstance(declaration, A.ParameterNode) else "var_type"


def _bool_lanes(node):
    """The number of ``bool`` values of a scalar or vector type, or 0."""
    value = type_from_node(node) if isinstance(node, A.TypeNode) else None
    return value.lanes if value is not None and value.scalar == BOOL else 0


def _innermost(node):
    while isinstance(node, A.ArrayType):
        node = node.element_type
    return node


def _is_storage(declaration, declared, generic_pointers=False):
    if isinstance(declared, A.PointerType):
        space = str(declared.address_space or "")
        return space in _STORAGE or (generic_pointers and not space)
    if generic_pointers and getattr(declared, "name", None) == "ptr":
        return True
    if getattr(declared, "name", None) in _BUFFERS:
        return True
    names = {
        str(getattr(attribute, "name", "")).lower()
        for attribute in getattr(declaration, "attributes", None) or []
    }
    qualifiers = {
        str(qualifier).lower()
        for field in ("qualifiers", "resource_qualifiers")
        for qualifier in getattr(declaration, field, None) or []
    }
    return bool(names & _BUFFER_ATTRIBUTES or qualifiers & _STORAGE)


def _words(node, scalar="uint"):
    """``node`` with ``scalar`` in place of ``bool``."""
    lanes = _bool_lanes(node)
    if lanes:
        unsigned = A.PrimitiveType(scalar)
        return unsigned if lanes == 1 else A.VectorType(unsigned, lanes)
    changed = copy.copy(node)
    if isinstance(node, A.ArrayType):
        changed.element_type = _words(node.element_type, scalar)
    elif isinstance(node, A.PointerType):
        changed.pointee_type = _words(node.pointee_type, scalar)
    elif isinstance(node, A.ReferenceType):
        changed.referenced_type = _words(node.referenced_type, scalar)
    elif getattr(node, "generic_args", None):
        changed.generic_args = [
            _words(argument, scalar) if isinstance(argument, A.TypeNode) else argument
            for argument in node.generic_args
        ]
    return changed


class _Plan:
    """The declarations and structures whose ``bool`` values become words."""

    def __init__(self, program, holds_blocks=False, holds_flags=True):
        # An enumeration is among them and has no members.
        self.structs = {
            struct.name: struct
            for struct in iter_structs(program)
            if hasattr(struct, "members")
        }
        self.shared = {}
        self.buffers, self.flags, self.members = [], [], []
        self.holds_blocks, self.holds_flags = holds_blocks, holds_flags
        declarations = [
            *(getattr(program, "global_variables", None) or []),
            *(
                variable
                for stage in program_stages(program)
                for variable in getattr(stage, "local_variables", None) or []
            ),
        ]
        for declaration in declarations:
            self._add(declaration)
        for function in iter_functions(program):
            for parameter in function.parameters or []:
                self._add(parameter)
        if holds_blocks:
            for block in (
                *(getattr(program, "cbuffers", None) or []),
                *(
                    block
                    for stage in program_stages(program)
                    for block in getattr(stage, "local_cbuffers", None) or []
                ),
            ):
                for member in block.members or []:
                    if isinstance(member, A.StructMemberNode):
                        self._add_member(member)

    def _add_member(self, member):
        if _bool_lanes(_innermost(member.member_type)):
            self.members.append(member)
        self._reach(_innermost(member.member_type))

    def _add(self, declaration):
        declared = getattr(declaration, _slot(declaration), None)
        if declared is None:
            return
        if (
            isinstance(declared, A.ReferenceType)
            and str(declared.address_space or "") == "constant"
        ):
            if self.holds_flags and _bool_lanes(declared.referenced_type):
                self.flags.append(declaration)
            return
        held = constant_buffer_element(_innermost(declared))
        if held is not None:
            if self.holds_blocks:
                self._reach(_innermost(held))
            return
        if _is_storage(declaration, declared, not self.holds_flags):
            self.buffers.append(declaration)
            self._reach(_innermost(element_type_node(declared) or declared))
        elif self.holds_flags and not self.holds_blocks and _is_uniform(declaration):
            if _bool_lanes(_innermost(declared)):
                self.members.append(declaration)
            self._reach(_innermost(declared))

    def _reach(self, node):
        struct = self.structs.get(getattr(node, "name", None))
        if struct is None or struct.name in self.shared:
            return
        self.shared[struct.name] = struct
        for member in struct.members or []:
            self._reach(_innermost(member.member_type))

    def holds_bool(self):
        """Whether a planned declaration holds a ``bool``."""
        return bool(
            self.flags
            or self.members
            or any(
                _bool_lanes(_innermost(member.member_type))
                for struct in self.shared.values()
                for member in struct.members or []
            )
            or any(
                _bool_lanes(_innermost(element_type_node(getattr(item, _slot(item)))))
                for item in self.buffers
            )
        )


def _dereferences(node):
    return isinstance(node, A.UnaryOpNode) and node.operator == "*"


class _Accesses(ScopedWalker):
    """The reads and writes of the planned values, found before their types change."""

    def __init__(self, program, plan, target):
        super().__init__(program)
        self.plan, self.target = plan, target
        self.memory = {id(getattr(item, _slot(item))) for item in plan.buffers}
        self.flag_types = {
            id(getattr(item, _slot(item))) for item in (*plan.flags, *plan.members)
        }
        self.bytes = {id(getattr(item, _slot(item))) for item in plan.flags}
        self.reads, self.writes, self.targets = [], [], set()
        self.array_reads, self.array_writes = [], []
        self.constants = collect_literal_int_constants(
            getattr(program, "constants", None)
        )

    # What an expression designates ------------------------------------------------------------------------------

    def _stored(self, node) -> bool:
        """Whether ``node`` designates a value inside a planned buffer element or structure."""
        if isinstance(node, A.MemberAccessNode):
            holder = self._type(node.object_expr)
            return getattr(holder, "name", None) in self.plan.shared
        if isinstance(node, A.ArrayAccessNode):
            return self._is_buffer(node.array_expr) or self._stored(node.array_expr)
        if _dereferences(node):
            return self._is_buffer(node.operand)
        if isinstance(node, A.FunctionCallNode):
            arguments = node.arguments or []
            return (
                call_name(node) == "buffer_load"
                and len(arguments) > 1
                and self._is_buffer(arguments[0])
            )
        if isinstance(node, A.IdentifierNode):
            return id(self.scope.lookup(node.name)) in self.flag_types
        return False

    def _is_buffer(self, node):
        return (
            isinstance(node, A.IdentifierNode)
            and id(self.scope.lookup(node.name)) in self.memory
        )

    def _type(self, node):
        if isinstance(node, A.FunctionCallNode):
            name, arguments = call_name(node), node.arguments or []
            if name == "buffer_load" and arguments:
                return element_type_node(self._type(arguments[0]))
            if name in self.plan.structs:
                return A.NamedType(name)
            return next(
                (
                    function.return_type
                    for function in iter_functions(self.program)
                    if function.name == name
                ),
                None,
            )
        if isinstance(node, A.MemberAccessNode):
            struct = self.plan.structs.get(
                getattr(self._type(node.object_expr), "name", None)
            )
            for member in getattr(struct, "members", None) or []:
                if member.name == node.member:
                    return member.member_type
            return None
        if isinstance(node, A.ArrayAccessNode):
            return element_type_node(self._type(node.array_expr))
        if _dereferences(node):
            return element_type_node(self._type(node.operand))
        declared = self.scope.node_type(node)
        if isinstance(declared, A.ReferenceType):
            return declared.referenced_type
        return declared

    def _lanes(self, node):
        """The ``bool`` lanes of the planned value ``node``, or 0."""
        return _bool_lanes(self._type(node)) if self._stored(node) else 0

    def _bool_array(self, node):
        """The sizes of the planned array of ``bool`` values that ``node`` is, or ``None``."""
        declared = self._type(node) if self._stored(node) else None
        if isinstance(declared, A.ArrayType) and _bool_lanes(_innermost(declared)):
            return self._sizes(declared)
        return None

    def _sizes(self, declared):
        """The sizes of an array type, from the outermost to the innermost, and the lanes of its elements."""
        sizes = []
        while isinstance(declared, A.ArrayType):
            size = declared.size
            if not isinstance(size, int):
                size = evaluate_literal_int_expression(size, self.constants)
            sizes.append(size)
            declared = declared.element_type
        return sizes, _bool_lanes(declared)

    def _keep_array(self, found, parent, field, key, sizes, lanes):
        """Note an array that is read or written whole in ``found``, with whether a list can stand for it there."""
        value = get_child(parent, field, key)
        listed = isinstance(value, A.ArrayLiteralNode) or (
            is_pure(value) and not isinstance(parent, A.TernaryOpNode)
        )
        if (
            None in sizes
            or math.prod(sizes) > _MOST_ELEMENTS
            or not (listed or self.target != "opencl")
        ):
            _refuse(
                self.target,
                "this program uses an array of them in a buffer as a whole; read or write its elements one by one",
            )
        found.append((parent, field, key, sizes, lanes, listed))

    # The walk ---------------------------------------------------------------------------------------------------

    def _walk(self, node):
        if isinstance(node, A.AssignmentNode):
            self._assign(node)
        super()._walk(node)
        if isinstance(node, A.VariableNode):
            self.visit(node)

    def _assign(self, node):
        target = node.target
        chain = target
        if _dereferences(target) and self._lanes(target):
            self.targets.add(id(target))
            self.writes.append((node, "value", None, self._lanes(target)))
            return
        shape = self._bool_array(target)
        if shape is not None:
            self._keep_array(self.array_writes, node, "value", None, *shape)
        while isinstance(chain, (A.MemberAccessNode, A.ArrayAccessNode, A.SwizzleNode)):
            self.targets.add(id(chain))
            lanes = self._lanes(chain)
            if lanes:
                if chain is not target:
                    written = self.scope.infer(target)
                    lanes = written.lanes if written is not None else 1
                self.writes.append((node, "value", None, lanes))
                return
            chain = next(
                getattr(chain, field)
                for field in ("object_expr", "array_expr", "vector_expr")
                if hasattr(chain, field)
            )

    def visit(self, node):
        if isinstance(node, A.FunctionCallNode):
            self._visit_call(node)
        if isinstance(node, A.UnaryOpNode) and node.operator == "&":
            return
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if not isinstance(child, A.ASTNode) or id(child) in self.targets:
                continue
            lanes = self._lanes(child)
            if lanes:
                flag = (
                    isinstance(child, A.IdentifierNode)
                    and id(self.scope.lookup(child.name)) in self.bytes
                )
                self.reads.append((node, field, key, lanes, flag))
            elif not isinstance(node, (A.ArrayAccessNode, A.MemberAccessNode)):
                shape = self._bool_array(child)
                if shape is None:
                    continue
                self._keep_array(self.array_reads, node, field, key, *shape)

    def _visit_call(self, node):
        name, arguments = call_name(node), node.arguments or []
        if name == "buffer_store" and len(arguments) == 3:
            if self._is_buffer(arguments[0]):
                lanes = _bool_lanes(element_type_node(self._type(arguments[0])))
                if lanes:
                    self.writes.append((node, "arguments", 2, lanes))
        elif name in self.plan.shared:
            members = self.plan.shared[name].members or []
            for index, (member, _argument) in enumerate(zip(members, arguments)):
                lanes = _bool_lanes(member.member_type)
                if lanes:
                    self.writes.append((node, "arguments", index, lanes))
                elif _bool_lanes(_innermost(member.member_type)):
                    shape = self._sizes(member.member_type)
                    self._keep_array(
                        self.array_writes, node, "arguments", index, *shape
                    )


@dataclass(frozen=True)
class _Place:
    """A place in memory whose type is ``shape``."""

    shape: object


class _Outputs(_Accesses):
    """The planned values that ``out`` and ``inout`` parameters write."""

    def __init__(self, program, plan, target):
        super().__init__(program, plan, target)
        self.places = {}
        self.copies = ElementArgumentCopies(
            program,
            lambda node: self.places.get(id(node)),
            clone,
            lambda reason: _refuse(target, reason),
        )

    def _assign(self, node):
        """Assignments pass nothing."""

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return
        arguments = node.arguments or []
        for index in self.copies.positions(call_name(node), len(arguments)):
            if index < len(arguments):
                declared = self._place_type(arguments[index])
                if declared is not None:
                    self.places[id(arguments[index])] = _Place(declared)

    def _place_type(self, node):
        if self._stored(node):
            declared = self._type(node)
            return declared if _bool_lanes(_innermost(declared)) else None
        holder = next(
            (
                getattr(node, field)
                for field in ("object_expr", "array_expr", "vector_expr")
                if hasattr(node, field)
            ),
            None,
        )
        if holder is None or self._lanes(holder) < 2:
            return None
        written = self.scope.infer(node)
        return type_node(written) if written is not None else None

    def copy(self):
        """Copy each of them around its call."""
        self.run_program()
        if self.places:
            for function in iter_functions(self.program):
                if function.body is not None:
                    self.copies.rewrite(function)


def _refuse(target, reason):
    raise BoolStorageError(
        f"{_NAMES.get(target, 'SPIR-V')} cannot share a bool with the host, and {reason}",
        target=target,
    )


def _list(value, sizes, converted):
    """The elements of ``value``, an array of ``sizes``, each as ``converted`` writes it."""
    if not sizes:
        return converted(value)
    elements = [
        (
            value.elements[index]
            if isinstance(value, A.ArrayLiteralNode)
            else A.ArrayAccessNode(
                clone(value), A.LiteralNode(index, A.PrimitiveType("int"))
            )
        )
        for index in range(sizes[0])
    ]
    return A.ArrayLiteralNode(
        [_list(element, sizes[1:], converted) for element in elements]
    )


class _Lists:
    """Lists of converted elements, and the functions that make them."""

    def __init__(self, program):
        self.program, self.made = program, {}

    def replace(self, found, name, declared, held, converted):
        """Convert the array of ``declared`` elements that ``found`` names to one of ``held`` elements."""
        parent, field, key, sizes, _lanes, listed = found
        value = get_child(parent, field, key)
        if listed:
            value = _list(value, sizes, converted)
        else:
            name = "_".join([name, *map(str, sizes)])
            if name not in self.made:
                self.made[name] = self._function(name, sizes, declared, held, converted)
            value = call(self.made[name], [value])
        set_child(parent, field, key, value)

    def _function(self, name, sizes, declared, held, converted):
        name = _unique(name, _global_names(self.program))
        for size in reversed(sizes):
            declared, held = A.ArrayType(declared, size), A.ArrayType(held, size)
        result = _list(A.IdentifierNode("values"), sizes, converted)
        self.program.functions.insert(
            0,
            A.FunctionNode(
                name,
                held,
                [A.ParameterNode("values", declared)],
                body=A.BlockNode([A.ReturnNode(result)]),
            ),
        )
        return name


def _flags(lanes):
    flag = A.PrimitiveType("bool")
    return flag if lanes == 1 else A.VectorType(flag, lanes)


def _is_set(value, lanes):
    if lanes > 1:
        return call(f"bvec{lanes}", [value])
    return A.BinaryOpNode(value, "!=", A.LiteralNode(0, A.PrimitiveType("uint")))


def _is_uniform(declaration):
    """Whether ``declaration`` is a loose ``uniform S s``, whose structure the host fills."""
    qualifiers = getattr(declaration, "qualifiers", None) or []
    return any(str(qualifier).lower() == "uniform" for qualifier in qualifiers)


def legalize_bool_storage(program, source, target) -> None:
    """Store the ``bool`` values of ``program``'s buffers and single uniforms as ``uint``, or as bytes in Rust and OpenCL C."""
    target = str(target or "").lower()
    if target not in _TARGETS or not isinstance(program, A.ShaderNode):
        return
    plan = _Plan(program, target in _SPIRV, target not in _BUFFERS_ONLY)
    if not plan.holds_bool():
        return
    _Outputs(program, plan, target).copy()
    accesses = _Accesses(program, plan, target)
    accesses.run_program()
    one_byte = str(source or "").lower() in _BYTE_BOOL_SOURCES
    in_bytes = one_byte and target in _BUFFERS_ONLY
    scalar, vector = ("uint8", "u8vec") if in_bytes else ("uint", "uvec")
    for parent, field, key, lanes, flag in accesses.reads:
        value = get_child(parent, field, key)
        if flag and one_byte:
            mask = A.LiteralNode(255, A.PrimitiveType("uint"))
            if lanes > 1:
                mask = call(f"uvec{lanes}", [mask])
            value = A.BinaryOpNode(value, "&", mask)
        set_child(parent, field, key, _is_set(value, lanes))
    lists = _Lists(program)
    for found in accesses.array_reads:
        lanes = found[4]
        lists.replace(
            found,
            f"cgl_flags{lanes}",
            _words(_flags(lanes), scalar),
            _flags(lanes),
            lambda element, lanes=lanes: _is_set(element, lanes),
        )
    for parent, field, key, lanes in accesses.writes:
        value = get_child(parent, field, key)
        name = scalar if lanes == 1 else f"{vector}{lanes}"
        set_child(parent, field, key, call(name, [value]))
    for found in accesses.array_writes:
        lanes = found[4]
        name = scalar if lanes == 1 else f"{vector}{lanes}"
        lists.replace(
            found,
            f"cgl_flag_words{lanes}",
            _flags(lanes),
            _words(_flags(lanes), scalar),
            lambda element, name=name: call(name, [element]),
        )
    for item in (*plan.buffers, *plan.flags, *plan.members):
        slot = _slot(item)
        changed = _words(getattr(item, slot), scalar)
        setattr(item, slot, changed)
        if getattr(item, "vtype", None) is not None:
            item.vtype = changed
    for struct in plan.shared.values():
        for member in struct.members or []:
            member.member_type = _words(member.member_type, scalar)
