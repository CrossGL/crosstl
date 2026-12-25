"""``bool`` values of storage buffers and uniforms, which WGSL, SPIR-V, rust-gpu and OpenCL C cannot share with the host.

A ``bool`` is not host-shareable in WGSL (section 6.4.1, "Host-shareable Types"), so ``var<storage> a: array<bool>`` is
an error. GLSL, SPIR-V and Slang give a ``bool`` in a buffer 32 bits, and so does this pass: each one becomes a
``uint``, each vector of them a ``uvec``, a read compares with zero, and a write converts:

.. code-block:: c

    a[i] = b[i] && flags.on;     ->   a[i] = uint(b[i] != 0u && flags.on != 0u);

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

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .constant_buffers import constant_buffer_element
from .hub_types import (
    BOOL,
    call_name,
    element_type_node,
    iter_functions,
    iter_structs,
    type_from_node,
)
from .rewrite import call, child_slot_list, get_child, set_child
from .scoped_walk import ScopedWalker, program_stages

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


class BoolStorageError(TranslationDiagnostic):
    """An array of ``bool`` in a buffer that is used whole."""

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
            elif (
                self._stored(child)
                and isinstance(self._type(child), A.ArrayType)
                and _bool_lanes(_innermost(self._type(child)))
                and not isinstance(node, A.ArrayAccessNode)
                and not isinstance(node, A.MemberAccessNode)
            ):
                raise BoolStorageError(
                    f"{_NAMES.get(self.target, 'SPIR-V')} cannot share a bool with the host, and this program uses an array of them in a buffer as a "
                    "whole; read or write its elements one by one",
                    target=self.target,
                )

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


def legalize_bool_storage(program, source, target) -> None:
    """Store the ``bool`` values of ``program``'s buffers and single uniforms as ``uint``, or as bytes in Rust and OpenCL C."""
    target = str(target or "").lower()
    if target not in _TARGETS or not isinstance(program, A.ShaderNode):
        return
    plan = _Plan(program, target in _SPIRV, target not in _BUFFERS_ONLY)
    if not plan.holds_bool():
        return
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
        if lanes == 1:
            zero = A.LiteralNode(0, A.PrimitiveType("uint"))
            value = A.BinaryOpNode(value, "!=", zero)
        else:
            value = call(f"bvec{lanes}", [value])
        set_child(parent, field, key, value)
    for parent, field, key, lanes in accesses.writes:
        value = get_child(parent, field, key)
        name = scalar if lanes == 1 else f"{vector}{lanes}"
        set_child(parent, field, key, call(name, [value]))
    for item in (*plan.buffers, *plan.flags, *plan.members):
        slot = _slot(item)
        changed = _words(getattr(item, slot), scalar)
        setattr(item, slot, changed)
        if getattr(item, "vtype", None) is not None:
            item.vtype = changed
    for struct in plan.shared.values():
        for member in struct.members or []:
            member.member_type = _words(member.member_type, scalar)
