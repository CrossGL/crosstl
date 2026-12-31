"""Metal's argument buffers that lead to one another, written as buffer references.

A bindless Metal renderer binds one buffer and finds all others through it::

    struct Submesh { constant uint* indices; };
    struct Mesh { constant packed_float3* positions; constant Submesh* submeshes; };
    struct Scene { constant Mesh* meshes; };
    fragment half4 shade(constant Scene& scene [[buffer(0)]], ...) { ... scene.meshes[id].submeshes[part].indices[i] ... }

Such a pointer is the 64-bit ``gpuAddress`` that the host stored (Metal Feature Set Tables, "Argument buffers tier 2").
:mod:`.metal_argument_buffers` binds what it can: a pointer in the bound structure has one buffer behind it, a table of
pointers is an array of buffers, and Vulkan finds the records behind each element of a table by a starting index. Any
other pointer names as many buffers as the host likes, so only the address leads there.
:func:`write_argument_buffer_addresses` writes the pointers of such structures as CrossGL's buffer references
(:mod:`.buffer_references`), as :mod:`.device_pointers` does for Slang's pointers, with the layout MSL gives the
memory. The host then stores the ``VkDeviceAddress`` of each buffer where Metal's host stores ``gpuAddress``.

The locals, parameters and results that hold such an address become buffer references too, and a reference
``constant Mesh& mesh = scene.meshes[id]`` becomes the address of what it names.

A texture or sampler in that memory is the 8-byte ``gpuResourceID`` that Metal's host stored. Other APIs have no such
number, but they have descriptor heaps, so it becomes an index into one: the host stores the 64-bit index of the
descriptor in the heap (:mod:`.descriptor_heaps`) in its place.
"""

from __future__ import annotations

import copy
import re

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .device_addresses import _Layouts
from .device_pointers import (
    _pointer_type,
    _Pointers,
    declare_block,
    reference_block,
)
from .hub_types import element_type_node, iter_functions
from .metal_argument_buffers import (
    ArgumentBufferUnsupportedError,
    legalize_metal_argument_buffers,
)
from .rewrite import (
    call,
    child_slot_list,
    clone,
    get_child,
    set_child,
)
from .scoped_walk import ScopedWalker
from .type_aliases import resolve_type_aliases

__all__ = ["ArgumentBufferAddressError", "write_argument_buffer_addresses"]

_TARGETS = frozenset({"opengl", "glsl", "slang", "spirv", "vulkan"})
# These have no 64-bit addresses of device memory.
_WITHOUT = {
    "directx": "HLSL",
    "hlsl": "HLSL",
    "wgsl": "WGSL",
    "webgl": "WebGL",
    "rust": "rust-gpu",
}
_RESOURCE = re.compile(r"[iu]?(?:texture|image)\w*|(sampler\w*)")
_POINTERS = (A.PointerType, A.ReferenceType)


class ArgumentBufferAddressError(TranslationDiagnostic):
    """An address in an argument buffer that the target cannot follow."""

    code = f"{CODE_PREFIX}argument-buffer-address-unsupported"

    def __init__(self, reason, *, target, node=None):
        self.source_location = getattr(node, "source_location", None)
        self.missing_capabilities = ("device-pointer",)
        super().__init__(reason, target=target, code=self.code)


def write_argument_buffer_addresses(program, target, source) -> int:
    """Write the addresses in argument buffers as buffer references; returns how many structures hold any."""
    if (
        source != "metal"
        or target not in _TARGETS | set(_WITHOUT)
        or not isinstance(program, A.ShaderNode)
        or not any(_pointer_members(struct) for struct in program.structs)
    ):
        return 0
    structs = {struct.name: struct for struct in program.structs}
    holders = _address_holders(program, structs, target in _TARGETS)
    if holders and _has_bindings(program, target):
        holders = []
    if target in _TARGETS:
        holders.extend(_record_views(program, structs, holders))
    if not holders:
        return 0
    if target in _WITHOUT:
        read = {
            node.member
            for node in program.walk()
            if isinstance(node, (A.MemberAccessNode, A.PointerAccessNode))
        }
        named = [
            (struct, member)
            for struct in holders
            for member in _pointer_members(struct)
            if member.name in read
        ]
        if not named:
            return 0
        struct, member = named[-1]
        raise ArgumentBufferAddressError(
            f"'{struct.name}.{member.name}' is an address that the host stores in memory behind another pointer, "
            f"and {_WITHOUT[target]} has no pointers to buffers; bind the buffer it points at instead",
            target=target,
            node=member,
        )
    resolve_type_aliases(program, target, keep=False)
    addresses = _Addresses(program, target)
    for struct in holders:
        for member in _pointer_members(struct):
            packed = any(
                attribute.name == "buffer_layout"
                and getattr(attribute.arguments[0], "name", "") == "hlsl_structured"
                for attribute in member.attributes or []
            )
            member.member_type = addresses.block(member.member_type, packed)
            member.attributes = [
                attribute
                for attribute in member.attributes or []
                if attribute.name not in ("buffer_layout", "constant", "device")
            ]
    addresses.follow()
    addresses.index_descriptors(program)
    layouts = _Layouts(program, addresses.pointees)
    for struct in program.structs:
        if struct.name in addresses.pointees:
            layout = layouts.struct(struct.name, "metal")
            struct.attributes[0].arguments = [
                A.LiteralNode(layout.alignment, A.PrimitiveType("int"))
            ]
    _MetalPointers(program, target, addresses.pointees, layouts).run_program()
    return len(holders)


def _pointer_members(struct):
    return [
        member
        for member in getattr(struct, "members", None) or []
        if isinstance(getattr(member, "member_type", None), A.PointerType)
    ]


def _holds_resources(struct):
    return any(
        _RESOURCE.fullmatch(_element_name(getattr(member, "member_type", None)))
        for member in getattr(struct, "members", None) or []
    )


def _held(type_node, structs):
    """The structures in memory of ``type_node``, without those behind pointers."""
    while type_node is not None and not isinstance(type_node, _POINTERS):
        struct = structs.get(getattr(type_node, "name", None))
        if struct is not None:
            yield struct
            for member in getattr(struct, "members", None) or []:
                yield from _held(getattr(member, "member_type", None), structs)
        type_node = element_type_node(type_node)


def _pointee(type_node):
    if isinstance(type_node, A.PointerType):
        return type_node.pointee_type
    if isinstance(type_node, A.ReferenceType):
        return type_node.referenced_type
    arguments = getattr(type_node, "generic_args", None) or []
    return arguments[0] if arguments else type_node


def _address_holders(program, structs, with_heaps):
    """The structures whose pointers only their addresses lead to, and those that lead to them.

    Textures and samplers behind a pointer have no binding either; a target ``with_heaps`` reads them by index.
    """
    found = {}
    for function in iter_functions(program):
        if not getattr(function, "attributes", None) and not _is_entry(
            program, function
        ):
            continue
        for parameter in function.parameters or []:
            root = parameter.param_type
            waiting = list(_held(_pointee(root), structs))
            reached, behind = {}, False
            while waiting:
                struct = waiting.pop()
                if struct.name in reached:
                    continue
                reached[struct.name] = struct
                for member in _pointer_members(struct):
                    inner = list(_held(_pointee(member.member_type), structs))
                    behind |= any(map(_pointer_members, inner)) or (
                        with_heaps and any(map(_holds_resources, inner))
                    )
                    waiting += inner
            if behind:
                found.update(
                    (name, struct)
                    for name, struct in reached.items()
                    if _pointer_members(struct)
                )
    return list(found.values())


def _untyped_buffer(declared):
    return (
        (isinstance(declared, A.PointerType) and declared.address_space == "device")
        or getattr(declared, "name", None) in ("StructuredBuffer", "RWStructuredBuffer")
    ) and getattr(element_type_node(declared), "name", None) == "void"


def _record_views(program, structs, holders):
    """A record reached through a void buffer has no typed binding for its pointer members."""
    if not any(
        _untyped_buffer(parameter.param_type)
        for function in iter_functions(program)
        for parameter in function.parameters or []
    ):
        return []
    views = _RecordViews(program)
    views.run_program()
    known = {struct.name for struct in holders}
    return [
        struct
        for name, struct in structs.items()
        if name in views.records and name not in known and _pointer_members(struct)
    ]


class _RecordViews(ScopedWalker):
    """Find casts of a device void pointer, possibly stepped in bytes, to a record pointer."""

    def __init__(self, program):
        super().__init__(program)
        self.records = set()

    def visit(self, node):
        if not isinstance(node, A.PointerReinterpretNode):
            return
        pointer = node.target_type
        if not isinstance(pointer, A.PointerType) or pointer.address_space != "device":
            return
        base = node.expression
        if isinstance(base, A.BinaryOpNode) and base.operator == "+":
            step = base.left
            if not isinstance(step, A.PointerReinterpretNode) or getattr(
                element_type_node(step.target_type), "name", None
            ) not in ("int8", "uint8", "i8", "u8"):
                return
            base = step.expression
        if isinstance(base, A.IdentifierNode) and _untyped_buffer(
            self.scope.lookup(base.name)
        ):
            self.records.add(getattr(pointer.pointee_type, "name", None))


def _has_bindings(program, target):
    """Whether :mod:`.metal_argument_buffers` finds bindings for the pointers behind pointers of ``program``."""
    bound = copy.deepcopy(program)
    try:
        legalize_metal_argument_buffers(bound, target)
    except ArgumentBufferUnsupportedError:
        return False
    structs = {struct.name: struct for struct in bound.structs}
    declared = [variable.var_type for variable in bound.global_variables or []]
    for function in iter_functions(bound):
        if getattr(function, "attributes", None) or _is_entry(bound, function):
            declared += [parameter.param_type for parameter in function.parameters]
    return not any(
        _pointer_members(struct) or _holds_resources(struct)
        for type_node in declared
        for struct in _held(_pointee(_innermost(type_node)), structs)
    )


def _innermost(type_node):
    while isinstance(type_node, A.ArrayType):
        type_node = type_node.element_type
    return type_node


def _is_entry(program, function):
    stages = getattr(program, "stages", None) or {}
    return any(
        getattr(stage, "entry_point", None) is function for stage in stages.values()
    )


class _Addresses:
    """Finds the variables, parameters and results that hold an address, and gives them the type of its block."""

    def __init__(self, program, target):
        self.program, self.target = program, target
        self.pointees = {}
        self.structs = {struct.name: struct for struct in program.structs}
        self.functions = {}
        for function in iter_functions(program):
            self.functions.setdefault(function.name, []).append(function)
        self.scopes, self.function = [], None
        self.aliases, self.plain = {}, {}
        self.changed = False

    def block(self, pointer, packed=False):
        """The type of the buffer reference for ``pointer``, whose block is declared."""
        pointee = _pointee(pointer)
        name = _pointer_type(A.PointerType(pointee), {}).name
        if packed:
            name += "_packed"
        if name not in self.pointees:
            self.pointees[name] = pointee
            block = reference_block(name, pointee, rules="metal")
            if packed:
                block.members[0].attributes = [A.AttributeNode("packed", [])]
            declare_block(self.program, block)
            self.structs[name] = block
        return A.NamedType(name)

    def refuse(self, reason, node):
        raise ArgumentBufferAddressError(reason, target=self.target, node=node)

    # Types ------------------------------------------------------------------------------------------------

    def is_block(self, type_node):
        return getattr(type_node, "name", None) in self.pointees

    def type(self, node):
        """The declared type of an expression, as far as memory and pointers need it."""
        if isinstance(node, A.IdentifierNode):
            declared = self.declaration(node.name)
            return None if declared is None else _type_of(declared)
        if isinstance(node, (A.MemberAccessNode, A.PointerAccessNode)):
            owner = self.type(getattr(node, "object_expr", None) or node.pointer_expr)
            if self.is_block(owner):
                owner = self.pointees[owner.name]
            elif isinstance(owner, _POINTERS):
                owner = _pointee(owner)
            struct = self.structs.get(getattr(owner, "name", None))
            for member in getattr(struct, "members", None) or []:
                if member.name == node.member:
                    return member.member_type
            return None
        if isinstance(node, A.ArrayAccessNode):
            return self.behind(self.type(node.array_expr))
        if isinstance(node, A.UnaryOpNode):
            held = self.type(node.operand)
            if node.operator == "*":
                return self.behind(held)
            if node.operator == "&":
                return A.PointerType(held) if held is not None else None
            return held
        if isinstance(node, A.BinaryOpNode) and node.operator in ("+", "-"):
            for side in (node.left, node.right):
                held = self.type(side)
                if self.is_block(held) or isinstance(held, A.PointerType):
                    return held
            return None
        if isinstance(node, A.TernaryOpNode):
            return self.type(node.true_expr) or self.type(node.false_expr)
        if isinstance(node, (A.CastNode, A.PointerReinterpretNode)):
            return node.target_type
        if isinstance(node, A.FunctionCallNode):
            name = _called(node)
            for function in self.functions.get(name, ()):
                return function.return_type
            if name == "buffer_load" and len(node.arguments or []) == 2:
                return self.behind(self.type(node.arguments[0]))
        return None

    def behind(self, type_node):
        """The type of an element of ``type_node`` or of what it points at."""
        if self.is_block(type_node):
            return self.pointees[type_node.name]
        if isinstance(type_node, _POINTERS):
            return _pointee(type_node)
        return element_type_node(type_node) if type_node is not None else None

    def is_reached(self, node):
        """Whether ``node`` names memory behind an address."""
        if isinstance(node, A.UnaryOpNode) and node.operator == "*":
            return self.is_address(node.operand)
        if isinstance(node, A.PointerAccessNode):
            return self.is_address(node.pointer_expr)
        if isinstance(node, A.ArrayAccessNode):
            return self.is_address(node.array_expr) or self.is_reached(node.array_expr)
        return isinstance(node, A.MemberAccessNode) and self.is_reached(
            node.object_expr
        )

    def is_address(self, node):
        """Whether the value of ``node`` is an address."""
        if isinstance(node, A.UnaryOpNode) and node.operator == "&":
            return self.is_reached(node.operand)
        if isinstance(node, A.BinaryOpNode) and node.operator in ("+", "-"):
            return self.is_address(node.left) or self.is_address(node.right)
        if isinstance(node, A.TernaryOpNode):
            return self.is_address(node.true_expr) or self.is_address(node.false_expr)
        if isinstance(node, (A.CastNode, A.PointerReinterpretNode)):
            return self.is_address(node.expression)
        return self.is_block(self.type(node))

    # Declarations -----------------------------------------------------------------------------------------

    def declaration(self, name):
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        return None

    def follow(self):
        """Give every declaration that receives an address the type of its block, until none is left."""
        functions = list(iter_functions(self.program))
        self.changed = True
        while self.changed:
            self.changed = False
            for function in functions:
                self.function = function
                self.scopes = [{p.name: p for p in function.parameters or []}]
                self.walk(function.body)

    def index_descriptors(self, program):
        """Read the textures and samplers behind addresses from the descriptor heaps, by the index in their place."""
        reached = {}
        structs = {
            name: struct
            for name, struct in self.structs.items()
            if name not in self.pointees
        }
        for pointee in self.pointees.values():
            for struct in _held(pointee, structs):
                reached[struct.name] = struct
        members = [
            (struct.name, member)
            for struct in reached.values()
            for member in getattr(struct, "members", None) or []
            if _RESOURCE.fullmatch(_element_name(member.member_type))
        ]
        if not members:
            return
        self.descriptors = {(name, member.name) for name, member in members}
        self.readers = {}
        for function in iter_functions(program):
            self.scopes = [{p.name: p for p in function.parameters or []}]
            self.read_heaps(function.body)
        program.functions = [*self.readers.values(), *program.functions]
        for _, member in members:
            member.member_type = _with_element(
                member.member_type, A.NamedType("uint64_t")
            )

    def read_heaps(self, node):
        if node is None or isinstance(node, (A.TypeNode, A.StructNode)):
            return
        scoped = isinstance(node, (A.BlockNode, A.ForNode))
        if scoped:
            self.scopes.append({})
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            heap = self.heap(child)
            self.read_heaps(child)
            if heap is not None:
                index = call("uint", [child])
                if isinstance(node, A.VariableNode) or _called(node) in self.functions:
                    made = _heap_element(heap, index)
                else:
                    kind = self.type(child)
                    if heap == "SamplerDescriptorHeap" and _compares(node):
                        kind = A.NamedType("comparison_sampler")
                    made = call(self.reader(heap, kind), [index])
                set_child(node, field, key, made)
        if isinstance(node, A.VariableNode):
            self.scopes[-1][node.name] = node
        if scoped:
            self.scopes.pop()

    def reader(self, heap, resource):
        """The function that reads a ``resource`` from ``heap``: its result names the type of the descriptor."""
        name = f"cgl_heap_{resource.name}"
        if name not in self.readers:
            element = _heap_element(heap, A.IdentifierNode("index"))
            self.readers[name] = A.FunctionNode(
                name,
                clone(resource),
                [A.ParameterNode("index", A.PrimitiveType("uint"))],
                A.BlockNode([A.ReturnNode(element)]),
            )
        return name

    def heap(self, node):
        """The heap that holds the resource ``node`` names in memory of the host, or ``None``."""
        place = node.array_expr if isinstance(node, A.ArrayAccessNode) else node
        while isinstance(place, A.ArrayAccessNode):
            place = place.array_expr
        if not isinstance(place, (A.MemberAccessNode, A.PointerAccessNode)):
            return None
        owner = self.type(getattr(place, "object_expr", None) or place.pointer_expr)
        if self.is_block(owner) or isinstance(owner, _POINTERS):
            owner = self.behind(owner)
        if (getattr(owner, "name", None), place.member) not in self.descriptors:
            return None
        kind = _RESOURCE.fullmatch(str(getattr(self.type(node), "name", "")))
        if kind is None:
            return None
        return "SamplerDescriptorHeap" if kind[1] else "ResourceDescriptorHeap"

    def retype(self, declaration, pointer):
        slot = "param_type" if isinstance(declaration, A.ParameterNode) else "var_type"
        made = self.block(pointer)
        setattr(declaration, slot, made)
        if getattr(declaration, "vtype", None) is not None:
            declaration.vtype = made
        declaration.qualifiers = [
            qualifier
            for qualifier in declaration.qualifiers or []
            if str(qualifier) not in ("constant", "device")
        ]
        self.changed = True

    def walk(self, node):
        if node is None or isinstance(node, (A.TypeNode, A.StructNode)):
            return
        scoped = isinstance(node, (A.BlockNode, A.ForNode))
        if scoped:
            self.scopes.append({})
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if isinstance(child, A.IdentifierNode) and id(child) not in self.plain:
                declared = self.declaration(child.name)
                if id(declared) in self.aliases:
                    self.plain[id(child)] = child
                    set_child(node, field, key, A.UnaryOpNode("*", child))
                    continue
            self.walk(child)
        if isinstance(node, A.VariableNode):
            self.declare(node)
        elif isinstance(node, A.AssignmentNode):
            self.assign(node)
        elif isinstance(node, (A.CastNode, A.PointerReinterpretNode)):
            if isinstance(node.target_type, A.PointerType) and self.is_address(
                node.expression
            ):
                node.target_type = self.block(node.target_type)
                self.changed = True
        elif isinstance(node, A.FunctionCallNode):
            self.pass_arguments(node)
        elif isinstance(node, A.ReturnNode) and node.value is not None:
            if isinstance(self.function.return_type, A.PointerType) and self.is_address(
                node.value
            ):
                self.function.return_type = self.block(self.function.return_type)
                self.changed = True
        if scoped:
            self.scopes.pop()

    def declare(self, node):
        value, declared = node.initial_value, node.var_type
        self.scopes[-1][node.name] = node
        if value is None:
            return
        if self.is_block(declared):
            self.check(value, node.name, node)
            return
        if isinstance(declared, A.ReferenceType):
            if self.is_reached(value):
                node.initial_value = A.UnaryOpNode("&", value)
                self.aliases[id(node)] = node
                self.retype(node, declared)
        elif self.is_address(value):
            if isinstance(declared, A.PointerType):
                self.retype(node, declared)
            elif declared is None or getattr(declared, "name", None) == "auto":
                self.retype(node, self.pointer_of(value))

    def pointer_of(self, value):
        held = self.type(value)
        return A.PointerType(self.behind(held)) if self.is_block(held) else held

    def assign(self, node):
        if isinstance(node.target, A.IdentifierNode) and self.is_address(node.value):
            declared = self.declaration(node.target.name)
            if isinstance(declared, A.VariableNode) and isinstance(
                declared.var_type, A.PointerType
            ):
                self.retype(declared, declared.var_type)
        elif node.operator == "=" and self.is_block(self.type(node.target)):
            self.check(node.value, getattr(node.target, "name", "a member"), node)

    def check(self, value, name, node):
        """Refuse the place of a bound buffer for a pointer that holds an address elsewhere."""
        null = getattr(value, "name", None) == "nullptr"
        if not null and not self.is_address(value):
            self.refuse(
                f"'{name}' points into a bound buffer and holds an address from an argument buffer as well; only the "
                "host knows the address of the bound one",
                node,
            )

    def pass_arguments(self, node):
        for function in self.functions.get(_called(node), ()):
            parameters = function.parameters or []
            if len(parameters) < len(node.arguments or []):
                continue
            for position, argument in enumerate(node.arguments):
                parameter = parameters[position]
                declared = parameter.param_type
                if id(parameter) in self.aliases:
                    if not self.is_address(argument):
                        self.pass_place(node, position)
                elif isinstance(declared, A.ReferenceType):
                    if self.is_reached(argument):
                        self.aliases[id(parameter)] = parameter
                        self.retype(parameter, declared)
                        self.pass_place(node, position)
                elif isinstance(declared, A.PointerType):
                    if self.is_address(argument):
                        self.retype(parameter, declared)
                elif self.is_block(declared) and not self.is_address(argument):
                    self.refuse(
                        f"'{function.name}' gets an address from an argument buffer for '{parameter.name}' in one call "
                        "and the place of a bound buffer in another",
                        node,
                    )

    def pass_place(self, node, position):
        argument = node.arguments[position]
        if not self.is_reached(argument):
            self.refuse(
                f"'{_called(node)}' gets a reference to memory behind an argument buffer in one call and to other "
                "memory in another",
                node,
            )
        node.arguments[position] = A.UnaryOpNode("&", clone(argument))
        self.changed = True


def _element_name(type_node):
    """The name of what an array of ``type_node``, or a value of it, holds."""
    while isinstance(type_node, A.ArrayType):
        type_node = type_node.element_type
    return str(getattr(type_node, "name", ""))


def _with_element(type_node, element):
    if isinstance(type_node, A.ArrayType):
        return A.ArrayType(
            _with_element(type_node.element_type, element), type_node.size
        )
    return element


def _type_of(declaration):
    slot = "param_type" if isinstance(declaration, A.ParameterNode) else "var_type"
    return getattr(declaration, slot, None)


def _called(node):
    function = getattr(node, "function", None)
    return getattr(function, "name", function)


def _compares(node):
    return str(_called(node)).startswith(("textureCompare", "textureGatherCompare"))


def _heap_element(heap, index):
    index = call("NonUniformResourceIndex", [index])
    return A.ArrayAccessNode(A.IdentifierNode(heap), index)


class _MetalPointers(_Pointers):
    """:mod:`.device_pointers`, beside pointers to bound buffers and locals, which stay."""

    rules = "metal"

    def address(self, place, node):
        inner = place
        while not isinstance(inner, A.IdentifierNode):
            if (
                isinstance(inner, A.MemberAccessNode)
                and inner.member == "value"
                and self.pointer(inner.object_expr) is not None
            ):
                return super().address(place, node)
            inner = getattr(inner, "object_expr", None) or getattr(
                inner, "array_expr", None
            )
            if inner is None:
                break
        node.operand = place
        return node
