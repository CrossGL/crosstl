"""The low bits of a pointer's address, for targets whose memory has no addresses.

A copy loop picks its widest vector from the alignment of its pointers, and an atomic on half a word finds the word
around it, as PyTorch's Metal headers do::

    const uint align = (reinterpret_cast<ulong>(dst) | reinterpret_cast<ulong>(src)) & 15;

No shading language gives a buffer an address, but the program does not read one: it reads the last bits. A buffer
binding starts at a multiple of 16 bytes for this translation, as constant buffers do everywhere, so those bits are the
ones of the byte offset that :mod:`.memory_views` already keeps for the pointer. ``low_bits`` writes them as a ``uint``.

The offset stands for the address only under ``& mask`` or ``% size`` with a constant that keeps at most the last four
bits. A variable that holds an address (``auto addr = reinterpret_cast<ulong>(p);``) is written as the offset when each of
its uses is such an expression. :func:`refuse_addresses` refuses every other use of an address.
"""

from __future__ import annotations

import itertools
from functools import cached_property

from .. import ast as A
from ..codegen.generic_pointer_deduction import STRUCTURED_BUFFER_TYPE_NAMES
from ..codegen.generic_pointer_spaces import function_body_nodes, program_function_nodes
from ..codegen.pointer_reinterpret import PointerReinterpretationError
from .hub_types import call_name, type_from_node
from .memory_places import INDEX, NULL, literal_int, storage_buffer
from .rewrite import call
from .scoped_walk import ScopedWalker

__all__ = [
    "AddressWriter",
    "address_conversion",
    "leave_addresses",
    "byte_terms",
    "integer_conversion",
    "refuse_addresses",
    "refuse_left_addresses",
]

# The outputs without addresses, by the name a refusal gives them.
_LANGUAGES = {
    "directx": "HLSL",
    "hlsl": "HLSL",
    "rust": "Rust",
    "slang": "Slang",
    "vulkan": "SPIR-V",
    "spirv": "SPIR-V",
    "wgsl": "WGSL",
}
_ALIGNMENT = 16
_INTEGER_TYPES = {"i32", "i64", "u32", "u64"} | frozenset(
    f"{sign}{size}"
    for sign, size in itertools.product(
        ("", "u"), ("int", "int32_t", "int64", "int64_t", "long")
    )
)
# As a value, an array is the address of its first element. The pointer argument of a CUDA kernel is read as an array.
_ADDRESSES = (A.PointerType, A.ArrayType)
# The program annotation that holds the source language of a program whose addresses its generator has to refuse.
_LEFT_ADDRESSES = "left_addresses"
_KEEPS_LOW_BITS = frozenset({"|", "&", "^", "+", "-"})


def _uint(expression):
    if isinstance(expression, A.LiteralNode) and isinstance(expression.value, int):
        return A.LiteralNode(expression.value, A.PrimitiveType("uint"))
    return call("uint", [expression])


def _is_integer(value_type, sizes=(32, 64)):
    scalar = type_from_node(value_type)
    return scalar is not None and scalar.kind in "iu" and scalar.bits in sizes


def integer_conversion(node):
    """``(value, type)`` of a conversion to an integer of 32 or 64 bits, or ``(None, None)``."""
    value = kind = None
    if isinstance(node, A.CastNode):
        value, kind = node.expression, node.target_type
    elif isinstance(node, A.FunctionCallNode) and len(node.arguments) == 1:
        name = call_name(node)
        if isinstance(name, str) and name in _INTEGER_TYPES:
            value, kind = node.arguments[0], A.PrimitiveType(name)
    return (value, kind) if value is not None and _is_integer(kind) else (None, None)


def _constant(node):
    """The value of an integer literal, which another pass may have converted to 64 bits."""
    value, _ = integer_conversion(node)
    return literal_int(node if value is None else value)


def _selected(node):
    """The operand of ``node`` whose low bits it reads and nothing else, or ``None``."""
    if not isinstance(node, A.BinaryOpNode):
        return None
    if node.operator == "%":
        size = _constant(node.right)
        return node.left if size in (1, 2, 4, 8, _ALIGNMENT) else None
    if node.operator == "&":
        for value, mask in ((node.left, node.right), (node.right, node.left)):
            bits = _constant(mask)
            if bits is not None and 0 <= bits < _ALIGNMENT:
                return value
    return None


class AddressWriter:
    """The part of the function writer that writes the low bits of addresses."""

    def reads_low_bits(self, node):
        """Whether ``node`` is ``address & mask`` or ``address % size``."""
        selected = _selected(node)
        return selected is not None and self._reads_address(selected)

    def low_bits(self, node):
        """``address & mask`` in the type of ``node``, or ``None`` when ``node`` reads no address."""
        if not self.reads_low_bits(node):
            return None
        selected = _selected(node)
        mask = node.right if selected is node.left else node.left
        bits = A.BinaryOpNode(
            self._low(selected), node.operator, _uint(self.node(mask))
        )
        wide = self._address_type(selected)
        return bits if self._takes_uint(node) else call(wide.name, [bits])

    def address_variable(self, node):
        """The declaration ``node`` of a variable that holds an address, as its low bits, or ``None``."""
        value = getattr(node, "initial_value", None)
        if value is None or not self._reads_address(value):
            return None
        if not self._only_low_bits(node.name):
            return None
        written = A.VariableNode(node.name, A.PrimitiveType("uint"), self._low(value))
        written.annotations = dict(node.annotations or {})
        return written

    def _place_of(self, node):
        """The memory whose address the cast ``node`` takes, or ``None``."""
        value, _ = integer_conversion(node)
        return None if value is None else self.lowering.pointer(self.instance, value)

    def _reads_address(self, node):
        if isinstance(node, A.BinaryOpNode) and node.operator in _KEEPS_LOW_BITS:
            return self._reads_address(node.left) or self._reads_address(node.right)
        if isinstance(node, A.IdentifierNode):
            return self._holds_address(node.name)
        value, _ = integer_conversion(node)
        return value is not None and (
            self._place_of(node) is not None or self._reads_address(value)
        )

    @cached_property
    def _address_declarations(self):
        """Index the function once. A shadowed name has no unique declaration."""
        unique = {}
        for node in self.info.nodes:
            if isinstance(node, A.VariableNode):
                unique[node.name] = None if node.name in unique else node
        return unique

    @cached_property
    def _unmasked_names(self):
        """Find the first unsafe use of each name, only if a local holds an address."""
        unmasked = set()
        for node in self.info.nodes:
            if (
                isinstance(node, A.IdentifierNode)
                and node.name not in unmasked
                and not self._under_low_bits(node)
            ):
                unmasked.add(node.name)
        return unmasked

    def _holds_address(self, name):
        """Whether ``name`` is a variable that :meth:`address_variable` writes."""
        if name in self.info.pointers:
            return False
        declared = self._address_declarations.get(name)
        value = getattr(declared, "initial_value", None)
        return (
            value is not None
            and not isinstance(value, A.IdentifierNode)
            and self._reads_address(value)
            and self._only_low_bits(name)
        )

    def _only_low_bits(self, name):
        """Whether each use of the variable ``name`` reads low bits, and none changes it."""
        return name not in self._unmasked_names

    def _under_low_bits(self, node):
        part, parent = node, self.info.parents.get(id(node))
        while parent is not None:
            if _selected(parent) is part:
                return True
            kept = isinstance(parent, A.BinaryOpNode) and (
                parent.operator in _KEEPS_LOW_BITS
            )
            if not kept and integer_conversion(parent)[0] is not part:
                return False
            part, parent = parent, self.info.parents.get(id(parent))
        return False

    def _low(self, node):
        """A ``uint`` with the low bits of the integer expression ``node``."""
        place = self._place_of(node)
        if place is not None:
            return _uint(self.integer(self.lowering.byte_terms(self.instance, place)))
        if isinstance(node, A.BinaryOpNode) and node.operator in _KEEPS_LOW_BITS:
            return A.BinaryOpNode(
                self._low(node.left), node.operator, self._low(node.right)
            )
        value, _ = integer_conversion(node)
        if value is not None:
            return self._low(value)
        return _uint(self.node(node))

    def _address_type(self, node):
        """The type C gives ``node``: the one of the widest address in it."""
        value, kind = integer_conversion(node)
        if value is not None:
            return kind
        if isinstance(node, A.BinaryOpNode):
            sides = [self._address_type(side) for side in (node.left, node.right)]
            known = [side for side in sides if side is not None]
            return max(known, key=lambda t: type_from_node(t).bits, default=None)
        if isinstance(node, A.IdentifierNode) and self._holds_address(node.name):
            declared = self._address_declarations[node.name]
            return self._address_type(declared.initial_value)
        return None

    def _takes_uint(self, node):
        """Whether a ``uint`` does for the value of ``node``, which is below 16."""
        parent = self.info.parents.get(id(node))
        if isinstance(parent, A.VariableNode):
            return _is_integer(parent.var_type, (32,))
        if integer_conversion(parent)[0] is node:
            return True
        if isinstance(parent, A.BinaryOpNode) and parent.operator in ("==", "!="):
            other = parent.right if parent.left is node else parent.left
            return _constant(other) is not None
        return False


def byte_terms(place):
    """The terms whose sum is the byte that the viewed pointer ``place`` starts at."""
    if place.space == NULL:
        return ()
    return next(value for kind, value in place.path if kind == INDEX)


def address_conversion(program, target, source):
    """A conversion of a pointer to an integer in ``program``, for a target without addresses, or ``None``.

    A Slang pointer is an address already, which Slang output keeps.
    """
    if _language(target) is None or str(source).lower() == "slang":
        return None
    members, (buffers, values) = _pointer_members(program), _global_names(program)
    for function in program_function_nodes(program):
        if not isinstance(getattr(function, "body", None), A.BlockNode):
            continue
        # Resolve casts only after seeing every declaration, including a
        # later local that shadows an earlier pointer name.
        conversions, declarations = [], []
        for node in function_body_nodes(function):
            if isinstance(node, A.VariableNode):
                declarations.append(node)
            value, _ = integer_conversion(node)
            if value is not None:
                conversions.append((node, value))
        if not conversions:
            continue
        lookup = _pointer_lookup(function, declarations, buffers, values)
        uncertain = {}
        for node, value in conversions:
            address = _is_pointer(value, lookup, members)
            if address is None:
                uncertain[id(node)] = value
            elif address:
                return node
        # A local in another block cannot cancel a real address conversion.
        # Pay for lexical lookup only for ambiguous names and possible address members.
        if uncertain:
            check = _ScopedAddresses(program, uncertain, members)
            check.run(function, None)
            if check.conversion is not None:
                return check.conversion
    return None


def refuse_addresses(program, target, source) -> None:
    """Raise for a pointer converted to an integer that :class:`AddressWriter` did not write."""
    node = address_conversion(program, target, source)
    if node is not None:
        raise PointerReinterpretationError(
            f"{_language(target)} output cannot write the address of a pointer: shader memory has no addresses, "
            f"and only the last bits of one, as in 'address & 3' or 'address % {_ALIGNMENT}', are known",
            target_backend=target,
            reason="pointer-address",
            source_location=getattr(node, "source_location", None),
        )


def leave_addresses(program, target, source) -> bool:
    """Leave the pointers that ``program`` converts to integers to :func:`refuse_left_addresses`, if it has any."""
    if address_conversion(program, target, source) is None:
        return False
    program.annotations[_LEFT_ADDRESSES] = str(source or "")
    return True


def refuse_left_addresses(program, target) -> None:
    """Raise for the addresses in ``program``, an entry point's or a whole file's, that no pass wrote."""
    source = (getattr(program, "annotations", None) or {}).get(_LEFT_ADDRESSES)
    if source is not None:
        refuse_addresses(program, target, source)


def _language(target):
    name = str(target or "").lower()
    if name.startswith(("opengl", "glsl", "webgl", "gles")):
        return "GLSL"
    return _LANGUAGES.get(name)


def _pointer_members(program):
    """Member names that may need a lookup on the actual receiver."""
    return {
        member.name
        for structure in getattr(program, "structs", None) or []
        for member in getattr(structure, "members", None) or []
        if isinstance(getattr(member, "member_type", None), _ADDRESSES)
    }


def _global_names(program):
    """The names that ``program`` declares outside its functions: those of its storage buffers, and the others."""
    buffers, values = set(), {item.name for item in program.constants or []}
    for variable in getattr(program, "global_variables", None) or []:
        is_buffer = storage_buffer(variable, "var_type") is not None
        (buffers if is_buffer else values).add(variable.name)
    return buffers, values


def _pointer_lookup(function, declarations, buffers, values):
    """Resolve identifiers without copying the module's buffers and values into each function."""
    names, others = set(), set()
    for parameter in function.parameters or []:
        is_pointer = isinstance(parameter.param_type, _ADDRESSES) or (
            storage_buffer(parameter, "param_type") is not None
        )
        (names if is_pointer else others).add(parameter.name)
    for node in declarations:
        is_pointer = isinstance(node.var_type, _ADDRESSES)
        (names if is_pointer else others).add(node.name)

    def lookup(name):
        if name not in names and name not in buffers:
            return False
        # A name used as both a pointer and a value needs lexical lookup.
        return None if name in others or name in values else True

    return lookup


class _ScopedAddresses(ScopedWalker):
    """Check integer casts whose operands can refer to either a pointer or a value."""

    def __init__(self, program, conversions, members):
        super().__init__(program)
        self.conversions = conversions
        self.members = members
        self.conversion = None

    def visit(self, node):
        value = self.conversions.get(id(node))
        if value is not None and _is_pointer(value, None, self.members, self.scope):
            self.conversion = node


def _is_pointer(node, lookup, members, scope=None):
    """Return None when a name needs lexical lookup to disambiguate it."""
    if isinstance(node, A.IdentifierNode):
        if scope is None:
            return lookup(node.name)
        kind = scope.lookup(node.name)
        return isinstance(kind, _ADDRESSES) or (
            isinstance(kind, A.NamedType) and kind.name in STRUCTURED_BUFFER_TYPE_NAMES
        )
    if isinstance(node, (A.MemberAccessNode, A.PointerAccessNode)):
        if node.member not in members:
            return False
        # An array member named x does not make a vector's .x an address.
        if scope is None:
            return None
        return isinstance(scope.node_type(node), _ADDRESSES)
    if isinstance(node, A.PointerReinterpretNode):
        return True
    if isinstance(node, A.UnaryOpNode):
        return node.operator == "&"
    if isinstance(node, A.BinaryOpNode) and node.operator in ("+", "-"):
        left = _is_pointer(node.left, lookup, members, scope)
        right = _is_pointer(node.right, lookup, members, scope)
        if left is None or right is None:
            return None
        return left != right
    return False
