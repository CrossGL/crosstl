"""``int`` structure members on the system values that HLSL, WGSL and Slang deliver as ``uint``.

Slang and CrossGL structures may declare ``int id : SV_PrimitiveID``. Direct3D wants ``uint`` there, so the HLSL
generator declares the member ``uint``, and ``(input.id - 3) / 2`` divided without a sign. WGSL's ``sample_mask`` is
``u32`` as well, and an ``int`` member on it did not compile. The Slang generator refused one.

:func:`read_signed_system_value_members` declares such members ``uint`` in the tree and reads them through ``int(...)``.
A stored value keeps its bits. ``/=``, ``%=`` and ``>>=`` depend on the sign and are written out.
"""

from __future__ import annotations

from .. import ast as A
from .builtin_output_writes import output_parameters
from .builtin_values import glsl_builtin_name
from .hlsl_unsigned_system_values import TARGETS
from .rewrite import call, clone, get_child, is_pure, set_child
from .scoped_walk import ScopedWalker
from .value_steps import changed_place

__all__ = ["read_signed_system_value_members", "signed_system_value_members"]

_BUILTINS = frozenset(
    "gl_VertexID gl_VertexIndex gl_InstanceID gl_InstanceIndex gl_PrimitiveID gl_PrimitiveIDIn gl_InvocationID "
    "gl_SampleID gl_Layer gl_ViewportIndex gl_ShadingRateEXT gl_PrimitiveShadingRateEXT".split()
)
_MASKS = frozenset({"gl_SampleMaskIn", "gl_SampleMask"})


def _carries(member, builtins):
    return any(
        glsl_builtin_name(attribute) in builtins
        for attribute in getattr(member, "attributes", None) or []
    )


class _MemberReads(ScopedWalker):
    """Converts the reads of ``members``, pairs of a structure's and a member's name, back to ``int``."""

    infers_locals = True

    def __init__(self, program, members, converts_writes):
        super().__init__(program)
        self.members = members
        # HLSL converts a stored ``int`` itself.
        self.converts_writes = converts_writes
        self.outputs = output_parameters(program)
        self.structures = {
            struct.name: [getattr(m, "name", None) for m in struct.members or []]
            for struct in program.structs or []
            if isinstance(struct, A.StructNode)
        }

    def _signed(self, node):
        if not isinstance(node, A.MemberAccessNode):
            return False
        owner = self.scope.node_type(node.object)
        return (str(getattr(owner, "name", owner)), node.member) in self.members

    def _is_place(self, node, field, key):
        """Whether the child at ``field`` of ``node`` is written there, not read."""
        if isinstance(node, A.AssignmentNode):
            return field in ("target", "left")
        if isinstance(node, A.UnaryOpNode):
            return str(node.operator) in ("++", "--", "&")
        if isinstance(node, A.FunctionCallNode) and field in ("arguments", "args"):
            written = self.outputs.get(str(getattr(node.name, "name", node.name)), ())
            return key < len(written) and written[key]
        return False

    def _signed_value(self, node, field, child):
        if self._signed(child):
            return True
        # The result of a step or assignment has the sign of its target, too.
        # Leave the statement itself alone when the result is discarded.
        if isinstance(node, (A.ExpressionStatementNode, A.BlockNode)) or (
            isinstance(node, A.ForNode) and field in ("init", "update")
        ):
            return False
        return self._signed(changed_place(child))

    def visit_slots(self, node, slots):
        for field, key in slots:
            child = get_child(node, field, key)
            if self._signed_value(node, field, child) and not self._is_place(
                node, field, key
            ):
                set_child(node, field, key, call("int", [child]))
        if isinstance(node, A.AssignmentNode) and self._signed(node.target):
            self._write(node)
        elif self.converts_writes and isinstance(node, A.FunctionCallNode):
            self._construct(node)

    def _write(self, node):
        operator = str(node.operator or "=")
        value = node.value
        if operator != "=":
            if not is_pure(node.target) or not (
                self.converts_writes or operator in ("/=", "%=", ">>=")
            ):
                return
            read = call("int", [clone(node.target)])
            value = A.BinaryOpNode(read, operator[:-1], value)
        if self.converts_writes:
            value = call("uint", [value])
        if value is not node.value:
            set_child(node, "value", None, value)
            node.operator = "="

    def _construct(self, node):
        """Convert the arguments of a structure's constructor that fill these members."""
        name = str(getattr(node.name, "name", node.name))
        for index, member in enumerate(self.structures.get(name, ())):
            if index < len(node.arguments) and (name, member) in self.members:
                argument = node.arguments[index]
                set_child(node, "arguments", index, call("uint", [argument]))


def signed_system_value_members(program, target) -> dict:
    """The signed members whose representation will change on this target."""
    target = str(target or "").lower()
    if target not in TARGETS | {"wgsl", "slang"} or not isinstance(
        program, A.ShaderNode
    ):
        return {}
    # slangc converts the other values itself.
    builtins = _MASKS if target == "slang" else _BUILTINS | _MASKS
    members = {}
    for struct in getattr(program, "structs", None) or []:
        for member in getattr(struct, "members", None) or []:
            declared = getattr(member, "member_type", None)
            if (
                isinstance(declared, A.PrimitiveType)
                and declared.name == "int"
                and _carries(member, builtins)
            ):
                members[struct.name, member.name] = member
    return members


def read_signed_system_value_members(program, target) -> int:
    """Declare the signed members unsigned, in place, and read them as ``int``."""
    members = signed_system_value_members(program, target)
    if members:
        _MemberReads(program, members, str(target).lower() == "wgsl").run_program()
        for member in members.values():
            member.member_type = A.PrimitiveType("uint")
    return len(members)
