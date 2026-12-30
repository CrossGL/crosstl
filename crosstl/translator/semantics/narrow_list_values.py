"""Values of 8- and 16-bit integers in brace lists, ``int8 a[2] = {200, x};``, converted to their type.

A declaration converts its value in C, OpenCL C and CrossGL, also where it is an element of a list
([C11 6.7.9]/11). The generators for HLSL, GLSL and Metal hold such numbers in 32 bits and convert the value of
``int8 b = x;``, but wrote the elements of a list as they are, so ``a[0]`` was 200. So did SPIR-V and WGSL output
with the members of a structure. CUDA and HIP read C++, which
refuses a list whose value may not fit ([dcl.init.list]/7).

:func:`convert_narrow_list_values` writes the conversion, ``{int8_t(-56), int8_t(x)}``, unless the value has the type
or is a number that fits.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import iter_structs, type_from_node
from .narrow import _is_union_layout
from .rewrite import call
from .scoped_walk import ScopedWalker, program_stages

__all__ = ["convert_narrow_list_values"]

# The generators for Rust, Mojo and OpenCL C write such conversions themselves.
_TARGETS = frozenset(
    {"directx", "opengl", "metal", "cuda", "hip", "slang", "vulkan", "wgsl"}
)


def convert_narrow_list_values(program, target) -> None:
    """Convert the values of the brace lists of ``program`` in place."""
    if target in _TARGETS and isinstance(program, A.ShaderNode):
        walker = _ListValues(program)
        walker.run_declarations()
        walker.run_program()


class _ListValues(ScopedWalker):
    def __init__(self, program):
        super().__init__(program)
        self.unions = {
            struct.name for struct in iter_structs(program) if _is_union_layout(struct)
        }

    def run_declarations(self):
        """The constants and variables outside functions."""
        for constant in self.program.constants or []:
            if isinstance(constant, A.ConstantNode):
                self.convert(constant.const_type, constant.value)
        variables = list(self.program.global_variables or [])
        for stage in program_stages(self.program):
            variables += getattr(stage, "local_variables", None) or []
        for variable in variables:
            if isinstance(variable, A.VariableNode):
                self.convert(variable.var_type, variable.initial_value)

    def visit_declaration(self, node):
        self.convert(node.var_type, getattr(node, "initial_value", None))

    def visit(self, node):
        if isinstance(node, A.AssignmentNode) and node.operator == "=":
            if isinstance(node.value, A.ArrayLiteralNode):
                self.convert(self.scope.node_type(node.target), node.value)

    def convert(self, declared, value):
        """Convert the narrow numbers of the list ``value``, whose braces follow the type ``declared``."""
        if not isinstance(value, A.ArrayLiteralNode) or declared is None:
            return
        elements = value.elements
        if isinstance(declared, A.ArrayType):
            slots = [declared.element_type] * len(elements)
        else:
            slots = self.scope.member_types(declared)
            if slots is None or getattr(declared, "name", None) in self.unions:
                return
        for index, (slot, element) in enumerate(zip(slots, elements)):
            if isinstance(element, A.ArrayLiteralNode):
                self.convert(slot, element)
                continue
            stored, given = type_from_node(slot), self.scope.infer(element)
            if given is None:
                continue
            if stored is None or stored.lanes != given.lanes:
                return  # The braces of an inner array or structure are left out.
            elements[index] = self.converted(stored, given, element)

    @staticmethod
    def converted(stored, given, element):
        """``element`` of the type ``given`` as a number of the type ``stored``, if that is a narrow integer."""
        narrow = stored.kind in ("i", "u") and stored.bits <= 16
        if not narrow or stored.lanes != 1 or given == stored:
            return element
        number = getattr(element, "value", None)
        if isinstance(element, A.LiteralNode) and type(number) is int:
            if 0 <= number < 1 << (stored.bits - (stored.kind == "i")):
                return element
        return call(f"{'u' * (stored.kind == 'u')}int{stored.bits}_t", [element])
