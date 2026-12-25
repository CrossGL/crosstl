"""Local names of a resource array's elements, kept as the index of the element.

.. code-block:: hlsl

    ConstantBuffer<Light> light = lights[i];
    if (far) light = lights[j];
    use(light.color);

HLSL lets a local variable stand for a resource. A shading language of Vulkan, OpenGL or Metal has no such variable for
a block of constants, nor one that is assigned again. While every value of the local is an element of one array of the
program, the element's index says as much, and an index is a number everywhere::

    uint light_index = uint(i);
    if (far) light_index = uint(j);
    use(lights[light_index].color);

An index marked ``NonUniformResourceIndex`` marks each access, since the descriptor still varies between invocations.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .. import ast as A
from .constant_buffers import constant_buffer_element
from .hub_types import call_name, iter_functions
from .rewrite import call, child_slots, get_child, set_child

__all__ = ["index_resource_locals"]

_KEEPING = frozenset({"directx", "hlsl", "slang", "cgl", "crossgl", ""})
_NON_UNIFORM = frozenset({"NonUniformResourceIndex", "nonuniformEXT"})


@dataclass
class _Local:
    """A local that may name a resource: its declaration, the assignments to it and the places that read it."""

    declaration: A.VariableNode
    assignments: list = field(default_factory=list)
    uses: list = field(default_factory=list)

    @property
    def values(self):
        first = self.declaration.initial_value
        return [value for value in [first] if value is not None] + [
            assignment.value for assignment in self.assignments
        ]

    def array(self):
        """The array that every value of the local is an element of, or ``None``."""
        names = {
            getattr(getattr(value, "array_expr", None), "name", None)
            for value in self.values
        }
        return names.pop() if len(names) == 1 else None


def _plain_index(element):
    index = element.index_expr
    if call_name(index) in _NON_UNIFORM:
        index = index.arguments[0]
    return call("uint", [index])


def _gather(node, scope, found, names):
    """Fill ``found`` with the locals below ``node``; ``scope`` maps a name to the local it means there."""
    if isinstance(node, (A.BlockNode, A.ForNode)):
        scope = dict(scope)
    if isinstance(node, A.AssignmentNode):
        local = scope.get(getattr(node.target, "name", None))
        if local is not None:
            local.assignments.append(node)
    for slot in list(child_slots(node)):
        child = get_child(node, *slot)
        if isinstance(child, A.IdentifierNode):
            local = scope.get(child.name)
            if local is not None:
                local.uses.append((node, slot))
        elif isinstance(child, A.ASTNode):
            _gather(child, scope, found, names)
            if isinstance(child, A.VariableNode):
                scope[child.name] = _Local(child)
                found.append(scope[child.name])
                names.add(child.name)


def _index(local, array, names):
    """Turn ``local`` into the index of its element of ``array``."""
    declaration = local.declaration
    name = f"{declaration.name}_index"
    while name in names:
        name += "_"
    names.add(name)
    non_uniform = any(
        call_name(value.index_expr) in _NON_UNIFORM for value in local.values
    )
    declaration.name = name
    declaration.var_type = declaration.vtype = A.PrimitiveType("uint")
    declaration.attributes = []
    if declaration.initial_value is not None:
        declaration.initial_value = _plain_index(declaration.initial_value)
    targets = {id(assignment) for assignment in local.assignments}
    for assignment in local.assignments:
        assignment.value = assignment.right = _plain_index(assignment.value)
        assignment.target = assignment.left = A.IdentifierNode(name)
    for node, slot in local.uses:
        if id(node) in targets:
            continue
        index = A.IdentifierNode(name)
        if non_uniform:
            index = call("NonUniformResourceIndex", [index])
        set_child(node, *slot, A.ArrayAccessNode(A.IdentifierNode(array), index))


def index_resource_locals(program, target, always=frozenset()) -> None:
    """Keep the locals of ``program`` that name a constant buffer, or an element of an array in ``always``, by index."""
    if str(target or "").lower() in _KEEPING or not isinstance(program, A.ShaderNode):
        return
    blocks = {
        variable.name
        for variable in program.global_variables
        if constant_buffer_element(getattr(variable.var_type, "element_type", None))
        is not None
    }
    arrays = blocks | set(always)
    if not arrays:
        return
    for function in iter_functions(program):
        found = []
        names = {parameter.name for parameter in function.parameters or []}
        _gather(function.body, {}, found, names)
        for local in found:
            array = local.array()
            if array in arrays and array not in names:
                _index(local, array, names)
