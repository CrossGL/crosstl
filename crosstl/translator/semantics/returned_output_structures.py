"""The output structure an entry point writes through an ``out`` parameter, returned for GLSL, SPIR-V, Metal and WGSL.

HLSL and CrossGL let an entry point deliver its outputs through a parameter:

.. code-block:: c

    void main(vec3 pos @location(0), out V o) {        V main(vec3 pos @location(0)) {
        o.uv = pos.xy;                                     V o;
        if (discarded) return;                             o.uv = pos.xy;
    }                                                      if (discarded) return o;
                                                           return o;
                                                       }

Their generators declare the members of a returned structure as outputs, but they took those of every structure
parameter as inputs. For these targets, a vertex or fragment entry that returns nothing and has one such parameter
returns the structure instead.
"""

from __future__ import annotations

from .. import ast as A
from .rewrite import child_slots, get_child
from .stage_varyings import SPIRV_TARGETS
from .written_stage_inputs import TARGETS, _entries, _lower_names

__all__ = ["return_output_structures"]

_TARGETS = TARGETS | SPIRV_TARGETS | {"metal", "wgsl"}


def return_output_structures(program, target) -> None:
    """Return the ``out`` structure of each entry point of ``program`` for the targets that need it so."""
    if str(target or "").lower() not in _TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return
    for function, _functions, structs in _entries(program):
        returned = getattr(function, "return_type", None)
        outputs = [
            parameter
            for parameter in function.parameters or []
            if "out" in _lower_names(getattr(parameter, "qualifiers", None))
            and getattr(parameter.param_type, "name", None) in structs
        ]
        if (
            len(outputs) == 1
            and getattr(returned, "name", None) == "void"
            and isinstance(function.body, A.BlockNode)
        ):
            _return_output(function, outputs[0])


def _return_output(function, output):
    function.parameters = [p for p in function.parameters if p is not output]
    function.return_type = output.param_type
    for node in _returns(function.body):
        node.value = A.IdentifierNode(output.name)
    statements = function.body.statements
    if not statements or not isinstance(statements[-1], A.ReturnNode):
        statements.append(A.ReturnNode(A.IdentifierNode(output.name)))
    local = A.VariableNode(output.name, output.param_type)
    function.body.statements = [local, *statements]


def _returns(node):
    if isinstance(node, A.ReturnNode):
        yield node
    for field, key in child_slots(node):
        child = get_child(node, field, key)
        if isinstance(child, A.ASTNode):
            yield from _returns(child)
