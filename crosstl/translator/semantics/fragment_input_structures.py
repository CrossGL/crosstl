"""A structure that a fragment entry point both takes and returns, in HLSL and Slang output.

Its members would carry ``SV_Target``, which marks an output, on the way in too. dxc refuses that, and slangc
gives several inputs location 0. The entry point takes a copy of the structure instead and fills the parameter's old name from it.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import iter_structs
from .rewrite import clone
from .stage_varyings import FreshNames, stage_name, stages, type_name

__all__ = ["separate_fragment_inputs"]


def separate_fragment_inputs(program, target) -> None:
    if target not in ("directx", "slang") or not isinstance(program, A.ShaderNode):
        return
    structs = {struct.name: struct for struct in iter_structs(program)}
    copies: dict = {}
    fresh = None
    for stage in stages(program):
        function = stage.entry_point
        returned = type_name(getattr(function, "return_type", None))
        if stage_name(stage) != "fragment" or returned not in structs:
            continue
        for parameter in getattr(function, "parameters", None) or []:
            if type_name(parameter.param_type) != returned:
                continue
            struct, name = structs[returned], parameter.name
            if fresh is None:
                fresh = FreshNames(program)
            if returned not in copies:
                copies[returned] = clone(struct)
                copies[returned].name = fresh(f"{returned}_input")
                program.structs.append(copies[returned])
            given = fresh(f"{name}_given")
            members = [
                A.MemberAccessNode(A.IdentifierNode(given), member.name)
                for member in struct.members
            ]
            value = A.FunctionCallNode(A.IdentifierNode(returned), members)
            local = A.VariableNode(name, A.NamedType(returned), value)
            parameter.name = given
            parameter.param_type = A.NamedType(copies[returned].name)
            function.body.statements.insert(0, local)
