"""A point size among the inputs of a fragment stage in Slang output.

Metal and HLSL let the vertex and the fragment stage share a structure with ``float size [[point_size]];``. The
fragment stage has no such input, and slangc refuses ``SV_PointSize`` there (E30702), although Slang's vertex stage
writes it. :func:`drop_fragment_point_sizes` takes the member away: from the structure when only fragment stages
exist, and otherwise by a structure of the fragment stage's own, whose values the entry point copies into the shared
one. A stage that reads the size is refused.
"""

from __future__ import annotations

import copy

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .hub_types import iter_structs
from .member_reads import reads_member
from .stage_varyings import FreshNames, builtin, stage_name, stages, type_name

__all__ = ["FragmentPointSizeError", "drop_fragment_point_sizes"]

_BUILTIN = "gl_PointSize"


class FragmentPointSizeError(TranslationDiagnostic):
    """A fragment stage that reads the point size."""

    def __init__(self, member):
        super().__init__(
            f"the fragment stage reads the point size '{member}', which is an output of the stage before it and "
            "no fragment input of Slang; pass the size in a varying of its own",
            target="slang",
            code=f"{CODE_PREFIX}slang-fragment-point-size-unsupported",
        )


def _copy_members(program, entry, parameter, struct, member, fresh):
    """Give ``parameter`` a structure without ``member`` and copy it into the shared one at the start of ``entry``."""
    kept = [item for item in struct.members if item is not member]
    own = A.StructNode(fresh(f"{struct.name}Fragment"), copy.deepcopy(kept))
    program.structs.insert(
        next(i for i, item in enumerate(program.structs) if item is struct) + 1, own
    )
    name, shared_type = parameter.name, parameter.param_type
    parameter.name = fresh(f"{name}_stage")
    parameter.param_type = A.NamedType(own.name)

    def access(owner, item):
        return A.MemberAccessNode(A.IdentifierNode(owner), item.name)

    statements = [A.VariableNode(name, shared_type)]
    for item in struct.members:
        value = (
            A.LiteralNode(0.0, A.PrimitiveType("float"))
            if item is member
            else access(parameter.name, item)
        )
        statements.append(
            A.ExpressionStatementNode(A.AssignmentNode(access(name, item), value))
        )
    entry.body.statements[:0] = statements


def drop_fragment_point_sizes(program, target) -> None:
    if target != "slang" or not isinstance(program, A.ShaderNode):
        return
    structs = {struct.name: struct for struct in iter_structs(program)}
    fragments = [stage for stage in stages(program) if stage_name(stage) == "fragment"]
    alone = len(fragments) == len(stages(program))
    for stage in fragments:
        entry = stage.entry_point
        for parameter in getattr(entry, "parameters", None) or []:
            struct = structs.get(type_name(parameter.param_type))
            member = next(
                (
                    item
                    for item in getattr(struct, "members", None) or []
                    if builtin(item) == _BUILTIN
                ),
                None,
            )
            if member is None:
                continue
            if reads_member(program, member.name, struct.name):
                raise FragmentPointSizeError(member.name)
            if alone:
                struct.members.remove(member)
            else:
                fresh = FreshNames(program)
                _copy_members(program, entry, parameter, struct, member, fresh)
