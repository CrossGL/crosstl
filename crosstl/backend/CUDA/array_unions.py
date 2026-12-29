"""Make an anonymous CUDA array union a named union inside its record.

The parser exposes the fields of an anonymous union directly on its owner.
A named field gives those views one shared location in CrossGL. It also lets
each target apply its existing union layout and access checks. In particular
a pair of writes to adjacent halves must stay independent on native CUDA.

Only promote simple records when every access can be tied to a declaration.
Leave unsupported uses to the importer's anonymous union diagnostic.
"""

import re
from collections import defaultdict
from itertools import chain

from ..common_ast import (
    ArrayAccessNode,
    CastNode,
    FunctionCallNode,
    InitializerListNode,
    MemberAccessNode,
    RangeForNode,
    StructNode,
    TypeAliasNode,
    VariableNode,
)
from .keyword_renames import source_identifier_names, unused_identifier_name
from .record_sizes import Layouts
from .record_types import RecordTypes, base_names, parameter_name, parameter_type, walk
from .record_union_sizes import _groups, _measure

__all__ = ["lower_array_unions"]


def _views(record, layouts):
    """A single measured overlay with equally sized views of the storage."""
    if layouts.records.get(record.name) is not record or not _measure(record, layouts):
        return None
    groups = [group for group in _groups(record.members) if len(group) > 1]
    if len(groups) != 1:
        return None
    fields = groups[0]
    if not all(isinstance(field.vtype, str) for field in fields) or not any(
        "[" in field.vtype for field in fields
    ):
        return None
    sizes = set()
    for field in fields:
        base = field.vtype.partition("[")[0].strip()
        if (
            field.qualifiers
            or field.is_const
            or "*" in base
            or field.vtype.count("[") > 1
            or not {"const", "volatile"}.isdisjoint(base.split())
            or base in layouts.aliases
            or base in layouts.records
        ):
            return None
        sizes.add(layouts.layout(field.vtype)[0])
    return fields if len(sizes) == 1 else None


def _receiver(access, declarations, types):
    """The record of a direct local, a pointer or an indexed array element."""
    obj = access.object
    indexed = isinstance(obj, ArrayAccessNode)
    name = obj.array if indexed else obj
    if not isinstance(name, str) or name in types.globals:
        return None
    text = declarations.get(name)
    if not text or "volatile" in text.split():
        return None
    if indexed or access.is_pointer:
        text = types.element(text)
    owner = types.record_of(text)
    if access.member in types.fields.get(owner, {}):
        return owner
    return None


def _accesses(program, views):
    """Check uses before mutating the unit. Ambiguity blocks all matching records."""
    by_field = defaultdict(set)
    for owner, fields in views.items():
        for field in fields:
            by_field[field.name].add(owner)
    types = RecordTypes(program)
    # Aliases, globals and enclosing aggregates need additional binding and
    # initialization rules. Keep those records out of this transformation.
    external = source_identifier_names(
        [
            getattr(program, "typedefs", None),
            program.global_variables,
            [(getattr(s, "members", None), base_names(s)) for s in program.structs],
        ]
    )
    blocked = set(views).intersection(external)
    pending = {}
    for item in walk(program):
        if isinstance(item, MemberAccessNode) and item.member in by_field:
            pending[id(item)] = item
        # An address such as &Block::raw names the member in text. Inserting
        # a field would change the type of this pointer to member.
        for value in vars(item).values():
            for text in value if isinstance(value, (list, tuple)) else (value,):
                if isinstance(text, str) and "::" in text:
                    blocked.update(re.findall(r"\b(\w+)\s*::", text))
    result = defaultdict(list)
    for function in [*program.functions, *program.kernels]:
        declarations = {}
        matches = []
        inspect_types = False
        for item in chain(function.params or (), walk(function.body)):
            if isinstance(item, (VariableNode, RangeForNode)):
                name = parameter_name(item)
                declarations[name] = (
                    parameter_type(item) if name not in declarations else None
                )
            elif isinstance(item, MemberAccessNode) and id(item) in pending:
                matches.append(pending.pop(id(item)))
            elif isinstance(item, (TypeAliasNode, InitializerListNode)):
                # A braced initializer can select an anonymous field without
                # naming it. A local type alias can hide a record name.
                inspect_types = True
            elif isinstance(item, CastNode):
                if (owner := types.record_of(item.target_type)) is not None:
                    blocked.add(owner)
            elif isinstance(item, FunctionCallNode) and isinstance(item.name, str):
                if item.name in views:
                    blocked.add(item.name)
        if inspect_types:
            blocked.update(views.keys() & source_identifier_names(function))
        for access in matches:
            owner = _receiver(access, declarations, types)
            if owner is None:
                blocked.update(by_field[access.member])
            elif owner in by_field[access.member]:
                result[owner].append(access)
    for access in pending.values():
        blocked.update(by_field[access.member])
    return {name: uses for name, uses in result.items() if name not in blocked}


def lower_array_unions(program):
    """Wrap concrete array views, redirecting only accesses on the matching record."""
    records = [
        record
        for record in program.structs
        if isinstance(record, StructNode)
        and any(
            getattr(member, "anonymous_union_width", 0)
            for member in record.members or ()
        )
    ]
    if not records:
        return
    layouts = Layouts(program)
    views = {
        record.name: fields for record in records if (fields := _views(record, layouts))
    }
    if not views:
        return
    taken = set(source_identifier_names(program))

    def fresh(name):
        if name in taken:
            name = unused_identifier_name(name, taken)
        taken.add(name)
        return name

    for owner, accesses in _accesses(program, views).items():
        record, fields = layouts.records[owner], views[owner]
        union = StructNode(fresh(f"cgl_{owner}_union"), fields)
        union.is_union = True
        field = fresh("cgl_union")
        start = record.members.index(fields[0])
        record.members[start : start + len(fields)] = [VariableNode(union.name, field)]
        del fields[0].anonymous_union_width
        for member in fields:
            del member.anonymous_aggregate
        program.structs.insert(program.structs.index(record), union)
        for access in accesses:
            access.object = MemberAccessNode(access.object, field, access.is_pointer)
            access.is_pointer = False
