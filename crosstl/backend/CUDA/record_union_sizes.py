"""Source layout queries for plain records containing anonymous unions.

The parser keeps HIP unions as child records. CUDA promotes the fields into
the parent, so the first field marks how many belong to the same union.
Measuring a record never grants permission to translate overlapping storage.
"""

from ..common_ast import StructNode, VariableNode
from .keyword_renames import source_identifier_names
from .record_types import base_names


def _round(size, alignment):
    return -(-size // alignment) * alignment


def _plain(record):
    return not base_names(record) and not any(
        getattr(record, field, None)
        for field in (
            "attributes",
            "layout_specifiers",
            "has_virtual_functions",
            "methods",
            "static_methods",
            "constructors",
            "flattened_bases",
        )
    )


def _groups(members):
    index = 0
    while index < len(members):
        member = members[index]
        width = getattr(member, "anonymous_union_width", 0)
        if width:
            fields = members[index : index + width]
            if len(fields) != width or any(
                getattr(item, "anonymous_aggregate", None) != "union" for item in fields
            ):
                yield ()
                return
            index += width
            yield fields
        else:
            index += 1
            if (
                isinstance(member, StructNode)
                and not member.name
                and getattr(member, "is_union", False)
                and _plain(member)
            ):
                yield member.members or ()
            elif getattr(member, "anonymous_aggregate", None):
                yield ()
                return
            else:
                yield (member,)


def _measure(record, layouts):
    if not record or getattr(record, "is_union", False) or not _plain(record):
        return None
    size, alignment, offsets = 0, 1, {}
    for fields in _groups(record.members or ()):
        if not fields:
            return None
        largest, boundary = 0, 1
        for field in fields:
            if (
                not isinstance(field, VariableNode)
                or not field.name
                or "&" in str(field.vtype)
                or getattr(field, "declarator_type_suffix", None)
                or getattr(field, "bitfield_width", None) is not None
                or getattr(field, "attributes", None)
                or getattr(field, "layout_specifiers", None)
                or getattr(field, "value", None) is not None
                or "static" in (getattr(field, "qualifiers", None) or ())
            ):
                return None
            extents = "".join(f"[{n}]" for n in getattr(field, "array_sizes", ()) or ())
            part = layouts.layout(f"{field.vtype}{extents}", (record.name,))
            if part is None or part[0] <= 0:
                return None
            largest, boundary = max(largest, part[0]), max(boundary, part[1])
        start = _round(size, boundary)
        for field in fields:
            offsets[str(field.name)] = start
        size = start + _round(largest, boundary)
        alignment = max(alignment, boundary)
    return _round(size, alignment), alignment, offsets


class UnionQueries:
    """Cache only direct queries on records with measured anonymous fields."""

    def __init__(self, layouts):
        self.layouts = layouts
        self.cache = {}
        self.measured = set()

    def query(self, name, index, member=None):
        record = self.layouts.records.get(name)
        if record is None:
            return None
        if name not in self.cache:
            if not any(
                getattr(item, "anonymous_union_width", None)
                or (
                    isinstance(item, StructNode)
                    and not item.name
                    and getattr(item, "is_union", False)
                )
                for item in record.members or ()
            ):
                return None
            self.cache[name] = _measure(record, self.layouts)
        placed = self.cache[name]
        if placed is None:
            return None
        result = placed[index] if member is None else placed[2].get(member)
        if result is not None:
            self.measured.add(name)
        return result

    def discard_measured_only(self, program):
        """Keep declarations referenced by any remaining code or interface."""
        if not self.measured:
            return
        # Scan once across the unit. Ignore only the declaration names,
        # keeping uses in other field types, aliases, kernels and globals.
        candidates = {id(self.layouts.records[name]): name for name in self.measured}
        roots = vars(program).copy()
        declarations = []
        for attr in ("structs", "statements"):
            items = roots.get(attr)
            if items:
                declarations.append(items)
                roots[attr] = [
                    item.members if id(item) in candidates else item for item in items
                ]
        live = source_identifier_names(roots)
        dead = {key for key, name in candidates.items() if name not in live}
        if dead:
            for items in declarations:
                items[:] = [item for item in items if id(item) not in dead]
