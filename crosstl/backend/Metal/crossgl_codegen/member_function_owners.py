"""The struct that a lowered member function's name ``Owner__member`` belongs to.

Every call and declaration type asks for the owner of a function name, and a program can hold thousands of structs, so
the spellings of the owners are indexed once and only the prefixes of the asked name are looked up.
"""

from __future__ import annotations

__all__ = ["MemberFunctionOwners", "member_function_owner_prefixes"]


def member_function_owner_prefixes(name):
    """Every ``prefix`` of ``name`` that ``__`` follows, longest first."""
    name = str(name)
    prefixes = []
    position = name.rfind("__")
    while position > 0:
        prefixes.append(name[:position])
        position = name.rfind("__", 0, position + 1)
    return prefixes


class MemberFunctionOwners:
    """The owners of one ``converter``, indexed again when its struct names change."""

    def __init__(self, converter):
        self.converter = converter
        self._lowered = None
        self._nested = None
        self._namespaces = None

    def lowered(self, function_name):
        """The one struct with the longest name that starts ``function_name``, or None when there is not exactly one."""
        prefixes = member_function_owner_prefixes(function_name)
        if not prefixes:
            return None
        names = self.converter.struct_name_map
        if self._lowered is None or self._lowered[:2] != (id(names), len(names)):
            owners_by_spelling = {}
            for owner in names:
                for spelling in (
                    owner,
                    self.converter.map_struct_name(owner),
                    self.converter.sanitize_identifier(owner),
                ):
                    owners_by_spelling.setdefault(spelling, set()).add(owner)
            # Keeping ``names`` alive keeps its id from being used again.
            self._lowered = (id(names), len(names), names, owners_by_spelling)
        for prefix in prefixes:
            owners = self._lowered[3].get(prefix)
            if owners:
                return next(iter(owners)) if len(owners) == 1 else None
        return None

    def namespace(self, function_name):
        """All matching owner spellings must agree on the enclosing namespace.

        Unlike lowered(), lookup considers every prefix and only the exact
        struct names. Two owners from one namespace still give a unique scope.
        """
        structs = self.converter.alias_template_structs
        known = self._namespaces
        if known is None or known[0] is not structs or known[1] != len(structs):
            scopes = {}
            for struct in structs:
                namespace = str(getattr(struct, "namespace", "") or "")
                scopes.setdefault(str(struct.name), set()).add(namespace)
            known = self._namespaces = structs, len(structs), scopes
        namespaces = {
            namespace
            for prefix in member_function_owner_prefixes(function_name)
            for namespace in known[2].get(prefix, ())
        }
        return namespaces.pop() if len(namespaces) == 1 else ""

    def nested(self, function_name):
        """The first of the owners of nested structs, longest name first, that starts ``function_name``."""
        prefixes = member_function_owner_prefixes(function_name)
        names = self.converter.struct_name_map
        nested = self.converter.nested_struct_types_by_owner
        if not prefixes or not nested:
            return None
        key = (id(names), len(names), id(nested), len(nested))
        if self._nested is None or self._nested[0] != key:
            ranks = {}
            for rank, owner in enumerate(sorted(nested, key=len, reverse=True)):
                for spelling in (owner, self.converter.map_struct_name(owner)):
                    ranks.setdefault(spelling, (rank, owner))
            self._nested = (key, names, nested, ranks)
        ranks = self._nested[3]
        found = [ranks[prefix] for prefix in prefixes if prefix in ranks]
        return min(found)[1] if found else None
