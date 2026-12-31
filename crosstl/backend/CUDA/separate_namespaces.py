"""A name of its own for each namespace member that shares its name with something else.

The CUDA and HIP importers declare every namespace member at program scope, since CrossGL has no namespaces.
``a::K`` and ``b::K`` need two names there, and so does ``n::K`` in a function that has a local ``K``.
:func:`separated_names` finds such names in the tokens and gives each member the names of its namespaces in front
(``a_K``, ``n_in_K``). It follows C++'s lookup: a declaration in a block, a parameter list, a record or its bases
hides the namespaces' names; then come the namespaces from the inside out, each with what ``using`` makes visible in
it ([basic.lookup.unqual]).

Functions of several namespaces keep one name together when one call chooses between them: ``using`` makes them
visible in one scope, or one of them takes a structure of its own namespace, which C++ then finds through the
arguments' types ([basic.lookup.argdep]).

A name that this lookup cannot settle keeps its spelling everywhere, for example a call of a template that only its
arguments' types name. The parser then refuses the program, because it declares the name twice.
"""

from __future__ import annotations

import re

from .namespace_scan import (
    GLOBAL_NAMESPACE,
    NamespaceMemberCollisionError,
    parent_path,
)
from .token_scopes import NAME

__all__ = ["separated_names"]


def separated_names(program):
    """``(renamed, overloads)`` for the namespace members that need a name of their own.

    ``renamed`` holds the new text of each token, by its index, and ``overloads`` the names that functions of several
    namespaces keep together.
    """
    if not program.scan.namespaces and not program.qualified:
        return {}, set()
    members = _Members(program)
    renamed = {}
    for name in members.shared_names():
        renamed.update(members.separate(name))
    return renamed, members.overloads


class _Function:
    """The parameters of one function: the words of their types and the number of those without a default value.

    A type that the function's own namespace declares stands there with the path of the namespace.
    """

    def __init__(self, types, required):
        self.types, self.required = types, required

    @property
    def own_types(self) -> set:
        return {
            word for words in self.types for word in words if isinstance(word, tuple)
        }

    def takes(self, count) -> bool:
        return self.required <= count <= len(self.types)


class _Unsettled(Exception):
    """A name that stands for a member this lookup does not find."""


class _Members:
    """The members of the namespaces of ``program``, a :class:`TokenScopes`."""

    def __init__(self, program):
        self.program, self.scan = program, program.scan
        self.word, self.path = program.word, program.path
        self.overloads = set()
        self.types = {
            (self.path(brace), entry[0])
            for found in (program.records, program.enumerations)
            for brace, entry in found.items()
            if program.at_namespace_scope(brace)
        }
        self.plain_records = {
            (self.path(brace), name)
            for brace, (name, _bases) in program.records.items()
            if program.at_namespace_scope(brace)
            and not any(
                brace < offset < program.close(brace) and self.word(offset + 1) == "("
                for offset in program.offsets.get(name, ())
            )
        }

    def shared_names(self):
        """The names that two namespaces declare, and those of qualified members where something hides them."""
        self.members = {}
        for name, offsets in self.program.offsets.items():
            for offset in offsets:
                if not self.program.at_namespace_scope(
                    offset
                ) or not self.program.declares(offset):
                    continue
                path = self.program.visibility(offset)[2]
                if path is not None:
                    self.members.setdefault(name, {}).setdefault(path, offset)
        for offset, path in self.program.qualified.items():
            name = self.word(offset)
            if (
                self.program.at_namespace_scope(offset)
                and self.program.ends_type(offset - 1)
                and path != GLOBAL_NAMESPACE
            ):
                self.members.setdefault(name, {}).setdefault(path, offset)
        shared = {name for name, owners in self.members.items() if len(owners) > 1}
        self.hidden = set()
        for offset, path in self.program.qualified.items():
            name = self.word(offset)
            if name in self.members and name not in shared and name not in self.hidden:
                locals_ = self.program.local_ranges(name)
                if self.hides(offset, locals_) or (
                    path != GLOBAL_NAMESPACE
                    and any(start <= offset < end for start, end, _ in locals_)
                ):
                    self.hidden.add(name)
        return [*shared, *self.hidden]

    def separate(self, name) -> dict:
        """The new texts of the tokens that name a member ``name``, by index."""
        self.name = name
        self.owners = self.members[name]
        self.used, self.joined, self.visible = {}, {}, {}
        locals_ = self.program.local_ranges(name)
        declared = {
            offset
            for offset in self.program.offsets[name]
            if self.program.declares(offset)
        }
        self.functions = self.read_functions(declared)
        try:
            for offset in self.program.offsets[name]:
                self.read_using(offset, locals_)
            chosen = {}
            for offset in self.program.offsets[name]:
                self.found = set()
                owner = self.owner(offset, locals_, offset in declared)
                if owner is not None:
                    chosen[offset] = owner
                    if offset not in declared:
                        self.visible[offset] = self.found | {owner}
            self.check_overloads()
        except _Unsettled:
            if name in self.hidden:
                raise NamespaceMemberCollisionError(
                    f"'{name}' is a member of a namespace and also a name in a function that uses the member; "
                    "rename one of them"
                ) from None
            return {}
        if any(
            path == GLOBAL_NAMESPACE
            and offset not in declared
            and self.hides(offset, locals_)
            for offset, path in chosen.items()
        ):
            self.hidden.add(name)
        texts = {
            path: self.new_name(path)
            for path in self.owners
            if self.group(path) == path
        }
        for path in self.owners:
            if self.group(path) != path:
                texts[path] = texts[self.group(path)]
                self.overloads.add(texts[path])
        return {
            self.scan.significant[offset]: texts[path]
            for offset, path in chosen.items()
            if texts[path] != name
        }

    def read_functions(self, declared) -> dict:
        """The parameters of the functions ``name``, by the namespace that declares them.

        A namespace that declares anything else of that name has the entry ``None``.
        """
        functions = {}
        for offset in declared:
            path = self.program.visibility(offset)[2]
            if path not in self.owners or offset in self.program.qualified:
                continue
            if self.word(offset + 1) != "(":
                functions[path] = None
            elif functions.setdefault(path, []) is not None:
                functions[path].append(self.parameters(offset + 1, path))
        return functions

    def parameters(self, bracket, path) -> _Function:
        types, required = [], 0
        for start, end in self.arguments(bracket):
            words, default = [], False
            for offset in range(start, end):
                word = self.word(offset)
                if word == "=":
                    default = True
                    break
                if not self.program.declares(offset):
                    words.append((path, word) if (path, word) in self.types else word)
            types.append(tuple(words))
            required += not default
        return _Function(tuple(types), required)

    def arguments(self, bracket):
        """The offsets of the arguments or parameters that ``bracket`` opens."""
        start, end = bracket + 1, self.program.close(bracket)
        if start == end:
            return
        cursor = start
        while cursor < end:
            if self.word(cursor) == ",":
                yield start, cursor
                start = cursor + 1
            elif (
                self.word(cursor) == "<" and self.word(cursor - 1) in self.program.types
            ):
                cursor = min(self.program.angles_close(cursor), end - 1)
            if self.word(cursor) in ("(", "[", "{"):
                cursor = self.program.close(cursor)
            cursor += 1
        yield start, end

    def found_by_arguments(self):
        """The namespaces whose functions ``name`` take a structure or an enumeration of the same namespace."""
        return {
            path
            for path, functions in self.functions.items()
            if functions and any(function.own_types for function in functions)
        }

    def group(self, path):
        while path in self.joined:
            path = self.joined[path]
        return path

    def join(self, paths):
        """Give the functions of the namespaces ``paths`` one name; return the first of them."""
        if any(not self.functions.get(path) for path in paths):
            raise _Unsettled
        self.found |= paths
        groups = sorted({self.group(path) for path in paths}, key=self.owners.get)
        if GLOBAL_NAMESPACE in groups:
            groups.remove(GLOBAL_NAMESPACE)
            groups.insert(0, GLOBAL_NAMESPACE)
        for path in groups[1:]:
            self.joined[path] = groups[0]
        return groups[0]

    def check_overloads(self) -> None:
        """Functions with one name differ in their parameters, and no use can mean one that it does not see."""
        seen = {}
        for path in self.functions:
            for function in self.functions[path] or ():
                if seen.setdefault((self.group(path), function.types), path) != path:
                    raise _Unsettled
        for offset, visible in self.visible.items():
            groups = set(map(self.group, visible))
            unseen = [
                function
                for path in self.functions
                if path not in visible and self.group(path) in groups
                for function in self.functions[path]
            ]
            if unseen and self.word(offset + 1) != "(":
                raise _Unsettled
            if not unseen:
                continue
            count = len(list(self.arguments(offset + 1)))
            # A structure without constructors is no conversion of another argument.
            seen_types = [
                function.own_types & self.plain_records
                for path in visible
                for function in self.functions[path]
                if function.takes(count)
            ]
            if not all(seen_types) and any(
                function.takes(count) and not function.own_types & self.plain_records
                for function in unseen
            ):
                raise _Unsettled

    def hides(self, offset, locals_) -> bool:
        """Whether a member of a record or a template parameter hides the members at ``offset``.

        Locals that do get other names.
        """
        return any(
            start <= offset < end and self.program.keeps_names(start)
            for start, end, owner in locals_
            if owner is None
        )

    def new_name(self, path):
        if not path and self.name not in self.hidden:
            return self.name
        name = "_".join([*(path.split("::") if path else ["global"]), self.name])
        return self.program.unused(re.sub("__+", "_", name).strip("_"))

    def read_using(self, offset, locals_) -> None:
        """Read ``using a::K;``, which ends at the name at ``offset``."""
        if self.word(offset + 1) != ";" or self.word(offset - 1) != "::":
            return
        start = offset - 1
        while (
            self.word(start) == "::"
            or NAME.fullmatch(self.word(start))
            and self.word(start) != "using"
        ):
            start -= 1
        if self.word(start) != "using":
            return
        leading_scope = self.word(start + 1) == "::"
        first = start + 1 + leading_scope
        path = GLOBAL_NAMESPACE
        if first != offset:
            end, path = self.scan.qualified_name(
                first, self.path(offset), leading_scope
            )
            if path is None or end != offset:
                return
        owner = self.member(path, offset)
        if owner is None:
            raise _Unsettled
        around = self.program.around[offset]
        if around is None or around in self.scan.blocks:
            self.used.setdefault(self.path(offset), []).append((offset, owner))
        else:
            locals_.append((offset, self.program.close(around), owner))

    def owner(self, offset, locals_, declared):
        """The namespace whose member the name at ``offset`` is, or ``None`` for another name."""
        before = self.word(offset - 1)
        if before == "goto" or (before != "::" and self.program.is_member(offset)):
            return None
        if before == "template" and self.word(offset - 2) in (".", "->", "::"):
            return None
        if before == "::":
            return self.qualified_owner(offset)
        if (
            self.word(offset + 1) == ":"
            and before in (";", "}")
            and not self.program.in_record(offset)
        ):
            return None
        if declared:
            return self.program.visibility(offset)[2]
        hiding = [
            (start, owner) for start, end, owner in locals_ if start <= offset < end
        ]
        if hiding and not self.program.is_elaborated(offset):
            return max(hiding, key=lambda entry: entry[0])[1]
        scope = self.path(offset)
        owner = self.member(scope, offset)
        while owner is None and scope:
            scope = parent_path(scope)
            owner = self.member(scope, offset)
        if self.word(offset + 1) == "(" and (
            owner is None or self.functions.get(owner)
        ):
            others = self.found_by_arguments()
            if others:
                return self.join(others | ({owner} - {None}))
        if owner is None:
            raise _Unsettled
        return owner

    def qualified_owner(self, offset):
        if offset in self.program.qualified:
            path = self.program.qualified[offset]
            owner = self.member(path, offset)
            # ``::fminf`` without a global one in the program is the function of the library.
            if owner is None and path != GLOBAL_NAMESPACE:
                raise _Unsettled
            return owner
        # ``Color::Red`` names an enumerator of an unscoped enumeration.
        owners = {
            self.program.visibility(member)[2]
            for member in self.program.offsets[self.name]
            if self.program.enumerations.get(self.program.around[member], ("",))[0]
            == self.word(offset - 2)
            and self.program.declares(member)
        } - {None}
        if len(owners) > 1:
            raise _Unsettled
        return next(iter(owners), None)

    def member(self, scope, offset):
        """The namespace whose member ``name`` is visible in ``scope`` at ``offset``."""
        found = set()
        if self.owners.get(scope, len(self.program.words)) <= offset:
            found.add(scope)
        found.update(
            owner for start, owner in self.used.get(scope, ()) if start < offset
        )
        if found and not any(map(self.functions.get, found)):
            return self.only(found)
        for used in self.scan.used_namespaces(scope, offset):
            if self.owners.get(used, len(self.program.words)) <= offset:
                found.add(used)
        return self.only(found) if found else None

    def only(self, found):
        return self.join(found) if len(found) > 1 else next(iter(found))
