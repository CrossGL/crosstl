"""Structs of the same name declared in several namespaces of a Metal unit, as ``ops::P`` and ``alt::P``.

CrossGL has one global scope, so the importer emits every namespace member at program scope under its unqualified
name, and the struct passes know a struct by that name. Two structs ``ops::P`` and ``alt::P`` then became one
``P``: their methods, static members and overloads taking them could not be told apart, and the import failed.

:func:`distinct_struct_homonyms` gives each such struct, except one declared in the global namespace, a name of its
own that occurs nowhere else in the unit, ``ops_P`` for ``ops::P``, and renames every reference to it the way C++
name lookup binds the reference ([basic.lookup.qual], [basic.lookup.unqual], [namespace.udir]). The rename keeps
every qualifier and namespace, so the text stays a valid unit that means what the source means, and the struct
passes then see distinct names.

Enumerations and the enumerators of unscoped ones are names of the namespace too, and are told apart the same way. So is
a constant of the program that has the name of a type of another namespace, as in ``constant modes::Blend Blend = ...``.

A helper in a third namespace can have the same spelling as two enums. Where every use is qualified, follow the
visible imports before changing the spelling. The helper keeps its name.

Names we cannot follow safely keep their spelling, including block and class declarations, unnamed namespaces,
aliases, other function collisions, member references after ``.`` and ``->``, and out-of-class member definitions
such as ``P::P``. A reference whose lookup finds structs of that name in more than one namespace is ambiguous in C++ too and keeps its
spelling, and the import refuses it with :class:`AmbiguousStructNameError`; one that owns a qualified member, as
``Limits::max``, keeps the name's spelling everywhere, so the static-member passes refuse it with the owner and member.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass

from crosstl.translator.diagnostics import CODE_PREFIX, TranslationDiagnostic

from .enum_declarations import ENUM, namespace_enums
from .enum_functions import EnumFunctions
from .name_patterns import any_name
from .namespaced_functions import namespace_target, nominated_namespaces_in_scope
from .text_scanners import mask_comments_and_literals

__all__ = ["AmbiguousStructNameError", "distinct_struct_homonyms"]


class AmbiguousStructNameError(TranslationDiagnostic):
    """An unqualified struct name whose lookup finds structs of that name in more than one namespace."""

    code = f"{CODE_PREFIX}metal-ambiguous-struct-name"


class _AmbiguousOwner(Exception):
    """An ambiguous name used as the owner of a qualified member, as in ``Limits::max``."""


_IDENT = r"[A-Za-z_]\w*"
_NAMESPACE_OPEN = re.compile(
    rf"\b(?:inline\s+)?namespace\b\s*(?P<name>(?:{_IDENT}\s*::\s*)*{_IDENT})?\s*(?:\[\[[^\]]*\]\]\s*)?\{{"
)
_STRUCT_DECLARATION = re.compile(
    rf"\b(?:struct|class|union)\s+(?:alignas\s*\([^)]*\)\s*)?(?:\[\[[^\]]*\]\]\s*)?(?P<name>{_IDENT})"
    r"\s*(?:final\s*)?(?=[:{;])(?!::)"
)
_USING_DIRECTIVE = re.compile(
    rf"\busing\s+namespace\s+(?P<target>(?:::\s*)?(?:{_IDENT}\s*::\s*)*{_IDENT})\s*;"
)
_NAMESPACE_ALIAS = re.compile(
    rf"\bnamespace\s+(?P<alias>{_IDENT})\s*=\s*(?P<target>(?:::\s*)?(?:{_IDENT}\s*::\s*)*{_IDENT})\s*;"
)
_CONSTANT = re.compile(
    rf"\bconstant\b[^;{{}}()=]*?\b(?P<name>{_IDENT})\s*(?=\[\[|=(?!=)|;)"
)
# Words that may precede a constructor or a call to a struct's constructor, as opposed to a function's return type.
_NOT_A_RETURN_TYPE = frozenset(
    {"return", "case", "else", "do", "explicit", "constexpr", "inline", "throw"}
)


@dataclass
class _Frame:
    start: int
    end: int
    namespace: None | (
        str
    )  # the full namespace name of a namespace body, None for any other brace block
    parent: int  # the index of the enclosing frame, -1 at file scope


def _frames(masked: str) -> list[_Frame]:
    """Every brace block of ``masked`` in source order, each with its enclosing block."""
    opens = {match.end() - 1: match for match in _NAMESPACE_OPEN.finditer(masked)}
    frames: list[_Frame] = []
    stack: list[int] = []
    for brace in re.finditer(r"[{}]", masked):
        position = brace.start()
        if brace.group() == "}":
            if stack:
                frames[stack.pop()].end = position + 1
            continue
        parent = stack[-1] if stack else -1
        namespace = None
        match = opens.get(position)
        if match is not None:
            name = re.sub(r"\s+", "", match.group("name") or "") or "<unnamed>"
            outer = _namespace_of(frames, parent)
            namespace = f"{outer}::{name}" if outer else name
        stack.append(len(frames))
        frames.append(_Frame(position, len(masked), namespace, parent))
    return frames


def _namespace_of(frames: list[_Frame], index: int) -> str:
    while index >= 0:
        if frames[index].namespace is not None:
            return frames[index].namespace
        index = frames[index].parent
    return ""


class _Scopes:
    def __init__(self, masked: str):
        self.frames = _frames(masked)
        self.starts = [frame.start for frame in self.frames]
        self.namespaces = {f.namespace for f in self.frames if f.namespace}
        self.nominated: dict[str, set[str]] = {}
        for match in _USING_DIRECTIVE.finditer(masked):
            origin = self.namespace_at(match.start())
            target = self.resolve(match["target"], origin)
            if target is not None:
                self.nominated.setdefault(origin, set()).add(target)

    def _innermost_index(self, position: int) -> int:
        index = bisect_right(self.starts, position) - 1
        while index >= 0 and self.frames[index].end <= position:
            index = self.frames[index].parent
        return index

    def innermost(self, position: int) -> _Frame | None:
        index = self._innermost_index(position)
        return self.frames[index] if index >= 0 else None

    def namespace_at(self, position: int) -> str:
        return _namespace_of(self.frames, self._innermost_index(position))

    def resolve(self, spelled: str, origin: str) -> str | None:
        """The namespace ``spelled`` names when looked up from namespace ``origin``."""
        spelled = re.sub(r"\s+", "", spelled)
        if spelled.startswith("::"):
            return spelled[2:] if spelled[2:] in self.namespaces else None
        parts = origin.split("::") if origin else []
        for depth in range(len(parts), -1, -1):
            prefix = "::".join(parts[:depth])
            candidate = f"{prefix}::{spelled}" if prefix else spelled
            if candidate in self.namespaces:
                return candidate
            found = {
                f"{namespace}::{spelled}" for namespace in self._nominated_by(prefix)
            }
            found &= self.namespaces
            if found:
                return next(iter(found)) if len(found) == 1 else None
        return None

    def resolve_at(self, spelling: str, position: int) -> str | None:
        return self.resolve(spelling, self.namespace_at(position))

    def _nominated_by(self, namespace: str) -> set[str]:
        """The namespaces whose names ``using namespace`` makes visible in ``namespace`` ([namespace.udir])."""
        seen: set[str] = set()
        pending = [namespace]
        while pending:
            new = self.nominated.get(pending.pop(), set()) - seen
            seen |= new
            pending.extend(new)
        return seen


def _enclosing(namespace: str) -> list[str]:
    parts = namespace.split("::") if namespace else []
    return ["::".join(parts[:depth]) for depth in range(len(parts), -1, -1)]


def _unsafe(name: str, masked: str, scopes: _Scopes, block_scoped: set[str]) -> bool:
    word = re.escape(name)
    if name in block_scoped:
        return True
    if re.search(rf"(?:\.|->)\s*{word}\b", masked):
        return True
    if re.search(rf"\b{word}\s*::\s*~?\s*{word}\b|~\s*{word}\b", masked):
        return True
    if re.search(rf"\busing\s+{word}\s*=", masked):
        return True
    if re.search(rf"\btypedef\b[^;{{}}]*\b{word}\s*;", masked):
        return True
    return False


def _enum_owner_lookup(masked, scopes):
    """Bind namespace aliases at declaration. Leave uncertain spellings to ordinary lookup."""
    matches = list(_NAMESPACE_ALIAS.finditer(masked))
    if not matches:
        return None

    declarations = {}
    aliases = {}
    for frame in scopes.frames:
        if frame.namespace:
            for namespace in _enclosing(frame.namespace):
                declarations.setdefault(namespace, frame.start)

    def resolve(spelling, at):
        def binding(namespace):
            alias = aliases.get(namespace)
            if alias is not None and alias[0] < at:
                return alias[1]
            if declarations.get(namespace, at) < at:
                return namespace
            return None

        owner = scopes.namespace_at(at)
        name = re.sub(r"\s+", "", spelling)
        target = namespace_target(
            name.lstrip(":"), name.startswith("::"), owner, binding
        ).lstrip(":")
        if declarations.get(target, at) >= at:
            target = scopes.resolve(spelling, owner)
        if declarations.get(target, at) < at:
            return target
        return None

    for match in matches:
        at = match.start()
        frame = scopes.innermost(at)
        if frame is not None and frame.namespace is None:
            return None
        owner = scopes.namespace_at(at)
        target = resolve(match["target"], at)
        key = f"{owner}::{match['alias']}" if owner else match["alias"]
        # A repeated alias is valid only for the same namespace.
        if key in declarations or (key in aliases and aliases[key][1] != target):
            return None
        aliases.setdefault(key, (at, target))
    return resolve


def _namespace_imports(masked, scopes, pattern, resolve):
    """Block imports do not introduce members for qualified lookup."""
    for match in pattern.finditer(masked):
        at = match.start()
        frame = scopes.innermost(at)
        if frame is None or frame.namespace is not None:
            owner = scopes.namespace_at(at)
            target = resolve(match["target"], at)
            if target is not None:
                yield owner, target, at


def _qualified_enum_uses(name, owners, enums, functions, masked, scopes, alias_lookup):
    """Resolve a spelling shared only by enums and unrelated free functions.

    Only declarations may use the bare name. A method, a function in the
    enum's own namespace, or an uncertain reference leaves the original
    safeguards in force.
    """
    types = [enum for enum in enums if enum.name == name]
    if {enum.namespace for enum in types} != owners:
        return None

    def member(namespace):
        return f"{namespace}::{name}" if namespace else name

    # Use declaration positions as distinct overload keys. Only the owner matters here.
    lookup = EnumFunctions({})
    uses = {}
    for enum in types:
        at = ENUM.match(masked, enum.span[0]).start("name")
        uses[at] = enum.namespace
        lookup.enums[member(enum.namespace)] = at
    for match in functions:
        frame = scopes.innermost(match.start())
        owner = scopes.namespace_at(match.start())
        if (
            owner in owners
            or "<unnamed>" in owner
            or (frame is not None and frame.namespace is None)
        ):
            return None
        at = match.start("name")
        uses[at] = owner
        lookup.functions[member(owner), at] = at

    resolve = alias_lookup or scopes.resolve_at
    for owner, target, at in _namespace_imports(
        masked, scopes, _USING_DIRECTIVE, resolve
    ):
        lookup.directives.setdefault(owner, []).append(
            {"target": target, "source_location": {"offset": at}}
        )
    named = re.compile(
        rf"\busing\s+(?P<target>(?:::\s*)?(?:{_IDENT}\s*::\s*)*{_IDENT})\s*::\s*{re.escape(name)}\s*;"
    )
    for owner, target, at in _namespace_imports(masked, scopes, named, resolve):
        lookup.imports.setdefault(member(owner), []).append(
            {"target": member(target), "source_location": {"offset": at}}
        )

    for match in re.finditer(rf"\b{re.escape(name)}\b", masked):
        at = match.start()
        if at in uses:
            continue
        qualifier, qualified = _qualifier(masked, at)
        if not qualified or qualifier is None:
            return None
        scope = resolve(qualifier, at) if qualifier != "::" else ""
        if scope is None:
            return None
        found = lookup.qualified_members(member(scope), at)
        if len(found) != 1:
            return None
        uses[at] = found.pop().rpartition("::")[0]
    return uses


def _qualifier(masked: str, start: int) -> tuple[str | None, bool]:
    """The ``a::b`` qualifier spelled before ``start`` (``None`` when it is not a namespace path) and whether the
    reference is qualified at all."""
    qualifier, begin = _qualified_path(masked, start)
    return qualifier, begin != start


def _qualified_path(masked: str, start: int) -> tuple[str | None, int]:
    """Read a qualifier and record where it starts, including any leading ::."""
    parts: list[str] = []
    cursor = start
    anchored = False
    while True:
        before = masked[:cursor].rstrip()
        if not before.endswith("::"):
            break
        cursor = len(before) - 2
        before = before[:-2].rstrip()
        found = re.search(rf"{_IDENT}$", before)
        # 'using ::name' and 'return ::name' start at global scope.
        if found is None or found.group() in ("using", "return"):
            if before.endswith(">"):
                return None, cursor
            anchored = True
            break
        parts.insert(0, found.group())
        cursor = found.start()
    if not parts and not anchored:
        return "", start
    return ("::" if anchored else "") + "::".join(parts), cursor


def _path_edit(masked, begin, end, spelling):
    """Keep tokens separate in spellings such as return::ops::Mode(x)."""
    if begin and masked[begin - 1].isalnum():
        spelling = " " + spelling
    return begin, end, spelling


def _enum_namespace(enums, scopes, qualifier, origin, enumerator):
    """The namespace of the enumeration ``qualifier``, seen from namespace ``origin``, with ``enumerator``."""
    outer, _separator, enum = qualifier.rpartition("::")
    if outer:
        seen = [scopes.resolve(outer, origin)]
    else:
        seen = _enclosing(origin)
    for namespace in seen:
        for declared in enums:
            if declared.namespace == namespace and declared.name == enum:
                return namespace if enumerator in declared.enumerators else None
    return None


def distinct_struct_homonyms(code: str) -> str:
    """``code`` with each struct whose name another namespace also declares renamed to a name of its own."""
    if "namespace" not in code:
        return code
    masked = mask_comments_and_literals(code)
    scopes = _Scopes(masked)
    declared: dict[str, set[str]] = {}
    block_scoped: set[str] = set()
    for match in _STRUCT_DECLARATION.finditer(masked):
        frame = scopes.innermost(match.start())
        name = match.group("name")
        if frame is not None and frame.namespace is None:
            block_scoped.add(name)
            continue
        declared.setdefault(name, set()).add(scopes.namespace_at(match.start()))
    enums = namespace_enums(masked, scopes)
    for enum in enums:
        for name in [enum.name, *([] if enum.scoped else enum.enumerators)]:
            if name:
                declared.setdefault(name, set()).add(enum.namespace)
    for match in _CONSTANT.finditer(masked):
        frame = scopes.innermost(match.start())
        if match["name"] in declared and (frame is None or frame.namespace is not None):
            declared[match["name"]].add(scopes.namespace_at(match.start()))
    homonyms = {
        name: namespaces
        for name, namespaces in declared.items()
        if len(namespaces) > 1
        and not any("<unnamed>" in namespace for namespace in namespaces)
        and not _unsafe(name, masked, scopes, block_scoped)
    }
    alias_lookup = None
    if homonyms and any(enum.name in homonyms for enum in enums):
        alias_lookup = _enum_owner_lookup(masked, scopes)
    resolved = {}
    for name, owners in list(homonyms.items()):
        functions = [
            match
            for match in re.finditer(
                rf"\b(?P<word>{_IDENT})[\s*&]+(?P<name>{re.escape(name)})\s*\(", masked
            )
            if match["word"] not in _NOT_A_RETURN_TYPE
        ]
        if not functions and "using" not in masked and alias_lookup is None:
            continue
        uses = _qualified_enum_uses(
            name, owners, enums, functions, masked, scopes, alias_lookup
        )
        if uses is not None:
            resolved.update(uses)
        elif functions:
            del homonyms[name]
    if not homonyms:
        return code

    taken = set(re.findall(_IDENT, masked))
    renamed: dict[tuple[str, str], str] = {}
    for name in sorted(homonyms):
        for namespace in sorted(homonyms[name]):
            if not namespace:
                continue
            candidate = f"{namespace.replace('::', '_')}_{name}"
            while candidate in taken:
                candidate += "_"
            taken.add(candidate)
            renamed[(namespace, name)] = candidate

    directives = []
    for match in _USING_DIRECTIVE.finditer(masked):
        frame = scopes.innermost(match.start())
        origin = scopes.namespace_at(match.start())
        target = scopes.resolve(match.group("target"), origin)
        if target is not None:
            directives.append((match.start(), origin, frame, target))

    def nominated(position: int):
        def nominated_by(namespace: str) -> list[str]:
            return [
                target
                for at, origin, frame, target in directives
                if origin == namespace
                and at < position
                and (
                    frame is None
                    or frame.namespace is not None
                    or frame.start <= position < frame.end
                )
            ]

        return nominated_by

    def lookup(name: str, position: int, qualifier: str, qualified: bool) -> str | None:
        if position in resolved:
            return resolved[position]
        origin = scopes.namespace_at(position)
        if qualified:
            namespace = scopes.resolve(qualifier, origin) if qualifier != "::" else ""
            if namespace is None:
                # `ops::Mode::On`: an unscoped enumeration qualifies its enumerators too.
                namespace = _enum_namespace(enums, scopes, qualifier, origin, name)
            if namespace is None or namespace not in homonyms[name]:
                return None
            return namespace
        nominated_by = nominated(position)
        for scope in _enclosing(origin):
            found = {scope} if scope in homonyms[name] else set()
            found.update(
                namespace
                for namespace in nominated_namespaces_in_scope(
                    origin, scope, nominated_by
                )
                if namespace in homonyms[name]
            )
            if len(found) > 1:
                if re.match(r"\s*::", masked[position + len(name) :]):
                    # `Limits::max` through an ambiguous owner: the static-member passes name the owner and member.
                    raise _AmbiguousOwner(name)
                line = code.count("\n", 0, position) + 1
                owners = " and ".join(
                    f"{namespace}::{name}" for namespace in sorted(found)
                )
                raise AmbiguousStructNameError(
                    f"line {line}: the unqualified name '{name}' is ambiguous: lookup finds {owners} "
                    "([namespace.udir])"
                )
            if found:
                return found.pop()
        return None

    pattern = re.compile(r"\b(?:" + any_name(sorted(homonyms)) + r")\b")
    edits: list[tuple[int, int, str]] = []
    kept: set[str] = set()
    for match in pattern.finditer(masked):
        qualifier, qualified = _qualifier(masked, match.start())
        if qualifier is None or match.group() in kept:
            continue
        try:
            namespace = lookup(match.group(), match.start(), qualifier, qualified)
        except _AmbiguousOwner:
            kept.add(match.group())
            continue
        replacement = (
            renamed.get((namespace, match.group())) if namespace is not None else None
        )
        if replacement is not None:
            edits.append((match.start(), match.end(), replacement))
    # A name used as an ambiguous owner keeps its spelling everywhere, so the later passes see the source's structs.
    edits = [edit for edit in edits if code[edit[0] : edit[1]] not in kept]
    for start, end, replacement in reversed(edits):
        code = code[:start] + replacement + code[end:]
    return code
