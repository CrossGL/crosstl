"""Which declaration a name in a CUDA or HIP source stands for, read from its tokens.

:class:`TokenScopes` finds the brackets, records, enumerations and templates of a file. :meth:`TokenScopes.declares`
tells a declared name from a use, and :meth:`TokenScopes.visibility` where the declared name is visible.
"""

from __future__ import annotations

import re
from functools import cached_property

from .namespace_scan import GLOBAL_NAMESPACE

__all__ = ["NAME", "TokenScopes"]

NAME = re.compile(r"[A-Za-z_]\w*")
_CLOSING = {"(": ")", "[": "]", "{": "}"}
_KEYWORDS = frozenset(
    "void bool char short int long float double signed unsigned auto wchar_t char8_t char16_t char32_t const".split()
)
_SCALARS = _KEYWORDS | {"half", "size_t", "__int64", "_Float16", "__half", "dim3"}
_VECTOR = re.compile(
    r"(?:u?(?:char|short|int|long|longlong)|float|double|half|__half)[1-4]|\w+_t"
)
_QUALIFIERS = frozenset(
    "const volatile __restrict__ __restrict restrict __volatile__".split()
)
_POINTERS = frozenset({"*", "&", "&&", "..."})
_RECORDS = frozenset({"struct", "class", "union"})
# Words that stand in front of a name without being its type.
_NOT_TYPES = frozenset(
    "case co_await co_return co_yield concept constexpr consteval constinit defined delete do else explicit export "
    "extern friend goto if inline __inline__ mutable namespace new noexcept operator private "
    "protected public register requires return sizeof alignof static template throw typedef typeid using virtual "
    "while volatile __global__ __device__ __host__ __shared__ __constant__ __managed__ __noinline__ "
    "__forceinline__ thread_local override final "
    # The operators that C++ spells as words.
    "and and_eq bitand bitor compl not not_eq or or_eq xor xor_eq".split()
)
_ATTRIBUTES = frozenset("__attribute__ __declspec __align__ alignas".split())
_BEHIND_DECLARATOR = frozenset({"=", ";", ",", ")", "[", "(", "{", ":", ">", ">>"})
_CONTROL = frozenset("if for while switch catch".split())


class TokenScopes:
    """The scopes of the file that ``scan``, a :class:`NamespaceScan`, has read.

    Offsets count the significant tokens; ``words`` are their texts, and ``offsets`` holds the places of each name.
    """

    def __init__(self, scan):
        self.scan = scan
        self.words = [scan.values[index] for index in scan.significant]
        self.offsets = {}
        for offset, word in enumerate(self.words):
            if NAME.fullmatch(word):
                self.offsets.setdefault(word, []).append(offset)
        self._pair_brackets()
        self._read_templates()
        self._read_records()
        self._read_qualified_names()

    # The structure of the file.

    def word(self, offset):
        return self.words[offset] if 0 <= offset < len(self.words) else ""

    def path(self, offset):
        """The namespace whose names are visible at ``offset``: a member defined outside sees its own."""
        for start, end, path in self.definitions:
            if start <= offset < end:
                return path
        return self.scan.paths[self.scan.significant[offset]]

    def _pair_brackets(self) -> None:
        self.closes, self.opens, self.around, open_brackets = {}, {}, [], []
        for offset, word in enumerate(self.words):
            if (
                word in _CLOSING.values()
                and open_brackets
                and _CLOSING[self.words[open_brackets[-1]]] == word
            ):
                self.opens[offset] = open_brackets[-1]
                self.closes[open_brackets.pop()] = offset
            self.around.append(open_brackets[-1] if open_brackets else None)
            if word in _CLOSING:
                open_brackets.append(offset)

    def close(self, offset):
        return self.closes.get(offset, len(self.words))

    def before(self, offset):
        """The offset in front of the word at ``offset``, or of the brackets that it closes."""
        return (self.opens[offset] if offset in self.opens else offset) - 1

    def _read_templates(self) -> None:
        """Note the parameter list of each template and the end of the declaration it belongs to."""
        self.headers, self.template_names = [], set()
        for offset, word in enumerate(self.words):
            if word != "template" or self.word(offset + 1) != "<":
                continue
            end = self.angles_close(offset + 1)
            declared = end + 1
            self.headers.append((offset, end, self.end_of_declaration(declared)))
            while declared < len(self.words) and self.words[declared] not in "(){};=<":
                self.template_names.add(self.words[declared])
                declared += 1

    def angles_close(self, offset):
        """The offset of the ``>`` that closes the ``<`` at ``offset``."""
        depth = 0
        while offset < len(self.words):
            word = self.words[offset]
            if word in _CLOSING:
                offset = self.close(offset)
            elif word == "<":
                depth += 1
            elif word in (">", ">>", ">>>"):
                depth -= len(word)
                if depth <= 0:
                    return offset
            elif word == ";":
                break
            offset += 1
        return offset

    def _read_records(self) -> None:
        """Find the braces of records and enumerations, and the names of the program's types."""
        self.records, self.enumerations, self.types = {}, {}, set()
        for offset, word in enumerate(self.words):
            if word in _RECORDS or word == "enum":
                self._read_record(offset, word)
            elif word == "using" and self.word(offset + 2) == "=":
                self.types.add(self.word(offset + 1))
            elif word == "typedef":
                end = self.end_of_statement(offset)
                self.types.add(self.word(end - 2))
            elif word == "typename":
                self.types.add(self.word(offset + 1))

    def _read_record(self, offset, word) -> None:
        cursor = offset + 1
        scoped = word == "enum" and self.word(cursor) in ("class", "struct")
        cursor += scoped
        name, bases = "", []
        while cursor < len(self.words) and self.words[cursor] not in (
            "{",
            ";",
            ")",
            "=",
            ",",
            ">",
            "}",
        ):
            current = self.words[cursor]
            if current in ("(", "["):
                cursor = self.close(cursor)
            elif current == "<":
                cursor = self.angles_close(cursor)
            elif current == ":":
                name = name or ":"
            elif NAME.fullmatch(current) and current not in (
                "final",
                "alignas",
                "__attribute__",
                "__align__",
            ):
                if ":" in self.words[offset:cursor] and word != "enum":
                    bases.append(current)
                elif not name or self.word(cursor - 1) == "::":
                    name = current
            cursor += 1
        if self.word(offset - 1) not in ("<", ",", "enum"):
            self.types.add(name)
        if self.word(cursor) != "{":
            return
        if word != "enum":
            self.records[cursor] = name, bases
        elif self.word(offset - 1) != "enum":
            self.enumerations[cursor] = name, scoped

    @cached_property
    def record_names(self):
        return {name for name, _bases in self.records.values()}

    @cached_property
    def lambdas(self):
        """The offsets of each lambda, from its captures to its end."""
        return [
            (offset, self.end_of_lambda(offset))
            for offset, word in enumerate(self.words)
            if word == "[" and self.captures(offset) and self.word(offset + 1) != "["
        ]

    def is_scope(self, brace) -> bool:
        """Whether the bracket at ``brace`` opens a namespace, a record or an enumeration."""
        return (
            brace in self.scan.blocks
            or brace in self.records
            or brace in self.enumerations
        )

    def _read_qualified_names(self) -> None:
        """Note the namespace of each qualified name, and the bodies of members defined outside their namespace."""
        offsets = {index: offset for offset, index in enumerate(self.scan.significant)}
        self.qualified, self.definitions = {}, []
        for index, name, path in self.scan.qualified_names():
            offset = offsets[name]
            self.qualified[offset] = path
            if self.scan.namespace_scope[index] and self.word(offset + 1) == "(":
                self.definitions.append(
                    (offset + 1, self.end_behind_parameters(offset + 1), path)
                )

    # The ends of statements.

    def end_of_statement(self, offset):
        """The offset behind the statement at ``offset``."""
        word = self.word(offset)
        if word == "{":
            return self.close(offset) + 1
        if word in _CONTROL:
            condition = offset + 1 + (self.word(offset + 1) == "constexpr")
            end = self.end_of_statement(self.close(condition) + 1)
            return self.end_of_statement(end + 1) if self.word(end) == "else" else end
        if word == "do":
            offset = self.end_of_statement(offset + 1)
        while offset < len(self.words) and self.words[offset] not in (";", "}"):
            offset = (
                self.close(offset) + 1 if self.words[offset] in _CLOSING else offset + 1
            )
        return offset + 1

    def end_of_declaration(self, offset):
        """The offset behind the declaration at ``offset``: its ``;``, or the brace that closes its body."""
        while offset < len(self.words):
            word = self.words[offset]
            if word == ";":
                return offset + 1
            if word == "{":
                return self.close(offset) + 1
            if word == "(":
                following = self.close(offset) + 1
                if self.word(following) == ":" or self.word(following) == "{":
                    return self.end_behind_parameters(offset)
                offset = following
            else:
                offset += 1
        return offset

    def end_behind_parameters(self, offset):
        """The offset behind the function whose parameter list opens at ``offset``, or behind the list."""
        before = self.word(offset - 1)
        if before in _CONTROL or (
            before == "constexpr" and self.word(offset - 2) == "if"
        ):
            return self.end_of_statement(offset - 1 - (before == "constexpr"))
        end = offset = self.close(offset) + 1
        initializers = self.word(offset) == ":"
        while offset < len(self.words):
            word = self.words[offset]
            if word == "{" and not (
                initializers and NAME.fullmatch(self.words[offset - 1])
            ):
                return self.close(offset) + 1
            if word in _CLOSING:
                offset = self.close(offset)
            elif word in ";)]}=" or (word == "," and not initializers):
                return end
            offset += 1
        return end

    # Declarations.

    def declares(self, offset) -> bool:
        """Whether the name at ``offset`` is the one a declaration declares."""
        before = self.word(offset - 1)
        following = self.word(offset + 1)
        around = self.around[offset]
        if around in self.enumerations:
            return before in ("{", ",")
        if following not in _BEHIND_DECLARATOR or offset in self.qualified:
            return False
        if any(
            self.word(offset) in words for words in (_KEYWORDS, _NOT_TYPES, _ATTRIBUTES)
        ):
            # ``(unsigned int)x``
            return False
        if before in ("typename", "class", "using"):
            return following in ("=", ",", ">", ">>", ";", "{", ":")
        if before in _RECORDS or before == "enum":
            return following in ("{", ":", ";")
        if self.word(around if around is not None else -1) == "[":
            return self.binds(around) or (following == "=" and self.captures(around))
        if before in _POINTERS and self.word(offset - 2) == "(" and following == ")":
            # ``int (&t)[4]``, but not ``first(&t)[4]``.
            word = self.word(offset - 3)
            named = not NAME.fullmatch(word) or (
                word in self.types or word in _SCALARS or _VECTOR.fullmatch(word)
            )
            return bool(
                named
                and self.word(offset + 2) in ("(", "[")
                and self.ends_type(offset - 3)
            )
        return self.ends_type(offset - 1, following) or (
            before == "," and self.follows_declarator(offset)
        )

    def ends_type(self, offset, following="") -> bool:
        """Whether a type ends at ``offset``, in front of a declared name that ``following`` stands behind."""
        pointer = qualified = False
        if self.word(offset) == ")":
            attribute = self.opens.get(offset, 0) - 1
            if self.word(attribute) in _ATTRIBUTES:
                return self.ends_type(attribute - 1, following)
        while (
            self.word(offset) in _QUALIFIERS
            or self.word(offset) in _POINTERS
            or self.word(offset) == "."
        ):
            pointer = pointer or self.word(offset) in _POINTERS
            qualified = True
            offset -= 1
        word = self.word(offset)
        if word in _SCALARS:
            return True
        if word in (">", ">>"):
            return self.opens_arguments(offset)
        if word == ")":
            return self.word(self.opens.get(offset, 0) - 1) in (
                "decltype",
                "typeof",
                "__typeof__",
            )
        if word == "," and qualified:
            return self.follows_declarator(offset + 1)
        if not NAME.fullmatch(word) or word in _NOT_TYPES:
            return False
        if not pointer:
            return self.word(offset - 1) not in (".", "->")
        if word in self.types or _VECTOR.fullmatch(word):
            return True
        if following == "=":
            return True
        # ``a * b;`` declares ``b`` unless ``a`` is a variable.
        return self.word(offset - 1) in (";", "{", "}") and not any(
            self.declares(place) for place in self.offsets[word] if place < offset
        )

    def opens_arguments(self, offset) -> bool:
        """Whether the ``>`` at ``offset`` closes template arguments."""
        depth = 0
        while offset >= 0:
            word = self.word(offset)
            if word in (">", ">>", ">>>"):
                depth += len(word)
            elif word == "<":
                depth -= 1
                if depth <= 0:
                    return bool(NAME.fullmatch(self.word(offset - 1)))
            elif word in (";", "{", "}", "||", "?", "=") or (
                word == "&&" and self.word(offset + 1) not in ",>"
            ):
                return False
            offset -= 1
        return False

    def follows_declarator(self, offset) -> bool:
        """Whether the comma in front of the name at ``offset`` separates declarators, as in ``int a = 1, b;``."""
        around = self.around[offset]
        if (
            around is not None
            and self.word(around) != "{"
            and self.word(around - 1) != "for"
        ):
            return False
        start = offset - 1
        while start > (around if around is not None else -1) and self.words[
            start
        ] not in (";", "}"):
            start -= 1
            if self.words[start] == "}" and self.follows_initializer(start):
                start = self.before(start)
        for cursor in range(start + 1, offset - 1):
            if self.words[cursor] in ("=", "(", ","):
                return False
            if (
                NAME.fullmatch(self.words[cursor])
                and self.word(cursor + 1) in _BEHIND_DECLARATOR
                and self.ends_type(cursor - 1)
            ):
                return True
        return False

    def follows_initializer(self, offset) -> bool:
        return self.word(offset + 1) in (",", ")", ";")

    def binds(self, bracket) -> bool:
        """Whether the ``[`` at ``bracket`` opens the names of a structured binding."""
        before = bracket - 1
        while self.word(before) in ("&", "&&"):
            before -= 1
        return self.word(before) == "auto"

    def captures(self, bracket) -> bool:
        """Whether the ``[`` at ``bracket`` opens the captures of a lambda."""
        before = self.word(bracket - 1)
        return before not in (")", "]") and (
            not NAME.fullmatch(before) or before == "return"
        )

    def visibility(self, offset, start=None):
        """The offsets ``(first, last, namespace)`` in which the name declared at ``offset`` is visible.

        ``namespace`` is ``None`` for a name of a function or a record, and the path for a namespace member.
        """
        start = offset if start is None else start
        for first, last, end in self.headers:
            if first < offset < last:
                return start, end, None
        around = self.around[offset]
        if around is None or around in self.scan.blocks:
            return start, len(self.words), self.path(offset)
        if around in self.enumerations:
            if self.enumerations[around][1]:
                return around, self.close(around), None
            return self.visibility(around, start)
        if around in self.records:
            return around, self.close(around), None
        if self.word(around) == "[":
            if self.binds(around):
                return self.visibility(around, start)
            return self.close(around), self.end_of_lambda(around), None
        if self.word(around) == "(":
            if around == offset - 2 and self.word(offset - 1) in _POINTERS:
                # ``float (&a)[4]``
                return self.visibility(around, start)
            return start, self.end_behind_parameters(around), None
        return start, self.close(around), None

    def end_of_lambda(self, bracket):
        """The offset behind the lambda whose captures open at ``bracket``."""
        following = self.close(bracket) + 1
        if self.word(following) == "<":
            following = self.angles_close(following) + 1
        if self.word(following) == "(":
            return self.end_behind_parameters(following)
        return self.end_of_declaration(following)

    # Names.

    def is_member(self, offset) -> bool:
        """Whether an object or a namespace stands in front of the name at ``offset``."""
        before = self.word(offset - 1)
        return before in (".", "::") or (
            before == "->" and not self.is_trailing(offset)
        )

    def is_elaborated(self, offset) -> bool:
        """Whether the name at ``offset`` is the type in ``enum Mode m;``, which no variable ``Mode`` hides."""
        return self.names_type(offset) and not self.declares(offset)

    def names_type(self, offset) -> bool:
        """Whether the name at ``offset`` stands behind ``struct``, ``class``, ``union`` or ``enum``."""
        return self.word(offset - 1) in _RECORDS or self.word(offset - 1) == "enum"

    def is_trailing(self, offset) -> bool:
        """Whether the name at ``offset`` is the type behind ``auto f(int x) ->``."""
        cursor = offset - 2
        while self.word(cursor) in ("const", "noexcept", "mutable"):
            cursor -= 1
        before = self.opens.get(cursor, 0) - 1
        if self.word(before) == "]":
            return self.captures(self.opens.get(before, 0))
        return self.word(before - 1) == "auto"

    def declares_global(self, name) -> bool:
        """Whether the program declares ``name`` in the global namespace."""
        return GLOBAL_NAMESPACE in self.namespaces_of(name)

    def is_namespace_member(self, name) -> bool:
        """Whether a namespace of the program, or the global one, declares ``name``."""
        return bool(self.namespaces_of(name))

    def namespaces_of(self, name) -> set:
        """The namespaces that declare ``name``."""
        return {
            self.visibility(offset)[2]
            for offset in self.offsets.get(name, ())
            if self.at_namespace_scope(offset) and self.declares(offset)
        } - {None}

    def at_namespace_scope(self, offset):
        around = self.outside_enumerations(offset)
        return around is None or around in self.scan.blocks

    def outside_enumerations(self, offset):
        """The bracket around ``offset`` that is not an unscoped enumeration's, whose members belong to its scope."""
        around = self.around[offset]
        while around in self.enumerations and not self.enumerations[around][1]:
            around = self.around[around]
        return around

    def in_record(self, offset):
        return self.around[offset] in self.records

    def local_ranges(self, name):
        """The ranges ``(first, last, owner)`` in which ``name`` is a name of a function or record.

        ``owner`` is the namespace that a ``using`` declaration takes the name from, or ``None``.
        """
        ranges = []
        members = {}
        for offset in self.offsets[name]:
            if self.is_member(offset) or not self.declares(offset):
                continue
            start, end, path = self.visibility(offset)
            if path is None:
                ranges.append((start, end, None))
                around = self.outside_enumerations(offset)
                if around in self.records:
                    members[self.records[around][0]] = True
        for brace, (record, bases) in sorted(self.records.items()):
            if any(base in members for base in bases):
                members[record] = True
                ranges.append((brace, self.close(brace), None))
        ranges += [
            (start, end, None)
            for start, end, owners in (self.member_definitions if members else ())
            if not owners.isdisjoint(members)
        ]
        return ranges

    def keeps_names(self, offset) -> bool:
        """Whether a scope of members or template parameters starts at ``offset``, which :func:`separated_locals` leaves."""
        return (
            offset in self.records
            or any(first < offset < last for first, last, _end in self.headers)
            or any(offset == start for start, _end, _owners in self.member_definitions)
        )

    @cached_property
    def member_definitions(self):
        """``(first, last, structures)`` for each function such as ``int A::B::f() { ... }``."""
        found = []
        for offset, word in enumerate(self.words):
            if (
                self.word(offset - 1) != "::"
                or self.word(offset + 1) != "("
                or not NAME.fullmatch(word)
                or not self.at_namespace_scope(offset)
            ):
                continue
            owners, start = set(), offset - 1
            while self.word(start) == "::":
                start -= 1
                if self.word(start) == ">":
                    end = start
                    while start > 0 and (
                        self.word(start) != "<" or self.angles_close(start) != end
                    ):
                        start -= 1
                    start -= 1
                owners.add(self.word(start))
                start -= 1
            if not owners.isdisjoint(self.record_names):
                found.append(
                    (offset + 1, self.end_behind_parameters(offset + 1), owners)
                )
        return found

    def unused(self, name):
        """``name``, or a longer one that the file does not have; no later call returns it again."""
        while name in self.offsets:
            name += "_"
        self.offsets[name] = []
        return name

    def numbered(self, name):
        """``name`` with the first number behind it that makes a name the file does not have."""
        number = 1
        while f"{name}_{number}" in self.offsets:
            number += 1
        return self.unused(f"{name}_{number}")

    def is_single(self, name) -> bool:
        """Whether the file declares ``name`` once at most."""
        return sum(map(self.declares, self.offsets.get(name, ()))) < 2

    def is_enumerator(self, name) -> bool:
        """Whether an enumeration declares ``name``."""
        return any(
            self.around[offset] in self.enumerations and self.declares(offset)
            for offset in self.offsets[name]
        )
