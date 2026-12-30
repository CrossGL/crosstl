"""The names that the structures of a CUDA or HIP program hide from the program around them.

``O::M`` in a structure with a member ``M`` names the constant of the namespace, and ``M`` alone names the member
([basic.lookup.qual], [basic.scope.hiding]). :class:`HiddenNames` tells, for a place in the source, whether a member of
a structure around it hides a name. This holds in the structure, in the member functions that the program defines
outside of it, and for the members that it has from its bases.
"""

from __future__ import annotations

__all__ = ["HiddenNames", "NamespaceFunction", "NamespaceValue"]

_RECORDS = frozenset({"struct", "class", "union"})
# What follows the name in the declaration of a member.
_AFTER_MEMBER = frozenset({"=", ";", ",", "[", ":", "(", "{"})
# What follows the name in the declaration of a template.
_AFTER_DECLARED = frozenset({"(", "=", ";", ":", "{"})
# These declare types and friends, which hide no value.
_NO_MEMBERS = frozenset({"typedef", "using", "friend", "template"})


class NamespaceFunction(str):
    """The name in a call such as ``calc::fminf(x, y)``, where a member of the structure around it hides ``fminf``.

    It is no call of the member function. ``::fminf`` could not tell this, because that is the one of the library.
    """

    __slots__ = ()

    def __str__(self):
        return self


class NamespaceValue(str):
    """The name before the ``<`` in ``calc::M < n``, which compares it, since the namespace has no such template."""

    __slots__ = ()

    def __str__(self):
        return self


class _Record:
    def __init__(self, name, bases, outer):
        self.name, self.bases, self.outer = name, bases, outer
        # The names of all members, and of those that are functions, which no value is mixed up with.
        self.members, self.functions = set(), set()


class HiddenNames:
    """Read from the ``names`` (the tokens that are identifiers, as flags) and ``texts`` of all tokens."""

    def __init__(self, names, texts):
        self.names, self.texts = names, texts
        self.records = {}
        # The records around each token, and the names of those whose member is defined there.
        self.around, self.owners = [], []
        self.heads, self.head_tokens = {}, set()
        # Where the statement or the member that each token is in starts.
        self.starts = []
        self.scan()

    def hides(self, index, name):
        """The structure that has the member that ``name``, written at the token ``index``, names, or ``None``."""
        found = list(self.around[index])
        for owner in self.owners[index]:
            found += self.records.get(owner, ())
        seen = set()
        while found:
            record = found.pop()
            if id(record) in seen:
                continue
            seen.add(id(record))
            if name in record.members:
                return record
            for base in record.bases:
                found += self.records.get(base, ())
        return None

    def calls(self, index, is_template):
        """Whether the name at the token ``index`` is called, as in ``f(x)`` and, with a template, ``f<int>(x)``."""
        if self.text(index + 1) != "<":
            return self.text(index + 1) == "("
        if not is_template:
            # ``cfg::M < a && b > (c)`` compares a constant.
            return False
        end = self.closing_angle(index + 1)
        return end > index + 1 and self.text(end + 1) == "("

    def declares_type(self, index):
        """Whether ``index`` is the name in a declaration such as ``struct T {``, ``using T = int;`` or ``typedef int T;``."""
        if self.text(index - 1) in (*_RECORDS, "enum", "using"):
            return self.text(index + 1) in ("{", ":", ";", "=")
        start = self.starts[index]
        return self.text(start) == "typedef" and self.text(index + 1) == ";"

    def declares_template(self, index):
        """Whether ``index`` is the name in a declaration such as ``template <class T> T f(T x);``."""
        if self.text(index + 1) not in _AFTER_DECLARED:
            return False
        start = self.starts[index]
        if self.text(start) != "template" or self.text(index - 1) == "::":
            return False
        # ``template <class T> constexpr int n = f(1);`` declares another name.
        header = self.closing_angle(start + 1)
        return start + 1 < header < index and "=" not in self.texts[header:index]

    def text(self, index):
        return self.texts[index] if 0 <= index < len(self.texts) else ""

    def scan(self):
        # What each open brace belongs to: a record, "enum", "scoped", "namespace" or "block"; and the open parentheses.
        stack, depths = [], [0]
        records, owners = (), ()
        statement = start = 0
        for index, text in enumerate(self.texts):
            self.starts.append(start)
            if text in (";", "{", "}"):
                start = index + 1
            outside = all(item == "namespace" for item in stack)
            if outside and not owners and not depths[-1]:
                owners = self.owners_of(index)
            self.around.append(records)
            self.owners.append(owners)
            if text in _RECORDS or text in ("enum", "namespace"):
                self.read_head(index, text)
            if text == "{":
                stack.append(self.opened(index, stack))
                depths.append(0)
                if isinstance(stack[-1], _Record):
                    records = (*records, stack[-1])
            elif text == "}" and stack:
                depths.pop()
                if isinstance(stack.pop(), _Record):
                    records = records[:-1]
            elif text == "(":
                depths[-1] += 1
            elif text == ")":
                depths[-1] = max(depths[-1] - 1, 0)
            if text in ("{", "}", ";") and not depths[-1]:
                statement = index + 1
                if all(item == "namespace" for item in stack):
                    owners = ()
            elif self.names[index] and stack and not depths[-1]:
                self.declare(index, stack, records, statement)

    def declare(self, index, stack, records, statement):
        """Note the member or the enumerator that the name at ``index`` declares."""
        if stack[-1] == "enum":
            declares = len(stack) > 1 and stack[-2] is (records or (None,))[-1]
            declares = declares and self.text(index - 1) in ("{", ",")
        else:
            declares = (
                isinstance(stack[-1], _Record)
                and index not in self.head_tokens
                and self.text(index + 1) in _AFTER_MEMBER
                and self.text(index - 1) != "::"
                and self.text(statement) not in _NO_MEMBERS
            )
        if declares:
            record = records[-1]
            record.members.add(self.texts[index])
            if stack[-1] is record and self.text(index + 1) == "(":
                record.functions.add(self.texts[index])
            while record.name is None and record.outer is not None:
                # The members of an anonymous one are those of the structure around it.
                record = record.outer
                record.members.add(self.texts[index])

    def opened(self, index, stack):
        if index not in self.heads:
            # ``extern "C" {`` is no scope.
            linkage = self.text(index - 2) == "extern"
            return "namespace" if linkage else "block"
        kind, name, bases = self.heads[index]
        if kind not in _RECORDS:
            return kind
        outer = next(
            (item for item in reversed(stack) if isinstance(item, _Record)), None
        )
        record = _Record(name, bases, outer)
        self.records.setdefault(name, []).append(record)
        return record

    def read_head(self, index, kind):
        """Note what the brace after the ``struct``, ``enum`` or ``namespace`` at ``index`` opens."""
        if kind in _RECORDS and self.text(index - 1) == "enum":
            return
        if kind == "enum" and self.text(index + 1) in _RECORDS:
            kind = "scoped"
        name, bases, depth, in_bases = None, [], 0, False
        end = index + 1
        while end < len(self.texts):
            text = self.texts[end]
            if text == "(":
                depth += 1
            elif text == ")":
                depth -= 1
            if depth < 0 or text in (";", "=", "}"):
                return
            if text == "{":
                break
            if not depth:
                if text == ":":
                    in_bases = True
                elif self.names[end] and text != "final" and self.text(end + 1) != "(":
                    if in_bases:
                        bases.append(text)
                    elif self.text(end - 1) not in ("<", ","):
                        name = text
            end += 1
        else:
            return
        self.heads[end] = (kind, name, bases)
        self.head_tokens.update(range(index, end))

    def owners_of(self, index):
        """The structures in ``A::B::f(``, the name of a member that is defined outside of them, or ``()``."""
        if not self.names[index] or self.text(index - 1) == "::":
            return ()
        owners, end = [], index
        while self.text(end) and end < len(self.texts) and self.names[end]:
            name = self.texts[end]
            end += 1
            if self.text(end) == "<":
                end = self.closing_angle(end) + 1
            if self.text(end) != "::":
                break
            owners.append(name)
            end += 1
            if self.text(end) in ("operator", "~"):
                return tuple(owners)
        return tuple(owners) if self.text(end) in ("(", "=", "{") else ()

    def closing_angle(self, index):
        depth = 0
        for end in range(index, len(self.texts)):
            text = self.texts[end]
            if text in (";", "{", "}"):
                break
            depth += {"<": 1, ">": -1, ">>": -2}.get(text, 0)
            if depth <= 0:
                return end
        return index
