"""Tells ``(N) - 1``, a difference, from ``(T) -1``, a cast, in CUDA and HIP programs ([expr.cast]).

The two have the same tokens. What decides is whether the name is one of a value or of a type where it stands, so
:class:`Declarations` reads the scopes of a program from its tokens before the parser asks.
"""

from __future__ import annotations

import re

__all__ = ["Declarations", "ends_expression"]

# The tokens that ``(S<1, 2>::N) - 1`` may take up to the operator.
_MAX_TOKENS = 40

_NAME = re.compile(r"[A-Za-z_]\w*")
_STRUCTURES = frozenset({"struct", "class", "union"})
_TYPE_WORDS = _STRUCTURES | {"enum", "typename", "using"}
# Words before a name that do not make it a declared one.
_OTHER_WORDS = _TYPE_WORDS | {
    *("return", "case", "goto", "else", "do", "new", "delete", "throw", "sizeof"),
    *("alignof", "operator", "namespace", "public", "private", "protected"),
    *("virtual", "template", "typedef", "friend", "explicit", "not", "and", "or"),
}
_AFTER_NAME = frozenset({"=", ";", ",", "[", "(", "{", ")", ":", ">"})
_AFTER_COMMA = frozenset({"=", ";", ",", "[", "(", "{", ":"})
# What may stand between the parameters of a function and its body.
_BEFORE_BODY = frozenset(
    {")", "const", "volatile", "override", "final", "noexcept", "mutable", "else"}
) | {"do", "try", ";", "}", "{", ":", "&", "&&", '"C"', "extern"}
_AFTER_PARAMETERS = (_BEFORE_BODY | {"->", "__attribute__"}) - {
    ")",
    ";",
    "}",
    "&",
    "&&",
}
# What a declaration can have between its type and its name, and the words that take parentheses in a type.
_POINTERS = frozenset({"*", "&", "&&", "const", "volatile", "__restrict__", "restrict"})
_IN_TYPE = frozenset({"decltype", "typeof", "__typeof__", "alignas", "__attribute__"})
_NOT_NAMED = frozenset({")", "=", "const", "override", "noexcept"})
_STATEMENTS = frozenset({"for", "if", "while", "switch"})
# The words before the ``[`` of a lambda expression, and what comes after a lambda that is part of an expression.
_BEFORE_LAMBDA = frozenset({"return", "else", "do", "case", "throw", "co_return"})
_AFTER_LAMBDA = frozenset(
    "( ) ] , ; . -> ? : + - * / % < > <= >= == != && || | ^ << >>".split()
)
# The words before the name of a base.
_BEFORE_BASE = frozenset({"public", "private", "protected", "virtual", "typename"})
# The number of aliases and bases that a name may lead through.
_MAX_DEPTH = 8
# From this number on the namespaces that a scope uses are indexed.
_MANY = 8
_CAPTURED = frozenset({"=", "{", "("})
# Between a value and what follows it, and before the operand of a cast.
_BOTH = frozenset({"*", "&", "+", "-", "(", "[", "++", "--"})
# What comes after an expression, but not before the operand of a cast.
_ENDS = frozenset(
    ") ] } , ; : ? . -> / % < > <= >= == != << >> | ^ && || = += -= *= /= %= &= |= ^= <<= >>=".split()
)


def ends_expression(text):
    """Whether the token ``text`` cannot start the operand of a cast."""
    return text in _ENDS


class _Scope:
    """A block, a structure, a namespace, or the parentheses of a declaration and what belongs to them."""

    def __init__(self, kind, parent, name=""):
        self.kind, self.parent, self.name = kind, parent, name
        # The scope that goes on after this one. The ``b`` in ``namespace a::b {`` is in ``a``, which ends with it.
        self.after = parent
        # For each name whether it is a value, with the place of the declaration.
        self.names = {}
        # The structures and namespaces in this one by name, and the paths of what aliases stand for.
        self.inner, self.aliases = {}, {}
        # The place and the path of ``using a::b;`` for each name, and the place and the scope of each namespace of a
        # ``using namespace a;``.
        self.used_names, self.used = {}, {}
        self.is_inline = False
        self.bases = []
        # The path in front of the name of a function that is defined here, ``["S"]`` for ``int S::f(int x) {``.
        self.owner = []
        # Whether the statement here has declared a name, so that a comma may start another declarator.
        self.declaring = False
        # The word before the parentheses of a loop or condition, which can declare variables, or ``do``.
        self.statement = ""
        # Whether the ``else`` of this ``if`` has begun.
        self.has_else = False

    @property
    def of_statement(self):
        return self.statement in _STATEMENTS

    @property
    def holder(self):
        """The scope that a declaration here belongs to."""
        scope = self
        while scope.kind in ("closed", "template"):
            scope = scope.parent
        return scope

    def share(self, other):
        """Have the names of ``other``, another part of the same namespace or one whose names are visible there."""
        self.names, self.inner, self.aliases = other.names, other.inner, other.aliases
        self.used_names, self.used = other.used_names, other.used

    def is_in(self, other):
        """Whether this scope is ``other``, another part of it, or in one of these."""
        scope = self
        while scope is not None and scope.names is not other.names:
            scope = scope.parent
        return scope is not None

    def use(self, scope, place):
        """Show the names of the namespace ``scope`` from ``place`` on."""
        self.used.setdefault(id(scope.names), (place, scope))

    def visible(self, place=None, inline=False):
        """This scope and the namespaces whose names it shows at ``place``, each once, or the ``inline`` ones of them."""
        found, seen = [self], {id(self)}
        for scope in found:
            for at, item in scope.used.values():
                shown = item.is_inline if inline else place is None or at < place
                if shown and id(item) not in seen:
                    seen.add(id(item))
                    found.append(item)
        return found

    def declare(self, name, place, is_value):
        self.names.setdefault(name, []).append((place, is_value))

    def find(self, name, place=None):
        """Whether ``name`` is a value here, seen from ``place``, or ``None`` when it is not declared."""
        # The members of a structure are known in all of its functions ([class.mem]).
        found = [
            is_value
            for at, is_value in self.names.get(name, ())
            if place is None or at < place or self.kind == "structure"
        ]
        # A variable hides a structure with its name ([basic.scope.hiding]p2).
        return any(found) if found else None


class Declarations:
    """What the names in a program with the tokens ``words`` stand for.

    ``references`` gives the namespace of each name whose qualifier the parser has dropped, by the index of its token.
    """

    def __init__(self, words, references=None):
        self.words = words
        self.references = references or {}
        self.root = self.scope = _Scope("namespace", None)
        # The scope of each parenthesis that may hold only a name.
        self.scopes = {}
        # For the scopes that use many namespaces, those that show each name, once all names are read.
        self.shown = None
        self.read()
        self.shown = {}

    def is_value(self, index):
        """Whether the ``N`` in ``(N) - 1``, at the parenthesis ``index``, is a value, or ``None`` when that is not told."""
        path = self.path(index)
        if path is None:
            return None
        return self.lookup(path, self.scopes.get(index, self.root), index)

    def is_callee(self, start, index):
        """Whether the name from ``start`` to the parenthesis at ``index`` is a value there, or ``None``."""
        path = self.read_path(start)
        return (
            self.lookup(path, self.scopes.get(index, self.root), index)
            if path
            else None
        )

    def path(self, index):
        """``["S", "N"]`` for ``(S::N)`` or ``(S<2>::N)`` before a token that can come after a value and before the operand
        of a cast, or for ``(S::N[``, else ``None``. A leading ``::`` gives an empty first name.
        """
        words, path, depth, inner = self.words, [], 0, 0
        for at in range(index + 1, min(index + _MAX_TOKENS, len(words))):
            word = words[at]
            if depth and (inner or word == "("):
                # ``S<(a > b)>::N``: a ``>`` in there closes nothing.
                inner += (word == "(") - (word == ")")
                continue
            if depth == 0 and word == ")":
                after = words[at + 1] if at + 1 < len(words) else ""
                return path if path and path[-1] and after in _BOTH else None
            if depth == 0 and word == "[" and path and path[-1]:
                # ``(N[1])`` is an element when ``N`` is a value.
                return path
            if word in ("<", ">", ">>"):
                depth += {"<": 1, ">": -1, ">>": -2}[word]
            elif depth:
                if word in (")", ";", "{"):
                    return None
            elif word == "::":
                path = path or [""]
            elif _NAME.fullmatch(word) and (not path or words[at - 1] == "::"):
                path = [*(self.qualifier(at) or path), word]
            else:
                return None
        return None

    def qualifier(self, index):
        """``["", "a", "b"]`` for the name at ``index`` that was ``a::b::N`` in the source, else ``[]``."""
        namespace = self.references.get(index)
        return ["", *namespace.split("::")] if namespace else []

    def lookup(self, path, scope, place):
        """Whether the last name of ``path`` is a value in ``scope`` at ``place``, or ``None`` when it is not declared."""
        name = path[-1]
        if len(path) == 1:
            used = []
            while scope is not None:
                found = self.member(scope, name, place, using=False)
                if found is None and scope.owner:
                    # The names of the structure or namespace that has the function, and of those around it.
                    owners = self.reach(scope.owner, scope.parent)
                    found = _first(self.lookup(path, item, place) for item in owners)
                used += self.showing(scope, name)
                if found is None and used and scope.kind == "namespace":
                    # ``using namespace a;`` shows the names in the first namespace around it and ``a``
                    # ([namespace.udir]).
                    found = _first(
                        self.member(item, name, place)
                        for at, item in used
                        if at < place and item.is_in(scope)
                    )
                if found is not None:
                    return found
                scope = scope.parent
            return None
        owner = path[0]
        if (
            owner
            and self.lookup([owner], scope, place) is False
            and self.is_parameter(owner, scope)
        ):
            # A name in a template parameter is a value without ``typename`` ([temp.res]).
            return True
        return _first(
            self.member(item, name, place) for item in self.reach(path[:-1], scope)
        )

    def showing(self, scope, name):
        """The places and scopes of the namespaces that ``scope`` uses, without some that do not show ``name``."""
        if self.shown is None or len(scope.used) < _MANY:
            return scope.used.values()
        if id(scope.used) not in self.shown:
            by_name = self.shown[id(scope.used)] = {}
            for at, item in scope.used.values():
                shown = item.visible()
                for known in {n for i in shown for n in (*i.names, *i.used_names)}:
                    by_name.setdefault(known, []).append((at, item))
        return self.shown[id(scope.used)].get(name, ())

    def member(self, scope, name, place, seen=(), using=True):
        """Whether ``name`` is a value in ``scope``, its bases and what it uses, or ``None``."""
        pending, seen = [scope], set(seen)
        while pending:
            scope = pending.pop()
            if id(scope) in seen:
                continue
            seen.add(id(scope))
            # What a block uses is looked up in a namespace around it.
            shown = [scope]
            if using and scope.kind == "namespace":
                shown = scope.visible(place)
            for item in shown:
                found = item.find(name, place)
                at, path = item.used_names.get(name, (None, None))
                if found is None and path and (place is None or at < place):
                    found = _first(
                        self.member(owner, path[-1], place, seen)
                        for owner in self.reach(path[:-1], item)
                    )
                if found is not None:
                    return found
            if scope.bases:
                bases = [
                    item
                    for base in scope.bases
                    for item in self.reach(base, scope.parent)
                ]
                pending += reversed(bases)
        return None

    def is_parameter(self, name, scope):
        """Whether ``name`` is the parameter of a template around ``scope``."""
        while scope is not None:
            if name in scope.names:
                return scope.kind == "template"
            scope = scope.parent
        return False

    def reach(self, path, scope, depth=0):
        """The structures and namespaces that ``path`` names in ``scope``. An empty first name is the program."""
        scopes = []
        if path[0] == "":
            scopes = [self.root]
        while scope is not None and not scopes:
            scopes = self.inside(scope, path[0], depth)
            if not scopes and scope.owner:
                scopes = [
                    found
                    for item in self.reach(scope.owner, scope.parent, depth)
                    for found in self.reach(path[:1], item, depth)
                ]
            scope = scope.parent
        for part in path[1:]:
            scopes = [
                item for outer in scopes for item in self.inside(outer, part, depth)
            ]
        return scopes

    def inside(self, scope, name, depth):
        """The structures and namespaces with the ``name`` in ``scope``, its bases and what it uses."""
        found = []
        for item in scope.visible():
            found += item.inner.get(name, ())
            target = item.aliases.get(name) or item.used_names.get(name, (0, None))[1]
            if name not in item.inner and target is not None and depth < _MAX_DEPTH:
                found += self.reach(target, item, depth + 1)
        if found:
            return found
        for base in scope.bases if depth < _MAX_DEPTH else ():
            for item in self.reach(base, scope.parent, depth + 1):
                found = self.inside(item, name, depth + 1)
                if found:
                    return found
        return []

    # Reading the tokens

    @staticmethod
    def namespace_in(outer, name, parent):
        """The scope of a block of the namespace ``name`` in ``outer``, or in an inline namespace in it."""
        known = outer.inner.get(name)
        if known is None and name:
            for scope in outer.visible(inline=True):
                if name in scope.inner:
                    known, parent = scope.inner[name], scope
                    break
        block = _Scope("namespace", parent, name)
        if known:
            block.share(known[0])
        else:
            outer.inner[name] = [block]
        return block

    def declare(self, name, place, is_value, scope=None):
        (scope or self.scope.holder).declare(name, place, is_value)

    def read(self):
        words, count = self.words, len(self.words)
        # Where the statement has a ``struct``, and whether it has a ``->``.
        self.keyword, self.arrow = None, False
        # The places of names that are read already.
        self.done = set()
        # The names that a lambda declares in its captures, by the place of the ``]``.
        self.captures = {}
        self.lambdas = set()
        index = 0
        while index < count:
            word = words[index]
            if word == "(":
                self.scopes[index] = self.scope
                self.scope = _Scope("open", self.scope)
                before = index - 1
                if words[before] == "constexpr" and words[before - 1] == "if":
                    before -= 1
                if index and words[before] in _STATEMENTS:
                    self.scope.statement = words[before]
                else:
                    self.scope.owner = self.function_owner(index)
            elif word == ")":
                self.close_parenthesis(index)
            elif word == "{":
                self.open_brace(index)
            elif word == "}":
                self.close_brace(index)
            elif word == ";":
                if self.scope.holder.kind == "open":
                    self.scope.holder.declaring = False
                elif not self.goes_on(index + 1):
                    self.end_declaration()
            elif word == "do":
                self.scope = _Scope("closed", self.scope)
                self.scope.statement = word
            elif word == "[" and self.is_lambda(index):
                self.read_captures(index)
            elif index in self.captures:
                self.scope = _Scope("closed", self.scope)
                for at in self.captures[index]:
                    self.declare(words[at], at, True, self.scope)
            elif word == "->":
                self.arrow = True
            elif word == "template" and words[index + 1 : index + 2] == ["<"]:
                index = self.read_parameters(index + 1)
                continue
            elif word == "typedef":
                self.read_typedef(index)
            elif word == "using" and words[index + 1 : index + 2] == ["namespace"]:
                self.read_directive(index)
                index += 2
                continue
            elif word == "using" and words[index + 2 : index + 3] == ["="]:
                self.declare(words[index + 1], index + 1, False)
                self.add_alias(words[index + 1], index + 3)
            elif word == "using" and "::" in words[index + 1 : index + 3]:
                path = self.read_path(index + 1)
                if len(path) > 1:
                    self.scope.holder.used_names[path[-1]] = (index, path)
                index += 2
                continue
            elif word == "namespace" and words[index + 2 : index + 3] == ["="]:
                self.add_alias(words[index + 1], index + 3)
            elif word in _STRUCTURES or word in ("enum", "namespace"):
                if self.keyword is None and self.scope.holder.kind != "open":
                    self.keyword = index
            elif word == "[" and index and words[index - 1] in ("auto", "&", "&&"):
                self.read_bindings(index)
            elif _NAME.fullmatch(word) and index not in self.done:
                self.read_name(index)
            index += 1

    def read_path(self, index):
        """``["a", "b"]`` for the ``a::b`` or ``a<c>::b`` at ``index``, with an empty first name for ``::a``."""
        words, path = self.words, []
        while index < len(words):
            if words[index] == "::":
                path = path or [""]
            elif _NAME.fullmatch(words[index]) and (
                not path or words[index - 1] == "::"
            ):
                path = [*(self.qualifier(index) or path), words[index]]
            elif words[index] == "<" and path:
                index = _closing_angle(words, index)
                if words[index + 1 : index + 2] != ["::"]:
                    break
            else:
                break
            index += 1
        return path

    def read_directive(self, index):
        """Note the namespace of the ``using namespace a::b;`` at ``index``."""
        path, holder = self.read_path(index + 2), self.scope.holder
        for scope in self.reach(path, holder) if path else ():
            holder.use(scope, index)

    def add_alias(self, name, index):
        """Note what the alias ``name`` stands for, whose type or namespace is at ``index``."""
        while self.words[index : index + 1] in (["typename"], ["struct"], ["const"]):
            index += 1
        path = self.read_path(index)
        if path and path != [name]:
            self.scope.holder.aliases[name] = path

    def function_owner(self, index):
        """``["R", "S"]`` for the parentheses at ``index`` in the declaration ``int R::S<T>::f(int x)``."""
        around = self.scope.parent.holder
        declared = around.names.get(self.words[index - 1], [(None, True)])[-1][0]
        if around.kind != "namespace" or (around.declaring and declared != index - 1):
            # The arguments of the call ``S::f(x)`` belong to the caller, also in ``int n = S::f(x);``.
            return []
        words, at = self.words, index - 1
        for back in range(1, 4):
            if index >= back and words[index - back] == "operator":
                at = index - back
        path = []
        while at > 1 and words[at - 1] == "::":
            at -= 2
            if words[at] in (">", ">>"):
                at = _opening_angle(words, at)
            if at < 0 or not _NAME.fullmatch(words[at]):
                break
            path.insert(0, words[at])
        # The parser has dropped the namespace in ``int n::S::f(int x)``, whose first name is at ``at`` now.
        return [*self.qualifier(at), *path]

    def goes_on(self, index):
        """Whether the ``else`` or ``while`` at ``index`` belongs to a statement that has not ended.

        ``if (int n = 5; n < 1) f(); else g(n);`` declares ``n`` for both branches ([stmt.if]).
        """
        word, scope = (self.words[index] if index < len(self.words) else ""), self.scope
        while scope is not None and scope.kind in ("closed", "template"):
            if word == "else" and scope.statement == "if" and not scope.has_else:
                scope.has_else = True
                self.scope = scope
                break
            if word == "while" and scope.statement == "do":
                self.scope = scope.parent
                break
            scope = scope.parent
        else:
            return False
        self.scope.holder.declaring = False
        self.keyword, self.arrow = None, False
        return True

    def is_lambda(self, index):
        before = self.words[index - 1] if index else ";"
        if self.words[index + 1 : index + 2] == ["["] or before == "[":
            return False
        if before in ("auto", "&", "&&"):
            # ``auto [x, y] = pair;``
            return self.words[_closing(self.words, index) :][:1] not in (["="], [":"])
        if _NAME.fullmatch(before):
            return before in _BEFORE_LAMBDA
        return before not in (")", "]", ">", ">>")

    def read_captures(self, index):
        """Note the names in ``[n = 5, &m = k]``, which are declared from the ``]`` on ([expr.prim.lambda.capture])."""
        words, end = self.words, _closing(self.words, index) - 1
        names, at = [], index + 1
        while at < end:
            while words[at] in ("&", "..."):
                at += 1
            if _NAME.fullmatch(words[at]) and words[at + 1] in _CAPTURED:
                names.append(at)
            while at < end and words[at] != ",":
                at = _closing(words, at) if words[at] in ("(", "{", "[") else at + 1
            at += 1
        self.lambdas.add(end)
        if names:
            self.captures[end] = names
            self.done.update(names)

    def read_bindings(self, index):
        """The names of ``auto [x, y] = pair;``."""
        end = _closing(self.words, index)
        if self.words[end : end + 1] in (["="], [":"], ["{"], ["("]):
            for at in range(index + 1, end - 1):
                if _NAME.fullmatch(self.words[at]):
                    self.declare(self.words[at], at, True)

    def read_name(self, index):
        words, word = self.words, self.words[index]
        before = words[index - 1] if index else ";"
        after = words[index + 1] if index + 1 < len(words) else ""
        if self.scope.kind.startswith("enumeration"):
            if before in ("{", ","):
                self.declare(word, index, True, self.scope)
                if self.scope.kind == "enumeration":
                    self.declare(word, index, True, self.scope.parent.holder)
            return
        if before in _TYPE_WORDS:
            if before != "using" and after != "::":
                self.declare(word, index, False)
            return
        if after not in _AFTER_NAME or word in _OTHER_WORDS:
            return
        if after == "(" and self.is_constructor(word):
            return
        if before in ("*", "&", "&&", ">"):
            named = after not in ("(", "{") or self.follows_type(index)
        elif before == ")":
            # ``decltype(a) N = 5;`` declares it, and ``if (c) N = 5;`` writes a value.
            named = after in ("=", ";", ",", "[") or (
                after in ("(", "{") and self.follows_type(index)
            )
        elif before == "const":
            named = after not in (")", ",", ">")
        elif before == "...":
            named = words[index - 2] not in _TYPE_WORDS
        elif before == ",":
            holder = self.scope.holder
            named = (
                holder.declaring
                and (holder.kind != "open" or holder.of_statement)
                and after in _AFTER_COMMA
            )
        else:
            named = _NAME.fullmatch(before) and before not in _OTHER_WORDS
        if named:
            self.declare(word, index, True)
            self.scope.holder.declaring = True

    def follows_type(self, index):
        """Whether the name at ``index`` in ``int& N(v)`` comes after a type, unlike the one in ``a & N(v)``."""
        words, at = self.words, index - 1
        while at >= 0 and words[at] in _POINTERS:
            at -= 1
        holder = self.scope.holder
        if at >= 0 and words[at] == "," and at < index - 1:
            return holder.declaring and (holder.kind != "open" or holder.of_statement)
        path, plain = [], True
        while at >= 0:
            word = words[at]
            if word == ")":
                at = _opening(words, at) - 1
                if at < 0 or words[at] not in _IN_TYPE:
                    return False
                plain = False
            elif word in (">", ">>"):
                at = _opening_angle(words, at)
                if at < 1:
                    return False
                plain = False
                continue
            elif word in ("typename", "struct", "class", "union", "enum"):
                plain = False
            elif _NAME.fullmatch(word):
                if word in _OTHER_WORDS:
                    return False
                if at + 1 < index and words[at + 1] == "::" or not path:
                    path = [*self.qualifier(at), word, *path]
            elif word != "::":
                break
            at -= 1
        if at >= 0 and words[at] not in ("{", "}", ";", ":"):
            if words[at] != "(" or not holder.of_statement:
                return False
        if not path and plain:
            return False
        # ``c ? x : a & N(v)`` has the value ``a`` there.
        return not plain or self.lookup(path, self.scope, index) is not True

    def is_constructor(self, word):
        scope = self.scope.holder
        return scope.kind == "structure" and scope.name == word

    def close_parenthesis(self, index):
        while self.scope.kind == "closed":
            self.scope = self.scope.parent
        if self.scope.kind != "open":
            return
        after = self.words[index + 1 : index + 2]
        if self.scope.of_statement or (
            (self.scope.names or self.scope.owner)
            and after
            and after[0] in _AFTER_PARAMETERS
        ):
            # The body of a function or loop sees them too.
            self.scope.kind = "closed"
        else:
            self.scope = self.scope.parent

    def end_declaration(self):
        self.scope = self.scope.holder
        self.scope.declaring = False
        self.keyword, self.arrow = None, False

    def open_brace(self, index):
        words = self.words
        before = words[index - 1] if index else ";"
        if self.keyword is not None and before not in _NOT_NAMED:
            self.open_named(index)
        elif before == '"C"':
            outer = self.scope.holder
            self.scope = _Scope("namespace", self.scope)
            self.scope.share(outer)
        elif before in _BEFORE_BODY or self.arrow or index - 1 in self.lambdas:
            self.scope = _Scope("block", self.scope)
        else:
            self.scope = _Scope("list", self.scope)
            return
        self.keyword, self.arrow = None, False

    def open_named(self, index):
        """Open the structure, enumeration or namespace that begins at :attr:`keyword`, whose ``{`` is at ``index``."""
        words = self.words
        keyword = words[self.keyword]
        header, bases, depth = [], [], 0
        in_bases = False
        for at in range(self.keyword + 1, index):
            word = words[at]
            if word in ("<", "("):
                depth += 1
            elif word in (">", ")"):
                depth -= 1
            elif word == ">>":
                depth -= 2
            elif depth == 0 and word == ":":
                in_bases = True
            elif depth == 0 and _NAME.fullmatch(word) and word != "final":
                if not in_bases:
                    header.append(word)
                elif words[at - 1] != "::" and word not in _BEFORE_BASE:
                    bases.append(self.read_path(at))
        kind = "structure"
        if keyword == "namespace":
            kind = "namespace"
        elif keyword == "enum":
            scoped = words[self.keyword + 1] in _STRUCTURES
            kind = "enumeration class" if scoped else "enumeration"
            header = [word for word in header if word not in _STRUCTURES]
        outer = self.scope.holder
        parts = header if keyword == "namespace" else header[-1:]
        if parts and keyword != "namespace":
            self.declare(parts[0], self.keyword, False)
            outer.names[parts[0]] = [
                (place, is_value)
                for place, is_value in outer.names[parts[0]]
                if not is_value or place < self.keyword
            ]
        if kind == "namespace":
            self.open_namespace(outer, parts)
            return
        scope = _Scope(kind, self.scope, parts[-1] if parts else "")
        if parts:
            outer.inner.setdefault(parts[-1], []).append(scope)
        if kind == "structure":
            scope.bases = bases
        self.scope = scope

    def open_namespace(self, outer, parts):
        """Open ``namespace a::b {`` with the names ``parts`` in ``outer``."""
        after = self.scope
        scope = after
        for part in parts[:-1]:
            scope = outer = self.namespace_in(outer, part, scope)
        # All blocks without a name are one namespace ([namespace.unnamed]).
        scope = self.namespace_in(outer, parts[-1] if parts else "", scope)
        if self.words[self.keyword - 1 : self.keyword] == ["inline"]:
            scope.is_inline = True
        if not parts or scope.is_inline:
            # The namespace around it shows its names ([namespace.def.general]).
            outer.use(scope, self.keyword)
        scope.after = after
        self.scope = scope

    def close_brace(self, index):
        while self.scope.kind in ("closed", "template", "open"):
            self.scope = self.scope.parent
        if self.scope.parent is None:
            return
        kind, self.scope = self.scope.kind, self.scope.after
        after = self.words[index + 1 : index + 2]
        if kind == "list":
            return
        if kind == "block":
            while self.scope.kind == "closed" and not self.scope.statement:
                # The parameters and captures of the function that ends here.
                self.scope = self.scope.parent
            if after and after[0] in _AFTER_LAMBDA:
                self.keyword, self.arrow = None, False
                return
            if self.goes_on(index + 1):
                return
        if kind == "structure" or kind.startswith("enumeration"):
            # ``struct S { } a, b;`` goes on with declarators.
            if after != [";"]:
                self.keyword = None
                self.read_declarator(index + 1)
                return
        self.end_declaration()

    def read_declarator(self, index):
        words = self.words
        if index in self.done or index + 1 >= len(words):
            return
        if _NAME.fullmatch(words[index]):
            if words[index + 1] in _AFTER_COMMA:
                self.declare(words[index], index, True)
                self.scope.holder.declaring = True

    def read_parameters(self, index):
        """Read the parameters of a template from the ``<`` at ``index``; returns the place behind them."""
        words = self.words
        self.scope = _Scope("template", self.scope)
        depth = 0
        while index < len(words):
            word = words[index]
            if word in ("(", "{", ";"):
                if word != "(":
                    return index
                index = _closing(words, index)
                continue
            if word in ("<", ">", ">>"):
                depth += {"<": 1, ">": -1, ">>": -2}[word]
                if depth <= 0:
                    return index + 1
            elif _NAME.fullmatch(word) and depth == 1:
                before, after = words[index - 1], words[index + 1 : index + 2]
                if before == "...":
                    before = words[index - 2]
                if after and after[0] in (",", ">", "=", ">>") and before not in "<,=":
                    is_value = before not in _TYPE_WORDS
                    self.declare(word, index, is_value, self.scope)
            index += 1
        return index

    def read_typedef(self, index):
        """The names of the ``typedef`` at ``index``, which its body, if it has one, does not see."""
        words, start, names, depth = self.words, index, [], 0
        while index < len(words) and words[index] != ";":
            word = words[index]
            if word == "{":
                index = _closing(words, index)
                continue
            depth += (word == "(") - (word == ")")
            after = words[index + 1] if index + 1 < len(words) else ";"
            pointer = depth == 1 and after == ")" and words[index - 1] in ("*", "&")
            if _NAME.fullmatch(word) and (
                (depth == 0 and after in (";", ",", "[")) or (pointer and not names)
            ):
                self.declare(word, index, False)
                self.done.add(index)
                names.append(word)
            index += 1
        if len(names) == 1 and _NAME.fullmatch(words[start + 1]):
            self.add_alias(names[0], start + 1)


def _first(answers):
    """The first of ``answers`` that is known, or ``None``."""
    return next((answer for answer in answers if answer is not None), None)


def _opening(words, index):
    """The place of the bracket that the one at ``index`` closes."""
    depth = 0
    while index >= 0:
        depth += (words[index] in (")", "}", "]")) - (words[index] in ("(", "{", "["))
        if depth == 0:
            break
        index -= 1
    return index


def _opening_angle(words, index):
    """The place before the ``<`` that the ``>`` at ``index`` closes, or ``-1`` when it is an operator."""
    depth = 0
    while index >= 0:
        word = words[index]
        if word in (";", "{", "}"):
            return -1
        if word == ")":
            index = _opening(words, index)
        depth += {">": 1, ">>": 2, "<": -1}.get(word, 0)
        if depth <= 0:
            return index - 1
        index -= 1
    return -1


def _closing_angle(words, index):
    """The place of the ``>`` that closes the ``<`` at ``index``."""
    depth = 0
    while index < len(words) and words[index] not in (";", "{", "}"):
        depth += {"<": 1, ">": -1, ">>": -2}.get(words[index], 0)
        if depth <= 0:
            break
        index = _closing(words, index) if words[index] == "(" else index + 1
    return index


def _closing(words, index):
    """The place after the bracket that closes the one at ``index``."""
    depth = 0
    while index < len(words):
        depth += (words[index] in ("(", "{", "[")) - (words[index] in (")", "}", "]"))
        index += 1
        if depth == 0:
            break
    return index
