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
        # For each name whether it is a value, with the place of the declaration.
        self.names = {}
        self.inner = {}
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
    """What the names in a program with the tokens ``words`` stand for."""

    def __init__(self, words):
        self.words = words
        self.root = self.scope = _Scope("namespace", None)
        # The scope of each parenthesis that may hold only a name.
        self.scopes = {}
        self.namespaces, self.aliases = [self.root], {}
        self.read()
        # The namespaces that declare a name, and the structures and namespaces in them by name.
        self.declared_in, self.inner = {}, {}
        for item in self.namespaces:
            for name in item.names:
                self.declared_in.setdefault(name, []).append(item)
            for name, scopes in item.inner.items():
                self.inner.setdefault(name, scopes)

    def is_value(self, index):
        """Whether the ``N`` in ``(N) - 1``, at the parenthesis ``index``, is a value, or ``None`` when that is not told."""
        path = self.path(index)
        if path is None:
            return None
        return self.lookup(path, self.scopes.get(index, self.root), index)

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
                path.append(word)
            else:
                return None
        return None

    def lookup(self, path, scope, place):
        name = path[-1]
        if len(path) == 1:
            while scope is not None:
                found = self.member(scope, name, place)
                if found is None and scope.owner:
                    found = self.lookup([*scope.owner, name], scope.parent, place)
                if found is not None:
                    return found
                scope = scope.parent
            # The parsers have dropped the ``n::`` of a namespace, whose names are all different.
            found = {item.find(name, place) for item in self.declared_in.get(name, ())}
            found.discard(None)
            return found.pop() if len(found) == 1 else None
        owner = path[0]
        if owner == "":
            scopes = [self.root]
        else:
            if self.lookup([owner], scope, place) is False and self.is_parameter(
                owner, scope
            ):
                # A name in a template parameter is a value without ``typename`` ([temp.res]).
                return True
            scopes = self.named(owner, scope)
        for part in path[1:-1]:
            scopes = [item for outer in scopes for item in outer.inner.get(part, ())]
        found = [self.member(item, name, None) for item in scopes]
        return next((answer for answer in found if answer is not None), None)

    def member(self, scope, name, place, seen=()):
        found = scope.find(name, place)
        if found is not None or scope.kind != "structure" or scope in seen:
            return found
        for base in scope.bases:
            for item in self.named(base, scope.parent):
                found = self.member(item, name, None, (*seen, scope))
                if found is not None:
                    return found
        return None

    def is_parameter(self, name, scope):
        """Whether ``name`` is the parameter of a template around ``scope``."""
        while scope is not None:
            if name in scope.names:
                return scope.kind == "template"
            scope = scope.parent
        return False

    def named(self, name, scope, depth=0):
        """The structures and namespaces that ``name`` names in ``scope``."""
        while scope is not None:
            if name in scope.inner:
                return scope.inner[name]
            scope = scope.parent
        if name in self.inner:
            return self.inner[name]
        target = self.aliases.get(name)
        if target is None or depth > 8:
            return []
        return self.named(target, self.root, depth + 1)

    # Reading the tokens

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
            elif word == "using" and words[index + 2 : index + 3] == ["="]:
                self.declare(words[index + 1], index + 1, False)
                if _NAME.fullmatch(words[min(index + 3, count - 1)]):
                    self.aliases[words[index + 1]] = words[index + 3]
            elif word in _STRUCTURES or word in ("enum", "namespace"):
                if self.keyword is None and self.scope.holder.kind != "open":
                    self.keyword = index
            elif word == "[" and index and words[index - 1] in ("auto", "&", "&&"):
                self.read_bindings(index)
            elif _NAME.fullmatch(word) and index not in self.done:
                self.read_name(index)
            index += 1

    def function_owner(self, index):
        """``["R", "S"]`` for the parentheses at ``index`` in the declaration ``int R::S<T>::f(int x)``."""
        around = self.scope.parent.holder
        if around.kind != "namespace" or around.declaring:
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
        return path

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
                    path.insert(0, word)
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
            self.scope = _Scope("namespace", self.scope)
            self.namespaces.append(self.scope)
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
        target = header
        for word in words[self.keyword + 1 : index]:
            if word in ("<", "("):
                depth += 1
            elif word in (">", ")"):
                depth -= 1
            elif word == ">>":
                depth -= 2
            elif depth == 0 and word == ":":
                target = bases
            elif depth == 0 and _NAME.fullmatch(word) and word != "final":
                target.append(word)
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
        scope = _Scope(kind, self.scope, parts[-1] if parts else "")
        if kind == "namespace":
            self.namespaces.append(scope)
        for part in parts[:-1]:
            between = _Scope("namespace", outer, part)
            outer.inner.setdefault(part, []).append(between)
            outer = between
        if parts:
            outer.inner.setdefault(parts[-1], []).append(scope)
        if kind == "structure":
            scope.bases = [
                word
                for word in bases
                if word not in ("public", "private", "protected", "virtual")
            ]
        self.scope = scope

    def close_brace(self, index):
        while self.scope.kind in ("closed", "template", "open"):
            self.scope = self.scope.parent
        if self.scope.parent is None:
            return
        kind, self.scope = self.scope.kind, self.scope.parent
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
            named = start + 2 if words[start + 1] in _STRUCTURES else start + 1
            self.aliases.setdefault(names[0], words[named])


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


def _closing(words, index):
    """The place after the bracket that closes the one at ``index``."""
    depth = 0
    while index < len(words):
        depth += (words[index] in ("(", "{", "[")) - (words[index] in (")", "}", "]"))
        index += 1
        if depth == 0:
            break
    return index
