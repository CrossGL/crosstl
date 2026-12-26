"""The items of ``mod name { ... }``, moved to the crate root before the program is parsed.

CrossGL has one namespace, so :func:`flatten_modules` gives each item of an inline module a name of its own and writes
it wherever a path leads to the item. An item keeps its name where no other item and no import of the crate has it, and
is named after its modules otherwise (``noise_hash``). A path is resolved as The Rust Reference, "Paths" and "Use
declarations", says: from the module it stands in, through its items, its imports and its glob imports, with ``crate``,
``self`` and ``super``. Imports from other crates move to the root too.

Modules for tests or for the host, ``#[cfg(test)]`` and ``#[cfg(not(target_arch = "spirv"))]``, are left out.
"""

from __future__ import annotations

import re

__all__ = ["flatten_modules"]

_WORD = re.compile(r"[A-Za-z_]\w*")
_KEYWORDS = frozenset(
    """as async await break const continue dyn else enum extern false fn for if impl in let loop match mod move mut pub ref
    return static struct trait true type unsafe use where while""".split()
)
_PATH_KEYWORDS = frozenset({"crate", "self", "super"})
_OPENING = {"{": "}", "(": ")", "[": "]"}
_CLOSING = frozenset(_OPENING.values())
_ITEMS = frozenset(
    {"fn", "struct", "enum", "union", "trait", "const", "static", "type"}
)
_ENDS_WITH_SEMICOLON = frozenset({"const", "static", "type"})
_QUALIFIERS = frozenset({"pub", "unsafe", "async", "extern", "default"})


class _Module:
    def __init__(self, name="", parent=None):
        self.name = name
        self.parent = parent
        self.modules = {}
        # The names of the items, and where each one is declared.
        self.items = {}
        self.variants = {}
        self.imports = {}
        self.globs = []
        # The ends of the items: a name that is a variable in one item may be a function in the next.
        self.ends = []
        # What is not copied to the output: (start, end, replacement).
        self.replaced = []
        self.body = (0, 0)

    def path(self):
        return [] if self.parent is None else [*self.parent.path(), self.name]

    def root(self):
        return self if self.parent is None else self.parent.root()

    def everything(self):
        yield self
        for module in self.modules.values():
            yield from module.everything()


def _is_name(text):
    return _WORD.fullmatch(text) is not None and text not in _KEYWORDS


class _Reader:
    """Reads the modules of a crate from its tokens."""

    def __init__(self, tokens):
        self.texts = [str(text) for _kind, text in tokens]
        self.left_out = False

    def closing(self, index):
        """The index after the bracket that closes the one at ``index``."""
        depth = 0
        while index < len(self.texts):
            text = self.texts[index]
            depth += (text in _OPENING) - (text in _CLOSING)
            index += 1
            if depth == 0:
                break
        return index

    def item_end(self, index, needs_semicolon):
        while index < len(self.texts):
            text = self.texts[index]
            if text == ";":
                return index + 1
            if text in _OPENING:
                index = self.closing(index)
                if text == "{" and not needs_semicolon:
                    return index
            elif text in _CLOSING:
                return index
            else:
                index += 1
        return index

    def attributes(self, index):
        """The index after the attributes at ``index``, and whether they leave their item out of a shader."""
        left_out = False
        while self.texts[index] == "#":
            start = index + 1 + (self.texts[index + 1] == "!")
            index = self.closing(start)
            words = "".join(self.texts[start:index]).replace('"', "")
            left_out |= words in {"[cfg(test)]", "[cfg(not(target_arch=spirv))]"}
        return index, left_out

    def read(self, module, index, end):
        module.body = (index, end)
        while index < end:
            start = index
            module.ends.append(start)
            index, left_out = self.attributes(index)
            while index < end and self.texts[index] in _QUALIFIERS:
                index += 1
                if self.texts[index] == "(":
                    index = self.closing(index)
                elif self.texts[index].startswith('"'):
                    index += 1
            if index >= end:
                return
            text = self.texts[index]
            if text == "const" and self.texts[index + 1] in {"fn", "unsafe", "async"}:
                index += 1
                continue
            if text == "use":
                index = self.read_use(module, start, index + 1)
            elif text == "mod":
                index = self.read_module(module, start, index + 1, left_out)
            elif text in _ITEMS and (
                text != "union" or _is_name(self.texts[index + 1])
            ):
                name = index + 1 + (self.texts[index + 1] == "mut")
                if _is_name(self.texts[name]) and self.texts[name] != "_":
                    module.items.setdefault(self.texts[name], []).append(name)
                index = self.item_end(name + 1, text in _ENDS_WITH_SEMICOLON)
                if text == "enum":
                    module.variants[self.texts[name]] = self.enum_variants(name, index)
            else:
                index = max(self.item_end(index, False), index + 1)

    def enum_variants(self, index, end):
        while index < end and self.texts[index] != "{":
            index += 1
        names, index = set(), index + 1
        while index < end - 1:
            index, _left_out = self.attributes(index)
            names.add(self.texts[index])
            while index < end - 1 and self.texts[index] != ",":
                bracket = self.texts[index] in _OPENING
                index = self.closing(index) if bracket else index + 1
            index += 1
        return names

    def read_module(self, module, start, index, left_out):
        name = self.texts[index]
        if self.texts[index + 1] != "{":
            end = self.item_end(index, False)
            if module.parent is not None:
                module.replaced.append((start, end, None))
            return end
        end = self.closing(index + 1)
        child = None
        if left_out:
            self.left_out = True
        else:
            child = module.modules[name] = _Module(name, module)
            self.read(child, index + 2, end - 1)
        module.replaced.append((start, end, child))
        return end

    def read_use(self, module, start, index):
        end = self.item_end(index, True)
        leaves = []
        self.use_tree(index, end - 1, (), leaves)
        for path, alias in leaves:
            if path[-1] == "*":
                module.globs.append(path[:-1])
            elif alias != "_":
                module.imports[alias] = path
        module.replaced.append((start, end, leaves))
        return end

    def use_tree(self, index, end, prefix, leaves):
        path = prefix
        while index < end:
            text = self.texts[index]
            if text == "{":
                close = self.closing(index)
                part = index + 1
                while part < close - 1:
                    comma = part
                    while comma < close - 1 and self.texts[comma] != ",":
                        comma = (
                            self.closing(comma)
                            if self.texts[comma] == "{"
                            else comma + 1
                        )
                    self.use_tree(part, comma, path, leaves)
                    part = comma + 1
                return
            if text == "as":
                leaves.append((path, self.texts[index + 1]))
                return
            if text != "::":
                # ``use a::{self}`` imports ``a``.
                path = path if text == "self" and path else (*path, text)
            index += 1
        if path:
            leaves.append((path, path[-1]))


class _Resolver:
    """What the paths of a crate lead to."""

    def __init__(self, root):
        self.root = root
        self.names = {}

    def member(self, module, name, seen=()):
        """What ``name`` is in ``module``: ``(module, item)``, a module, the path of another crate, or ``None``."""
        if (module, name) in seen:
            return None
        seen = (*seen, (module, name))
        if name in module.items:
            return module, name
        if name in module.modules:
            return module.modules[name]
        if name in module.imports:
            return self.follow(module, module.imports[name], seen)
        for path in module.globs:
            target = self.follow(module, path, seen)
            if isinstance(target, _Module):
                found = self.member(target, name, seen)
                if found is not None:
                    return found
            elif isinstance(target[0], _Module) and len(target) == 2:
                holder, enumeration = target
                if name in holder.variants.get(enumeration, ()):
                    return holder, enumeration, name
        return None

    def follow(self, module, path, seen=()):
        """What the import path ``path`` of ``module`` leads to, or itself where it leaves the crate."""
        found, rest = self.lead(module, path, seen)
        if found is None:
            return tuple(path)
        if not rest:
            return found
        if isinstance(found, tuple) and found and isinstance(found[0], _Module):
            # A variant of an enumeration.
            return (*found, *rest)
        return (*found, *rest) if isinstance(found, tuple) else tuple(path)

    def lead(self, module, path, seen=()):
        """The furthest that ``path`` leads from ``module``, and the segments after it."""
        first, rest = path[0], list(path[1:])
        if first == "crate":
            found = self.root
        elif first == "self":
            found = module
        elif first == "super":
            found = module.parent
        else:
            found = self.member(module, first, seen)
        while isinstance(found, _Module) and rest:
            if rest[0] == "super":
                found = found.parent
            else:
                found = self.member(found, rest[0], seen)
            rest = rest[1:]
        return found, rest


def flatten_modules(tokens):
    """``tokens`` with the items of inline modules at the root of the crate."""
    if not any(
        kind == "MOD" and tokens[index + 2 : index + 3] == [("LBRACE", "{")]
        for index, (kind, _text) in enumerate(tokens)
    ):
        return tokens
    end = len(tokens) - (tokens[-1][0] == "EOF")
    reader = _Reader(tokens)
    root = _Module()
    reader.read(root, 0, end)
    if not root.modules and not reader.left_out:
        return tokens
    writer = _Writer(tokens, reader.texts, root)
    return [*writer.write(), *tokens[end:]]


class _Writer:
    def __init__(self, tokens, texts, root):
        self.tokens = tokens
        self.texts = texts
        self.root = root
        self.resolver = _Resolver(root)
        self.outside = {}
        self.used = {text for text in texts if _WORD.fullmatch(text)}
        self.names = self.item_names()
        self.imported = []

    def item_names(self):
        """``{(module, item): name}``, each name once."""
        holders = {}
        for module in self.root.everything():
            for name in module.items:
                holders.setdefault(name, []).append(module)
            for alias in module.imports:
                target = self.resolver.follow(module, module.imports[alias])
                if isinstance(target, tuple) and not isinstance(target[0], _Module):
                    holders.setdefault(alias, []).append(target)
        names = {}
        for module in self.root.everything():
            for name in module.items:
                others = [holder for holder in holders[name] if holder is not module]
                own = module is self.root or not others
                names[module, name] = name if own else self.free(module, name)
        return names

    def free(self, module, name):
        candidate = "_".join([*module.path(), name])
        while candidate in self.used:
            candidate += "_"
        self.used.add(candidate)
        return candidate

    def write(self):
        body = self.module_tokens(self.root)
        return [*self.imported, *body]

    def module_tokens(self, module):
        written = []
        index, end = module.body
        for start, stop, content in sorted(module.replaced, key=lambda part: part[0]):
            written += self.items(module, index, start)
            if isinstance(content, _Module):
                written += self.module_tokens(content)
            elif isinstance(content, list):
                self.move_imports(module, content)
            index = stop
        return written + self.items(module, index, end)

    def items(self, module, start, end):
        """The rewritten tokens of the items between ``start`` and ``end``."""
        written = []
        for stop in [*(stop for stop in module.ends if start < stop < end), end]:
            written += self.rewritten(module, start, stop)
            start = stop
        return written

    def move_imports(self, module, leaves):
        for path, alias in leaves:
            is_glob = path[-1] == "*"
            target = self.resolver.follow(module, path[:-1] if is_glob else path)
            if isinstance(target, _Module) or isinstance(target[0], _Module):
                continue
            if is_glob:
                self.import_path((*target, "*"), None)
            else:
                self.outside_name(target, alias)

    def outside_name(self, path, alias):
        """The name at the root of what ``path`` of another crate names, which its module calls ``alias``."""
        if (path, alias) not in self.outside:
            taken = set(self.outside.values()) | {
                self.names[self.root, name] for name in self.root.items
            }
            name = alias
            while name in taken:
                name += "_"
            self.outside[path, alias] = name
            self.import_path(path, name)
        return self.outside[path, alias]

    def import_path(self, path, name):
        tokens = [("USE", "use")]
        for index, segment in enumerate(path):
            tokens += [("DOUBLE_COLON", "::")] if index else []
            tokens.append(self.word(segment))
        if name is not None and name != path[-1]:
            tokens += [("AS", "as"), ("IDENTIFIER", name)]
        tokens.append(("SEMICOLON", ";"))
        self.imported += tokens

    def word(self, text):
        for token in self.tokens:
            if token[1] == text:
                return token
        return "IDENTIFIER", text

    def rewritten(self, module, index, end):
        declared = {
            position: self.names[module, name]
            for name, positions in module.items.items()
            for position in positions
        }
        local = self.local_names(index, end)
        written = []
        while index < end:
            kind, text = self.tokens[index]
            if index in declared:
                name = declared[index]
                written.append((kind if name == text else "IDENTIFIER", name))
                index += 1
                continue
            if text == "#" and self.texts[index + 1] in {"[", "!"}:
                close = self.closing(index + 1 + (self.texts[index + 1] == "!"))
                written += self.tokens[index:close]
                index = close
                continue
            path = self.path_at(index, end)
            replacement = path and self.replacement(module, path, index, local)
            if replacement:
                index += 2 * len(path) - 1
                written += replacement
            else:
                step = max(2 * len(path) - 1, 1)
                written += self.tokens[index : index + step]
                index += step
        return written

    def closing(self, index):
        depth = 0
        while index < len(self.texts):
            depth += (self.texts[index] in _OPENING) - (self.texts[index] in _CLOSING)
            index += 1
            if depth == 0:
                break
        return index

    def local_names(self, index, end):
        """The names between ``index`` and ``end`` of variables, parameters and fields, and those of closures."""
        names, closures = set(), set()
        for position in range(index, end):
            text, before = self.texts[position], self.texts[position - 1]
            after = self.texts[position + 1 : position + 2]
            if not _is_name(text) or before in {"const", "static"}:
                continue
            if before == "mut" and self.texts[position - 2] == "static":
                continue
            if after == [":"] or before in {"let", "mut", "ref", "for", "|"}:
                names.add(text)
                if after == [":"] or self.texts[position + 2] in {"|", "move", "||"}:
                    closures.add(text)
        return names, closures

    def path_at(self, index, end):
        """The segments of the path that starts at ``index``."""
        before = self.texts[index - 1] if index else ""
        if before in {".", "::", "fn", "struct", "enum", "trait", "mod", "'"}:
            return []
        path = []
        while index < end:
            text = self.texts[index]
            if not (_is_name(text) or text in _PATH_KEYWORDS):
                break
            path.append(text)
            if index + 1 >= end or self.texts[index + 1] != "::":
                break
            index += 2
        if len(path) == 1 and path[0] in _PATH_KEYWORDS:
            return []
        return path

    def replacement(self, module, path, index, local):
        after = self.texts[index + 1 : index + 2]
        names, closures = local
        if len(path) == 1 and (
            after in ([":"], ["!"])
            or path[0] in (closures if after == ["("] else names)
        ):
            return None
        found, rest = self.resolver.lead(module, path)
        if found is None or isinstance(found, _Module):
            return None
        if isinstance(found[0], _Module):
            segments = [self.names[found[0], found[1]], *found[2:], *rest]
        else:
            used = len(path) - len(rest)
            segments = [self.outside_name(tuple(found), path[used - 1]), *rest]
        if segments == path:
            return None
        written = []
        for position, segment in enumerate(segments):
            written += [("DOUBLE_COLON", "::")] if position else []
            written.append(self.word(segment))
        return written
