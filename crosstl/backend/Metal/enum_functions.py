"""An enumeration and a function can share a name in Metal.

Before the first declaration of a function named Word, Word(x) can construct
an enum. After it, the function hides the enum. CrossGL emits the helpers
together, so select a distinct name for the calls the source binds to them.
"""

from itertools import chain

from .namespaced_functions import using_directive_visible_at


def _named_import(declaration):
    position = (declaration.get("source_location") or {}).get("offset")
    return declaration["target"], position


class EnumFunctions:
    """Declaration positions for one name, across namespaces and overloads."""

    def __init__(self, directives):
        self.enums = {}
        self.functions = {}
        self.imports = {}
        self.directives = directives

    def _qualified_imports(self, name, offset):
        """Direct members hide using-directives during qualified lookup."""
        named = False
        for declaration in self.imports.get(name, ()):
            if declaration.get(
                "scope_end_offset"
            ) is None and using_directive_visible_at(declaration, offset):
                named = True
                yield _named_import(declaration)
        owner, _, local = name.rpartition("::")
        if named or owner not in self.directives:
            return
        if name in self.enums and (offset is None or self.enums[name] <= offset):
            return
        for (function, _), position in self.functions.items():
            if function == name and (offset is None or position <= offset):
                return
        # A using-directive sees later declarations too. A named import
        # above sees only overloads present at the import.
        for directive in self.directives[owner]:
            if using_directive_visible_at(directive, offset):
                yield f"{directive['target'].lstrip(':')}::{local}", offset

    def _unqualified_targets(self, names, offset):
        """A block import hides outer names until the end of the block."""
        targets = dict.fromkeys(names, offset)
        inner_end = None
        pending = []
        for declaration in chain.from_iterable(
            self.imports.get(name, ()) for name in names
        ):
            if not using_directive_visible_at(declaration, offset):
                continue
            end = declaration.get("scope_end_offset")
            if end is not None and offset is None:
                continue
            if inner_end is not None and (end is None or end > inner_end):
                continue
            if end is not None and end != inner_end:
                targets.clear()
                pending.clear()
                inner_end = end
            pending.append(_named_import(declaration))
        return targets, pending

    def visible_targets(self, names, offset, qualified):
        """Keep every path to an overload visible at the point of use."""
        if qualified:
            targets = {}
            pending = [(name, offset) for name in names]
        else:
            targets, pending = self._unqualified_targets(names, offset)

        # A later declaration can hide an earlier using-directive, so follow
        # each distinct position, even when two paths reach the same name.
        seen = set()
        while pending:
            name, position = pending.pop()
            if (name, position) in seen:
                continue
            seen.add((name, position))
            if name not in targets or (
                targets[name] is not None
                and (position is None or targets[name] < position)
            ):
                targets[name] = position
            pending.extend(self._qualified_imports(name, position))
        return targets

    def qualified_members(self, name: str, offset: int) -> set[str]:
        """Find the declarations behind a qualified name before flattening namespaces."""
        targets = self.visible_targets([name], offset, True)
        found = {
            target
            for target, at in targets.items()
            if target in self.enums and self.enums[target] <= at
        }
        found.update(
            target
            for (target, _), position in self.functions.items()
            if target in targets and position <= targets[target]
        )
        return found

    def lookup(self, groups, names, offset, *, qualified):
        """Match visible overloads. An empty group ends lookup at an enum."""
        targets = self.visible_targets(names, offset, qualified)
        matches = {
            signature: declarations
            for signature, declarations in groups.items()
            if signature[0] in targets
            and (
                targets[signature[0]] is None
                or self.functions.get(signature, 0) <= targets[signature[0]]
            )
        }
        if matches or any(
            name in self.enums and (pos is None or self.enums[name] <= pos)
            for name, pos in targets.items()
        ):
            return matches
        return None


def colliding_enums(converter, ast):
    """Index only names for which a constructor and a helper could be confused."""
    names = {}
    directives = {}
    for enum in getattr(ast, "enums", None) or ():
        if enum.name in converter.user_function_overloads_by_name:
            group = names.setdefault(enum.name, EnumFunctions(directives))
            qualified = getattr(enum, "qualified_name", None) or enum.name
            group.enums[qualified] = converter.alias_source_offset(enum) or 0
    if not names:
        return names

    for directive in getattr(ast, "using_namespace_directives", None) or ():
        if (
            not directive.get("declaration_context")
            and directive.get("scope_end_offset") is None
        ):
            directives.setdefault(directive["namespace"], []).append(directive)
    prototypes = getattr(ast, "function_declarations", None) or ()
    for function in chain(ast.functions, prototypes):
        if function.name not in names or getattr(function, "qualifier", None):
            continue
        signature = (
            getattr(function, "qualified_name", None) or function.name,
            converter.metal_source_overload_declaration_signature(function),
        )
        positions = names[function.name].functions
        offset = converter.alias_source_offset(function) or 0
        positions[signature] = min(offset, positions.get(signature, offset))
    for declaration in getattr(ast, "located_using_declarations", ()):
        target = declaration["target"]
        name = target.rpartition("::")[2]
        if name not in names:
            continue
        group = names[name]
        scope = declaration["namespace"]
        local = f"{scope}::{name}" if scope else name
        group.imports.setdefault(local, []).append(declaration)
    return names
