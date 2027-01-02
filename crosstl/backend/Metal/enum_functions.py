"""An enumeration and a function can share a name in Metal.

Before the first declaration of a function named Word, Word(x) can construct
an enum. After it, the function hides the enum. CrossGL emits the helpers
together, so select a distinct name for the calls the source binds to them.
"""

from itertools import chain

from .namespaced_functions import using_directive_visible_at


class EnumFunctions:
    """Declaration positions for one name, across namespaces and overloads."""

    def __init__(self):
        self.enums = {}
        self.functions = {}
        self.imports = {}

    def visible_targets(self, names, offset, qualified):
        """Local imports hide outer names. An import binds the overloads already declared there."""
        targets = dict.fromkeys(names, offset)
        inner_end = None
        pending = []
        for declaration in chain.from_iterable(
            self.imports.get(name, ()) for name in names
        ):
            if not using_directive_visible_at(declaration, offset):
                continue
            end = declaration.get("scope_end_offset")
            if end is not None and (qualified or offset is None):
                continue
            if inner_end is not None and (end is None or end > inner_end):
                continue
            if end is not None and end != inner_end:
                targets.clear()
                pending.clear()
                inner_end = end
            pending.append(declaration)

        # Each using-declaration can itself name an import. Follow only namespace
        # declarations visible at that step. If two routes reach the same owner,
        # the later position includes the overloads seen by the earlier one.
        while pending:
            declaration = pending.pop()
            target = declaration["target"]
            position = (declaration.get("source_location") or {}).get("offset")
            if target in targets and (
                targets[target] is None
                or (position is not None and targets[target] >= position)
            ):
                continue
            targets[target] = position
            pending.extend(
                earlier
                for earlier in self.imports.get(target, ())
                if earlier.get("scope_end_offset") is None
                and using_directive_visible_at(earlier, position)
            )
        return targets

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
    for enum in getattr(ast, "enums", None) or ():
        if enum.name in converter.user_function_overloads_by_name:
            group = names.setdefault(enum.name, EnumFunctions())
            qualified = getattr(enum, "qualified_name", None) or enum.name
            group.enums[qualified] = converter.alias_source_offset(enum) or 0
    if not names:
        return names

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
