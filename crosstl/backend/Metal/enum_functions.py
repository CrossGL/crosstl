"""An enumeration and a function can share a name in Metal.

Before the first declaration of a function named Word, Word(x) can construct
an enum. After it, the function hides the enum. CrossGL emits the helpers
together, so select a distinct name for the calls the source binds to them.
"""

from itertools import chain


class EnumFunctions:
    """Declaration positions for one name, across namespaces and overloads."""

    def __init__(self):
        self.enums = {}
        self.functions = {}

    def lookup(self, groups, names, offset):
        """Match visible overloads. An empty group ends lookup at an enum."""
        matches = {
            signature: declarations
            for signature, declarations in groups.items()
            if signature[0] in names
            and (offset is None or self.functions.get(signature, 0) <= offset)
        }
        if matches or any(
            name in self.enums and (offset is None or self.enums[name] <= offset)
            for name in names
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
    return names
