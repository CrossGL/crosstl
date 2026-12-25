"""Calls to Metal functions that the translation unit declares but does not define.

MSL compiles each source file separately and links the functions of a library, so a file may call a function it only
declares (``half3 tonemap(half3 color);``) and that another file defines. The importer keeps the declaration of such a
function as a CrossGL prototype marked ``@external``, which Metal output declares again and every other target refuses
(:mod:`crosstl.translator.semantics.external_functions`).

The linker finds the definition by its name, its namespace and its parameter types. A function template, a function in a
namespace and a function of the file's own (``static``, ``inline``) are therefore refused with
:class:`MetalExternalFunctionError`; translating the files that define them together resolves it.
"""

from __future__ import annotations

__all__ = [
    "MetalExternalFunctionError",
    "declare_external_functions",
    "iterate_nodes",
]


class MetalExternalFunctionError(ValueError):
    """A call to a function the Metal translation unit declares without defining it."""

    project_diagnostic_code = "project.translate.metal-external-function"
    missing_capabilities = ("crossgl.external-function-declarations",)

    def __init__(self, name):
        self.function_name = name
        super().__init__(
            f"Metal function '{name}' is declared but not defined in this translation unit; CrossGL cannot "
            "declare it as an external function, so translate it together with the source that defines it"
        )


def _short(name):
    return str(name).lstrip(":").rsplit("::", 1)[-1].split("<", 1)[0]


def iterate_nodes(root):
    seen = set()
    stack = [root]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, (list, tuple)):
            stack.extend(reversed(node))
            continue
        if isinstance(node, dict):
            stack.extend(reversed(list(node.values())))
            continue
        if not hasattr(node, "__dict__") or isinstance(node, type):
            continue
        yield node
        for field, value in vars(node).items():
            if field in ("parent", "source_location"):
                continue
            if isinstance(value, (list, tuple, dict)) or hasattr(value, "__dict__"):
                stack.append(value)


def _is_linkable(function):
    """Whether another file's definition of ``function`` is found under the name and types the output gives it."""
    qualifiers = set(getattr(function, "declaration_qualifiers", None) or ())
    return (
        not qualifiers & {"static", "inline", "constexpr"}
        and "::" not in str(getattr(function, "qualified_name", None) or function.name)
        and not getattr(function, "internal_linkage", False)
    )


def declare_external_functions(ast):
    """Keep the declaration of every function the unit calls and another file defines.

    ``ast.function_prototypes`` holds the names of all prototypes and ``ast.function_declarations`` the nodes of those
    that are no template. A name counts as defined when any function of the unit, in any namespace or as a template,
    has the same unqualified name. :class:`MetalExternalFunctionError` refuses a call of a declared function that no
    CrossGL declaration can stand for.
    """
    prototypes = getattr(ast, "function_prototypes", None) or {}
    if not prototypes:
        return
    defined = {
        _short(function.name)
        for function in getattr(ast, "functions", None) or []
        if getattr(function, "name", None)
    }
    external = {_short(name) for name in prototypes} - defined
    if not external:
        return
    declarations = {}
    for function in getattr(ast, "function_declarations", None) or []:
        if _is_linkable(function):
            declarations.setdefault(function.name, []).append(function)
    called = []
    for node in iterate_nodes(ast.functions):
        if type(node).__name__ != "FunctionCallNode":
            continue
        name = getattr(node, "name", None)
        if isinstance(name, str) and _short(name) in external:
            if name.lstrip(":") not in declarations:
                raise MetalExternalFunctionError(_short(name))
            if name.lstrip(":") not in called:
                called.append(name.lstrip(":"))
    written = []
    for name in called:
        signatures = set()
        for function in declarations[name]:
            signature = tuple(
                (
                    str(parameter.vtype),
                    tuple(getattr(parameter, "qualifiers", None) or ()),
                )
                for parameter in function.params
            )
            if signature not in signatures:
                signatures.add(signature)
                function.is_external_declaration = True
                written.append(function)
    ast.functions = written + list(ast.functions)
