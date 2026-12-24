"""GLSL subroutines, as a choice by number that every target can write.

A subroutine uniform (GLSL 4.60 section 6.1.2) names one of the functions of a subroutine type, and the host chooses
which with ``glUniformSubroutinesuiv``:

.. code-block:: glsl

    subroutine vec4 Shade(vec3 n);
    layout(index = 0) subroutine(Shade) vec4 plain(vec3 n) { ... }
    layout(index = 1) subroutine(Shade) vec4 lit(vec3 n) { ... }
    subroutine uniform Shade shade;    // shade(n) calls plain or lit

Vulkan GLSL, SPIR-V and the other languages have no such uniform. :func:`lower_subroutines` makes it a ``uint`` in a
constant buffer that holds the ``index`` of the function, and the call a call of a function that compares it,
``subroutine_Shade(shade, n)``. A function without an ``index`` takes the lowest one that is free, in the order of
their declaration. The host sets the number in the buffer instead. A number that no function has selects the last one,
where OpenGL leaves the result undefined.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .hub_types import call_name, iter_functions
from .rewrite import call, clone
from .scoped_walk import program_stages

__all__ = ["SubroutineUnsupportedError", "lower_subroutines"]

_ATTRIBUTE = "subroutine"
_BLOCK = "SubroutineUniforms"


class SubroutineUnsupportedError(TranslationDiagnostic):
    """A subroutine uniform whose type has no function."""

    def __init__(self, name, declared, target, *, source_location=None):
        self.source_location = source_location
        self.missing_capabilities = ("glsl.subroutine-uniform",)
        super().__init__(
            f"the subroutine uniform '{name}' has the type '{declared}', and the program defines no function of that "
            "subroutine type to call (GLSL 4.60 section 6.1.2)",
            target=str(target or "") or None,
            code=f"{CODE_PREFIX}subroutine-without-function",
        )


def _attribute(node, name):
    for attribute in getattr(node, "attributes", None) or []:
        if str(getattr(attribute, "name", "")).lower() == name:
            return attribute
    return None


def _without(node, *names):
    node.attributes = [
        attribute
        for attribute in node.attributes or []
        if str(getattr(attribute, "name", "")).lower() not in names
    ]


def _argument_names(attribute):
    return [
        getattr(argument, "name", argument) for argument in attribute.arguments or []
    ]


def _element(type_node):
    while isinstance(type_node, A.ArrayType):
        type_node = type_node.element_type
    return type_node


def _numbered(functions):
    """Each function of ``functions`` with its ``index``, or the lowest free number."""
    given = {}
    for function in functions:
        index = _attribute(function, "index")
        value = getattr(index.arguments[0], "value", None) if index else None
        if value is not None:
            given[id(function)] = int(value)
    taken, numbered = set(given.values()), []
    for function in functions:
        number = given.get(id(function))
        if number is None:
            number = next(n for n in range(len(functions) + 1) if n not in taken)
            taken.add(number)
        numbered.append((number, function))
    return sorted(numbered, key=lambda pair: pair[0])


def _chooser(name, prototype, functions):
    """The function that calls the one of ``functions`` whose number is its first argument."""
    parameters = [clone(parameter) for parameter in prototype.parameters or []]
    for position, parameter in enumerate(parameters):
        parameter.name = f"argument{position}"
    returns = getattr(prototype.return_type, "name", None) != "void"
    statements = []
    for number, function in functions:
        chosen = call(function.name, [A.IdentifierNode(p.name) for p in parameters])
        body = (
            [A.ReturnNode(chosen)]
            if returns
            else [A.ExpressionStatementNode(chosen), A.ReturnNode()]
        )
        if function is functions[-1][1]:
            statements += body if returns else body[:1]
            break
        equal = A.BinaryOpNode(
            A.IdentifierNode("chosen"),
            "==",
            A.LiteralNode(number, A.PrimitiveType("uint")),
        )
        statements.append(A.IfNode(equal, A.BlockNode(body)))
    selector = A.ParameterNode("chosen", A.PrimitiveType("uint"))
    return A.FunctionNode(
        name,
        clone(prototype.return_type),
        [selector, *parameters],
        A.BlockNode(statements),
    )


def lower_subroutines(program, target) -> None:
    """Replace the subroutine uniforms of ``program`` with numbers that a function chooses by."""
    if not isinstance(program, A.ShaderNode):
        return
    uniforms = [
        variable
        for variable in getattr(program, "global_variables", None) or []
        if _attribute(variable, _ATTRIBUTE)
    ]
    marked = [f for f in iter_functions(program) if _attribute(f, _ATTRIBUTE)]
    if not uniforms and not marked:
        return
    prototypes, functions = {}, {}
    for function in marked:
        types = _argument_names(_attribute(function, _ATTRIBUTE))
        if not types:
            prototypes[function.name] = function
        for name in types:
            functions.setdefault(name, []).append(function)
    choosers = {}
    for variable in uniforms:
        declared = getattr(_element(variable.var_type), "name", None)
        if declared not in prototypes or declared not in functions:
            raise SubroutineUnsupportedError(
                variable.name,
                declared,
                target,
                source_location=getattr(variable, "source_location", None),
            )
        choosers[variable.name] = _unused(program, f"subroutine_{declared}")
    names = {
        getattr(_element(v.var_type), "name", None): choosers[v.name] for v in uniforms
    }
    _call_choosers(program, choosers)
    added = {
        declared: _chooser(name, prototypes[declared], _numbered(functions[declared]))
        for declared, name in names.items()
    }
    _place(program, prototypes, functions, added)
    for function in marked:
        _without(function, _ATTRIBUTE, "index")
    if uniforms:
        _declare_numbers(program, uniforms)


def _unused(program, name):
    taken = {function.name for function in iter_functions(program)}
    while name in taken:
        name += "_"
    return name


def _call_choosers(program, choosers):
    for function in iter_functions(program):
        if function.body is None:
            continue
        hidden = {parameter.name for parameter in function.parameters or []}
        for node in function.body.walk():
            if not isinstance(node, A.FunctionCallNode):
                continue
            # The parser keeps the callee ``shade[i]`` as a name.
            spelling = call_name(node)
            name = spelling.split("[", 1)[0]
            if name not in choosers or name in hidden:
                continue
            node.arguments.insert(0, _expression(spelling))
            node.function = node.name = A.IdentifierNode(choosers[name])


def _expression(source):
    from ..lexer import Lexer
    from ..parser import Parser

    return Parser(Lexer(source).tokens).parse_expression()


def _place(program, prototypes, functions, added):
    """Drop the prototypes and put each chooser after the last function it calls."""
    lists = [program.functions] + [
        stage.local_functions for stage in program_stages(program)
    ]
    dropped = {id(prototype) for prototype in prototypes.values()}
    for declared, chooser in added.items():
        last = functions[declared][-1]
        for members in lists:
            position = next((i for i, f in enumerate(members) if f is last), None)
            if position is not None:
                members.insert(position + 1, chooser)
    for members in lists:
        members[:] = [function for function in members if id(function) not in dropped]


def _declare_numbers(program, uniforms):
    members = []
    for variable in uniforms:
        declared = variable.var_type
        if isinstance(declared, A.ArrayType):
            declared = clone(declared)
            inner = declared
            while isinstance(inner.element_type, A.ArrayType):
                inner = inner.element_type
            inner.element_type = A.PrimitiveType("uint")
        else:
            declared = A.PrimitiveType("uint")
        members.append(A.StructMemberNode(variable.name, declared))
    removed = {id(variable) for variable in uniforms}
    program.global_variables[:] = [
        variable for variable in program.global_variables if id(variable) not in removed
    ]
    if getattr(program, "cbuffers", None) is None:
        program.cbuffers = []
    block = A.StructNode(_BLOCK, members)
    block.is_cbuffer = True
    program.cbuffers.append(block)
