"""Calls through a table of functions become a choice by number in every language but Metal.

A Metal host puts functions of the library in a ``visible_function_table<vec3, Light, vec3>`` (the result's type, then
those of the parameters) and the shader calls the one at an index, ``shaders[i](light, normal)``. The other languages
have no pointers to functions. There the table is a buffer of ``uint`` that the host fills with numbers, and the call
goes to a function that compares the number::

    vec3 call_shaders(uint which, Light light, vec3 normal) {
        if (which == 1u) { return flat(light, normal); }
        return round(light, normal);
    }

``shaders.size()`` is the length of the buffer, and ``shaders[i] != nullptr`` compares with 0.

The numbers count the program's ``[[visible]]`` functions with the table's types in the order of their declarations,
from 1 on. The artifact's first lines name them (:mod:`..function_table_records`). Zero stands for an empty place; to
call one is undefined in Metal, and calls the last function here.
"""

from __future__ import annotations

import copy

from .. import ast as A
from .function_table_calls import FunctionTableCallError
from .hub_types import iter_functions
from .program_words import program_words
from .scoped_walk import ScopedWalker, parameter_type, program_stages
from .table_signatures import is_visible_function, table_signature

__all__ = ["choose_table_functions"]

_MATTERS = ("const", "constant", "device", "inout", "out", "thread", "threadgroup")
_IS_NULL = "is_null_visible_function_table"
_NULL = {"nullptr", "NULL", "null"}


def choose_table_functions(program, target) -> None:
    """Replace the tables of functions of ``program`` by buffers of numbers unless ``target`` is Metal."""
    if not isinstance(program, A.ShaderNode):
        return
    if target == "metal":
        _name_signatures(program)
        return
    calls = _TableCalls(program)
    calls.run_program()
    calls.add_functions()
    records = _TableTypes(program, calls.functions).replace()
    if records:
        program.annotations["function_tables"] = records


def _name_signatures(program):
    """Give the types behind each table's name one name, for a generator that passes types on as text."""
    names, signatures, fitting = {}, {}, _visible_functions(program)
    for declared in list(program.walk()):
        types = table_signature(declared)
        if types is None or "table_signature" in declared.annotations:
            continue
        shape = _signature_shape(types)
        name = names.setdefault(shape, f"crosstl_signature_{len(names)}")
        functions = [function.name for function in fitting.get(shape, ())]
        signatures.setdefault(name, {"types": types, "functions": functions})
        declared.annotations["table_signature"] = types
        declared.generic_args = [A.NamedType(name)]
    if signatures:
        program.annotations["table_signatures"] = signatures


def _shape(declared, qualifiers):
    kept = sorted({str(q).lower() for q in qualifiers or []}.intersection(_MATTERS))
    return f"{' '.join(kept)} {declared!r}"


def _signature_shape(types):
    result, *parameters = types
    if len(parameters) == 1 and getattr(parameters[0], "name", None) == "void":
        parameters = []
    return tuple(
        _shape(t, getattr(t, "qualifiers", None)) for t in (result, *parameters)
    )


def _function_shape(function):
    return (
        _shape(function.return_type, None),
        *(_shape(parameter_type(p), p.qualifiers) for p in function.parameters or []),
    )


def _visible_functions(program):
    """The types of the program's ``[[visible]]`` functions, each with the functions that have them, in order."""
    found = {}
    for function in iter_functions(program):
        if is_visible_function(function) and function.body is not None:
            found.setdefault(_function_shape(function), []).append(function)
    return found


def _held_table(node):
    return FunctionTableCallError(
        "a table of functions in a structure, an array or a variable has no form in a target without pointers to "
        "functions: give the table a buffer of its own",
        span=getattr(node, "source_location", None),
    )


class _TableCalls(ScopedWalker):
    """Sends each call through a table to the function that chooses by number."""

    infers_locals = True

    def __init__(self, program):
        super().__init__(program)
        self.functions = _visible_functions(program)
        self.choosers = {}
        self.words = None

    def types(self, expression):
        return table_signature(self.scope.node_type(expression))

    def visit(self, node):
        if isinstance(node, A.BinaryOpNode) and node.op in {"==", "!="}:
            self.compare_with_zero(node)
        if not isinstance(node, A.FunctionCallNode):
            return
        callee = node.function
        if isinstance(callee, A.MemberAccessNode) and callee.member == "size":
            if self.types(callee.object_expr) is not None:
                callee.member = "length"
            return
        if getattr(callee, "name", None) == _IS_NULL and len(node.arguments) == 1:
            if self.types(node.arguments[0]) is not None:
                # Every buffer of the other languages' programs is bound.
                node.function = A.IdentifierNode("bool")
                node.arguments = [A.LiteralNode(False, A.PrimitiveType("bool"))]
            return
        if not isinstance(callee, A.ArrayAccessNode):
            return
        types = self.types(callee.array_expr)
        if types is None:
            return
        if not isinstance(callee.array_expr, A.IdentifierNode):
            raise _held_table(node)
        name = callee.array_expr.name
        shape = _signature_shape(types)
        fitting = self.functions.get(shape)
        if not fitting:
            raise FunctionTableCallError(
                f"no [[visible]] function of this program fits the table '{name}', so a target without pointers to "
                "functions cannot tell which one a number of the table stands for",
                span=getattr(node, "source_location", None),
            )
        chooser = self.choosers.get(shape)
        if chooser is None:
            chooser = self.choosers[shape] = self.chooser(name, fitting)
        node.function = A.IdentifierNode(chooser.name)
        node.arguments = [callee, *node.arguments]

    def compare_with_zero(self, node):
        """``table[i] == nullptr`` asks for a number of 0."""
        for side, other in (("left", node.right), ("right", node.left)):
            null = getattr(node, side)
            if (
                getattr(null, "name", getattr(null, "value", None)) in _NULL
                and isinstance(other, A.ArrayAccessNode)
                and self.types(other.array_expr) is not None
            ):
                setattr(node, side, A.LiteralNode(0, A.PrimitiveType("uint")))

    def fresh_name(self, stem):
        if self.words is None:
            self.words = set(program_words(self.program).words)
        name, count = stem, 1
        while name in self.words:
            count += 1
            name = f"{stem}_{count}"
        self.words.add(name)
        return name

    def chooser(self, table, functions):
        """The function that calls the one of ``functions`` whose number, from 1 on, is its first argument."""
        pattern = functions[0]
        parameters = []
        for parameter in pattern.parameters or []:
            copied = copy.deepcopy(parameter)
            copied.attributes, copied.default_value = [], None
            parameters.append(copied)
        taken = {parameter.name for parameter in parameters}
        taken.update(function.name for function in functions)
        which = next(n for n in ("which", "which_function", "which_") if n not in taken)
        returns = getattr(pattern.return_type, "name", None) != "void"
        statements = []
        for number, function in enumerate(functions, 1):
            call = A.FunctionCallNode(
                A.IdentifierNode(function.name),
                [A.IdentifierNode(parameter.name) for parameter in parameters],
            )
            chosen = (
                [A.ReturnNode(call)] if returns else [A.ExpressionStatementNode(call)]
            )
            if number == len(functions):
                statements.extend(chosen)
                break
            if not returns:
                chosen.append(A.ReturnNode(None))
            uint = A.PrimitiveType("uint")
            is_it = A.BinaryOpNode(
                A.IdentifierNode(which), "==", A.LiteralNode(number, uint)
            )
            statements.append(A.IfNode(is_it, A.BlockNode(chosen)))
        return A.FunctionNode(
            self.fresh_name(f"call_{table}"),
            copy.deepcopy(pattern.return_type),
            [A.ParameterNode(which, A.PrimitiveType("uint")), *parameters],
            A.BlockNode(statements),
        )

    def add_functions(self):
        """Declare each new function behind the last one that it calls."""
        for shape, chooser in self.choosers.items():
            last = self.functions[shape][-1]
            for holder in (self.program.functions, *self.local_functions()):
                place = next((i for i, f in enumerate(holder) if f is last), None)
                if place is not None:
                    holder.insert(place + 1, chooser)
                    break

    def local_functions(self):
        for stage in program_stages(self.program):
            yield getattr(stage, "local_functions", None) or []


class _TableTypes:
    """Gives every declaration of a table the type of a buffer of numbers."""

    def __init__(self, program, functions):
        self.program = program
        self.functions = functions
        self.records = []

    def replace(self):
        entries = {
            id(stage.entry_point)
            for stage in program_stages(self.program)
            if getattr(stage, "entry_point", None) is not None
        }
        for variable in self.program.global_variables or []:
            self.resource(variable, "var_type", {})
        for function in iter_functions(self.program):
            owner = {"entryPoint": function.name} if id(function) in entries else None
            for parameter in function.parameters or []:
                self.resource(parameter, "param_type", owner)
        self.refuse_other_tables()
        return self.records

    def refuse_other_tables(self):
        """Refuse a table that is no buffer by itself, and leave out the structures with one that nothing uses."""
        holding = {}
        for structure in self.program.structs or []:
            if any(table_signature(node) is not None for node in structure.walk()):
                holding[structure.name] = structure
        kept = [s for s in self.program.structs or [] if s.name not in holding]
        self.program.structs = kept
        for node in self.program.walk():
            if table_signature(node) is not None:
                raise _held_table(node)
            if isinstance(node, A.NamedType) and node.name in holding:
                raise _held_table(holding[node.name])

    def resource(self, declaration, field, owner):
        """Change one declaration, and record it unless it is a parameter of a function that is no entry point."""
        types = table_signature(getattr(declaration, field, None))
        if types is None:
            return
        numbers = A.NamedType("StructuredBuffer", [A.PrimitiveType("uint")])
        setattr(declaration, field, numbers)
        if owner is None:
            return
        functions = self.functions.get(_signature_shape(types), [])
        names = [function.name for function in functions]
        self.records.append({**owner, "name": declaration.name, "functions": names})
