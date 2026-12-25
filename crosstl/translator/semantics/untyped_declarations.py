"""Declarations outside functions that write no type get the type of their initializer.

``let scale = 2.0;`` and ``var count = 3;`` at shader or stage scope reached the generators without a type. HLSL and
GLSL output left the declaration out and still read the name, and SPIR-V refused it. :func:`type_untyped_declarations`
writes the type each initializer has, as Rust's ``const`` and WGSL's ``let`` and ``var`` would, before a pass or a
generator reads the declaration. The initializer may read the declarations before it.

A ``let`` without ``mut`` cannot change, so one whose initializer is a constant expression becomes a constant:
``let N = 4;`` can size an array, and a program-scope one is not a uniform the host can set. An initializer whose type
is not known, such as an empty array, is refused, at stage scope with :class:`UntypedDeclarationError`.
"""

from __future__ import annotations

from copy import deepcopy

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .array_values import type_from_spelling
from .builtin_type_names import vector_type_name
from .declared_identifiers import recorded_undeclared_identifier
from .hub_types import call_name, iter_structs
from .initializer_shapes import value_shape_walker
from .scoped_walk import program_stages
from .static_locals import _constant_names, _is_constant

__all__ = ["UntypedDeclarationError", "type_untyped_declarations"]

_SCALARS = {
    ("b", 1): "bool",
    ("i", 8): "int8_t",
    ("i", 16): "int16_t",
    ("i", 32): "int",
    ("i", 64): "int64_t",
    ("u", 8): "uint8_t",
    ("u", 16): "uint16_t",
    ("u", 32): "uint",
    ("u", 64): "uint64_t",
    ("f", 16): "half",
    ("f", 32): "float",
    ("f", 64): "double",
}

# The qualifiers of a module-scope and a stage-scope constant that every generator declares as one.
_PROGRAM_CONSTANT, _STAGE_CONSTANT = "constant", "const"


class UntypedDeclarationError(TranslationDiagnostic):
    """A declaration without a type whose initializer does not tell it."""

    # The program is incomplete CrossGL whatever the target, so the code names no target.
    code = CODE_PREFIX + "untyped-declaration"

    def __init__(self, target, name, *, source_location=None):
        self.source_location = source_location
        self.missing_capabilities = ()
        self.name = name
        super().__init__(
            f"declaration of '{name}' has no type and its initializer does not tell one; write it, as in "
            f"'let {name}: <type> = ...;'",
            target=target,
        )


def type_untyped_declarations(program, target) -> int:
    """Give each untyped declaration at shader or stage scope its type; returns how many were typed."""
    if not isinstance(program, A.ShaderNode):
        return 0
    variables = getattr(program, "global_variables", None) or []
    stages = list(program_stages(program))
    everything = [variables] + [
        getattr(stage, "local_variables", None) or [] for stage in stages
    ]
    if not any(_is_untyped(v) or _is_let(v) for group in everything for v in group):
        return 0
    typer = _Typer(program, target)
    typer.settle(variables, _PROGRAM_CONSTANT)
    for stage in stages:
        with typer.stage(stage):
            typer.settle(getattr(stage, "local_variables", None) or [], _STAGE_CONSTANT)
    return typer.typed


def _is_untyped(variable):
    return (
        type(variable) is A.VariableNode
        and variable.var_type is None
        and variable.initial_value is not None
    )


def _is_let(variable):
    return type(variable) is A.VariableNode and getattr(
        variable, "is_let_declaration", False
    )


class _Typer:
    def __init__(self, program, target):
        self.program = program
        self.target = target
        self.walker = value_shape_walker(program, target)
        self.scope = self.walker.scope
        self.structs = {struct.name for struct in iter_structs(program)}
        self.constants = _constant_names(program)
        # The constant arrays declared so far by a ``let``: name -> literal.
        self.arrays = {}
        self.typed = 0

    def stage(self, stage):
        return _StageScope(self, stage)

    def settle(self, variables, constant_qualifier):
        for variable in variables:
            if _is_untyped(variable):
                inferred = self.type_of(variable.initial_value)
                if inferred is None:
                    if (
                        constant_qualifier == _PROGRAM_CONSTANT
                        or recorded_undeclared_identifier(self.program) is not None
                    ):
                        # The generators refuse a program-scope one, and an undeclared name is the better diagnostic.
                        self.scope.declare(variable.name, None)
                        continue
                    raise UntypedDeclarationError(
                        self.target,
                        variable.name,
                        source_location=getattr(variable, "source_location", None),
                    )
                variable.var_type = variable.vtype = inferred
                self.typed += 1
            if (
                _is_let(variable)
                and not variable.qualifiers
                and self.is_constant(variable.initial_value)
            ):
                variable.qualifiers = [constant_qualifier]
                variable.is_mutable = False
                self.name_no_array(variable)
            if getattr(variable, "name", None) is None:
                continue
            self.scope.declare(variable.name, variable.var_type)
            if {"const", "constant"} & set(variable.qualifiers or []):
                self.constants.add(variable.name)
            else:
                self.constants.discard(variable.name)

    def is_constant(self, value):
        """:func:`~.static_locals._is_constant`, with the constructors of the program's structures."""
        if isinstance(value, A.FunctionCallNode) and call_name(value) in self.structs:
            return all(self.is_constant(argument) for argument in value.arguments or [])
        return _is_constant(value, self.constants)

    def name_no_array(self, variable):
        """Write the values of a constant array that is another one's name: HLSL initializes no array from a name."""
        value = variable.initial_value
        if isinstance(value, A.IdentifierNode) and value.name in self.arrays:
            variable.initial_value = deepcopy(self.arrays[value.name])
        if isinstance(variable.initial_value, A.ArrayLiteralNode):
            self.arrays[variable.name] = variable.initial_value

    def type_of(self, value):
        """The type of ``value`` as a new ``TypeNode``, or ``None`` when it is not known."""
        if isinstance(value, A.ArrayLiteralNode):
            element = self.type_of(value.elements[0]) if value.elements else None
            if element is None:
                return None
            return A.ArrayType(
                element,
                A.LiteralNode(len(value.elements), A.PrimitiveType("int")),
            )
        if isinstance(value, A.ConstructorNode):
            return deepcopy(value.constructor_type)
        if isinstance(value, A.CastNode):
            return deepcopy(value.target_type)
        if isinstance(value, A.TernaryOpNode) and self.scope.infer(value) is None:
            return self.type_of(value.true_expr)
        if isinstance(value, A.FunctionCallNode):
            name = call_name(value)
            if name in self.structs:
                return A.NamedType(name, deepcopy(value.generic_args or []))
            returned = self.scope.functions.get(name)
            if returned is not None:
                return deepcopy(returned)
            if name.endswith("]"):
                # An array constructor, ``float[2](1.0, 2.0)``.
                return type_from_spelling(name)
        declared = self.scope.node_type(value)
        if declared is not None:
            return deepcopy(declared)
        shape = self.walker.value_shape(value)
        if shape is not None and shape[0] == "matrix":
            return type_from_spelling(shape[-1])
        hub = self.scope.infer(value)
        if hub is not None:
            scalar = _SCALARS.get((hub.kind, hub.bits))
            if scalar is None:
                return None
            return type_from_spelling(
                scalar if hub.lanes == 1 else vector_type_name(scalar, hub.lanes)
            )
        if shape is not None and shape[0] == "vector":
            return type_from_spelling(shape[-1])
        return None


class _StageScope:
    """The names one stage declares, on top of the program's."""

    def __init__(self, typer, stage):
        self.typer, self.stage = typer, stage

    def __enter__(self):
        self.constants = set(self.typer.constants)
        self.arrays = dict(self.typer.arrays)
        self.typer.scope.push()
        for cbuffer in getattr(self.stage, "local_cbuffers", None) or []:
            self.typer.scope.declare_cbuffer(cbuffer)

    def __exit__(self, *_error):
        self.typer.scope.pop()
        self.typer.constants = self.constants
        self.typer.arrays = self.arrays
