"""Constants the host supplies before a kernel runs, for the targets where no other constant can follow one.

``constant uint tile [[function_constant(3)]];`` in MSL has a value only once the host builds the pipeline (MSL 3.2
section 5.8.1), and ``constant uint twice = tile * 2;`` follows it. Some targets cannot declare the second:

* CUDA and HIP declare ``__constant__ uint tile;``, which the host writes through ``cuModuleGetGlobal`` or
  ``hipModuleGetGlobal``. No program-scope initializer may read it, because its value is not known when the module is
  compiled.
* OpenCL C and Mojo have no program-scope memory the host can name, so the constant is a kernel argument, as a
  ``uniform`` of the program is.
* rust-gpu reads a specialization constant, also one with a default value, only as a parameter of the entry point.

:func:`lower_host_constants` therefore replaces each read of a constant that follows a host constant with its
initializer, converted to the constant's type, and removes the declaration. A constant that is no scalar or vector is
refused when it follows one. On the targets other than rust-gpu, a constant with a default value, as GLSL's
``constant_id`` has, keeps the default.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.specialization_constants import (
    SpecializationConstantError,
    declares_specialization_id,
    identifier_names,
)
from .hub_types import type_from_node
from .rewrite import call, child_slots, clone, get_child, set_child
from .scoped_walk import program_stages

__all__ = ["lower_host_constants"]

_TARGETS = frozenset({"cuda", "hip", "opencl", "mojo"})
# Targets with specialization constants that no program-scope constant can follow.
_ENTRY_TARGETS = frozenset({"rust"})
_VECTORS = {
    "float": "vec",
    "half": "f16vec",
    "double": "dvec",
    "int": "ivec",
    "uint": "uvec",
    "bool": "bvec",
}
_CONSTANT_QUALIFIERS = frozenset({"const", "constant"})


def lower_host_constants(program, target) -> int:
    """Rewrite the host constants of ``program`` for ``target``; returns how many it declares."""
    target = str(target or "").lower()
    if target not in _TARGETS | _ENTRY_TARGETS:
        return 0
    if not isinstance(program, A.ShaderNode):
        return 0
    variables = [
        v
        for v in program.global_variables or []
        if isinstance(getattr(v, "name", None), str)
    ]
    if target in _ENTRY_TARGETS:
        supplied = [
            c
            for c in [*variables, *(program.constants or [])]
            if declares_specialization_id(c)
        ]
    else:
        supplied = [
            v
            for v in variables
            if v.initial_value is None and declares_specialization_id(v)
        ]
    if not supplied:
        return 0
    followers = _followers({v.name for v in supplied}, program, variables)
    _Inliner(followers, target).run_program(program)
    program.global_variables = [
        v for v in program.global_variables if getattr(v, "name", None) not in followers
    ]
    program.constants = [c for c in program.constants or [] if c.name not in followers]
    if target in _ENTRY_TARGETS:
        return len(supplied)
    for variable in supplied:
        variable.qualifiers = [
            q for q in variable.qualifiers or [] if q not in _CONSTANT_QUALIFIERS
        ] + ["uniform"]
        variable.attributes = [
            a
            for a in variable.attributes or []
            if not declares_specialization_id(_Attributes([a]))
        ]
    return len(supplied)


class _Attributes:
    def __init__(self, attributes):
        self.attributes = attributes


def _followers(names, program, variables):
    """``{name: (type, initializer)}`` of the constants whose value follows one of ``names``."""
    declared = [(c.name, c.const_type, c.value) for c in program.constants or []]
    declared += [
        (v.name, v.var_type, v.initial_value)
        for v in variables
        if _CONSTANT_QUALIFIERS & set(v.qualifiers or [])
    ]
    followers = {}
    reached = set(names)
    found = True
    while found:
        found = False
        for name, declared_type, value in declared:
            if name not in reached and identifier_names(value) & reached:
                followers[name] = (declared_type, value)
                reached.add(name)
                found = True
    return followers


def _constructor(type_node):
    """The conversion constructor of a scalar or vector type; None for another type."""
    if isinstance(type_node, A.VectorType):
        prefix = _VECTORS.get(getattr(type_node.element_type, "name", None))
        return None if prefix is None else f"{prefix}{type_node.size}"
    if type_from_node(type_node) is None or getattr(type_node, "generic_args", None):
        return None
    return type_node.name


class _Inliner:
    """Replaces the reads of the followers that no parameter or local of the same name hides."""

    def __init__(self, followers, target):
        self.followers = followers
        self.target = target

    def run_program(self, program):
        functions = list(program.functions or [])
        for stage in program_stages(program):
            functions += [*(stage.local_functions or []), stage.entry_point]
        for function in functions:
            if isinstance(function, A.FunctionNode) and function.body is not None:
                hidden = {p.name for p in function.parameters or []}
                self._statement(function, "body", None, hidden)

    def _statement(self, owner, field, key, hidden):
        node = get_child(owner, field, key)
        if isinstance(node, A.IdentifierNode):
            if node.name in self.followers and node.name not in hidden:
                set_child(owner, field, key, self.value(node.name))
            return
        if isinstance(node, (A.BlockNode, A.ForNode)):
            hidden = set(hidden)
        for slot in list(child_slots(node)):
            self._statement(node, *slot, hidden)
        if isinstance(node, A.VariableNode):
            hidden.add(node.name)

    def value(self, name):
        """The initializer of the constant ``name``, itself free of followers, as a value of its type."""
        declared_type, initializer = self.followers[name]
        spelling = _constructor(declared_type)
        if spelling is None:
            raise SpecializationConstantError(
                f"constant '{name}' follows a constant the host supplies, and {self.target} can compute only a scalar "
                "or a vector where it is read",
                target=self.target,
                constant_name=name,
                kind="dependent",
            )
        holder = call(spelling, [clone(initializer)])
        for slot in list(child_slots(holder)):
            self._statement(holder, *slot, set())
        return holder
