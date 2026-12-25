"""A post-order walk over every function body with the declarations in scope, for rule passes that need types."""

from __future__ import annotations

from .. import ast as A
from .hub_types import TypeScope
from .rewrite import child_slot_list, get_child

__all__ = ["ScopedWalker", "parameter_type", "program_stages"]


def parameter_type(parameter):
    declared = getattr(parameter, "param_type", None)
    return declared if declared is not None else getattr(parameter, "var_type", None)


def program_stages(program):
    stages = getattr(program, "stages", None) or {}
    return list(stages.values()) if isinstance(stages, dict) else list(stages)


class ScopedWalker:
    """Visits every node of every function body after its children, tracking declarations in a :class:`TypeScope`.

    Program constants, globals and constant buffers are in scope everywhere; a stage's variables and constant
    buffers within the functions of that stage; parameters and block-local declarations as they appear. Subclasses
    override :meth:`visit`. With :attr:`infers_locals` a local declared without a type (``let x = f(y)``) has the
    type its initializer is inferred to have.
    """

    infers_locals = False
    scope_type = TypeScope

    def __init__(self, program):
        self.program = program
        self.scope = self.scope_type(program)
        for constant in getattr(program, "constants", None) or []:
            # A constant buffer built as a structure has no type of its own here.
            if getattr(constant, "const_type", None) is not None:
                self.scope.declare(constant.name, constant.const_type)
        for variable in getattr(program, "global_variables", None) or []:
            # Layout declarations share the list and declare no value.
            if getattr(variable, "name", None) is None:
                continue
            self.scope.declare(variable.name, self.declared_type(variable))
            self.scope.declare_block_members(variable)
        for cbuffer in getattr(program, "cbuffers", None) or []:
            self.scope.declare_cbuffer(cbuffer)

    def declared_type(self, declaration):
        """The type a parameter or a variable is declared with; a subclass may read more from the declaration."""
        return parameter_type(declaration)

    def run_program(self):
        for function in getattr(self.program, "functions", None) or []:
            if isinstance(function, A.FunctionNode):
                self.run(function, None)
        for stage in program_stages(self.program):
            for function in getattr(stage, "local_functions", None) or []:
                if isinstance(function, A.FunctionNode):
                    self.run(function, stage)
            entry = getattr(stage, "entry_point", None)
            if isinstance(entry, A.FunctionNode):
                self.run(entry, stage)

    def run(self, function, stage):
        if getattr(function, "body", None) is None:
            return
        scope = self.scope
        scope.push()
        if stage is not None:
            for variable in getattr(stage, "local_variables", None) or []:
                if getattr(variable, "name", None) is None:
                    continue
                scope.declare(variable.name, self.declared_type(variable))
                scope.declare_block_members(variable)
            for cbuffer in getattr(stage, "local_cbuffers", None) or []:
                scope.declare_cbuffer(cbuffer)
        scope.push()
        for parameter in function.parameters or []:
            scope.declare(
                getattr(parameter, "name", None), self.declared_type(parameter)
            )
        self._walk(function.body)
        scope.pop()
        scope.pop()

    def _walk(self, node):
        if node is None or isinstance(node, (A.FunctionNode, A.StructNode)):
            return
        scoped = isinstance(node, (A.BlockNode, A.ForNode))
        if scoped:
            self.scope.push()
        for field, key in child_slot_list(node):
            self._walk(get_child(node, field, key))
        if isinstance(node, A.VariableNode):
            self.visit_declaration(node)
            self.declare(node)
        else:
            self.visit(node)
        if scoped:
            self.scope.pop()

    def declare(self, node):
        """Called once per variable declared in a body, after the nodes of its initializer; names it in its scope."""
        declared = node.var_type
        if self.infers_locals and (
            declared is None or getattr(declared, "name", None) == "auto"
        ):
            declared = self.scope.infer(node.initial_value) or declared
        self.scope.declare(node.name, declared)

    def visit(self, node):
        """Called once per non-declaration node, after its children."""

    def visit_declaration(self, node):
        """Called once per declaration of a local variable, after its initializer and before it is in scope."""
