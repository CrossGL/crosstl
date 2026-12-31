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


def _shared_argument_names(program):
    """Entry point -> the globals and constant buffers that stand for its arguments, where another's has its name."""
    owners, users = {}, {}
    for declaration in [
        *(getattr(program, "global_variables", None) or []),
        *(getattr(program, "cbuffers", None) or []),
    ]:
        owner = (getattr(declaration, "annotations", None) or {}).get("entry_argument")
        if not isinstance(owner, str):
            continue
        members = getattr(declaration, "members", None)
        names = {m.name for m in members} if members else {declaration.name}
        owners.setdefault(owner, []).append((declaration, names))
        for name in names:
            users.setdefault(name, set()).add(owner)
    return {
        owner: [d for d, names in found if any(len(users[n]) > 1 for n in names)]
        for owner, found in owners.items()
    }


# Skip nested declarations and open block scopes according to the concrete node
# type. Nodes of the same type need not share children or even the same fields.
_SKIP, _SCOPED, _PLAIN = range(3)
_WALK_KINDS = {type(None): _SKIP}


def _walk_kind(node_type):
    if issubclass(node_type, (A.FunctionNode, A.StructNode)):
        kind = _SKIP
    elif issubclass(node_type, (A.BlockNode, A.ForNode)):
        kind = _SCOPED
    else:
        kind = _PLAIN
    _WALK_KINDS[node_type] = kind
    return kind


class ScopedWalker:
    """Visits every node of every function body after its children, tracking declarations in a :class:`TypeScope`.

    Program constants, globals and constant buffers are in scope everywhere, and in an entry point the ones that stand
    for its own arguments hide those of other entry points with the same names; a stage's variables and constant
    buffers within the functions of that stage; parameters and block-local declarations as they appear. Subclasses
    override :meth:`visit`. With :attr:`infers_locals` a local declared without a type (``let x = f(y)``) has the
    type its initializer is inferred to have.

    A pass that only replaces existing children can implement ``visit_slots(node, slots)`` instead. It receives
    the nonempty slot list used for the descent, after all children and before declaring a local. Read the slots'
    current values so replacements of later siblings are visible. Set ``visit_empty_slots`` when the visitor must
    also see nodes without children, such as a call with no arguments. Use the regular hooks when a pass can
    change which slots exist during the descent.
    """

    visit_slots = None
    visit_empty_slots = False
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
            self._declare_variable(variable)
        for cbuffer in getattr(program, "cbuffers", None) or []:
            self.scope.declare_cbuffer(cbuffer)
        self._entry_declarations = _shared_argument_names(program)

    def _declare_variable(self, variable):
        if getattr(variable, "is_type_alias", False):
            # ``typedef float Real;`` declares a type, and no value has its name.
            return
        self.scope.declare(variable.name, self.declared_type(variable))
        self.scope.declare_block_members(variable)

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
        for declaration in self._entry_declarations.get(function.name, ()):
            if isinstance(declaration, A.VariableNode):
                self._declare_variable(declaration)
            else:
                scope.declare_cbuffer(declaration)
        if stage is not None:
            for variable in getattr(stage, "local_variables", None) or []:
                if getattr(variable, "name", None) is None:
                    continue
                self._declare_variable(variable)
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
        kind = _WALK_KINDS.get(type(node))
        if kind is None:
            kind = _walk_kind(type(node))
        if kind == _SKIP:
            return
        if kind == _SCOPED:
            self.scope.push()
        slots = child_slot_list(node)
        for field, key in slots:
            self._walk(
                getattr(node, field) if key is None else get_child(node, field, key)
            )
        declaration = isinstance(node, A.VariableNode)
        if self.visit_slots is not None:
            if slots or self.visit_empty_slots:
                self.visit_slots(node, slots)
        elif declaration:
            self.visit_declaration(node)
        else:
            self.visit(node)
        if declaration:
            self.declare(node)
        if kind == _SCOPED:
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
