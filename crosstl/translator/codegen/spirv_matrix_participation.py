"""Prove that all invocations of a subgroup reach each native cooperative matrix instruction.

The structural SPIR-V validator cannot see a lane-dependent decision. Follow entry points into
helpers, retaining the uniform arguments of each call. Locals start out uniform and lose that
property on a varying write. At each loop, account for writes and exits that can change an
earlier decision on the next iteration.
"""

from .. import ast as A
from ..semantics.hub_types import call_name, is_pure_callee
from ..semantics.local_bindings import local_bindings
from ..semantics.rewrite import child_slots, get_child
from ..semantics.uniform_functions import uniform_functions
from .ast_walk import walk_ast_values
from .spirv_values import UnsupportedSPIRVFeatureError
from .spirv_written_parameters import output_arguments

_UNIFORM = {
    "gl_WorkGroupID",
    "gl_WorkGroupSize",
    "gl_NumWorkGroups",
    "gl_SubgroupID",
    "gl_SubgroupSize",
    "gl_NumSubgroups",
}
_LOOPS = (A.ForNode, A.WhileNode, A.DoWhileNode, A.LoopNode, A.ForInNode)
_EXPRESSIONS = (
    A.BinaryOpNode,
    A.UnaryOpNode,
    A.CastNode,
    A.MemberAccessNode,
    A.SwizzleNode,
    A.ArrayAccessNode,
    A.TernaryOpNode,
    A.ConstructorNode,
)
_EXITS = {A.BreakNode: "break", A.ContinueNode: "continue", A.ReturnNode: "return"}


def _children(node):
    if isinstance(node, A.AssignmentNode):
        # Diagnose the operation that produces a value before the store of that value.
        yield "value", node.value
        yield "target", node.target
        return
    for field, slot in child_slots(node):
        child = get_child(node, field, slot)
        if not isinstance(child, A.TypeNode):
            yield field, child


class UnverifiedMatrixParticipation(UnsupportedSPIRVFeatureError):
    """A subgroup may be incomplete even if the generated instructions would validate."""

    project_diagnostic_code = "project.translate.spirv-cooperative-matrix-unverified"
    uniformity = "unverified"
    reason = "subgroup-participation"


def _refuse(node, operation, reason):
    error = UnverifiedMatrixParticipation(
        f"cooperative-matrix-{operation}-control-flow",
        f"SPIR-V requires statically unconditional subgroup participation for {operation}. "
        f"The controlling expression depends on {reason}.",
        missing_capabilities=(
            f"spirv.cooperative_matrix.{operation}-uniform-control-flow",
        ),
        source_location=node.source_location,
    )
    error.operation = operation
    error.controlling_expression = reason
    error.matrix_type = getattr(node, "result_type", None)
    raise error


class _Function:
    def __init__(self, program, function, parameters):
        self.program = program
        self.function = function
        self.bindings = local_bindings(function.body)
        self.parameters = parameters
        self.matrices = {
            param.name
            for param in function.parameters or ()
            if isinstance(param.param_type, A.CooperativeMatrixType)
        }
        self.varying = {}

    def key(self, node):
        binding = self.bindings.get(id(node))
        return id(binding[1]) if binding else node.name

    def reason(self, node):
        """The first operand that prevents a proof of subgroup uniformity."""
        if node is None or isinstance(node, A.LiteralNode):
            return None
        if isinstance(node, A.BuiltinVariableNode):
            return None if node.builtin_name in _UNIFORM else node.builtin_name
        if isinstance(node, A.IdentifierNode):
            key = self.key(node)
            if key in self.varying:
                return self.varying[key]
            if isinstance(key, int):
                return None
            if key in self.parameters:
                return self.parameters[key]
            return None if key in self.program.uniform else key
        if isinstance(node, A.FunctionCallNode):
            name = call_name(node)
            if name in self.program.functions:
                if name not in self.program.pure:
                    return name
            elif not is_pure_callee(name):
                return name or "an indirect call"
            children = node.arguments or ()
        elif isinstance(node, _EXPRESSIONS):
            children = (child for _, child in _children(node))
        else:
            return type(node).__name__
        for child in children:
            reason = self.reason(child)
            if reason:
                return reason
        return None

    def write(self, target, reason):
        if not reason:
            return
        while isinstance(
            target, (A.MemberAccessNode, A.SwizzleNode, A.ArrayAccessNode)
        ):
            target = next((n for _, n in _children(target)), None)
        if isinstance(target, A.IdentifierNode):
            self.varying.setdefault(self.key(target), reason)

    def call(self, node, cause):
        name = call_name(node)
        arguments = node.arguments or ()
        if name in ("discard", "clip") and name not in self.program.functions:
            return cause or (self.reason(arguments[0]) if arguments else None)
        for argument in output_arguments(self.program.codegen, node):
            self.write(argument, name or "an output argument")
        termination = None
        for helper in self.program.functions.get(name, ()):
            if helper.body is None:
                continue
            parameters = {}
            for i, param in enumerate(helper.parameters or ()):
                argument = arguments[i] if i < len(arguments) else None
                parameters[param.name] = (
                    self.reason(argument) if argument else param.name
                )
            killed = self.program.check(helper, parameters, cause)
            termination = termination or killed
        return termination

    def loop(self, node, cause):
        """A varying exit or write may change who reaches the next iteration."""
        if isinstance(node, A.ForNode) and node.init is not None:
            initial = self.visit(node.init, cause)
            cause = cause or next(iter(initial.values()), None)
        if isinstance(node, A.ForInNode):
            cause = cause or "a range loop"
        condition = getattr(node, "condition", None)
        while True:
            before = len(self.varying), cause
            cause = cause or self.reason(condition)
            exits = {}
            for field, child in _children(node):
                if field == "init":
                    continue
                nested = cause
                if child is condition and isinstance(child, A.CooperativeMatrixOpNode):
                    nested = cause or "the loop condition"
                exits.update(self.visit(child, nested))
            cause = cause or next(iter(exits.values()), None)
            if before == (len(self.varying), cause):
                exits.pop("break", None)
                exits.pop("continue", None)
                return exits

    def visit(self, node, cause):
        """Return nonuniform exits that still affect the caller of this region."""
        if isinstance(node, _LOOPS):
            return self.loop(node, cause)
        if isinstance(node, A.CooperativeMatrixOpNode):
            if cause:
                _refuse(node, node.operation, cause)
            self.program.proven.add(id(node))
        elif isinstance(node, A.IdentifierNode):
            if node.name == "discard" and cause:
                return {"terminate": cause}
            binding = self.bindings.get(id(node))
            matrix = (
                isinstance(binding[1].var_type, A.CooperativeMatrixType)
                if binding
                else node.name in self.matrices
            )
            if cause and matrix:
                _refuse(node, "access", cause)
            return {}
        elif isinstance(node, A.VariableNode):
            reason = cause or (
                self.reason(node.initial_value)
                if node.initial_value is not None
                else node.name
            )
            if reason:
                self.varying.setdefault(id(node), reason)
        elif isinstance(node, A.AssignmentNode):
            self.write(
                node.target,
                cause or self.reason(node.value) or self.reason(node.target),
            )
        elif isinstance(node, A.UnaryOpNode) and node.op in ("++", "--", "&"):
            self.write(node.operand, "an address taken" if node.op == "&" else cause)

        decision = cause
        if isinstance(node, (A.IfNode, A.TernaryOpNode)):
            decision = cause or self.reason(node.condition)
            for other in getattr(node, "else_if_conditions", ()) or ():
                decision = decision or self.reason(other)
        elif isinstance(node, (A.SwitchNode, A.MatchNode)):
            decision = cause or self.reason(node.expression)
            if isinstance(node, A.MatchNode):
                for arm in node.arms:
                    decision = decision or self.reason(arm.guard)
        elif isinstance(node, A.BinaryOpNode) and node.op in ("&&", "||"):
            decision = cause or self.reason(node.left)

        exits = {}
        for field, child in _children(node):
            nested = cause if field in ("condition", "expression", "left") else decision
            if isinstance(node, (A.BlockNode, A.CaseNode)):
                nested = cause or next(iter(exits.values()), None)
            exits.update(self.visit(child, nested))

        if isinstance(node, A.SwitchNode):
            exits.pop("break", None)
        elif type(node) in _EXITS and cause:
            exits[_EXITS[type(node)]] = cause
        elif isinstance(node, A.FunctionCallNode):
            killed = self.call(node, cause)
            if killed:
                exits["terminate"] = killed
        return exits

    def check(self, cause):
        # A helper's early return rejoins its caller. Termination does not.
        return self.visit(self.function.body, cause).get("terminate")


class _Program:
    def __init__(self, codegen, ast, stages):
        self.proven = set()
        self.active = set()
        self.results = {}
        self.codegen = codegen
        self.functions = codegen.function_nodes_by_name
        self.uniform = _UNIFORM | {c.name for c in getattr(ast, "constants", ()) or ()}
        for scope in [ast, *stages]:
            variables = getattr(scope, "global_variables", None) or getattr(
                scope, "local_variables", ()
            )
            for variable in variables or ():
                qualifiers = set(getattr(variable, "qualifiers", ()) or ())
                attributes = {a.name for a in getattr(variable, "attributes", ()) or ()}
                if (
                    qualifiers & {"uniform", "constant"}
                    or "constant_id" in attributes
                    or (
                        "const" in qualifiers
                        and isinstance(variable.initial_value, A.LiteralNode)
                    )
                ):
                    self.uniform.add(variable.name)
        self.pure = uniform_functions(ast, self.uniform)

    def check(self, function, parameters, cause):
        key = id(function), tuple(parameters.values()), cause
        if key in self.results:
            return self.results[key]
        if id(function) in self.active:
            _refuse(function, "call", "a recursive call to " + function.name)
        self.active.add(id(function))
        self.results[key] = _Function(self, function, parameters).check(cause)
        self.active.remove(id(function))
        return self.results[key]


def prove_matrix_participation(codegen, ast, functions):
    """Identify the operations with proven participation on every path from an entry point."""
    if not any(
        isinstance(n, (A.CooperativeMatrixType, A.CooperativeMatrixOpNode))
        for n in walk_ast_values(ast)
    ):
        return set()
    stages = getattr(ast, "stages", None) or {}
    if isinstance(stages, dict):
        stages = stages.values()
    program = _Program(codegen, ast, stages)
    entries = {id(s.entry_point) for s in stages}
    for function in functions:
        if function.body and (
            id(function) in entries or codegen.function_is_entry_point(function)
        ):
            program.check(
                function, {p.name: p.name for p in function.parameters or ()}, None
            )
    return program.proven
