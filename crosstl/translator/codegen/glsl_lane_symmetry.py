"""Workgroup-uniform collectives of lane-symmetric values, in GLSL software subgroups.

GLSL software subgroups synchronize the whole workgroup, so every invocation must
reach each collective. The control flow proofs accept exits and loops decided by
values that are uniform by construction. ``lane_symmetry.py`` proves more: when each
subgroup is full and runs the same lane-symmetric computation, a reduction gives every
subgroup the same result, and a loop or helper that leaves on it leaves in every
invocation together (#2546).

:func:`lane_symmetry_facts` runs that analysis from the compute entry point down its
calls, and records the nodes the proofs in ``GLSL_codegen.py`` and
``opengl_subgroup_control_flow.py`` accept because of it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..ast import (
    ASTNode,
    BinaryOpNode,
    BlockNode,
    BreakNode,
    ContinueNode,
    FunctionCallNode,
    IfNode,
    PointerType,
    ReferenceType,
    ReturnNode,
    TernaryOpNode,
    WaveOpNode,
)
from .array_utils import evaluate_literal_int_expression
from .lane_symmetry import (
    SYMMETRIC,
    UNIFORM,
    LaneSymmetryAnalysis,
    SymmetryRules,
)

__all__ = ["LaneSymmetryFacts", "lane_symmetry_facts"]


_REDUCTIONS = frozenset(
    {
        "WaveActiveSum",
        "WaveActiveProduct",
        "WaveActiveMin",
        "WaveActiveMax",
        "WaveActiveAllTrue",
        "WaveActiveAnyTrue",
    }
)


@dataclass
class LaneSymmetryFacts:
    """Nodes, by id, that every invocation of the workgroup agrees on."""

    # Expressions built from a collective whose value is the same everywhere.
    expressions: set = field(default_factory=set)
    # Returns, breaks and continues that every invocation takes together.
    exits: set = field(default_factory=set)
    # Calls in conditions that every invocation reaches together, with the positions of
    # the arguments that are the same everywhere.
    calls: dict = field(default_factory=dict)

    def add_arguments(self, codegen, function, arguments):
        """Add the proven positions of ``function``'s calls to ``arguments``."""
        for call in codegen.walk_ast(function.body):
            if id(call) in self.calls:
                arguments.setdefault(id(call), set()).update(self.calls[id(call)])


def _rules(codegen, functions_by_id):
    analysis = codegen.glsl_software_subgroup_uniform_returns
    invocations = codegen.glsl_software_subgroup_workgroup_invocation_count
    width = codegen.software_subgroup_width

    def collective(node):
        if isinstance(node, WaveOpNode):
            operation = node.operation
        elif isinstance(node, FunctionCallNode):
            name = codegen.function_call_name(node)
            if name in codegen.function_return_types:
                return None
            operation = codegen.glsl_wave_operation_name(name)
        else:
            return None
        return operation if operation in codegen.GLSL_WAVE_INTRINSIC_ARITIES else None

    def storage_parameter(parameter):
        declared = parameter.param_type
        if isinstance(declared, PointerType):
            return True
        if isinstance(declared, ReferenceType):
            return declared.address_space not in {None, "", "thread"}
        return bool(analysis.resource_type(declared, parameter, read_only=False))

    def written_parameter(parameter):
        return isinstance(parameter.param_type, ReferenceType) or bool(
            set(codegen.glsl_parameter_qualifiers(parameter)) & {"out", "inout"}
        )

    def private_reference(parameter):
        return (
            written_parameter(parameter)
            and not storage_parameter(parameter)
            and (
                isinstance(parameter.param_type, ReferenceType)
                or bool(analysis.value_type(parameter.param_type))
            )
        )

    def seeded_parameter(parameter):
        return not written_parameter(parameter) and bool(
            analysis.value_type(parameter.param_type)
            or analysis.resource_type(parameter.param_type, parameter)
        )

    def call_writes(call):
        writes = codegen.glsl_software_subgroup_call_mutations.get(id(call))
        if writes is not None:
            return writes
        return codegen.glsl_software_subgroup_expression_identifier_names(
            list(call.arguments or [])
        )

    return SymmetryRules(
        walk=codegen.walk_ast,
        map_operator=codegen.map_operator,
        collective=collective,
        call_target=lambda call: functions_by_id.get(
            codegen.glsl_software_subgroup_resolved_call_targets.get(id(call))
        ),
        pure_call=lambda call: id(call)
        in codegen.glsl_software_subgroup_uniform_call_ids,
        call_dependencies=analysis.dependencies,
        volatile=lambda declaration: any(
            analysis._qualified(node, {"volatile"})
            for node in (declaration, getattr(declaration, "var_type", None))
        ),
        storage_parameter=storage_parameter,
        private_reference=private_reference,
        storage_load=analysis.storage_load,
        constant_int=lambda expression: evaluate_literal_int_expression(
            expression, codegen.glsl_active_literal_int_constants()
        ),
        call_writes=call_writes,
        seeded_parameter=seeded_parameter,
        width=width,
        full_subgroups=bool(invocations) and invocations % width == 0,
        reductions=_REDUCTIONS,
        broadcasts=frozenset({"WaveReadLaneAt"}),
        lane_preserving=frozenset(
            {
                *codegen.GLSL_SOFTWARE_SUBGROUP_SCANS,
                *codegen.GLSL_SOFTWARE_SUBGROUP_RELATIVE_SHUFFLES,
            }
        ),
    )


def _calls_whenever_evaluated(codegen, condition, uniform):
    """The calls every invocation makes when all of them evaluate ``condition``.

    A call under a conditional operator, or in the right operand of ``&&`` or
    ``||``, runs only where the operator selects it, so it counts only when
    ``uniform`` proves that every invocation selects it alike.
    """
    calls = []
    pending = [condition]
    while pending:
        node = pending.pop()
        if not isinstance(node, ASTNode):
            continue
        if isinstance(node, TernaryOpNode):
            pending.append(node.condition)
            if uniform(node.condition):
                pending += [node.true_expr, node.false_expr]
        elif isinstance(node, BinaryOpNode) and codegen.map_operator(node.operator) in {
            "&&",
            "||",
        }:
            pending.append(node.left)
            if uniform(node.left):
                pending.append(node.right)
        else:
            if isinstance(node, FunctionCallNode):
                calls.append(node)
            pending += node.child_nodes()
    return calls


def _condition_calls(codegen, body, uniform):
    """The ids of calls in the condition of an ``if`` outside loops."""
    calls = set()
    pending = [body]
    while pending:
        node = pending.pop()
        if isinstance(node, list):
            pending.extend(node)
        elif isinstance(node, BlockNode):
            pending.extend(node.statements)
        elif isinstance(node, IfNode):
            pending += [node.if_body, node.else_body, *(node.else_if_bodies or [])]
            calls.update(
                id(call)
                for call in _calls_whenever_evaluated(codegen, node.condition, uniform)
            )
    return calls


def _callers_first(entry_id, edges, skipped):
    """The functions ``entry_id`` reaches, callers first; None if any recurse."""
    order, state = [], {}

    def visit(function_id):
        state[function_id] = "open"
        for call, target in edges.get(function_id, ()):
            if id(call) in skipped or state.get(target) == "closed":
                continue
            if state.get(target) == "open" or not visit(target):
                return False
        state[function_id] = "closed"
        order.append(function_id)
        return True

    return order[::-1] if visit(entry_id) else None


def lane_symmetry_facts(codegen, ast, entry, functions_by_id, edges, entry_seeds):
    """The :class:`LaneSymmetryFacts` of the program that starts at ``entry``.

    ``edges`` maps a function id to its ``(call, target id)`` pairs, and
    ``entry_seeds`` names what the entry point starts with that is the same in
    every invocation.
    """
    facts = LaneSymmetryFacts()
    program_seeds = codegen.glsl_software_subgroup_uniform_seed_names(ast, None)
    skipped = getattr(codegen, "glsl_software_subgroup_dead_node_ids", set())
    order = _callers_first(id(entry), edges, skipped)
    if order is None:
        return facts
    analysis = LaneSymmetryAnalysis(_rules(codegen, functions_by_id))
    resource_names = codegen.glsl_software_subgroup_resource_names
    # The levels of each function's parameters, and whether every subgroup enters it
    # with the same lanes.
    levels = {}
    symmetric_entries = {id(entry): True}
    for function_id in order:
        function = functions_by_id[function_id]
        parameters = list(function.parameters or [])
        is_entry = function is entry
        local_facts = codegen.glsl_software_subgroup_exit_facts(
            function, entry_seeds if is_entry else program_seeds, is_entry
        )
        own_names = {parameter.name for parameter in parameters}
        seeds = {
            name: UNIFORM
            for name in local_facts["uniform_names"] - local_facts["mutable_names"]
            if is_entry or name not in own_names
        }
        if "gl_SubgroupInvocationID" not in own_names | local_facts["mutable_names"]:
            seeds["gl_SubgroupInvocationID"] = SYMMETRIC
        for index, parameter in enumerate(parameters):
            if parameter.name in local_facts["mutable_names"]:
                seeds.pop(parameter.name, None)
                continue
            if is_entry:
                semantic = codegen.map_semantic(codegen.semantic_from_node(parameter))
                if semantic == "gl_SubgroupInvocationID":
                    seeds[parameter.name] = SYMMETRIC
            elif analysis.rules.seeded_parameter(parameter):
                level = levels[function_id][index]
                if level >= SYMMETRIC:
                    seeds[parameter.name] = level
        symmetry = analysis.analyze(function, seeds, symmetric_entries[function_id])
        for node in codegen.walk_ast(function.body):
            if (
                isinstance(node, ASTNode)
                and symmetry.level(node) == UNIFORM
                and symmetry.collective_derived(node)
            ):
                facts.expressions.add(id(node))
            if (
                isinstance(node, (ReturnNode, BreakNode, ContinueNode))
                and symmetry.reach(node) == UNIFORM
            ):
                facts.exits.add(id(node))
        conditions = _condition_calls(
            codegen,
            function.body,
            lambda condition, symmetry=symmetry: symmetry.level(condition) == UNIFORM,
        )
        for call, target in edges.get(function_id, ()):
            if id(call) in skipped:
                continue
            passed = [symmetry.level(argument) for argument in call.arguments]
            uniform_call = symmetry.reach(call) == UNIFORM
            if uniform_call and id(call) in conditions:
                facts.calls[id(call)] = {
                    index for index, level in enumerate(passed) if level == UNIFORM
                }
            if not uniform_call:
                # A value uniform among the invocations of one call can differ between
                # calls that only some reach.
                passed = [min(level, SYMMETRIC) for level in passed]
            known = levels.get(target)
            levels[target] = (
                passed if known is None else [min(pair) for pair in zip(known, passed)]
            )
            symmetric_entries[target] = symmetric_entries.get(
                target, True
            ) and symmetry.entered_symmetrically(call)
    codegen.glsl_software_subgroup_resource_names = resource_names
    return facts
