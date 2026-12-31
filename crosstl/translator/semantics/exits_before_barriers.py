"""Keep the invocations that return early in step with a workgroup barrier.

CUDA's ``__syncthreads()`` waits for the threads of the block that have not returned, and Apple GPUs treat
``threadgroup_barrier`` the same way, so kernels leave before a barrier::

    if (row >= rows) return;
    ... threadgroup_barrier(mem_flags::mem_threadgroup); ...

Every other target needs all invocations of the workgroup to reach the barrier. HLSL's
``GroupMemoryBarrierWithGroupSync`` and GLSL's ``barrier()`` are undefined in non-uniform control flow (GLSL 4.60 section
8.16, HLSL "GroupMemoryBarrierWithGroupSync"), as is SPIR-V's ``OpControlBarrier`` when some invocations have ended, and
a WGSL module with such a barrier is an error (WGSL section 15.2, "Uniformity").

Here a return that only some invocations take clears a flag instead::

    bool still_running = !(row >= rows);
    if (still_running) { ... }
    workgroupBarrier();
    if (!still_running) return;
    ...

The invocations that left run the barriers, the loops and branches that hold them, and the statements that compute
those loops' and branches' conditions, and nothing else. That needs the conditions to have one value in the whole
workgroup (:class:`_Uniformity`) and the loops to end by themselves. A function that does not meet this keeps its
returns. One with subgroup operations does too in HLSL and GLSL, whose software subgroups converge its exits themselves
(:mod:`..codegen.subgroup_control_flow`). The other targets have them in hardware, for the invocations still running.
"""

from __future__ import annotations

import re
from contextlib import contextmanager

from .. import ast as A
from .binding_constants import SPECIALIZATION_INDEX_ATTRIBUTES
from .builtin_input_reads import stage_entries
from .enum_values import enumerator_names
from .hub_types import call_name, is_pure_callee, iter_functions, iter_structs
from .rewrite import child_values, clone
from .static_locals import zero_value
from .uniform_functions import uniform_functions
from .unwritten_buffers import unwritten_buffers
from .workgroup_uniform_load import FUNCTION as UNIFORM_LOAD
from .workgroup_uniform_load import PREFIX as UNIFORM_LOAD_HELPER

__all__ = ["SOFTWARE_SUBGROUPS", "TARGETS", "drop_uncalled", "keep_barriers_in_step"]

TARGETS = frozenset({"directx", "opencl", "opengl", "rust", "slang", "vulkan", "wgsl"})
SOFTWARE_SUBGROUPS = frozenset({"directx", "opengl"})
FLAG = "still_running"
IN_STEP = "in_step"
# Counts the invocations that go on with a loop (:mod:`.uneven_loop_rounds`), which ends once it stands still.
ROUNDS = "uneven_rounds"

_BARRIERS = frozenset(
    "barrier workgroupBarrier workgroupExecutionBarrier storageBarrier textureBarrier GroupMemoryBarrierWithGroupSync "
    "DeviceMemoryBarrierWithGroupSync AllMemoryBarrierWithGroupSync".split()
)
# Fences order the memory accesses of the invocation that runs them, so running one more changes nothing. They stay
# beside the barrier they belong to, which the generators merge them with.
_FENCES = frozenset(
    "memoryBarrier memoryBarrierShared memoryBarrierBuffer memoryBarrierImage groupMemoryBarrier allMemoryBarrier "
    "deviceMemoryBarrier GroupMemoryBarrier DeviceMemoryBarrier AllMemoryBarrier".split()
)
# WGSL has none of these: its barriers for one kind of memory wait for the whole workgroup, and so do the ones that
# stand in for a subgroup's.
_WGSL_BARRIERS = _FENCES | frozenset(
    "subgroupBarrier subgroupMemoryBarrier subgroupMemoryBarrierBuffer subgroupMemoryBarrierImage "
    "subgroupMemoryBarrierShared".split()
)
_SUBGROUP_PREFIXES = (
    "wave",
    "quad",
    "subgroup",
    "simd",
    "coop",
    "syncthreads",
    "gl_subgroup",
)
_UNIFORM_INPUTS = frozenset(
    {"gl_WorkGroupID", "gl_NumWorkGroups", "gl_WorkGroupSize", "SV_GroupID"}
)
_UNIFORM_RESOURCES = frozenset(
    {"ByteAddressBuffer", "ConstantBuffer", "StructuredBuffer", "TextureBuffer"}
)
_SHARED = frozenset({"groupshared", "shared", "threadgroup", "workgroup"})
_CONSTANT = frozenset({"const", "constexpr"})
_LOOPS = (A.ForNode, A.WhileNode, A.DoWhileNode, A.ForInNode, A.LoopNode)
_JUMPS = (A.BreakNode, A.ContinueNode)
_VALUES = (
    A.ArrayAccessNode, A.ArrayLiteralNode, A.BinaryOpNode, A.CastNode, A.ConstructorNode, A.MemberAccessNode,
    A.SwizzleNode, A.TernaryOpNode, A.UnaryOpNode,
)  # fmt: skip
# These common nodes can contain writes, but neither write nor change
# which invocations run their children. Keep the full check for subclasses.
_NESTED_WRITES_ONLY = (
    A.IdentifierNode,
    A.BinaryOpNode,
    A.ArrayAccessNode,
    A.MemberAccessNode,
    A.ExpressionStatementNode,
    A.BlockNode,
)


class _Unproven(Exception):
    """The function holds a barrier that not every invocation can be shown to reach."""


def _children(node):
    return child_values(node)


def _nodes(root, child_lists=None):
    pending = list(root) if isinstance(root, list) else [root]
    while pending:
        node = pending.pop()
        if node is not None:
            yield node
            children = _children(node)
            if child_lists is not None:
                child_lists[id(node)] = children
            pending.extend(children)


def _statements(body):
    if body is None:
        return []
    if isinstance(body, A.BlockNode):
        return body.statements
    return body if isinstance(body, list) else [body]


def _names(root):
    return {node.name for node in _nodes(root) if isinstance(node, A.IdentifierNode)}


def _expression(statement):
    if isinstance(statement, A.ExpressionStatementNode):
        return statement.expression
    return statement


def _written(node):
    """The operand ``node`` writes, or ``None``."""
    if isinstance(node, A.AssignmentNode):
        return node.target
    if isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--"):
        return node.operand
    return None


def _root(place):
    while isinstance(place, (A.ArrayAccessNode, A.MemberAccessNode, A.SwizzleNode)):
        place = _children(place)[0]
    return place.name if isinstance(place, A.IdentifierNode) else None


def _qualifiers(declaration):
    return {str(value) for value in getattr(declaration, "qualifiers", None) or []}


def _is_pointer(statement):
    return isinstance(statement, A.VariableNode) and isinstance(
        statement.var_type, A.PointerType
    )


def _exit_names(function):
    """Choose an unused flag and find the variables that pointers may reach in one walk."""
    taken = {parameter.name for parameter in function.parameters or []}
    indirect = {
        parameter.name
        for parameter in function.parameters or []
        if isinstance(parameter.param_type, A.PointerType)
        and not _uniform_memory(parameter.param_type)
    }
    for node in _nodes(function.body):
        if isinstance(node, (A.IdentifierNode, A.VariableNode)):
            taken.add(getattr(node, "name", None))
        if _is_pointer(node):
            indirect.add(node.name)
        elif isinstance(node, A.UnaryOpNode) and node.operator == "&":
            indirect.add(_root(node.operand))
    flag = FLAG
    while flag in taken:
        flag += "_"
    return flag, indirect


def _is_shared(declaration):
    """Whether ``declaration`` is shared memory itself, not a pointer to it."""
    declared = declaration.var_type
    while isinstance(declared, A.ArrayType):
        declared = declared.element_type
    return bool(_qualifiers(declaration) & _SHARED) and not isinstance(
        declared, (A.PointerType, A.ReferenceType)
    )


def _loop_header(loop):
    return [
        part
        for field in ("init", "condition", "update")
        if (part := getattr(loop, field, None)) is not None
    ]


def _branches(statement):
    """The statement lists directly inside a block, a branch or a loop."""
    if isinstance(statement, A.IfNode):
        return [
            _statements(statement.then_branch),
            _statements(statement.else_branch),
            *(_statements(body) for body in statement.else_if_bodies),
        ]
    if isinstance(statement, A.BlockNode):
        return [statement.statements]
    if isinstance(statement, _LOOPS):
        return [_statements(statement.body)]
    return []


def _jumps(statement, inner=False):
    """Whether ``statement`` breaks or continues a loop around it."""
    if isinstance(statement, _JUMPS):
        return not inner
    if isinstance(statement, _LOOPS):
        return False
    return any(_jumps(child, inner) for child in _children(statement))


def _returns(statement):
    return any(isinstance(node, A.ReturnNode) for node in _nodes(statement))


def _uniform_memory(declared):
    """Whether every invocation reads the same values through a resource of the type ``declared``."""
    while isinstance(declared, A.ArrayType):
        declared = declared.element_type
    if isinstance(declared, (A.PointerType, A.ReferenceType)):
        return getattr(declared, "address_space", None) == "constant"
    return getattr(declared, "name", None) in _UNIFORM_RESOURCES


class _Program:
    """What the passes over the functions share: the uniform globals, the pure functions and the barriers inside."""

    def __init__(self, program, target):
        self.counts_rounds = False
        self.barriers = _BARRIERS
        if target == "wgsl":
            self.barriers |= _WGSL_BARRIERS
        elif target == "metal":
            # Metal lowers a workgroup fence to a threadgroup barrier. The
            # fence and the execution barrier must leave a branch together.
            self.barriers |= _FENCES
        self.functions = {}
        self.structures = {struct.name for struct in iter_structs(program)}
        self.steps = _constant_values(program)
        for function in iter_functions(program):
            self.functions.setdefault(function.name, []).append(function)
        self.uniform = {
            constant.name for constant in getattr(program, "constants", None) or []
        } | enumerator_names(program)
        for scope in (program, *_stages(program)):
            for variable in (
                getattr(scope, "global_variables", None)
                or getattr(scope, "local_variables", None)
                or []
            ):
                if _uniform_global(variable):
                    self.uniform.add(variable.name)
            for block in (
                getattr(scope, "cbuffers", None)
                or getattr(scope, "local_cbuffers", None)
                or []
            ):
                self.uniform.add(block.name)
                self.uniform.update(member.name for member in block.members)
        self.pure = uniform_functions(program, self.uniform)
        self.held = {}
        self.added = []
        self.synchronizing = set()
        self.initial_sync = set()
        self.calls = {}
        self.branching = set()
        self.looping = set()
        self.returning = set()
        self._scan_functions()

    def _scan_functions(self):
        """Find synchronizing overloads before rewriting any bodies, following calls backwards."""
        callers, pending = {}, []
        for overloads in self.functions.values():
            for function in overloads:
                calls = self.calls[id(function)] = []
                for node in _nodes(function.body):
                    if isinstance(node, A.FunctionCallNode):
                        name = call_name(node)
                        if name in self.functions:
                            calls.append(node)
                            callers.setdefault(name, []).append(function)
                        elif name in self.barriers or self.loads_uniformly(node):
                            pending.append(function)
                    elif isinstance(node, A.IfNode):
                        self.branching.add(id(function))
                    elif isinstance(node, _LOOPS):
                        self.looping.add(id(function))
                    elif isinstance(node, A.ReturnNode):
                        self.returning.add(id(function))
        # The caller may resolve to any overload. Keep each overload's own status
        # for the uniformity pass, which runs before any branches or exits move.
        while pending:
            function = pending.pop()
            self.initial_sync.add(id(function))
            if function.name not in self.synchronizing:
                self.synchronizing.add(function.name)
                pending.extend(callers.get(function.name, ()))

    def written_arguments(self, call):
        """The arguments ``call`` may write."""
        name = call_name(call)
        if name in self.pure or name == "buffer_load":
            return []
        overloads = self.functions.get(name)
        if overloads is None:
            return [] if is_pure_callee(name) else list(call.arguments)
        return [
            argument
            for position, argument in enumerate(call.arguments)
            if any(
                position >= len(function.parameters)
                or _is_writable(function.parameters[position])
                for function in overloads
            )
        ]

    @contextmanager
    def trial(self):
        """Drop the functions added in the block when a barrier in it stays out of reach."""
        count, known = len(self.added), dict(self.held)
        try:
            yield
        except _Unproven:
            del self.added[count:]
            self.held = known

    def held_function(self, name, uniform):
        """The name of the copy of the function ``name`` for calls that invocations which left make as well."""
        overloads = self.functions.get(name) or []
        key = (name, tuple(uniform))
        if key in self.held:
            return self.held[key]
        if len(overloads) != 1 or not _is_void(overloads[0]):
            raise _Unproven
        function = overloads[0]
        parameters = function.parameters or []
        if len(parameters) != len(uniform) or any(
            "out" in _qualifiers(parameter) for parameter in parameters
        ):
            raise _Unproven
        taken = set(self.functions) | set(self.held.values())
        held = f"{name}_{IN_STEP}"
        while held in taken:
            held += "_"
        self.held[key] = held
        same = {parameter.name for parameter, even in zip(parameters, uniform) if even}
        values = _Uniformity(self, function, same)
        self.added.append((function, _Exits(self, function, values).held(held)))
        return held

    def is_structure(self, name):
        """Whether a call of ``name`` builds a structure from its arguments."""
        return name in self.structures and name not in self.functions

    def is_barrier(self, statement):
        """Whether ``statement`` is a barrier, a fence, or a call of a function that holds nothing else."""
        call = _expression(statement)
        if not isinstance(call, A.FunctionCallNode) or call.arguments:
            return False
        overloads = self.functions.get(call_name(call))
        if overloads is None:
            return call_name(call) in self.barriers | _FENCES
        return all(
            function.body is not None
            and _statements(function.body)
            and all(self.is_barrier(item) for item in _statements(function.body))
            for function in overloads
        )

    def loads_uniformly(self, node):
        """Whether ``node`` is a ``workgroupUniformLoad``: a barrier whose value the whole workgroup shares."""
        name = call_name(node) if isinstance(node, A.FunctionCallNode) else ""
        return name == UNIFORM_LOAD or name.startswith(UNIFORM_LOAD_HELPER)

    def synchronizes(self, root):
        """Whether a barrier runs inside ``root``."""
        for node in _nodes(root):
            if isinstance(node, A.FunctionCallNode):
                name = call_name(node)
                if name in self.functions:
                    if name in self.synchronizing:
                        return True
                elif name in self.barriers or self.loads_uniformly(node):
                    return True
        return False


def _stages(program):
    stages = getattr(program, "stages", None) or {}
    return list(stages.values()) if isinstance(stages, dict) else list(stages)


def _is_writable(parameter):
    """Whether a function may write the argument it is given for ``parameter``."""
    return bool(_qualifiers(parameter) & {"inout", "out", "ref"}) or isinstance(
        parameter.param_type, (A.PointerType, A.ReferenceType)
    )


def _uniform_global(variable):
    if getattr(variable, "name", None) is None:
        return False
    return (
        bool(_qualifiers(variable) & {"const", "uniform"})
        and not _qualifiers(variable) & _SHARED
        or any(
            attribute.name in SPECIALIZATION_INDEX_ATTRIBUTES
            for attribute in variable.attributes or []
        )
        or _uniform_memory(variable.var_type)
    )


class _Uniformity:
    """The names of one function that hold the same value in every invocation of the workgroup.

    An invocation that has returned holds no value, so a return does not make what follows vary: :class:`_Exits` has
    the invocations that left compute the names they need.
    """

    def __init__(self, program, function, uniform):
        self.program = program
        # The function is read-only until the varying names stop growing.
        # The rewrites that use these facts can then change the same nodes.
        self._child_lists = {}
        try:
            self.locals = {
                node.name
                for node in _nodes(function.body, self._child_lists)
                if isinstance(node, A.VariableNode)
            }
            self.inputs = set(uniform)
            self.varying = {parameter.name for parameter in function.parameters or []}
            self.varying -= self.inputs
            while True:
                count = len(self.varying)
                for statement in _statements(function.body):
                    self._visit(statement, True)
                if len(self.varying) == count:
                    return
        finally:
            self._child_lists.clear()

    def _children(self, node):
        found = self._child_lists.get(id(node))
        return found if found is not None else _children(node)

    def name(self, name):
        if name in self.varying:
            return False
        if name in self.locals or name in self.inputs:
            return True
        return name in self.program.uniform or name in _UNIFORM_INPUTS

    def value(self, node):
        """Whether ``node`` has one value in the workgroup and may be computed by any invocation."""
        if node is None or isinstance(node, A.LiteralNode):
            return True
        if isinstance(node, A.IdentifierNode):
            return self.name(node.name)
        if isinstance(node, A.FunctionCallNode):
            name = call_name(node)
            if name.lower().startswith(_SUBGROUP_PREFIXES):
                return False
            if name in self.program.functions:
                known = name in self.program.pure
            else:
                known = name == "buffer_load" or is_pure_callee(name)
            if self.program.loads_uniformly(node):
                return all(map(self._same_place, node.arguments))
            return known and all(self.value(argument) for argument in node.arguments)
        if isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--", "&", "*"):
            return False
        return isinstance(node, _VALUES) and all(
            self.value(child) for child in self._children(node)
        )

    def _same_place(self, place):
        """Whether ``place``, which a uniform load reads, is the same memory for every invocation."""
        while isinstance(place, (A.ArrayAccessNode, A.MemberAccessNode)):
            place, *indices = _children(place)
            if not all(map(self.value, indices)):
                return False
        return isinstance(place, A.IdentifierNode) or self.value(place)

    def _write(self, place, same):
        root = _root(place)
        if root in self.locals and not (
            same and all(self.value(child) for child in self._children(place))
        ):
            self.varying.add(root)

    def _visit(self, node, same):
        """Mark what ``node`` writes; ``same`` tells whether every invocation runs it equally often."""
        if node is None or isinstance(node, A.LiteralNode):
            return
        if type(node) in _NESTED_WRITES_ONLY:
            for child in self._children(node):
                self._visit(child, same)
            return
        if isinstance(node, A.VariableNode):
            if (
                not (same and self.value(node.initial_value))
                or _qualifiers(node) & _SHARED
            ):
                self.varying.add(node.name)
            self._visit(node.initial_value, same)
            return
        if isinstance(node, A.IfNode):
            conditions = [node.condition, *node.else_if_conditions]
            inside = same and all(self.value(condition) for condition in conditions)
            for condition in conditions:
                self._visit(condition, same)
            for branch in _branches(node):
                for statement in branch:
                    self._visit(statement, inside)
            return
        if isinstance(node, _LOOPS):
            inside = same and self.even_loop(node)
            for child in self._children(node):
                self._visit(child, inside)
            return
        place = _written(node)
        if place is not None:
            self._write(place, same and self.value(getattr(node, "value", None)))
        elif isinstance(node, A.FunctionCallNode):
            for argument in self.program.written_arguments(node):
                self._write(argument, False)
        elif isinstance(node, A.UnaryOpNode) and node.operator == "&":
            self._write(node.operand, False)
        elif isinstance(node, A.SwitchNode):
            same = same and self.value(node.expression)
        elif isinstance(node, A.MatchNode):
            same = False
        for child in self._children(node):
            self._visit(child, same)

    def even_loop(self, loop):
        """Whether every invocation runs the loop's body equally often."""
        if isinstance(loop, (A.ForInNode, A.LoopNode)):
            return False
        return self.value(loop.condition) and not any(
            self._uneven_jump(statement, True) for statement in _statements(loop.body)
        )

    def _uneven_jump(self, statement, same, jumps=_JUMPS):
        if isinstance(statement, jumps):
            return not same
        if isinstance(statement, _LOOPS):
            return False
        if isinstance(statement, A.IfNode):
            same = same and all(
                self.value(condition)
                for condition in [statement.condition, *statement.else_if_conditions]
            )
        elif isinstance(statement, A.SwitchNode):
            # A break in it ends its own cases, not a turn of the loop.
            same, jumps = same and self.value(statement.expression), A.ContinueNode
        elif isinstance(statement, A.MatchNode):
            same = False
        return any(
            self._uneven_jump(child, same, jumps) for child in self._children(statement)
        )


class _Exits:
    """Rewrites the returns of one function that only some invocations take before a barrier."""

    def __init__(self, program, function, values):
        self.program = program
        self.function = function
        self.values = values
        self.needed = set()
        # The variables that only invocations which still run have the values of, and those that pointers may reach.
        self.partial = set()

    def rewrite(self):
        """The new statements of the function, or ``None`` when it keeps its own."""
        statements = _statements(self.function.body)
        for index, statement in enumerate(statements):
            rest = statements[index + 1 :]
            if self._leaves_unevenly(statement, self.program.synchronizes(rest)):
                break
        else:
            return None
        self.flag, self.indirect = _exit_names(self.function)
        start = A.LiteralNode(True, A.PrimitiveType("bool"))
        region = statements[index:]
        if self._is_exit(statement):
            start = A.UnaryOpNode("!", statement.condition)
            region = rest
        with self.program.trial():
            lowered = self._lowered(region)
            flag = A.VariableNode(self.flag, A.PrimitiveType("bool"), start)
            flag.source_location = getattr(statement, "source_location", None)
            return [*statements[:index], flag, *lowered]
        return None

    def _lowered(self, region):
        region = [clone(item) for item in region]
        self._collect_needed(region)
        return self._block(region, outermost=True)

    def held(self, name):
        """A copy of the function, called ``name``, that also takes whether its invocation is still running."""
        self.flag, self.indirect = _exit_names(self.function)
        function = clone(self.function)
        function.name = name
        flag = A.ParameterNode(self.flag, A.PrimitiveType("bool"))
        function.parameters = [*(self.function.parameters or []), flag]
        function.body = A.BlockNode(self._lowered(_statements(self.function.body)))
        return function

    @staticmethod
    def _is_exit(statement):
        """Whether ``statement`` is ``if (condition) return;``."""
        if (
            not isinstance(statement, A.IfNode)
            or statement.else_branch
            or statement.else_if_conditions
        ):
            return False
        body = _statements(statement.then_branch)
        return len(body) == 1 and isinstance(body[0], A.ReturnNode)

    def _leaves_unevenly(self, statement, barrier_follows):
        """Whether some invocations may return from ``statement`` before a barrier that others go on to."""
        if not _returns(statement):
            return False
        inside = self.program.synchronizes(statement)
        if not (barrier_follows or inside):
            return False
        if isinstance(statement, A.IfNode):
            even = all(
                self.values.value(condition)
                for condition in [statement.condition, *statement.else_if_conditions]
            )
        elif isinstance(statement, _LOOPS):
            even = self.values.even_loop(statement)
            barrier_follows = barrier_follows or inside
        elif isinstance(statement, A.ReturnNode):
            return False
        else:
            even = isinstance(statement, A.BlockNode)
        if not even:
            return True
        for branch in _branches(statement):
            # All lanes take this branch or none do. If every path returns,
            # even lanes that leave an inner loop early cannot meet the
            # barrier after the branch. A jump to an enclosing loop can.
            if (
                not inside
                and isinstance(statement, A.IfNode)
                and len(branch) > 1
                and isinstance(branch[-1], A.ReturnNode)
                and not any(_jumps(part) for part in branch)
            ):
                continue
            follows = barrier_follows
            for inner in reversed(branch):
                if self._leaves_unevenly(inner, follows):
                    return True
                follows = follows or self.program.synchronizes(inner)
        return False

    def _collect_needed(self, region):
        """Find the names every invocation has to compute: the ones that steer the barriers."""

        def steer(statements):
            for statement in statements:
                if not self.program.synchronizes(statement) and not _jumps(statement):
                    leaves.append(statement)
                    continue
                if isinstance(statement, A.IfNode):
                    self.needed |= _names(
                        [statement.condition, *statement.else_if_conditions]
                    )
                elif isinstance(statement, _LOOPS):
                    header = _loop_header(statement)
                    self.needed |= _names(header)
                    self.needed |= {
                        node.name
                        for node in _nodes(header)
                        if isinstance(node, A.VariableNode)
                    }
                elif isinstance(statement, A.VariableNode):
                    self.needed |= _names(statement.initial_value)
                for branch in _branches(statement):
                    steer(branch)

        leaves = []
        steer(region)
        while True:
            count = len(self.needed)
            for statement in leaves:
                if self._writes(statement) & self.needed:
                    self.needed |= _names(statement)
            if len(self.needed) == count:
                return

    def _writes(self, statement):
        names = set()
        for node in _nodes(statement):
            if isinstance(node, A.VariableNode):
                names.add(node.name)
            elif (place := _written(node)) is not None:
                names.add(_root(place))
        return names

    def _computed_by_all(self, statement):
        """Whether ``statement`` only computes local names that hold one value in the workgroup."""
        for node in _nodes(statement):
            if isinstance(node, (A.ReturnNode, A.SwitchNode, A.MatchNode)):
                return False
            if (
                isinstance(node, A.ExpressionStatementNode)
                and _written(node.expression) is None
            ):
                return False
        return all(
            name in self.values.locals and self.values.name(name)
            for name in self._writes(statement)
        ) and not _jumps(statement)

    # -- statements ------------------------------------------------------------------------------------------------

    def _block(self, statements, outermost=False):
        """``statements`` with the invocations that left running only what steers the barriers."""
        result, segment = [], []
        for index, statement in enumerate(statements):
            rest = statements[index:]
            if outermost and not self.program.synchronizes(rest):
                self._flush(segment, rest, result)
                if not all(isinstance(item, A.ReturnNode) for item in rest):
                    left = A.UnaryOpNode("!", A.IdentifierNode(self.flag))
                    result.append(A.IfNode(left, A.BlockNode([A.ReturnNode()])))
                    result.extend(rest)
                return result
            if self.program.is_barrier(statement):
                self._flush(segment, rest, result)
                result.append(statement)
            elif self.program.synchronizes(statement):
                self._flush(segment, rest, result)
                result.append(self._synchronizing(statement))
            elif _jumps(statement):
                self._flush(segment, rest, result)
                result.append(self._jump(statement))
            elif _returns(statement):
                if self._writes(statement) & self.needed:
                    raise _Unproven
                segment += self._masked([statement])
                self._flush(segment, rest[1:], result)
            elif self._writes(statement) & self.needed:
                if not self._computed_by_all(statement):
                    raise _Unproven
                if not (
                    isinstance(statement, A.VariableNode)
                    and statement.name not in _names(segment)
                ):
                    self._flush(segment, rest, result)
                result.append(statement)
            else:
                segment.append(statement)
        self._flush(segment, [], result)
        return result

    def _flush(self, segment, rest, result):
        """Move ``segment`` to ``result`` under the flag, with what ``rest`` reads of it declared before."""
        read = _names(rest)
        for position, statement in enumerate(segment):
            if (
                _is_pointer(statement)
                and statement.name in read
                and statement.initial_value is not None
            ):
                following = segment[position + 1 :]
                self._flush(segment[:position], [*segment[position:], *rest], result)
                if not self._is_address(statement.initial_value):
                    raise _Unproven
                result.append(statement)
                self._flush(following, rest, result)
                segment.clear()
                return
        guarded = []
        for statement in segment:
            if not isinstance(statement, A.VariableNode):
                guarded.append(statement)
            elif _is_shared(statement) or (
                statement.name in read and statement.initial_value is None
            ):
                result.append(statement)
            elif statement.name in read:
                if self._computed_early(statement.initial_value, guarded):
                    result.append(statement)
                else:
                    guarded += self._assigned_later(statement, result)
            else:
                guarded.append(statement)
        if guarded:
            self.partial |= self._changes(guarded)
            result.append(A.IfNode(A.IdentifierNode(self.flag), A.BlockNode(guarded)))
        segment.clear()

    def _computed_early(self, value, guarded):
        """Whether every invocation may compute ``value``, ahead of the statements ``guarded``."""
        names = _names(value)
        if names & (self.indirect | self.partial | self._changes(guarded)):
            return False
        return self._harmless(value) and not any(
            isinstance(node, A.BinaryOpNode)
            and node.operator in ("/", "%")
            and not isinstance(node.right, A.LiteralNode)
            for node in _nodes(value)
        )

    def _changes(self, statements):
        """The variables that ``statements`` declare or may write."""
        names = self._writes(statements)
        for node in _nodes(statements):
            if isinstance(node, A.FunctionCallNode):
                names.update(map(_root, self.program.written_arguments(node)))
        return names

    def _assigned_later(self, declaration, result):
        """Declare the variable of ``declaration`` in ``result``; returns the assignments of its initial value."""
        declared, value = declaration.var_type, declaration.initial_value
        if (
            declared is None
            or getattr(declared, "name", None) == "auto"
            or isinstance(declared, (A.PointerType, A.ReferenceType))
        ):
            raise _Unproven
        place = A.IdentifierNode(declaration.name)
        assignments = [A.AssignmentNode(place, value)]
        if not _names(value) and self.values.value(value):
            assignments = []
        elif isinstance(value, A.ArrayLiteralNode) or isinstance(declared, A.ArrayType):
            if (
                not isinstance(value, A.ArrayLiteralNode)
                or not isinstance(declared, A.ArrayType)
                or getattr(declared.size, "value", declared.size) != len(value.elements)
                or any(
                    isinstance(element, A.ArrayLiteralNode)
                    for element in value.elements
                )
            ):
                raise _Unproven
            assignments = [
                A.AssignmentNode(
                    A.ArrayAccessNode(
                        A.IdentifierNode(declaration.name),
                        A.LiteralNode(position, A.PrimitiveType("int")),
                    ),
                    element,
                )
                for position, element in enumerate(value.elements)
            ]
        if assignments:
            declaration.initial_value = zero_value(declared)
        declaration.qualifiers = [
            qualifier
            for qualifier in declaration.qualifiers or []
            if str(qualifier) not in _CONSTANT
        ]
        declaration.is_mutable = True
        result.append(declaration)
        return [A.ExpressionStatementNode(assignment) for assignment in assignments]

    def _steers(self, *parts):
        """Refuse a condition that may differ between the invocations or that they cannot all compute."""
        if not all(self.values.value(part) for part in parts):
            raise _Unproven

    def _synchronizing(self, statement):
        """A statement that holds a barrier, for every invocation."""
        if isinstance(statement, A.BlockNode):
            return A.BlockNode(self._block(statement.statements))
        if isinstance(statement, A.IfNode):
            return self._branch(statement)
        if isinstance(statement, A.VariableNode):
            if self.program.loads_uniformly(statement.initial_value):
                self._steers(statement.initial_value)
                return statement
        elif isinstance(statement, A.ExpressionStatementNode):
            return self._held_call(statement)
        elif isinstance(statement, (A.ForNode, A.WhileNode, A.DoWhileNode)):
            if not self.values.even_loop(statement) or not self._ends(statement):
                raise _Unproven
            header = _loop_header(statement)
            if self.program.synchronizes(header) or any(
                name not in self.values.locals or not self.values.name(name)
                for name in self._writes(header)
            ):
                raise _Unproven
            statement.body = A.BlockNode(self._block(_statements(statement.body)))
            return statement
        raise _Unproven

    def _held_call(self, statement):
        """A call of a function that holds a barrier: it runs for every invocation and is told which still run."""
        call = statement.expression
        if not isinstance(call, A.FunctionCallNode) or not all(
            self._harmless(argument) for argument in call.arguments
        ):
            raise _Unproven
        name = self.program.held_function(
            call_name(call),
            [self.values.value(argument) for argument in call.arguments],
        )
        flag = A.IdentifierNode(self.flag)
        result = A.ExpressionStatementNode(
            A.FunctionCallNode(A.IdentifierNode(name), [*call.arguments, flag])
        )
        result.source_location = getattr(statement, "source_location", None)
        return result

    def _harmless(self, argument):
        """Whether an invocation that left may compute ``argument``: it reads no memory at an address of its own."""
        if self.values.value(argument) or isinstance(argument, A.IdentifierNode):
            return True
        if isinstance(argument, A.FunctionCallNode):
            name = call_name(argument)
            if not is_pure_callee(name) and not self.program.is_structure(name):
                return False
        elif isinstance(argument, A.ArrayAccessNode):
            root = _root(argument)
            if root not in self.values.locals or not self.values.value(
                argument.index_expr
            ):
                return False
        elif not isinstance(argument, _VALUES) or _written(argument) is not None:
            return False
        return all(self._harmless(child) for child in _children(argument))

    def _is_address(self, value):
        """Whether an invocation that left may compute the pointer ``value``, which reads no memory."""
        if isinstance(value, A.IdentifierNode):
            return True
        if isinstance(value, (A.CastNode, A.PointerReinterpretNode)):
            return self._is_address(value.expression)
        if isinstance(value, A.BinaryOpNode) and value.operator in ("+", "-"):
            return self._is_address(value.left) and self._harmless(value.right)
        if not isinstance(value, A.UnaryOpNode) or value.operator != "&":
            return False
        place = value.operand
        while not isinstance(place, A.IdentifierNode):
            if isinstance(place, A.ArrayAccessNode) and self._harmless(
                place.index_expr
            ):
                place = place.array_expr
            elif isinstance(place, A.MemberAccessNode):
                place = place.object_expr
            else:
                return False
        return True

    def _branch(self, statement):
        if statement.else_if_conditions or self.program.synchronizes(
            statement.condition
        ):
            raise _Unproven
        self._steers(statement.condition)
        otherwise = None
        if statement.else_branch is not None:
            otherwise = A.BlockNode(self._block(_statements(statement.else_branch)))
        result = A.IfNode(
            statement.condition,
            A.BlockNode(self._block(_statements(statement.then_branch))),
            otherwise,
        )
        result.source_location = getattr(statement, "source_location", None)
        return result

    def _jump(self, statement):
        """A statement that breaks or continues a loop with a barrier, for every invocation."""
        if isinstance(statement, _JUMPS):
            return statement
        if isinstance(statement, A.BlockNode):
            return A.BlockNode(self._block(statement.statements))
        if isinstance(statement, A.IfNode):
            return self._branch(statement)
        raise _Unproven

    def _ends(self, loop):
        """Whether the loop ends whatever values the invocations that left have not checked.

        ``if (count == 0) return; for (i = 0; i < n; i += count)`` never ends for a workgroup that left as a whole,
        so a variable of the condition has to change by a literal step or by a constant of the module. A
        specialization constant counts by its default: with a zero, no other invocation would leave the loop either.
        """
        if any(ROUNDS in _names(item) for item in _statements(loop.body)):
            return True
        steered = _names(loop.condition)
        for node in _nodes(
            [part for part in (getattr(loop, "update", None), loop.body) if part]
        ):
            place = _written(node)
            if place is None or _root(place) not in steered:
                continue
            if isinstance(node, A.UnaryOpNode):
                return True
            value, operator = node.value, node.operator
            if (
                operator == "="
                and isinstance(value, A.BinaryOpNode)
                and _root(place) in _names(value.left)
            ):
                value, operator = value.right, value.operator + "="
            if isinstance(value, A.IdentifierNode):
                value = self.program.steps.get(value.name)
            if isinstance(value, A.LiteralNode) and value.value not in (0, False, None):
                if operator in ("+=", "-=", "<<=", ">>="):
                    return True
                if operator in ("*=", "/=") and value.value != 1:
                    return True
        return False

    def _masked(self, statements, looping=False):
        """``statements``, run by invocations that have not left, with each return clearing the flag."""
        result = []
        for index, statement in enumerate(statements):
            if isinstance(statement, A.ReturnNode):
                cleared = A.AssignmentNode(
                    A.IdentifierNode(self.flag),
                    A.LiteralNode(False, A.PrimitiveType("bool")),
                )
                result.append(A.ExpressionStatementNode(cleared))
                return result + ([A.BreakNode()] if looping else [])
            if not _returns(statement):
                result.append(statement)
                continue
            result.append(self._masked_statement(statement, looping))
            rest = self._masked(statements[index + 1 :], looping)
            running = A.IdentifierNode(self.flag)
            if not looping:
                return result + ([A.IfNode(running, A.BlockNode(rest))] if rest else [])
            if isinstance(statement, _LOOPS):
                result.append(
                    A.IfNode(A.UnaryOpNode("!", running), A.BlockNode([A.BreakNode()]))
                )
            return result + rest
        return result

    def _masked_statement(self, statement, looping):
        if isinstance(statement, A.BlockNode):
            return A.BlockNode(self._masked(statement.statements, looping))
        if isinstance(statement, A.IfNode) and not statement.else_if_conditions:
            otherwise = None
            if statement.else_branch is not None:
                otherwise = A.BlockNode(
                    self._masked(_statements(statement.else_branch), looping)
                )
            result = A.IfNode(
                statement.condition,
                A.BlockNode(self._masked(_statements(statement.then_branch), looping)),
                otherwise,
            )
            result.source_location = getattr(statement, "source_location", None)
            return result
        if isinstance(statement, _LOOPS):
            statement.body = A.BlockNode(
                self._masked(_statements(statement.body), True)
            )
            return statement
        raise _Unproven


def _constant_values(program):
    """``{name: literal}`` for the constants of the module that a literal initialises."""
    values = {
        constant.name: getattr(constant, "value", None)
        for constant in program.constants or []
    }
    for variable in program.global_variables or []:
        names = {str(name).lower() for name in variable.qualifiers or []}
        if "const" in names:
            values[variable.name] = variable.initial_value
    return {
        name: value
        for name, value in values.items()
        if isinstance(value, A.LiteralNode)
    }


def _is_void(function):
    declared = function.return_type
    return declared is None or getattr(declared, "name", None) == "void"


def _uses_subgroups(program, function):
    """Whether ``function``, or a function it calls, combines values of a subgroup or counts threads at a barrier."""
    pending, seen = [function], set()
    while pending:
        for node in _nodes(pending.pop().body):
            if isinstance(node, A.WaveOpNode):
                return True
            name = call_name(node) if isinstance(node, A.FunctionCallNode) else ""
            if name in program.functions:
                if name not in seen:
                    seen.add(name)
                    pending += program.functions[name]
            elif name.lower().startswith(_SUBGROUP_PREFIXES):
                return True
    return False


def keep_barriers_in_step(program, target) -> int:
    """Have the invocations that return before a workgroup barrier reach it; returns how many functions changed."""
    if target not in TARGETS:
        return 0
    kernels = [entry for entry in stage_entries(program) if entry[0] == "compute"]
    if not kernels:
        return 0
    return _rewrite_exits(program, target, kernels, _Program(program, target))


def _rewrite_exits(program, target, kernels, facts, functions=None, uniformity=None):
    """Rewrite exits using a barrier scan of the current program."""
    if facts.initial_sync.isdisjoint(facts.returning):
        return 0
    if functions is None:
        functions = workgroup_parameters(facts, kernels)
    changed = 0
    # Each function occurs once. An exit rewrite replaces its own body
    # with a copy, leaving the bodies still to visit as the scan saw them.
    for function, uniform in functions.values():
        if (
            not isinstance(function, A.FunctionNode)
            or function.body is None
            or not _is_void(function)
            or id(function) not in facts.returning
            or id(function) not in facts.initial_sync
            or (target in SOFTWARE_SUBGROUPS and _uses_subgroups(facts, function))
        ):
            continue
        values = uniformity.get(id(function)) if uniformity is not None else None
        if values is None:
            values = _Uniformity(facts, function, uniform)
        statements = _Exits(facts, function, values).rewrite()
        if statements is not None:
            function.body = A.BlockNode(statements)
            changed += 1
    for origin, function in facts.added:
        _declare_beside(program, origin, function)
    drop_uncalled(program, [origin for origin, _ in facts.added])
    return changed


def _uniform_parameters(facts, entry):
    """The parameters of a kernel that hold one value in the workgroup."""
    unwritten = _unwritten_parameters(facts, entry)
    return unwritten_buffers(entry) | {
        parameter.name
        for parameter in entry.parameters or []
        if _uniform_memory(parameter.param_type)
        or any(
            attribute.name in _UNIFORM_INPUTS
            for attribute in parameter.attributes or []
        )
        # A number that the host passes; an input of the invocation has an attribute.
        or (parameter.name in unwritten and not parameter.attributes)
    }


def workgroup_parameters(facts, kernels, of_entry=None):
    """Each function of ``kernels``, by its id, with the parameters that hold one value in the workgroup.

    Such a parameter of a helper gets an argument with one value in every call. ``of_entry`` tells the parameters of
    a kernel itself.
    """
    of_entry = of_entry or _uniform_parameters
    found = {id(entry): (entry, of_entry(facts, entry)) for _, entry, _, _ in kernels}
    for _, _, helpers, _ in kernels:
        for function in helpers:
            if id(function) not in found:
                known = _unwritten_parameters(facts, function)
                found[id(function)] = function, known
    # Calls can only remove names from these sets. A module without candidates
    # needs no propagation, even if every kernel contains a barrier.
    if not any(known for _, known in found.values()):
        return found
    callers = [
        (caller, uniform)
        for caller, uniform in found.values()
        if id(caller) in facts.initial_sync
    ]
    changed = True
    while changed:
        changed = False
        for caller, uniform in callers:
            values = None
            for node in facts.calls[id(caller)]:
                for function in facts.functions.get(call_name(node), ()):
                    known = found.get(id(function), (None, ()))[1]
                    for parameter, argument in zip(function.parameters, node.arguments):
                        if parameter.name not in known:
                            continue
                        if values is None:
                            values = _Uniformity(facts, caller, uniform)
                        if not values.value(argument):
                            known.discard(parameter.name)
                            changed = True
    return found


def _is_number(declared):
    """Whether ``declared`` is a number or a vector; the sized types, such as ``int64``, are named ones."""
    return isinstance(declared, (A.PrimitiveType, A.VectorType)) or (
        isinstance(declared, A.NamedType)
        and re.fullmatch(r"(?:u?int|b?float)\d+(?:_t)?", declared.name) is not None
    )


def _unwritten_parameters(facts, function):
    """The parameters of ``function`` that are plain values it never changes, where it reaches a barrier."""
    if len(facts.functions.get(function.name, ())) != 1 or function.body is None:
        return set()
    candidates = {
        parameter.name
        for parameter in function.parameters or []
        if _is_number(parameter.param_type)
        and "out" not in "".join(_qualifiers(parameter))
    }
    if not candidates or id(function) not in facts.initial_sync:
        return set()
    for node in _nodes(function.body):
        candidates.discard(_root(_written(node)))
        if isinstance(node, A.FunctionCallNode):
            candidates.difference_update(map(_root, facts.written_arguments(node)))
        elif isinstance(node, A.UnaryOpNode) and node.operator == "&":
            candidates.discard(_root(node.operand))
        if not candidates:
            break
    return candidates


def _function_lists(program):
    return [
        functions
        for scope, field in (
            (program, "functions"),
            *((stage, "local_functions") for stage in _stages(program)),
        )
        if (functions := getattr(scope, field, None))
    ]


def _declare_beside(program, origin, function):
    """Declare ``function`` after ``origin``, in the list that holds it."""
    for functions in _function_lists(program):
        for position, candidate in enumerate(functions):
            if candidate is origin:
                functions.insert(position + 1, function)
                return


def drop_uncalled(program, origins):
    """Remove the functions of ``origins`` whose calls all go to their copies now."""
    while origins:
        called = {
            call_name(node)
            for function in iter_functions(program)
            for node in _nodes(function.body)
            if isinstance(node, A.FunctionCallNode)
        }
        unused = [origin for origin in origins if origin.name not in called]
        if not unused:
            return
        for functions in _function_lists(program):
            functions[:] = [
                item for item in functions if not any(item is old for old in unused)
            ]
        origins = [origin for origin in origins if origin.name in called]
