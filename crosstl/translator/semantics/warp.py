"""CUDA warp intrinsics in CrossGL programs: an exact workgroup-memory emulation for targets without CUDA warps.

CrossGL programs may call the CUDA warp shuffles ``__shfl_sync``, ``__shfl_up_sync``, ``__shfl_down_sync`` and
``__shfl_xor_sync`` directly. CUDA defines them over a warp: 32 threads of consecutive linear thread index, the
first warp starting at thread 0 (CUDA C++ Programming Guide, "SIMT Architecture" and "Warp Shuffle Functions"; the
source-lane rules are those of PTX ``shfl.sync``). No other target has that unit. Vulkan, Direct3D, Metal, OpenGL
and WebGPU subgroups have an implementation-defined size and no specified mapping from invocations to subgroups,
so a shuffle cannot be lowered to subgroup operations without changing which lanes exchange values. The emitters
used to print the CUDA names verbatim.

A compute entry point's declared workgroup of ``W = x * y * z`` invocations holds ``ceil(W / 32)`` warps: warp
``k`` is the invocations whose ``gl_LocalInvocationIndex`` lies in ``[32 k, 32 k + 32)``, and a lane's index is
``gl_LocalInvocationIndex & 31``. CUDA requires every lane named in the mask to execute the same shuffle. When the
workgroup is one warp (``W <= 32``), a mask that names all ``W`` lanes therefore brings every invocation of the
workgroup to each shuffle, and a workgroup barrier there is valid. When it holds several warps, different warps
may take different paths, so the shuffle must also be at a point a conservative uniformity check proves
workgroup-uniform: every condition that controls it, and every jump before it, depends only on constants,
uniforms and workgroup-uniform built-ins. After a return that only some invocations take, the barriers of Metal and
Mojo wait for the others, and :mod:`.exits_before_barriers` keeps the invocations in step for the other targets
(:mod:`.warp_barrier_checks`). This pass then rewrites each shuffle into::

    T value = <value>;                    uint source = <warp base + PTX source lane, or own index>;
    exchange[gl_LocalInvocationIndex] = value;   barrier();
    T result = exchange[source];          barrier();

A workgroup whose size the host chooses holds at most the 1,024 threads of a CUDA block, so ``exchange`` has as many
slots, and ``W`` is read from ``gl_WorkGroupSize``. The emulation returns exactly the value CUDA returns, on any
subgroup size: lane ``source``'s value when PTX's range check passes and the lane exists, and the caller's own value
otherwise (a lane at or past ``W`` is inactive; CUDA leaves that result undefined). The second barrier keeps the next
exchange from overwriting a slot still being read.
Subgroup operations cannot replace it: Vulkan, Direct3D, Metal, OpenGL and WebGPU subgroups have an
implementation-defined size (lavapipe's is 4 or 8, WARP's 4) and no specified mapping from invocations to subgroups.

The votes (``__ballot_sync``, ``__any_sync``, ``__all_sync``), the integer reductions (``__reduce_*_sync``) and
``__match_any_sync`` use the same exchange: each lane stores its operand, a barrier publishes it, each lane folds
its warp's slots in lane order (a partial last warp folds only the lanes that exist), and a second barrier frees
the exchange. ``__syncwarp()`` orders the global and shared memory accesses of the lanes it waits for, so it
becomes a workgroup barrier with a workgroup-scope fence over all memory on each side. CUDA lets the lanes of one
warp meet at different ``__syncwarp`` calls (PTX ``bar.warp.sync``), so an entry point that calls it needs
workgroup-uniform control flow at every warp intrinsic.

Every other use is refused with :class:`CudaWarpIntrinsicUnsupportedError`: an intrinsic of a multi-warp workgroup
at a point not proved uniform, a mask that is not a literal naming every lane of a warp, a width that is not a literal
power of two up to 32, an intrinsic outside a compute entry point, in a
conditionally evaluated operand, or in a statement whose other operands have side effects, and the intrinsics this
pass does not emulate (``__activemask``, ``__match_all_sync``, ``__uni_sync`` and the forms without a mask).
WGSL rejects a barrier outside uniform control flow (WGSL section 15.2, uniformity analysis), so for WGSL a
one-warp workgroup's intrinsic must be at a uniform point too.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from ..host_workgroup_size import is_compute_function_entry
from .hub_types import (
    HubType,
    TypeScope,
    call_name,
    is_pure_callee,
    iter_functions,
    type_from_name,
    type_from_node,
)
from .local_bindings import local_bindings
from .rewrite import (
    call,
    child_slot_list,
    child_slots,
    clone,
    field_slots,
    get_child,
    is_pure,
    set_child,
)
from .uniform_functions import uniform_functions
from .unwritten_buffers import unwritten_buffers
from .warp_exchanges import SharedExchanges
from .warp_exits import divided_branches, returns_before
from .warp_helpers import (
    _is_pointer,
    _is_reference,
    fresh_warp_name,
    inline_warp_helpers,
    refuse_returning_warp_helpers,
)

__all__ = [
    "ORDERED_WORKGROUP_BARRIER",
    "SHUFFLES",
    "UNPROVEN_BARRIER",
    "WARP_TARGETS",
    "WarpLegalizer",
    "CudaWarpIntrinsicUnsupportedError",
    "WARP_INTRINSICS",
    "inline_cuda_warp_helpers",
    "refuse_returning_cuda_warp_helpers",
    "legalize_cuda_warp_intrinsics",
]

WARP_SIZE = 32
UNPROVEN_BARRIER = "cgl_warp_barrier"
SHUFFLES = {
    "__shfl_sync": "idx",
    "__shfl_up_sync": "up",
    "__shfl_down_sync": "down",
    "__shfl_xor_sync": "bfly",
    # The value of the invocation with a local index, which :mod:`.grid_quads` writes for a quad.
    "__cgl_shfl_group": "group",
}
GROUP_SHUFFLE = "__cgl_shfl_group"
# Votes: the predicate's truth per lane, combined over the warp (CUDA "Warp Vote Functions").
VOTES = {"__ballot_sync": "ballot", "__any_sync": "any", "__all_sync": "all"}
# Reductions over a warp's 32-bit integers (CUDA "Warp Reduce Functions"); and, or and xor take unsigned values.
REDUCTIONS = {
    "__reduce_add_sync": "+",
    "__reduce_min_sync": "min",
    "__reduce_max_sync": "max",
    "__reduce_and_sync": "&",
    "__reduce_or_sync": "|",
    "__reduce_xor_sync": "^",
}
MATCH_ANY = "__match_any_sync"
SYNCWARP = "__syncwarp"
# CrossGL for a barrier that waits for the workgroup and orders all of its memory: a workgroup-scope fence over
# buffer, image and shared memory (groupMemoryBarrier, GLSL 4.60 section 8.16) on each side of the execution barrier.
# CUDA's __syncthreads and __syncwarp order global memory as well as shared memory for the threads they wait for
# (CUDA C++ Programming Guide, "Synchronization Functions"), and workgroupBarrier alone orders shared memory only.
ORDERED_WORKGROUP_BARRIER = (
    "groupMemoryBarrier",
    "workgroupBarrier",
    "groupMemoryBarrier",
)
OTHER_WARP_INTRINSICS = frozenset(
    {
        "__shfl",
        "__shfl_up",
        "__shfl_down",
        "__shfl_xor",
        "__ballot",
        "__ballot_sync",
        "__any",
        "__any_sync",
        "__all",
        "__all_sync",
        "__uni_sync",
        "__activemask",
        "__syncwarp",
        "__match_any_sync",
        "__match_all_sync",
        "__reduce_add_sync",
        "__reduce_min_sync",
        "__reduce_max_sync",
        "__reduce_and_sync",
        "__reduce_or_sync",
        "__reduce_xor_sync",
    }
)
# Every name a call of which is a warp intrinsic.
WARP_INTRINSICS = OTHER_WARP_INTRINSICS | frozenset(SHUFFLES)
# Targets without CUDA warps, and why a warp cannot be mapped onto their subgroups.
WARP_TARGETS = {
    "metal": (
        "the SIMD-group width is a property of the device (MSL threads_per_simdgroup)"
    ),
    "directx": (
        "the wave size is driver-defined between 4 and 128 lanes (HLSL WaveGetLaneCount)"
    ),
    "opengl": "gl_SubgroupSize is implementation-chosen (GL_KHR_shader_subgroup)",
    "webgl": "WebGL 2 has neither compute workgroups nor subgroups",
    "vulkan": "subgroupSize is implementation-defined (Vulkan limits, subgroupSize)",
    "wgsl": (
        "subgroup sizes are implementation-chosen powers of two in [4, 128] (WGSL subgroups)"
    ),
    "rust": "subgroupSize is implementation-defined (Vulkan limits, subgroupSize)",
    "opencl": (
        "the sub-group size is implementation-defined (OpenCL C 3.0, section 6.15.19)"
    ),
    "mojo": "only NVIDIA's GPUs have warps of 32 threads",
    "slang": "the wave size follows the compilation target (WaveGetLaneCount)",
}
_UNIFORM_BUILTINS = frozenset(
    {"gl_WorkGroupID", "gl_NumWorkGroups", "gl_WorkGroupSize"}
)
# SV_GroupID is a parameter semantic, not a built-in identifier.
_UNIFORM_INPUTS = _UNIFORM_BUILTINS | {"SV_GroupID"}
_UNIFORM_QUALIFIERS = frozenset({"uniform", "const", "constant"})
# Nobody writes these while the program runs, so one element is the same for all (WGSL section 15.2.8 agrees).
_READ_ONLY_BUFFERS = frozenset({"StructuredBuffer", "ByteAddressBuffer"})
_ESCAPES = (A.BreakNode, A.ContinueNode, A.ReturnNode)
_LANE = "gl_LocalInvocationIndex"
# A workgroup barrier of these targets waits for the invocations that have not returned, as CUDA's does.
_WAITS_FOR_RUNNING = frozenset({"metal", "mojo"})


class CudaWarpIntrinsicUnsupportedError(TranslationDiagnostic):
    """A CUDA warp intrinsic the target cannot compute with CUDA's lane semantics."""

    def __init__(self, target, what, *, reason_code, source_location=None):
        self.reason_code = reason_code
        self.source_location = source_location
        self.missing_capabilities = (f"{target}.cuda-warp-{reason_code}",)
        super().__init__(
            f"{what}; a CUDA warp is 32 threads of consecutive index, and on {target} "
            f"{WARP_TARGETS[target]}",
            target=target,
            code=f"{CODE_PREFIX}{target}-cuda-warp-intrinsic-unsupported",
        )


def _uint(value):
    return A.LiteralNode(int(value), A.PrimitiveType("uint"))


def _zero(kind):
    return A.LiteralNode(0, A.PrimitiveType("int" if kind == "i" else "uint"))


def _binary(left, op, right):
    return A.BinaryOpNode(left, op, right)


def _ident(name):
    return A.IdentifierNode(name)


def _statement(expression):
    return A.ExpressionStatementNode(expression)


def _literal_int(node):
    """The integer value of a literal (``0xFFFFFFFF``, ``32u``), or ``None``."""
    if not isinstance(node, A.LiteralNode) or isinstance(node.value, bool):
        return None
    if isinstance(node.value, int):
        return node.value
    if isinstance(node.value, str):
        text = node.value.strip().rstrip("uUlL")
        try:
            return int(text, 0)
        except ValueError:
            return None
    return None


def _descendants(node):
    yield node
    for field, key in child_slots(node):
        yield from _descendants(get_child(node, field, key))


def _contains(node, ids):
    return any(id(item) in ids for item in _descendants(node))


def _off_path_pure(node, ids):
    """True when every operand that is not an ancestor of a replaced shuffle is free of side effects."""
    if id(node) in ids:
        return True
    if not _contains(node, ids):
        return is_pure(node)
    return all(
        _off_path_pure(get_child(node, field, key), ids)
        for field, key in child_slots(node)
    )


def _value_type(node):
    """A scalar or vector numeric ``TypeNode`` the exchange array can hold, or ``None``."""
    element = node.element_type if isinstance(node, A.VectorType) else node
    if str(getattr(element, "name", "")) == "bfloat16":
        # A shuffle only moves it, so the exchange holds it like any other type.
        return node
    if not isinstance(element, A.PrimitiveType):
        return None
    hub = type_from_name(element.name)
    if hub is None or hub.kind not in ("i", "u", "f"):
        return None
    return node


_SIZES = ("local_size_x", "local_size_y", "local_size_z")
# The most threads of a CUDA block (CUDA C++ Programming Guide, "Compute Capabilities"), which bounds a workgroup whose
# size the host chooses.
_MOST_THREADS = 1024


def _declared_size(stage):
    """The workgroup size that ``stage`` declares, by the names of its axes; empty without one."""
    config = getattr(stage, "execution_config", None) or {}
    declared = {key: config[key] for key in _SIZES if key in config}
    numthreads = config.get("numthreads")
    if not declared and isinstance(numthreads, (list, tuple)):
        declared = dict(zip(_SIZES, numthreads))
    return declared


class WarpLegalizer:
    # Whether no later pass changes which invocations reach a barrier.
    is_final = False

    def __init__(self, program, target, entry_point=None):
        self.program = program
        self.target = target
        self.selected = _entry_selector(program, entry_point)
        self.scope = TypeScope(program)
        self.user_functions = {
            f.name for f in iter_functions(program) if getattr(f, "body", None)
        }
        self.constants = {
            c.name: _literal_int(getattr(c, "value", None))
            for c in getattr(program, "constants", None) or []
        }
        # The final barrier check emits no variables.
        self.next_index = {}
        self.names = {
            value
            for node in (() if self.is_final else program.walk())
            for value in (
                getattr(node, "name", None),
                getattr(node, "identifier", None),
            )
            if isinstance(value, str)
        }
        self.lanes = 0
        # Whether the host chooses the workgroup size, of which ``lanes`` is then the bound.
        self.is_host_sized = False
        # The intrinsic whose barrier may be out of some invocations' reach.
        self.unproven = None
        self.strict = self.has_group_shuffle = False
        self.escapes = _ESCAPES[:2] if target in _WAITS_FOR_RUNNING else _ESCAPES
        self.may_exit = self.has_syncwarp = self.has_combine = False
        self.exchanges = {}
        self.declarations = []
        self.early_returns = set()
        # The workgroup array that says which lanes have not returned, where a vote or reduction needs it.
        self.running = None
        self.uniform_here = True
        self.tainted = False
        self.left_divergently = False
        self.skipped_divergently = False
        self.continued_divergently = False
        self.locals = frozenset()
        self.bindings = {}
        self.nonuniform = set()
        self.nonuniform_names = set()
        self.uniform_globals = set()
        self.uniform_inputs = {}
        self.uniform_functions = frozenset()
        self.shared = SharedExchanges()
        self.private_names = set()
        self.readers = set()
        self.writable_arguments = {}
        self.indirect_writes = []

    # Program structure ------------------------------------------------------------------------------------------
    def is_warp_call(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return False
        name = call_name(node)
        if name == MATCH_ANY and self.target == "mojo":
            return False  # Mojo's generator writes it with the lanes that run (:mod:`..codegen.mojo_wave_ops`).
        return (
            name in SHUFFLES or name in OTHER_WARP_INTRINSICS
        ) and name not in self.user_functions

    def mentions(self, node):
        return node is not None and any(self.is_warp_call(item) for item in node.walk())

    def refuse(self, what, reason_code, node=None):
        raise CudaWarpIntrinsicUnsupportedError(
            self.target,
            what,
            reason_code=reason_code,
            source_location=getattr(node, "source_location", None),
        )

    def fresh(self, stem):
        return fresh_warp_name(stem, self.names, self.next_index)

    def run(self):
        if not self.mentions(self.program):
            return False
        # enum_values reads this module's entries through sized_enums.
        from .enum_values import enumerator_names
        from .exits_before_barriers import _is_writable

        self.uniform_globals |= enumerator_names(self.program)
        for constant in getattr(self.program, "constants", None) or []:
            self.scope.declare(constant.name, constant.const_type)
            self.uniform_globals.add(constant.name)
        self._declare_globals(getattr(self.program, "global_variables", None) or [])
        self._declare_blocks(getattr(self.program, "cbuffers", None) or [])
        self.uniform_functions = uniform_functions(
            self.program, self.uniform_globals | _UNIFORM_BUILTINS
        )
        self.readers = set(self.uniform_functions)
        # An overloaded helper can write an argument if any of its
        # declarations takes that position by mutable reference.
        for function in iter_functions(self.program):
            if not isinstance(function.return_type, A.PrimitiveType):
                self.readers.discard(function.name)
            for position, parameter in enumerate(function.parameters or []):
                if _is_writable(parameter) or _is_reference(parameter):
                    self.writable_arguments.setdefault(function.name, set()).add(
                        position
                    )

        reached = _reached_functions(self.program, self.selected)
        for function in getattr(self.program, "functions", None) or []:
            if is_compute_function_entry(function):
                if self.selected(function) and self._prepare_entry(function):
                    self.entry(function, function)
                continue
            if reached is None or id(function) in reached:
                self._refuse_inside(
                    function, "a function other than a compute entry point"
                )
        stages = getattr(self.program, "stages", None) or {}
        for stage in stages.values() if isinstance(stages, dict) else stages:
            for function in getattr(stage, "local_functions", None) or []:
                if reached is None or id(function) in reached:
                    self._refuse_inside(
                        function, "a function other than the entry point"
                    )
            entry = getattr(stage, "entry_point", None)
            if not isinstance(entry, A.FunctionNode) or not self.selected(entry):
                continue
            if not self._prepare_entry(entry):
                continue
            kind = getattr(getattr(stage, "stage", None), "value", stage.stage)
            if str(kind) != "compute":
                self.refuse(f"a CUDA warp intrinsic in a {kind} stage", "stage", entry)
            self.entry(stage, entry)
        return True

    def _declare_globals(self, variables):
        for variable in variables:
            self.scope.declare(variable.name, variable.var_type)
            if (
                set(variable.qualifiers or []) & _UNIFORM_QUALIFIERS
                or getattr(variable.var_type, "name", None) in _READ_ONLY_BUFFERS
            ):
                self.uniform_globals.add(variable.name)

    def _declare_blocks(self, blocks):
        for block in blocks:
            self.scope.declare_cbuffer(block)
            self.uniform_globals.update(m.name for m in block.members or [])

    def _refuse_inside(self, function, where):
        if isinstance(function, A.FunctionNode) and self.mentions(function):
            self.refuse(
                f"a CUDA warp intrinsic in {where}", "helper-function", function
            )

    def workgroup_lanes(self, stage, entry):
        config = _declared_size(stage)
        self.is_host_sized = not config
        if not config:
            return _MOST_THREADS
        lanes = 1
        for key in _SIZES:
            text = str(config.get(key, "1")).strip().rstrip("uU")
            value = int(text) if text.isdigit() else self.constants.get(text)
            if value is None or value < 1:
                self.refuse(
                    f"a CUDA warp shuffle with a non-literal workgroup size ({key} = {text})",
                    "workgroup-size",
                    entry,
                )
            lanes *= value
        return lanes

    def workgroup_size(self):
        """The number of invocations of the workgroup."""
        if not self.is_host_sized:
            return _uint(self.lanes)
        x, y, z = (A.MemberAccessNode(_ident("gl_WorkGroupSize"), a) for a in "xyz")
        return _binary(_binary(x, "*", y), "*", z)

    def has_partial_warp(self):
        """Whether the last warp may hold fewer than 32 lanes."""
        return self.is_host_sized or self.lanes % WARP_SIZE != 0

    def _prepare_entry(self, entry):
        """Find the warp operations and possible exits before rewriting one entry."""
        # Neither lowering nor checking a warp operation adds a break, continue or return.
        # Check once per entry before the uniformity analysis visits each loop repeatedly.
        self.has_group_shuffle = False
        self.may_exit = self.has_syncwarp = self.has_combine = False
        found, declared, others = False, set(), set()
        self.indirect_writes = []
        borrowed = set()
        for node in entry.walk():
            if isinstance(node, A.VariableNode):
                is_private = set(node.qualifiers or []) <= {"const"}
                (declared if is_private else others).add(node.name)
                if (
                    isinstance(node.var_type, A.ReferenceType)
                    and node.var_type.is_mutable
                ):
                    self.indirect_writes.append(node.initial_value)
            elif isinstance(node, A.UnaryOpNode) and node.op == "&":
                if id(node) not in borrowed:
                    self.indirect_writes.append(node.operand)
            elif isinstance(node, self.escapes):
                self.may_exit = True
            elif isinstance(node, A.FunctionCallNode):
                name = call_name(node)
                if name == SYNCWARP:
                    self.has_syncwarp = True
                if name in self.readers:
                    # A pure scalar helper cannot modify or return the
                    # address it receives directly.
                    borrowed.update(id(arg) for arg in node.arguments or [])
                else:
                    for index in self.writable_arguments.get(name, ()):
                        if index < len(node.arguments):
                            self.indirect_writes.append(node.arguments[index])
                if self.is_warp_call(node):
                    found = True
                    if call_name(node) == GROUP_SHUFFLE:
                        self.has_group_shuffle = True
                    self.has_combine = self.has_combine or self.combines(node)
        self.private_names = declared - others
        return found

    def entry(self, stage, entry):
        self.lanes = self.workgroup_lanes(stage, entry)
        # Several warps may take different paths, so their shared barrier needs workgroup-uniform control flow. CUDA
        # lets the lanes of one warp meet at different __syncwarp calls (PTX bar.warp.sync, sm_70 and later), so an
        # entry that calls it needs uniform control flow at every warp intrinsic too.
        self.strict = (
            self.is_final  # Only a barrier that has to be proved is marked.
            or self.target == "wgsl"
            or self.lanes > WARP_SIZE
            or self.has_syncwarp
            or self.has_group_shuffle
        )
        self.exchanges, self.declarations = {}, []
        self.scope.push()
        self._declare_globals(getattr(stage, "local_variables", None) or [])
        self._declare_blocks(getattr(stage, "local_cbuffers", None) or [])
        # Input aliases are local to this entry and may shadow uniform globals.
        self.uniform_inputs = {}
        unwritten = unwritten_buffers(entry)
        for parameter in entry.parameters or []:
            declared = getattr(parameter, "param_type", None)
            self.scope.declare(parameter.name, declared)
            # An attribute names a built-in value; without one it is a number that the host passes.
            inputs = {attribute.name for attribute in parameter.attributes or []}
            self.uniform_inputs[parameter.name] = parameter.name in unwritten or (
                inputs <= _UNIFORM_INPUTS and type_from_node(declared) is not None
            )
        self.find_early_returns(entry.body)
        self.uniform_here, self.tainted, self.left_divergently = True, False, False
        if isinstance(entry.body, list):
            entry.body[:] = self.statements(entry.body)
        else:
            entry.body = self.branch(entry.body)
        if self.running:
            start = [self.mark_running(1), _statement(call("barrier", []))]
            if isinstance(entry.body, list):
                entry.body[:0] = start
            else:
                entry.body = A.BlockNode([*start, *entry.body.statements])
        self.scope.pop()
        if stage is entry:
            # A top-level ``@ compute fn`` entry declares its workgroup memory in its body.
            for declaration in self.declarations:
                declaration.qualifiers = ["workgroup"]
            if isinstance(entry.body, list):
                entry.body[:0] = self.declarations
            else:
                entry.body.statements[:0] = self.declarations
        else:
            stage.local_variables = (
                list(stage.local_variables or []) + self.declarations
            )

    def combines(self, node):
        """Whether ``node`` is a vote or reduction, which must know the lanes that take part."""
        return (
            isinstance(node, A.FunctionCallNode)
            and self.is_warp_call(node)
            and call_name(node) not in SHUFFLES
            and call_name(node) != SYNCWARP
        )

    def find_early_returns(self, body):
        """Find what differs between lanes, and the returns and branches that leave a vote or reduction to others."""
        strict, self.strict = self.strict, True
        self.nonuniform = self.nonuniform_locals(body)
        self.early_returns, self.divided = set(), {}
        if self.has_combine:
            self.early_returns = returns_before(
                body, self.combines, self._uniform_expression, self.divergent_exit
            )
            self.divided = divided_branches(
                body, self.combines, self._uniform_expression
            )
        self.strict = strict
        self.running = None
        if self.early_returns or self.divided:
            self.running = self.exchange(A.PrimitiveType("uint"), "cgl_warp_running")

    def mark_running(self, value):
        slot = A.ArrayAccessNode(_ident(self.running), _ident(_LANE))
        return _statement(A.AssignmentNode(slot, _uint(value)))

    # Statements -------------------------------------------------------------------------------------------------
    def statements(self, items):
        result = []
        for item in items:
            result.extend(self.statement(item))
        return self.shared.join(result, self.private_names)

    def branch(self, node, uniform=True):
        """Rewrite a nested statement; ``uniform`` says whether control reaching it stays uniform."""
        if node is None:
            return None
        outer = self.uniform_here
        self.uniform_here = outer and uniform
        try:
            if isinstance(node, list):
                return self.statements(node)
            rewritten = self.statement(node)
            return rewritten[0] if len(rewritten) == 1 else A.BlockNode(rewritten)
        finally:
            self.uniform_here = outer

    def statement(self, node):
        """Rewrite one statement; returns it preceded by the statements its shuffles expand to."""
        if isinstance(node, A.BlockNode):
            self.scope.push()
            node.statements = self.statements(node.statements or [])
            self.scope.pop()
            return [node]
        if isinstance(node, A.VariableNode):
            prelude = self.eager(node, "initial_value", node)
            self.scope.declare(node.name, node.var_type)
            return prelude + [node]
        if isinstance(node, A.ExpressionStatementNode):
            if self.is_warp_call(node.expression) and (
                call_name(node.expression) == SYNCWARP
            ):
                return self.syncwarp(node.expression)
            return self.eager(node, "expression", node) + [node]
        if isinstance(node, A.AssignmentNode):
            return self.eager_all(node, ("target", "value")) + [node]
        if isinstance(node, A.ReturnNode):
            prelude = self.eager(node, "value", node)
            self.escape(node)
            if id(node) in self.early_returns:
                prelude.append(self.mark_running(0))
            return prelude + [node]
        if isinstance(node, (A.BreakNode, A.ContinueNode)):
            self.escape(node)
            return [node]
        if isinstance(node, A.IfNode):
            return self.if_statement(node)
        if isinstance(node, (A.ForNode, A.WhileNode, A.DoWhileNode)):
            return self.loop(node)
        if isinstance(node, A.SwitchNode):
            return self.switch(node)
        if self.mentions(node):
            self.refuse(
                f"a CUDA warp shuffle inside a {type(node).__name__}", "statement", node
            )
        return [node]

    def escape(self, node):
        """A jump at a non-uniform point makes everything after it non-uniform (conservatively, in strict mode)."""
        if not self.uniform_here:
            self.tainted = True
            if isinstance(node, (A.BreakNode, A.ContinueNode)):
                self.skipped_divergently = True
                if isinstance(node, A.ContinueNode):
                    self.continued_divergently = True
            else:
                self.left_divergently = True

    def if_statement(self, node):
        prelude = self.eager(node, "condition", node)
        uniform = self.is_uniform(node.condition)
        for condition in node.else_if_conditions or []:
            self.forbid(condition, "an else-if condition")
            uniform = uniform and self.is_uniform(condition)
        set_child(node, "then_branch", None, self.branch(node.then_branch, uniform))
        bodies = node.else_if_bodies or []
        bodies[:] = [self.branch(body, uniform) for body in bodies]
        if node.else_branch is not None:
            set_child(node, "else_branch", None, self.branch(node.else_branch, uniform))
        if id(node) not in self.divided:
            return prelude + [node]
        # The lanes of the branch without the vote stand aside until both branches end.
        for field in self.divided[id(node)]:
            branch = getattr(node, field)
            branch = branch if isinstance(branch, list) else [branch] if branch else []
            set_child(node, field, None, A.BlockNode([self.mark_running(0), *branch]))
        return prelude + [node, self.mark_running(1)]

    def loop(self, node):
        prelude = []
        tainted, skipped = self.tainted, self.skipped_divergently
        continued = self.continued_divergently
        uniform = not self.divergent_exit(node.body)
        self.scope.push()
        if isinstance(node, A.ForNode) and isinstance(node.init, list):
            for part in node.init:
                self.forbid(part, "one of several loop variables")
                self.statement(part)
                uniform = uniform and self.is_uniform_statement(part)
        elif isinstance(node, A.ForNode) and node.init is not None:
            init = self.statement(node.init)
            prelude, node.init = init[:-1], init[-1]
            uniform = uniform and self.is_uniform_statement(node.init)
        for field in ("condition", "update"):
            for slot in field_slots(node, field):
                part = get_child(node, *slot)
                self.forbid(part, f"a loop {field}")
                uniform = uniform and self.is_uniform_statement(part)
        set_child(node, "body", None, self.branch(node.body, uniform))
        self.scope.pop()
        self.skipped_divergently, self.continued_divergently = skipped, continued
        # Every invocation that does not return leaves the loop, so a divergent condition, break or continue in it does
        # not reach past it: GLSL 4.60 section 8.16 (and Vulkan, Direct3D and Metal) ask only that the conditions that
        # lead to a barrier be dynamically uniform, and the loop's do not. WGSL section 15.2.6 likewise gives a loop that
        # always goes on to the next statement the control flow that reached it.
        self.tainted = tainted or self.left_divergently
        return prelude + [node]

    def switch(self, node):
        prelude = self.eager(node, "expression", node)
        uniform = self.is_uniform(node.expression)
        tainted, skipped = self.tainted, self.skipped_divergently
        continued, self.continued_divergently = self.continued_divergently, False
        for case in node.cases or []:
            self.forbid(getattr(case, "value", None), "a case label")
            outer = self.uniform_here
            self.uniform_here = outer and uniform
            self.scope.push()
            case.statements = self.statements(case.statements or [])
            self.scope.pop()
            self.uniform_here = outer
        if node.default_case is not None:
            node.default_case = self.branch(node.default_case, uniform)
        if not self.continued_divergently and not self.left_divergently:
            # A break leaves the switch alone, and the lanes meet again behind it.
            self.tainted, self.skipped_divergently = tainted, skipped
        self.continued_divergently = self.continued_divergently or continued
        return prelude + [node]

    def forbid(self, node, where):
        if self.mentions(node):
            self.refuse(
                f"a CUDA warp shuffle in {where}, which is not evaluated exactly once",
                "conditional-evaluation",
                node,
            )

    # Expressions ------------------------------------------------------------------------------------------------
    def eager_all(self, node, fields):
        prelude, results = [], set()
        for field in fields:
            child = getattr(node, field, None)
            if child is not None:
                replacement = self.expression(child, prelude, results)
                if replacement is not child:
                    set_child(node, field, None, replacement)
        if results and not _off_path_pure(node, results):
            self.refuse(
                "a CUDA warp shuffle in a statement whose other operands have side effects",
                "evaluation-order",
                node,
            )
        return prelude

    def eager(self, node, field, owner):
        return (
            self.eager_all(owner, (field,))
            if getattr(node, field, None) is not None
            else []
        )

    def expression(self, node, prelude, results, conditional=False):
        if isinstance(node, (A.FunctionNode, A.LambdaNode)):
            return node
        if self.is_warp_call(node):
            if conditional:
                self.forbid(node, "a conditionally evaluated operand")
            arguments = [
                self.expression(argument, prelude, results)
                for argument in node.arguments or []
            ]
            result = self.collective(node, arguments, prelude)
            results.add(id(result))
            return result
        operator = getattr(node, "op", None)
        lazy = set()
        if isinstance(node, A.BinaryOpNode) and operator in ("&&", "||"):
            lazy = {"right"}
        elif isinstance(node, A.TernaryOpNode):
            lazy = {"true_expr", "false_expr"}
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            replacement = self.expression(
                child, prelude, results, conditional or field in lazy
            )
            if replacement is not child:
                set_child(node, field, key, replacement)
        return node

    def collective(self, node, arguments, prelude):
        name = call_name(node)
        self.unproven = None
        if name in SHUFFLES:
            return self.shuffle(node, arguments, prelude)
        if name in VOTES or name in REDUCTIONS or name == MATCH_ANY:
            return self.warp_combine(name, node, arguments, prelude)
        self.refuse(f"CUDA warp intrinsic {name}", "intrinsic", node)

    def require_convergence(self, name, node):
        if not self.strict or not (self.tainted or not self.uniform_here):
            return
        if self.target in _WAITS_FOR_RUNNING and self.uniform_here:
            if not self.skipped_divergently:
                return
        if not self.is_final:
            # Later passes may let every invocation reach the barrier; :mod:`.warp_barrier_checks` finds out.
            self.unproven = name
            return
        if self.target == "wgsl":
            why = "where WGSL forbids the workgroup barrier its emulation needs (WGSL section 15.2)"
        elif self.lanes > WARP_SIZE:
            held = "may hold" if self.is_host_sized else "holds"
            size = "" if self.is_host_sized else f" of {self.lanes} invocations"
            why = (
                f"and the workgroup{size} {held} several warps that may diverge "
                "there, so not every invocation reaches the workgroup barrier its emulation needs"
            )
        else:
            why = (
                "in an entry point that calls __syncwarp, whose lanes may meet at different calls (PTX "
                "bar.warp.sync), so not every invocation reaches the workgroup barrier its emulation needs"
            )
        self.refuse(
            f"{name} outside uniform control flow, {why}",
            "non-uniform-control-flow",
            node,
        )

    def syncwarp(self, node):
        """``__syncwarp()`` waits for every lane of the warp and orders their global and shared memory accesses; at a
        point every invocation of the workgroup reaches, a workgroup barrier fenced over all memory does both for
        each warp. Returns the replacement statements.
        """
        arguments = node.arguments or []
        if len(arguments) > 1:
            self.refuse(
                f"{SYNCWARP} with {len(arguments)} arguments", "arguments", node
            )
        if arguments:
            self.check_mask(SYNCWARP, arguments[0])
        self.unproven = None
        self.require_convergence(SYNCWARP, node)
        return [
            (
                self.barrier(name)
                if name == "workgroupBarrier"
                else _statement(call(name, []))
            )
            for name in ORDERED_WORKGROUP_BARRIER
        ]

    def barrier(self, name="barrier"):
        """A workgroup barrier of the emulation, marked where it is not proved to be reached by every invocation."""
        node = call(name, [])
        if self.unproven:
            node.add_annotation(UNPROVEN_BARRIER, self.unproven)
        return _statement(node)

    def shuffle(self, node, arguments, prelude):
        name = call_name(node)
        is_group = name == GROUP_SHUFFLE
        if is_group:
            name = "a quad read"
            value, operand = arguments
        elif len(arguments) not in (3, 4):
            self.refuse(f"{name} with {len(arguments)} arguments", "arguments", node)
        else:
            mask, value, operand = arguments[:3]
        self.require_convergence(name, node)
        if not is_group:
            self.check_mask(name, mask)
            width = self.width(name, arguments[3] if len(arguments) == 4 else None)
        value_type = self.exchange_type(name, value)
        value_name = self.fresh("cgl_warp_value")
        prelude.append(A.VariableNode(value_name, clone_type(value_type), value))
        source_name = (
            self.temporary(operand, prelude)
            if is_group
            else self.source_lane(SHUFFLES[name], operand, width, prelude)
        )
        exchange = self.exchange(value_type)
        result_name = self.fresh("cgl_warp_result")
        slot = A.ArrayAccessNode(_ident(exchange), _ident(_LANE))
        store = _statement(A.AssignmentNode(slot, _ident(value_name)))
        load = A.ArrayAccessNode(_ident(exchange), _ident(source_name))
        result = A.VariableNode(result_name, clone_type(value_type), load)
        opening, closing = self.barrier(), self.barrier()
        prelude.extend([store, opening, result, closing])
        own = isinstance(value, A.IdentifierNode) and value.name in self.private_names
        self.shared.add(exchange, value.name if own else None, store, opening, closing)
        self.scope.declare(value_name, value_type)
        self.scope.declare(result_name, value_type)
        return _ident(result_name)

    # Votes, reductions and matches -----------------------------------------------------------------------------
    def warp_combine(self, name, node, arguments, prelude):
        """Each invocation stores its operand in the exchange, then folds its warp's slots in lane order: lane ``k``
        of warp ``w`` is slot ``32 w + k``, and a partial last warp folds only the lanes that exist.
        """
        if len(arguments) != 2:
            self.refuse(f"{name} with {len(arguments)} arguments", "arguments", node)
        self.require_convergence(name, node)
        mask, value = arguments
        self.check_mask(name, mask)
        operation = VOTES.get(name) or REDUCTIONS.get(name) or "match"
        operand = self.scope.infer(value) if operation == "match" else None
        if operand == HubType("f", 32):
            value = call("asuint", [value])  # Numbers match if their bits do.
        kind = self.scalar_kind(name, value, votes=name in VOTES)
        uint = A.PrimitiveType("uint")
        if name in VOTES:
            truth = value if kind == "b" else _binary(value, "!=", _zero(kind))
            stored, slot_type = A.TernaryOpNode(truth, _uint(1), _uint(0)), uint
        elif operation in ("match", "min", "max"):
            stored, slot_type = value, A.PrimitiveType("int" if kind == "i" else "uint")
        else:
            # Unsigned sums wrap on every target, as CUDA's do; and, or and xor take unsigned values (CUDA).
            stored, slot_type = (value if kind == "u" else call("uint", [value])), uint
        own = self.fresh("cgl_warp_value")
        prelude.append(A.VariableNode(own, clone_type(slot_type), stored))
        self.scope.declare(own, slot_type)
        exchange = self.exchange(slot_type)
        prelude.extend(
            [
                _statement(
                    A.AssignmentNode(
                        A.ArrayAccessNode(_ident(exchange), _ident(_LANE)), _ident(own)
                    )
                ),
                self.barrier(),
            ]
        )
        base = None
        if self.lanes > WARP_SIZE:
            within = _binary(_ident(_LANE), "&", _uint(WARP_SIZE - 1))
            base = self.temporary(_binary(_ident(_LANE), "-", within), prelude)

        def slot(index, array=exchange):
            position = index if base is None else _binary(_ident(base), "+", index)
            return A.ArrayAccessNode(_ident(array), position)

        lane = self.fresh("cgl_warp_lane")
        folds = {
            "ballot": (_uint(0), _binary(slot(_ident(lane)), "<<", _ident(lane))),
            "any": (_uint(0), slot(_ident(lane))),
            "all": (_uint(1), slot(_ident(lane))),
            "match": (
                _uint(0),
                A.TernaryOpNode(
                    _binary(slot(_ident(lane)), "==", _ident(own)),
                    _binary(_uint(1), "<<", _ident(lane)),
                    _uint(0),
                ),
            ),
        }
        result = self.fresh("cgl_warp_result")
        if operation in folds:
            initial, item = folds[operation]
            start = 0
            accumulator_type = uint
        else:
            initial, item, start = slot(_uint(0)), slot(_ident(lane)), 1
            accumulator_type = slot_type
            if self.running:
                # Lane 0 may have returned. The caller has not, and its own value changes none of the other results.
                initial, start = _uint(0) if operation in "+^" else _ident(own), 0
        if operation in ("min", "max"):
            folded = call(operation, [_ident(result), item])
        else:
            # Votes and matches fold their bits; the integer reductions fold with their own operator.
            joiner = {"ballot": "|", "any": "|", "all": "&", "match": "|"}
            joiner.update({op: op for op in ("+", "&", "|", "^")})
            folded = _binary(_ident(result), joiner[operation], item)
        fold = _statement(A.AssignmentNode(_ident(result), folded))
        if self.running:
            runs = _binary(slot(_ident(lane), self.running), "!=", _uint(0))
            fold = A.IfNode(runs, A.BlockNode([fold]))
        prelude.extend(
            [
                A.VariableNode(result, clone_type(accumulator_type), initial),
                A.ForNode(
                    A.VariableNode(lane, A.PrimitiveType("uint"), _uint(start)),
                    _binary(_ident(lane), "<", self.warp_lane_count(base)),
                    A.UnaryOpNode("++", _ident(lane), is_postfix=True),
                    A.BlockNode([fold]),
                ),
                self.barrier(),
            ]
        )
        self.scope.declare(result, accumulator_type)
        if operation in ("any", "all") or (operation == "+" and kind == "i"):
            return call("int", [_ident(result)])
        return _ident(result)

    def warp_lane_count(self, base):
        """The lanes of the caller's warp that exist: ``W`` in a one-warp workgroup, else up to 32."""
        if base is None:
            return _uint(self.lanes)
        if not self.has_partial_warp():
            return _uint(WARP_SIZE)
        remaining = _binary(self.workgroup_size(), "-", _ident(base))
        return call("min", [_uint(WARP_SIZE), remaining])

    def scalar_kind(self, name, value, votes):
        """``i`` or ``u`` for a 32-bit integer operand, or ``b`` for a vote's bool predicate; else a refusal."""
        hub = self.scope.infer(value)
        if hub is None:
            declared = self.scope.node_type(value)
            if isinstance(declared, A.PrimitiveType):
                hub = type_from_name(declared.name)
        allowed = ("b", "i", "u") if votes else ("i", "u")
        if (
            hub is None
            or hub.lanes != 1
            or hub.kind not in allowed
            or (hub.kind != "b" and hub.bits != 32)
        ):
            what = "a 32-bit integer or bool" if votes else "a 32-bit integer"
            self.refuse(
                f"{name} of a value that is not {what}, which CUDA defines it for",
                "value-type",
                value,
            )
        return hub.kind

    def check_mask(self, name, mask):
        value = _literal_int(mask)
        if mask is not None and isinstance(mask, A.IdentifierNode):
            value = self.constants.get(mask.name)
        count = min(self.lanes, WARP_SIZE)
        lanes = (1 << count) - 1
        if value is None or value & lanes != lanes:
            self.refuse(
                f"{name} with a mask that is not a literal naming all {count} lanes of "
                "a warp, so not every invocation reaches the emulation's barrier",
                "mask",
                mask,
            )

    def width(self, name, node):
        if node is None:
            return WARP_SIZE
        value = _literal_int(node)
        if isinstance(node, A.IdentifierNode):
            value = (
                WARP_SIZE if node.name == "warpSize" else self.constants.get(node.name)
            )
        if value is None or value < 1 or value > WARP_SIZE or value & (value - 1):
            self.refuse(
                f"{name} with a width that is not a literal power of two up to 32",
                "width",
                node,
            )
        return value

    def exchange_type(self, name, value):
        declared = self.scope.node_type(value)
        if declared is None and isinstance(value, A.LiteralNode):
            declared = value.literal_type
        if declared is None:
            inferred = self.scope.infer(value)
            if inferred is not None and inferred.lanes == 1 and inferred.bits == 32:
                declared = A.PrimitiveType(
                    {"i": "int", "u": "uint", "f": "float"}.get(inferred.kind, "bool")
                )
        checked = _value_type(declared) if declared is not None else None
        if checked is None:
            self.refuse(
                f"{name} of a value whose numeric type is unknown", "value-type", value
            )
        return checked

    def exchange(self, value_type, purpose="cgl_warp_exchange"):
        """The workgroup array of ``value_type`` for ``purpose``, with one slot for each invocation."""
        key = purpose, repr(value_type)
        if key not in self.exchanges:
            name = self.fresh(purpose)
            self.exchanges[key] = name
            self.declarations.append(
                A.VariableNode(
                    name,
                    A.ArrayType(
                        clone_type(value_type),
                        A.LiteralNode(self.lanes, A.PrimitiveType("int")),
                    ),
                    qualifiers=["shared"],
                )
            )
        return self.exchanges[key]

    def source_lane(self, mode, operand, width, prelude):
        """Declare the exchange slot to read: the warp's base plus PTX's source lane when its range check passes and
        the lane exists, else the caller's own slot."""
        if self.lanes <= WARP_SIZE:
            return self.warp_source_lane(mode, operand, width, prelude, _LANE)
        own = self.temporary(_binary(_ident(_LANE), "&", _uint(WARP_SIZE - 1)), prelude)
        lane = self.warp_source_lane(mode, operand, width, prelude, own)
        base = _binary(_ident(_LANE), "-", _ident(own))
        return self.temporary(_binary(base, "+", _ident(lane)), prelude)

    def warp_source_lane(self, mode, operand, width, prelude, own):
        """The source lane within the warp, from the caller's lane ``own``; ``self.lanes`` bounds the lanes that exist
        in a one-warp workgroup, and a multi-warp workgroup's last warp is bounded by ``W``.
        """
        segment = (WARP_SIZE - width) & (WARP_SIZE - 1)
        low = width - 1
        lane = _ident(own)
        if mode == "up":
            delta = self.temporary(
                _binary(call("uint", [operand]), "&", _uint(31)), prelude
            )
            keep = _binary(_binary(_ident(own), "&", _uint(low)), ">=", _ident(delta))
            chosen = A.TernaryOpNode(
                keep, _binary(lane, "-", _ident(delta)), _ident(own)
            )
            return self.temporary(chosen, prelude)
        if mode == "idx":
            bits = _binary(call("uint", [operand]), "&", _uint(low))
            candidate = (
                _binary(_binary(lane, "&", _uint(segment)), "|", bits)
                if segment
                else bits
            )
        else:
            offset = _binary(call("uint", [operand]), "&", _uint(31))
            candidate = _binary(lane, "+" if mode == "down" else "^", offset)
        source = self.temporary(candidate, prelude)
        checks = []
        if mode != "idx" and segment:
            limit = _binary(_binary(_ident(own), "&", _uint(segment)), "|", _uint(low))
            checks.append(_binary(_ident(source), "<=", limit))
        if self.lanes <= WARP_SIZE:
            if mode == "down" or self.lanes < WARP_SIZE or segment:
                checks.append(_binary(_ident(source), "<", _uint(self.lanes)))
        else:
            if mode == "down":
                checks.append(_binary(_ident(source), "<", _uint(WARP_SIZE)))
            if self.has_partial_warp():
                # The last warp is partial: its lanes at or past W do not exist.
                first = _binary(_ident(_LANE), "-", _ident(own))
                place = _binary(first, "+", _ident(source))
                checks.append(_binary(place, "<", self.workgroup_size()))
        if not checks:
            return source
        condition = checks[0]
        for check in checks[1:]:
            condition = _binary(condition, "&&", check)
        return self.temporary(
            A.TernaryOpNode(condition, _ident(source), _ident(own)), prelude
        )

    def temporary(self, value, prelude):
        name = self.fresh("cgl_warp_lane")
        prelude.append(A.VariableNode(name, A.PrimitiveType("uint"), value))
        self.scope.declare(name, A.PrimitiveType("uint"))
        return name

    # Uniformity (WGSL, and multi-warp workgroups) -------------------------------------------------------------
    def is_uniform(self, node):
        return not self.strict or self._uniform_expression(node)

    def is_uniform_statement(self, node):
        if not self.strict:
            return True
        if isinstance(node, A.VariableNode):
            return node.initial_value is None or self.is_uniform(node.initial_value)
        if isinstance(node, A.ExpressionStatementNode):
            node = node.expression
        if isinstance(node, A.AssignmentNode):
            root = _storage_base(node.target)
            return (
                isinstance(root, A.IdentifierNode)
                and not self._is_nonuniform(root)
                and self.is_uniform(node.value)
            )
        if isinstance(node, A.UnaryOpNode):
            root = _storage_base(node.operand)
            return isinstance(root, A.IdentifierNode) and not self._is_nonuniform(root)
        return self.is_uniform(node)

    def _uniform_expression(self, node):
        if node is None or isinstance(node, A.LiteralNode):
            return True
        if isinstance(node, A.IdentifierNode):
            if self._is_nonuniform(node):
                return False
            if self._variable_key(node) != node.name:
                return True
            if node.name in self.uniform_inputs:
                return self.uniform_inputs[node.name]
            return (
                node.name in self.uniform_globals
                or node.name in _UNIFORM_BUILTINS
                or node.name in self.locals
            )
        if isinstance(node, A.FunctionCallNode):
            name = call_name(node)
            if not is_pure_callee(name) and name not in self.uniform_functions:
                return False
            return all(self._uniform_expression(a) for a in node.arguments or [])
        if isinstance(node, A.UnaryOpNode) and node.op in ("++", "--"):
            return False
        if isinstance(
            node,
            (
                A.MemberAccessNode,
                A.SwizzleNode,
                A.ArrayAccessNode,
                A.BinaryOpNode,
                A.UnaryOpNode,
                A.TernaryOpNode,
                A.CastNode,
            ),
        ):
            return all(
                self._uniform_expression(get_child(node, field, key))
                for field, key in child_slots(node)
            )
        return False

    def nonuniform_locals(self, body):
        """Variables of the entry point that may hold different values in different invocations (a fixed point).

        A local is keyed by its declaration (``local_bindings``), so locals that share a name in different scopes
        are told apart; a name that resolves to no local of the original body (a global, a parameter, or a node
        this pass created) is keyed by the name, and is non-uniform when any variable of that name is.
        """
        declared = set()
        writes = []
        # The tree is stable only for this fixed point. Later barrier
        # checks must see the current loop body, including any rewrites.
        jump_paths = set() if self.may_exit else None
        _collect_writes(body, declared, writes, jump_paths)
        self.locals = frozenset(declared)
        self.bindings = local_bindings(body)
        self.nonuniform = set()
        self.nonuniform_names = set()
        # A helper can change a loop bound or an index after an otherwise
        # uniform read. Seed the same scoped fixed point as a direct write.
        for place in self.indirect_writes:
            self._mark_storage(place)
        while True:
            before = len(self.nonuniform)
            for _, node, children in writes:
                self._writes(node, children, False, jump_paths)
            if len(self.nonuniform) == before:
                return self.nonuniform

    def _variable_key(self, identifier):
        """The declaration a resolved identifier names (as its id), or the identifier's name."""
        entry = self.bindings.get(id(identifier))
        if entry is not None and entry[0] is identifier:
            return id(entry[1])
        return identifier.name

    def _is_nonuniform(self, identifier):
        if identifier is None:
            return False
        key = self._variable_key(identifier)
        if key == identifier.name:
            return identifier.name in self.nonuniform_names
        return key in self.nonuniform

    def _mark_nonuniform(self, key, name):
        self.nonuniform.add(key)
        self.nonuniform_names.add(name)

    def _mark_storage(self, place):
        root = _storage_base(place)
        if isinstance(root, A.IdentifierNode):
            self._mark_nonuniform(self._variable_key(root), root.name)
        elif isinstance(root, A.TernaryOpNode):
            self._mark_storage(root.true_expr)
            self._mark_storage(root.false_expr)
        elif isinstance(root, A.BinaryOpNode) and root.op in {"+", "-"}:
            # Both p + i and i + p name storage in p. A scalar offset
            # is read, never overwritten by a write through that pointer.
            for operand in (root.left, root.right) if root.op == "+" else (root.left,):
                local = self.bindings.get(id(operand))
                if local and isinstance(
                    getattr(local[1], "var_type", None), A.PrimitiveType
                ):
                    continue
                self._mark_storage(operand)

    def _writes(self, node, children, divergent, jump_paths):
        if isinstance(node, A.VariableNode):
            if divergent or (
                node.initial_value is not None
                and not self._uniform_expression(node.initial_value)
            ):
                self._mark_nonuniform(id(node), node.name)
            # An array can decay to a pointer without an address operator.
            # A write through that pointer can change its original storage.
            if id(node) in self.nonuniform and _is_pointer(node.var_type):
                self._mark_storage(node.initial_value)
        elif isinstance(node, A.AssignmentNode):
            if (
                divergent
                or not self._uniform_expression(node.value)
                or not self._uniform_expression(node.target)
            ):
                self._mark_storage(node.target)
                if node.operator == "=" and isinstance(node.target, A.IdentifierNode):
                    local = self.bindings.get(id(node.target))
                    if local and _is_pointer(getattr(local[1], "var_type", None)):
                        self._mark_storage(node.value)
        elif divergent and isinstance(node, A.UnaryOpNode) and node.op in ("++", "--"):
            self._mark_storage(node.operand)
        nested = divergent
        if isinstance(node, A.IfNode):
            nested = divergent or not all(
                self._uniform_expression(c)
                for c in [node.condition, *(node.else_if_conditions or [])]
            )
        elif isinstance(node, (A.ForNode, A.WhileNode, A.DoWhileNode)):
            nested = (
                divergent
                or not self._uniform_expression(node.condition)
                or self.divergent_exit(node.body, jump_paths)
            )
        elif isinstance(node, A.SwitchNode):
            nested = divergent or not self._uniform_expression(node.expression)
        for field, child, subtree in children:
            # A loop can evaluate its condition again after only some
            # invocations broke out. An if evaluates its condition once.
            once = field == "condition" and isinstance(node, A.IfNode)
            self._writes(child, subtree, divergent if once else nested, jump_paths)

    def divergent_exit(self, body, jump_paths=None):
        """True when a jump out of ``body`` or its turn sits under a non-uniform condition (strict mode only).

        A break or continue in a loop of ``body`` stays in it. Where barriers wait for the invocations that have not
        returned, a return leaves the others in step.
        """
        if not self.strict or not self.may_exit:
            return False
        if isinstance(body, list):
            return any(self.divergent_exit(item, jump_paths) for item in body)

        def search(node, divergent, escapes):
            if not escapes or (jump_paths is not None and id(node) not in jump_paths):
                return False
            if isinstance(node, escapes) and divergent:
                return True
            if isinstance(node, A.IfNode):
                divergent = divergent or not all(
                    self._uniform_expression(c)
                    for c in [node.condition, *(node.else_if_conditions or [])]
                )
            elif isinstance(node, (A.ForNode, A.WhileNode, A.DoWhileNode)):
                divergent = divergent or not self._uniform_expression(node.condition)
                escapes = tuple({A.ReturnNode} & {*escapes})
            elif isinstance(node, A.SwitchNode):
                divergent = divergent or not self._uniform_expression(node.expression)
                escapes = tuple({*escapes} - {A.BreakNode})
            return any(
                search(get_child(node, field, key), divergent, escapes)
                for field, key in child_slots(node)
            )

        return body is not None and search(body, False, tuple(self.escapes))


def _collect_writes(node, declared, writes, jump_paths, field=None):
    """Keep paths to writes and jumps for one fixed point. Return whether a jump was found.

    Only the tree shape is stable. Each round must check expressions and divergent
    exits on the original nodes with the facts known at that point in the walk.
    """
    has_jump = False
    if isinstance(node, list):
        for item in node:
            if _collect_writes(item, declared, writes, jump_paths, field):
                has_jump = True
        return has_jump
    if not isinstance(node, A.ASTNode):
        return False
    if isinstance(node, A.VariableNode):
        declared.add(node.name)
    children = []
    for name, key in child_slot_list(node):
        if _collect_writes(
            get_child(node, name, key), declared, children, jump_paths, name
        ):
            has_jump = True
    if (
        children
        or isinstance(node, (A.VariableNode, A.AssignmentNode))
        or (isinstance(node, A.UnaryOpNode) and node.op in ("++", "--"))
    ):
        writes.append((field, node, children))
    if jump_paths is not None and (has_jump or isinstance(node, _ESCAPES)):
        jump_paths.add(id(node))
        return True
    return False


def _storage_base(node):
    while True:
        if isinstance(node, (A.ArrayAccessNode, A.MemberAccessNode, A.SwizzleNode)):
            node = (
                getattr(node, "array_expr", None)
                or getattr(node, "object_expr", None)
                or getattr(node, "vector_expr", None)
            )
        elif isinstance(node, A.PointerAccessNode):
            node = node.pointer_expr
        elif isinstance(node, (A.CastNode, A.PointerReinterpretNode)):
            node = node.expression
        elif isinstance(node, A.UnaryOpNode) and node.op in {"*", "&"}:
            node = node.operand
        else:
            return node


def clone_type(node):
    return clone(node) if isinstance(node, A.ASTNode) else node


def _entries(program):
    """The program's entry functions: its stages' entry points and its compute ``fn`` entries."""
    stages = getattr(program, "stages", None) or {}
    found = [
        stage.entry_point
        for stage in (stages.values() if isinstance(stages, dict) else stages)
        if isinstance(getattr(stage, "entry_point", None), A.FunctionNode)
    ]
    return found + [
        function
        for function in getattr(program, "functions", None) or []
        if isinstance(function, A.FunctionNode) and is_compute_function_entry(function)
    ]


def _entry_selector(program, entry_point):
    """Whether an entry is translated: every entry, or only those ``entry_point`` names when it names one.

    The DirectX, Metal, OpenGL and SPIR-V generators write a selected entry without the program's other entries and
    the functions only those reach, so their warp intrinsics are neither emulated nor refused. ``entry_point`` is the
    name of one entry, or the sequence of names :func:`crosstl.translate_entries` writes one artifact each for.
    """
    if isinstance(entry_point, str):
        entry_point = [entry_point]
    names = {str(name).strip() for name in entry_point or []}
    names &= {function.name for function in _entries(program)}
    if not names:
        return lambda function: True
    return lambda function: function.name in names


def _reached_functions(program, selected):
    """Ids of the functions the selected entries reach by name, or ``None`` when every entry is selected."""
    entries = _entries(program)
    if all(selected(function) for function in entries):
        return None
    stages = getattr(program, "stages", None) or {}
    groups = [getattr(program, "functions", None) or []] + [
        getattr(stage, "local_functions", None) or []
        for stage in (stages.values() if isinstance(stages, dict) else stages)
    ]
    by_name = {}
    for function in (item for group in groups for item in group):
        if isinstance(function, A.FunctionNode):
            by_name.setdefault(function.name, []).append(function)
    reached, pending = set(), [function for function in entries if selected(function)]
    while pending:
        function = pending.pop()
        for node in function.walk():
            name = call_name(node) if isinstance(node, A.FunctionCallNode) else None
            for callee in by_name.get(str(name or "").split("<", 1)[0].strip(), []):
                if id(callee) not in reached:
                    reached.add(id(callee))
                    pending.append(callee)
    return reached


def inline_cuda_warp_helpers(program, target, entry_point=None) -> None:
    """Expand the device functions that use CUDA warp intrinsics into the compute entries that call them.

    :func:`.builtin_input_reads.pass_builtin_inputs` runs this before it threads entry inputs through helper
    parameters, so the expanded body reads its built-ins in the entry (:mod:`.warp_helpers`).
    """
    if target not in WARP_TARGETS:
        return
    legalizer = WarpLegalizer(program, target, entry_point)
    if legalizer.mentions(program):
        inline_warp_helpers(
            program,
            legalizer.is_warp_call,
            legalizer.refuse,
            legalizer.names,
            legalizer.selected,
        )


def refuse_returning_cuda_warp_helpers(program, target, entry_point=None) -> None:
    """Refuse, before the other passes run, what the emulation of the warp intrinsics is known to refuse.

    These are the device functions that :func:`inline_cuda_warp_helpers` cannot expand.
    """
    if target not in WARP_TARGETS or not isinstance(program, A.ShaderNode):
        return
    own = {f.name for f in iter_functions(program) if getattr(f, "body", None)}

    def refuse(what, reason_code, node):
        raise CudaWarpIntrinsicUnsupportedError(
            target,
            what,
            reason_code=reason_code,
            source_location=getattr(node, "source_location", None),
        )

    refuse_returning_warp_helpers(
        program,
        lambda name: (
            (name in SHUFFLES or name in OTHER_WARP_INTRINSICS) and name not in own
        ),
        refuse,
        _entry_selector(program, entry_point),
    )


def legalize_cuda_warp_intrinsics(program, target, entry_point=None) -> bool:
    """Emulate or refuse ``program``'s CUDA warp intrinsics for ``target``; returns whether any were present."""
    if target not in WARP_TARGETS:
        return False
    return WarpLegalizer(program, target, entry_point).run()
