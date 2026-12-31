"""Metal's threadgroup arguments and variables, in the form each target gives workgroup memory.

An MSL kernel can take one value of threadgroup memory as an argument, ``threadgroup T& t [[threadgroup(n)]]``: the
host sizes the slot and binds nothing (MSL 4.1 section 5.2.1). Only Metal has such arguments. HLSL output declared
``inout T t``, which the entry point cannot have, SPIR-V declared an ``Input`` variable, GLSL left ``t`` undeclared,
CUDA, HIP and Mojo passed a private copy to every thread, and Rust, Slang and WGSL refused the kernel. The argument
is the same memory as ``threadgroup T t;`` declared in the kernel's body, one ``T`` per threadgroup without an initial
value (MSL 4.1 section 4.4), so it is declared there. A pointer argument names memory whose size only the host knows
and is left alone.

A threadgroup variable declared in the kernel's body is workgroup memory too, and some targets need another form of it:

- the CUDA and HIP generators know it by CrossGL's ``shared``, and declared a ``threadgroup`` one private to each
  thread;
- rust-gpu has workgroup memory only as an entry-point argument, which the Rust generator writes for a stage's
  ``shared`` variables, so the variable moves to the stage, or to the module from a kernel that is a plain function,
  as CUDA's are. It was a local of each invocation;
- WGSL declares workgroup memory at module scope, where the variable needs a name of its own;
- Mojo declares workgroup memory in the kernel, and only arrays of it, so a module's variables move to the compute
  stages and a single value becomes an array of one element.

CUDA and HIP also declare ``__shared__`` variables in device functions: static ones, one for the block whatever the
number of calls (CUDA C++ Programming Guide, "Static Variables inside Function"). Metal and OpenCL C allow such a
declaration only in a kernel, and WGSL and Mojo output refused it. :func:`share_function_memory` moves it to the
module, where the outputs already know how to give a function a file's ``__shared__`` variable.
"""

from __future__ import annotations

from collections import Counter

from .. import ast as A
from ..host_workgroup_size import is_compute_function_entry
from .declaration_scopes import ScopedRenamer
from .rewrite import child_slots, clone, get_child, set_child
from .scoped_walk import program_stages
from .storage_blocks import _walk

__all__ = [
    "name_group_memory_apart",
    "place_threadgroup_memory",
    "share_function_memory",
]

_KEEPING = frozenset({"metal", "cgl", "crossgl", ""})
# The sources whose functions declare memory of the block, and the targets whose functions cannot.
_STATIC_SOURCES = frozenset({"cuda", "hip"})
_KERNEL_DECLARATIONS = frozenset({"metal", "mojo", "opencl", "wgsl"})
_WORKGROUP = frozenset(
    {"groupshared", "shared", "threadgroup", "thread_group", "workgroup"}
)


def _names(values):
    return {str(getattr(value, "name", value)).lower() for value in values or []}


def _threadgroup_value(parameter):
    """The type of the value a ``threadgroup T& t [[threadgroup(n)]]`` parameter refers to, else ``None``."""
    declared = getattr(parameter, "param_type", None)
    qualifiers = _names(getattr(parameter, "qualifiers", None))
    if "threadgroup" not in _names(getattr(parameter, "attributes", None)):
        return None
    if isinstance(declared, A.ReferenceType):
        space = str(getattr(declared, "address_space", "") or "").lower()
        in_memory = "threadgroup" in qualifiers | {space}
        return declared.referenced_type if in_memory else None
    if isinstance(declared, A.PointerType):
        return None
    return declared if {"inout", "threadgroup"} <= qualifiers else None


def _declare_references(entry):
    """Declare the threadgroup reference arguments of ``entry`` in its body; returns how many there were."""
    variables, kept = [], []
    for parameter in entry.parameters or []:
        value_type = _threadgroup_value(parameter)
        if value_type is None:
            kept.append(parameter)
            continue
        variable = A.VariableNode(
            parameter.name, value_type, qualifiers=["threadgroup"]
        )
        variable.source_location = getattr(parameter, "source_location", None)
        variables.append(variable)
    if variables:
        entry.parameters = kept
        entry.body.statements[:0] = variables
    return len(variables)


def _is_workgroup_variable(node):
    """Whether ``node`` declares workgroup memory, and not a pointer into it."""
    return (
        isinstance(node, A.VariableNode)
        and bool(_names(getattr(node, "qualifiers", None)) & _WORKGROUP)
        and not isinstance(node.var_type, (A.PointerType, A.ReferenceType))
        and node.initial_value is None
    )


def _declaration_counts(program, taken=None):
    """Count declarations and optionally reserve all identifiers on the same walk."""
    counts = Counter()
    declarations = (A.VariableNode, A.ParameterNode, A.FunctionNode)
    for node in _walk(program):
        if isinstance(node, declarations) and isinstance(node.name, str):
            counts[node.name] += 1
        if taken is not None and isinstance(node, A.IdentifierNode):
            taken.add(node.name)
    return counts


class _ProgramNames:
    """The names of ``program``, read once for all of its kernels: a library can have a thousand."""

    def __init__(self, program):
        taken = set()
        counts = _declaration_counts(program, taken)
        taken.update(counts)
        self._renamer = ScopedRenamer(
            taken,
            lambda node: _is_workgroup_variable(node) and counts[node.name] > 1,
        )

    def name_apart(self, entry):
        """Give the workgroup variables in the body of ``entry`` names that nothing else in the program has."""
        self._renamer.statements(entry.body.statements or [], {})


def _take_workgroup_variables(node):
    """Remove the workgroup variables declared under ``node`` and return them in order."""
    taken = []
    if isinstance(node, A.BlockNode):
        taken = [item for item in node.statements if _is_workgroup_variable(item)]
        if taken:
            node.statements = [
                item for item in node.statements if not _is_workgroup_variable(item)
            ]
    for field, key in list(child_slots(node)):
        child = get_child(node, field, key)
        if isinstance(child, A.ASTNode):
            taken.extend(_take_workgroup_variables(child))
    return taken


def _mark_shared(entry):
    """Mark the workgroup variables in the body of ``entry`` with CrossGL's own qualifier."""
    variables = [node for node in _walk(entry.body) if _is_workgroup_variable(node)]
    for variable in variables:
        variable.qualifiers = ["shared"]
    return len(variables)


def _move_to_stage(stage, entry, names):
    if not _mark_shared(entry):
        return 0
    names.name_apart(entry)
    variables = _take_workgroup_variables(entry.body)
    stage.local_variables = [*(stage.local_variables or []), *variables]
    return len(variables)


def _move_to_module(program, names):
    """Move the workgroup variables of the functions outside stages, such as CUDA's kernels, to the module."""
    moved = []
    for function in program.functions or []:
        if (
            isinstance(function, A.FunctionNode)
            and isinstance(function.body, A.BlockNode)
            and _mark_shared(function)
        ):
            names.name_apart(function)
            moved += _take_workgroup_variables(function.body)
    program.global_variables = [*(program.global_variables or []), *moved]
    return len(moved)


def share_function_memory(program, target, source) -> int:
    """Move the ``__shared__`` variables of the functions that kernels call to the module; returns their number."""
    if source not in _STATIC_SOURCES or target not in _KERNEL_DECLARATIONS:
        return 0
    if not isinstance(program, A.ShaderNode):
        return 0
    functions = [
        function
        for function in program.functions or []
        if isinstance(function, A.FunctionNode)
        and isinstance(function.body, A.BlockNode)
        and not is_compute_function_entry(function)
        and any(map(_is_workgroup_variable, _walk(function.body)))
    ]
    if not functions:
        return 0
    names, moved = _ProgramNames(program), []
    for function in functions:
        names.name_apart(function)
        moved += _take_workgroup_variables(function.body)
    program.global_variables = [*(program.global_variables or []), *moved]
    return len(moved)


def _index_uses(node, names, hidden=frozenset()):
    """Write each use of a variable of ``names`` under ``node`` that no other declaration hides as its element 0."""
    if isinstance(node, (A.BlockNode, A.ForNode)):
        hidden = set(hidden)
    for field, key in list(child_slots(node)):
        child = get_child(node, field, key)
        if isinstance(child, A.IdentifierNode):
            if child.name not in names or child.name in hidden:
                continue
            if isinstance(node, A.FunctionCallNode) and field == "function":
                continue
            element = A.ArrayAccessNode(child, A.LiteralNode(0, A.PrimitiveType("int")))
            element.source_location = child.source_location
            set_child(node, field, key, element)
        elif isinstance(child, A.ASTNode):
            _index_uses(child, names, hidden)
            if (
                isinstance(child, A.VariableNode)
                and isinstance(hidden, set)
                and not _is_workgroup_variable(child)
            ):
                hidden.add(child.name)


def _values_to_arrays(stage, entry, names):
    """Declare the single workgroup values of ``stage`` as arrays of one element."""
    names.name_apart(entry)
    return _declare_as_arrays([*(stage.local_variables or []), *_walk(entry.body)])


def _declare_as_arrays(nodes):
    """Declare the single workgroup values among ``nodes`` as arrays of one element; returns their names."""
    names = set()
    for node in nodes:
        if _is_workgroup_variable(node) and not isinstance(node.var_type, A.ArrayType):
            size = A.LiteralNode(1, A.PrimitiveType("int"))
            node.var_type = node.vtype = A.ArrayType(node.var_type, size)
            names.add(node.name)
    return names


def _index_program(program, names):
    """Index the uses of the workgroup values ``names`` in every function of ``program``."""
    functions = list(program.functions or [])
    for stage in program_stages(program):
        functions += [*(stage.local_functions or []), stage.entry_point]
    for function in functions:
        if isinstance(function, A.FunctionNode) and function.body is not None:
            parameters = {parameter.name for parameter in function.parameters or []}
            _index_uses(function.body, names, parameters)


def _declare_in_stages(program):
    """Move the workgroup variables of the module to the compute stages, whose kernels declare them for Mojo."""
    variables = [v for v in program.global_variables or [] if _is_workgroup_variable(v)]
    stages = [
        stage
        for stage in program_stages(program)
        if getattr(stage.stage, "value", stage.stage) == "compute"
    ]
    if not variables or not stages:
        return
    program.global_variables = [
        v for v in program.global_variables if not _is_workgroup_variable(v)
    ]
    for stage in stages:
        stage.local_variables = [
            *(clone(variable) for variable in variables),
            *(stage.local_variables or []),
        ]


def place_threadgroup_memory(program, target) -> int:
    """Rewrite the threadgroup arguments and variables ``target`` has no form for; returns how many there were."""
    target = str(target or "").lower()
    if target in _KEEPING or not isinstance(program, A.ShaderNode):
        return 0
    stages = getattr(program, "stages", None) or {}
    # Only the Rust and Mojo paths move or rename declarations here.
    # Their name snapshot must precede changes to the module and the entries.
    names = _ProgramNames(program) if target in ("rust", "mojo") else None
    count = 0
    values = set()
    if target == "mojo":
        _declare_in_stages(program)
        # Those that only function-form compute entries reach stay in the module.
        values |= _declare_as_arrays(program.global_variables or [])
        for function in program.functions or []:
            if getattr(function, "body", None) is not None:
                own = _declare_as_arrays(_walk(function.body))
                _index_uses(function.body, own, {p.name for p in function.parameters})
                count += len(own)
    elif target == "rust":
        count += _move_to_module(program, names)
    for stage in stages.values() if hasattr(stages, "values") else stages:
        entry = getattr(stage, "entry_point", None)
        if not isinstance(entry, A.FunctionNode) or not isinstance(
            entry.body, A.BlockNode
        ):
            continue
        count += _declare_references(entry)
        if target in ("cuda", "hip"):
            count += _mark_shared(entry)
        elif target == "rust":
            count += _move_to_stage(stage, entry, names)
        elif target == "mojo":
            values |= _values_to_arrays(stage, entry, names)
    if values:
        _index_program(program, values)
    return count + len(values)


def name_group_memory_apart(program, target) -> None:
    """Give each group variable of a kernel a name that nothing else in the program has, for WGSL's module scope."""
    if str(target or "").lower() != "wgsl" or not isinstance(program, A.ShaderNode):
        return
    names = _ProgramNames(program)
    for stage in program_stages(program):
        entry = getattr(stage, "entry_point", None)
        if isinstance(getattr(entry, "body", None), A.BlockNode):
            names.name_apart(entry)
