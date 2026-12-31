"""A second form for the HLSL, GLSL and SPIR-V output of programs with pointers that the generators refuse.

The HLSL and GLSL generators write some pointers to another element type than their buffer's themselves
(``((device float*)words)[i]`` as ``asfloat(words[i])``) and refuse the others. A program they refuse is imported
again with those pointers written on the 32-bit words of the buffers (:mod:`.memory_pointers`), which leaves no such
pointer to the generator. A program they accept keeps its output. SPIR-V output always reads reinterpreted pointers
that way; its generator refuses a pointer to a part of a buffer's element, which the second form names by its index.
The second form also keeps the pointers of a structure beside it (:mod:`.pointer_members`), where the generators write
some of them as the number of a buffer and an offset in the structure and refuse the others.

The two forms bind a buffer of 8- or 16-bit elements differently. The generators' own form holds each element in a
32-bit slot, as in programs without such pointers. In the second form the buffer holds the bytes of the source
program's buffer, since a pointer to another type reads them together.

:func:`needs_word_views` finds the programs whose first form is always refused, to write only the second.
"""

from __future__ import annotations

import copy
import re

from .. import ast as A
from ..codegen.ast_text_leaks import GeneratedAstTextError
from ..codegen.directx_pointer_alias_errors import DirectXResourcePointerAliasError
from ..codegen.directx_values import (
    DirectXContextualConversionError,
    DirectXPrivatePointerParameterError,
    DirectXResourcePointerArrayError,
    DirectXResourcePointerParameterError,
    DirectXUnionLayoutError,
    DirectXWorkgroupPointerError,
)
from ..codegen.glsl_float_atomic_storage import OpenGLFloatAtomicStorageError
from ..codegen.glsl_refusals import OpenGLLoweringRefused
from ..codegen.glsl_union_storage import OpenGLUnionLayoutError
from ..codegen.hlsl_refusals import DirectXLoweringRefused
from ..codegen.hlsl_shared_array_outputs import DirectXSharedArrayOverflow
from ..codegen.opencl_memory import BLOCK_ADDRESS
from ..codegen.opencl_refusals import OpenCLLoweringRefused
from ..codegen.opengl_values import (
    OpenGLPrivatePointerParameterError,
    OpenGLScalarConversionError,
    OpenGLStoragePointerError,
    OpenGLWorkgroupPointerError,
)
from ..codegen.pointer_reinterpret import PointerReinterpretationError
from ..codegen.resource_aggregates import ResourceAggregateError
from ..codegen.resource_array_bounds import ResourceArrayIndexUnboundedError
from ..codegen.spirv_refusals import SpirvLoweringRefused
from ..codegen.spirv_values import UnsupportedSPIRVFeatureError
from .builtin_input_reads import stage_entries
from .hub_types import call_name, element_type_node
from .memory_pointers import WORD_VIEWS
from .narrow_buffer_writes import writes_wide_numbers
from .scoped_walk import ScopedWalker, parameter_type, program_stages
from .structured_layouts import StructuredLayoutUnsupportedError

__all__ = [
    "WordViewRetry",
    "generate_or_view_words",
    "import_or_view_words",
    "needs_word_views",
    "request_word_views",
]

# What the generators raise for a pointer, a reference to its element or a union that they cannot write.
_POINTER_REFUSALS = (
    PointerReinterpretationError,
    DirectXContextualConversionError,
    DirectXPrivatePointerParameterError,
    DirectXResourcePointerAliasError,
    DirectXResourcePointerArrayError,
    DirectXResourcePointerParameterError,
    DirectXUnionLayoutError,
    DirectXWorkgroupPointerError,
    OpenGLFloatAtomicStorageError,
    OpenGLPrivatePointerParameterError,
    OpenGLStoragePointerError,
    OpenGLUnionLayoutError,
    OpenGLWorkgroupPointerError,
    ResourceAggregateError,
)
# The reasons that name a fault of the program itself or a conversion to ``half``, which another form of its pointers
# doesn't mend. A second translation of a large file takes as long as the first one.
_PROGRAM_FAULT = re.compile(
    r"out-of-bounds|read-?only|access-contract|conflicting-access|^half-"
)
_SPIRV_POINTER_FEATURES = frozenset(
    {
        "null-pointer-argument",
        "pointer dereference",
        "storage-buffer-function-overload",
        "variable-pointer-ternary",
    }
)
_SPIRV_POINTER_REFUSAL = re.compile(
    r"requires a storage buffer argument for parameter|^Unknown variable nullptr$"
    r"|requires void\* storage buffer type for argument"
    r"|^Unknown type [^,]*\*, using|^Unsupported LHS type in assignment: PointerAccessNode"
    r"|^cannot point SPIR-V pointer \S+ into another resource"
    r"|^Pointer-bearing aggregate member|^runtime-array aggregate values cannot be loaded"
)
_WORKGROUP = frozenset({"threadgroup", "workgroup", "groupshared"})
_POINTER_CONSTRUCTS = (
    "generic pointer:",
    "comparison of buffer pointer",
    "difference of buffer pointer",
)


def request_word_views(program):
    """Ask :func:`.memory_pointers.lower_memory_pointers` to write the reinterpreted pointers of ``program``."""
    program.annotations[WORD_VIEWS] = True


class _UntypedArguments(ScopedWalker):
    """Finds the calls that pass a pointer to a value of some type where the function takes a ``void*``."""

    def __init__(self, program):
        super().__init__(program)
        self.untyped = {}
        for function in _functions(program):
            places = {
                index
                for index, parameter in enumerate(function.parameters or [])
                if _points_to_void(parameter_type(parameter))
            }
            if places and function.body is not None:
                self.untyped.setdefault(function.name, set()).update(places)
        self.callers = {}
        self.current = None

    def run(self, function, stage):
        self.current = function.name
        super().run(function, stage)

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return
        name = call_name(node)
        callers = self.callers.setdefault(name, [set(), False])
        callers[0].add(self.current)
        for index, argument in enumerate(node.arguments or []):
            if index in self.untyped.get(name, ()):
                passed = self.scope.node_type(argument)
                if passed is not None and element_type_node(passed) is not None:
                    callers[1] |= not _points_to_void(passed)


def _functions(program):
    for function in getattr(program, "functions", None) or []:
        if isinstance(function, A.FunctionNode):
            yield function
    for stage in program_stages(program):
        for function in getattr(stage, "local_functions", None) or []:
            if isinstance(function, A.FunctionNode):
                yield function


class WordViewRetry:
    """One selected batch's program just before its first layout-dependent pass.

    The typed program and its report are rewritten in place. Neither can be
    shared with the fallback. The caller owns this snapshot until the first
    retry, and shares the finished word import across entries as usual.
    """

    def __init__(self):
        self.saved = None

    def remember(self, program, report, entry_point):
        if (
            report.source != "metal"
            or report.target not in ("opengl", "directx")
            or program.annotations.get(WORD_VIEWS)
        ):
            return
        # Only pay for a copy when a private pointer argument could need
        # a word-backed retry. This never decides which layout to use.
        for function in _functions(program):
            for parameter in function.parameters or ():
                kind = parameter_type(parameter)
                if isinstance(kind, A.PointerType) and kind.address_space == "thread":
                    self.saved = copy.deepcopy((program, report, entry_point))
                    return

    def resume(self):
        if self.saved is None:
            return None
        from . import _carry_groups
        from .passes import GROUPS, stages

        program, report, entry_point = self.saved
        self.saved = None
        request_word_views(program)
        _carry_groups(program, report, entry_point, GROUPS[GROUPS.index(stages) :])
        return program


def _points_to_void(type_node):
    pointee = element_type_node(type_node)
    return getattr(pointee, "name", None) == "void"


def _record_cast(value, destination, buffers, records):
    if not isinstance(value, A.PointerReinterpretNode) or not isinstance(
        value.target_type, A.PointerType
    ):
        return False
    source = value.expression
    # Offsetting a void buffer via a byte pointer keeps the same backing
    # store. The typed form still cannot read a record from that buffer.
    if (
        isinstance(source, A.BinaryOpNode)
        and source.operator == "+"
        and isinstance(source.left, A.PointerReinterpretNode)
        and isinstance(source.left.target_type, A.PointerType)
        and isinstance(source.left.target_type.pointee_type, A.PrimitiveType)
        and source.left.target_type.pointee_type.name in {"i8", "u8"}
    ):
        source = source.left.expression
    if not isinstance(source, A.IdentifierNode) or source.name not in buffers:
        return False
    record = value.target_type.pointee_type
    expected = element_type_node(destination)
    return (
        isinstance(record, A.NamedType)
        and record.name in records
        and isinstance(expected, A.NamedType)
        and expected.name == record.name
    )


def _casts_entry_buffer(entry, records, functions, resources, stage):
    """A top-level local pointer or helper argument directly backed by an untyped entry buffer."""
    body = getattr(entry, "body", None)
    if not isinstance(body, A.BlockNode):
        return False
    buffers = set(resources.get(entry.name, ()))
    for local in getattr(stage, "local_variables", None) or ():
        buffers.discard(getattr(local, "name", None))
    for param in entry.parameters or ():
        buffers.discard(param.name)
        typ = parameter_type(param)
        if isinstance(typ, A.ArrayType) and typ.size is None and _points_to_void(typ):
            buffers.add(param.name)
    # A cast in a nested block may never reach the generator, or refer
    # to a shadowing local. Only inspect the entry's own declarations and calls.
    for statement in body.statements or ():
        if not buffers:
            break
        if isinstance(statement, A.VariableNode):
            buffers.discard(statement.name)
            if _record_cast(
                statement.initial_value, statement.var_type, buffers, records
            ):
                return True
        elif isinstance(statement, A.ExpressionStatementNode):
            call = statement.expression
            if not isinstance(call, A.FunctionCallNode):
                continue
            callee = functions.get(call_name(call))
            if (
                callee is not None
                and callee.body is not None
                and any(
                    _record_cast(arg, parameter_type(param), buffers, records)
                    for arg, param in zip(call.arguments or (), callee.parameters or ())
                )
            ):
                return True
        elif isinstance(statement, A.ReturnNode):
            break
    return False


def _record_views(program, stages, target):
    """Both HLSL and GLSL require scalar backing elements for typed views. A void buffer cannot supply one."""
    records = {s.name for s in program.structs or () if isinstance(s, A.StructNode)}
    if not records:
        return False
    resources = {}
    if target == "directx":
        # HLSL moves storage parameters to module scope. Two entries can
        # have identically named arguments with different element types.
        for decl in program.global_variables or ():
            owner = (getattr(decl, "annotations", None) or {}).get("entry_argument")
            typ = getattr(decl, "var_type", None)
            if (
                isinstance(owner, str)
                and isinstance(typ, A.NamedType)
                and typ.name in {"StructuredBuffer", "RWStructuredBuffer"}
                and _points_to_void(typ)
            ):
                resources.setdefault(owner, set()).add(decl.name)
    functions = {}
    for function in _functions(program):
        # An overloaded helper needs resolution before its parameter type is known.
        functions[function.name] = function if function.name not in functions else None
    return all(
        kind == "compute"
        and _casts_entry_buffer(entry, records, functions, resources, stage)
        for kind, entry, _helpers, stage in stages
    )


def _passes_shared_number(entry, functions, target):
    """Whether ``entry`` passes the address of a number in workgroup memory to a function: ``count(&total)``.

    HLSL, GLSL and SPIR-V have no pointer for the parameter. Their generators write one into a shared array as an index,
    and refuse a number or a vector, which only the second form gives to the function by its name. SPIR-V's refuses a
    structure too.
    """
    kinds = (A.PrimitiveType, A.VectorType)
    if target == "vulkan":
        kinds += (A.NamedType,)
    body = getattr(entry, "body", None)
    if not isinstance(body, A.BlockNode):
        return False
    numbers = {
        node.name
        for node in body.walk()
        if isinstance(node, A.VariableNode)
        and isinstance(node.var_type, kinds)
        and _WORKGROUP & {str(word).lower() for word in node.qualifiers or []}
    }
    if not numbers:
        return False
    for node in body.walk():
        callee = (
            functions.get(call_name(node))
            if isinstance(node, A.FunctionCallNode)
            else None
        )
        if callee is None or callee.body is None:
            continue
        for argument, parameter in zip(node.arguments or (), callee.parameters or ()):
            if (
                isinstance(argument, A.UnaryOpNode)
                and argument.operator == "&"
                and isinstance(argument.operand, A.IdentifierNode)
                and argument.operand.name in numbers
                and isinstance(parameter_type(parameter), A.PointerType)
                and (target != "vulkan" or _reads(callee, parameter.name))
            ):
                return True
    return False


def _reads(function, name):
    return any(
        isinstance(node, A.IdentifierNode) and node.name == name
        for node in function.body.walk()
    )


def _refused_entries(program, stages, target, entry_points):
    """Whether every output of ``program`` has a kernel that is refused for a pointer in its own statements.

    :func:`_passes_shared_number` and :func:`.narrow_buffer_writes.writes_wide_numbers` find them.

    ``entry_points`` has an output for each of its names; ``None`` stands for one output with all entry points.
    """
    functions = {}
    for function in _functions(program):
        # An overloaded helper needs resolution before its parameter type is known.
        functions[function.name] = function if function.name not in functions else None
    names = [entry_points] if isinstance(entry_points, str) else entry_points
    entries = [entry for _kind, entry, _helpers, _stage in stages if entry is not None]
    if names:
        entries = [entry for entry in entries if entry.name in names]
    found = (
        _passes_shared_number(entry, functions, target)
        or (target != "vulkan" and writes_wide_numbers(entry))
        for entry in entries
    )
    return bool(entries) and (all(found) if names else any(found))


def needs_word_views(program, target, entry_points=None) -> bool:
    """Whether the generator of ``target`` always refuses the first form of ``program``."""
    if not isinstance(program, A.ShaderNode):
        return False
    if target in ("directx", "opengl", "vulkan") and _refused_entries(
        program, stage_entries(program), target, entry_points
    ):
        return True
    return target in ("directx", "opengl") and _needs_typed_views(program, target)


def _needs_typed_views(program, target) -> bool:
    """Whether an entry point's call requires a word view in HLSL or GLSL."""
    calls = _UntypedArguments(program)
    moved_buffers = target == "directx" and program.structs and program.global_variables
    if not calls.untyped and not moved_buffers:
        return False
    stages = stage_entries(program)
    if len(stages) > 1 and _record_views(program, stages, target):
        return True
    if not calls.untyped:
        return False
    calls.run_program()
    entries = {entry.name for _, entry, _, _ in stages if entry is not None}
    pending = [name for name, (_, untyped) in calls.callers.items() if untyped]
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        if name in entries:
            return True
        pending.extend(calls.callers.get(name, (set(),))[0])
    return False


def _refuses_a_pointer(error):
    if isinstance(error, SpirvLoweringRefused):
        return any(map(_SPIRV_POINTER_REFUSAL.search, error.reasons))
    if isinstance(error, UnsupportedSPIRVFeatureError):
        return error.feature in _SPIRV_POINTER_FEATURES
    if isinstance(error, OpenGLScalarConversionError):
        return "*" in str(error.source_type)  # The truth of a pointer.
    if isinstance(error, OpenCLLoweringRefused):
        return any(reason.startswith(BLOCK_ADDRESS) for reason in error.reasons)
    if isinstance(error, (DirectXLoweringRefused, OpenGLLoweringRefused)):
        return all(reason.startswith(_POINTER_CONSTRUCTS) for reason in error.reasons)
    if isinstance(error, GeneratedAstTextError):
        return error.node_text.startswith("PointerAccessNode(")
    return isinstance(error, _POINTER_REFUSALS) and not _PROGRAM_FAULT.search(
        str(getattr(error, "reason", ""))
    )


def import_or_view_words(import_target):
    """``import_target()``, or ``import_target(word_views=True)`` where a pointer keeps a buffer from its layout.

    A buffer whose elements the target lays out differently becomes words, of which every access names its element. A
    pointer that the generator would write itself, as in ``set(&flags[2])``, names none until it is an index.
    """
    try:
        return import_target()
    except StructuredLayoutUnsupportedError as error:
        refusal = error
    try:
        return import_target(word_views=True)
    except ValueError:
        raise refusal from None


def should_retry_with_words(program, error):
    """A typed pointer refusal the regular generator retries on word-backed buffers."""
    return program.annotations.get(WORD_VIEWS) is False and _refuses_a_pointer(error)


def generate_or_view_words(program, generate, reimport):
    """``generate(program)``, or ``generate(reimport())`` where the generator refuses reinterpreted pointers.

    ``reimport`` returns the program again with :func:`request_word_views` applied before its rules are lowered.
    The generator's own refusal is raised if this form is refused too, also for a refused index, since this form doesn't
    check its range. A refusal of this form is raised where it names what no form can mend: a comparison of two buffers,
    an array of buffers whose length the target must know, or a fault of the program itself, such as a pointer that
    leaves its array.
    """
    try:
        return generate(program)
    except ValueError as error:
        if not should_retry_with_words(program, error):
            raise
        refusal = error
    try:
        return generate(reimport())
    except ValueError as error:
        # These say what the program asks that the target cannot answer in any form.
        reason = str(getattr(error, "reason", ""))
        if (
            reason == "buffer-identity"
            or reason.endswith("out-of-bounds")
            or isinstance(
                error, (ResourceArrayIndexUnboundedError, DirectXSharedArrayOverflow)
            )
        ):
            raise
        raise refusal from None
