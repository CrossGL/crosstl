"""Calls no overload takes: a call whose argument count no overload of a user function accepts is refused.

A call written with a plain name (``inc(x, x, x)`` beside ``void inc(inout float value)``) names a function the
program declares, but no overload of it takes that many arguments, and no built-in of that name does either. The
Metal, HLSL, GLSL, Slang, WGSL and Mojo generators copied such a call into the target as written, where the target
compiler rejects it; the CUDA and HIP generators rename the user function where its name collides with a library
function and left the call on the old, undeclared name; and SPIR-V output inlined the function with the arguments
its parameters take and silently dropped the rest, so the module validated and computed the wrong thing.
:func:`refuse_wrong_argument_count_calls` raises :class:`WrongArgumentCountError` for the first such call, naming
the function and the argument count, so the translation fails with a typed diagnostic on every target instead.

An overload accepts a call when the argument count lies between its parameters without a default value and its
full parameter list, as a call may omit defaulted arguments. A generic overload also accepts the count that names
its type arguments ahead of the values (``bump(vec2, w, w)`` for ``bump<T>(T, T)``); explicit type arguments in
the callee spelling (``inc<float>(x, 1.0)``) are not arguments. A call whose count only a built-in of the same
name takes reaches the built-in, as ``clamp(x, 0.0, 1.0)`` beside a user ``clamp(float)`` does, and the generators
that resolve calls by name alone rename the user function for it (:mod:`.function_name_collisions`). The built-in
names are the union of the languages the importers read (:data:`~.builtin_function_names.BUILTIN_FUNCTION_NAMES`),
so a count is refused beside a built-in name only when the core built-ins of
:data:`CORE_BUILTIN_ARGUMENT_COUNTS` fix that name's argument counts in every language that defines it and the
count is none of them, as ``clamp(x, x)`` beside a user ``clamp(float)`` is. A built-in outside that table (the
texture and image functions, whose counts vary with the form) is left to the generators, as the rename machinery
leaves it.

Only plain names are read, as for :mod:`.declared_functions`: a callee with a namespace or member qualifier is a
library or method spelling the generators resolve themselves, and structure methods have already been lowered to
free functions (:mod:`.struct_methods`), so a method call with a count no overload takes is refused under its
lowered ``Owner_name``. A name that is also a type the program declares or a built-in type is a constructor
spelling, a name that is also a value is a callable-value spelling, and an entry point's name is the host's, so
calls of those names are not read. Every function body is read, skipping the bodies a translation never writes,
exactly as the undeclared-function check skips them.

One call form is the SPIR-V generator's own: its storage-buffer inliner aligns a call of a helper that takes
storage-buffer parameters with an overload by subsequence, skipping extra arguments the importers generate for
scratch locals (``block_sort(keys, outKeys, staticScratch, dynamicScratch, block, lane, 3u, tid, gid)`` for a
seven-parameter ``block_sort``), so for the Vulkan and SPIR-V targets a count above every overload's parameter
list is not refused when an overload of the name takes a storage-buffer parameter. The inliner still refuses a
call it cannot align. A count below an overload's parameters, and every count on another target, is refused as
above.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from ..validation import RESOURCE_BUFFER_TYPE_NAMES, _type_base_name
from .builtin_function_names import BUILTIN_FUNCTION_NAMES, RESERVED_NAME_PREFIX
from .builtin_type_names import BUILTIN_TYPE_NAMES
from .declared_functions import _callee_name, _unwritten_body_ids
from .declared_types import _add_declared_type_name, _nodes, _short

__all__ = [
    "CORE_BUILTIN_ARGUMENT_COUNTS",
    "WrongArgumentCountError",
    "refuse_wrong_argument_count_calls",
    "wrong_argument_count_calls",
]

# The core built-in functions whose argument counts every language that defines them fixes: GLSL 4.60 chapter 8,
# the HLSL intrinsic functions and the Metal Shading Language standard library agree on each count below (``atan``
# is the one- and two-argument GLSL form; HLSL and MSL spell the two-argument form ``atan2``). A call beside a user
# function of one of these names is refused when its count is neither an overload's nor the built-in's.
CORE_BUILTIN_ARGUMENT_COUNTS = {
    name: frozenset({1})
    for name in (
        "abs acos acosh asin asinh bitCount bitfieldReverse ceil cos cosh countbits degrees exp exp2 "
        "findLSB findMSB firstbithigh firstbitlow floatBitsToInt floatBitsToUint floor fract intBitsToFloat "
        "inversesqrt isinf isnan length log log2 normalize radians reversebits round roundEven rsqrt saturate "
        "sign sin sinh sqrt tan tanh trunc uintBitsToFloat"
    ).split()
}
CORE_BUILTIN_ARGUMENT_COUNTS.update(
    {
        name: frozenset({2})
        for name in "atan2 cross distance dot fmod max min mod pow reflect step".split()
    }
)
CORE_BUILTIN_ARGUMENT_COUNTS.update(
    {
        name: frozenset({3})
        for name in "bitfieldExtract clamp faceforward fma lerp mad mix refract smoothstep".split()
    }
)
CORE_BUILTIN_ARGUMENT_COUNTS["atan"] = frozenset({1, 2})
CORE_BUILTIN_ARGUMENT_COUNTS["bitfieldInsert"] = frozenset({4})


def _arguments(count):
    return f"{count} argument" + ("" if count == 1 else "s")


def _count_list(counts):
    counts = [str(count) for count in sorted(counts)]
    if len(counts) == 1:
        return counts[0]
    return ", ".join(counts[:-1]) + " or " + counts[-1]


class WrongArgumentCountError(TranslationDiagnostic):
    """A call whose argument count no overload of the user function, and no built-in of that name, takes."""

    def __init__(
        self,
        target,
        name,
        argument_count,
        accepted_counts,
        generic_counts=(),
        builtin_counts=None,
        *,
        source_location=None,
    ):
        self.source_location = source_location
        self.function_name = name
        self.argument_count = argument_count
        self.accepted_argument_counts = tuple(sorted(accepted_counts))
        self.generic_argument_counts = tuple(sorted(generic_counts))
        self.builtin_argument_counts = (
            tuple(sorted(builtin_counts)) if builtin_counts else None
        )
        reason = (
            f"call to '{name}' passes {_arguments(argument_count)}, but no overload of '{name}' takes "
            f"{_arguments(argument_count)}: the declared overloads take {_count_list(accepted_counts)}"
        )
        if generic_counts:
            reason += f", or {_count_list(generic_counts)} with the generic type arguments named first"
        if builtin_counts:
            reason += f", and the built-in '{name}' takes {_count_list(builtin_counts)}"
        super().__init__(
            reason,
            target=target,
            code=f"{CODE_PREFIX}wrong-argument-count",
        )


def _base_name(name):
    return name.split("<", 1)[0].strip()


def _entry_names(program):
    names = set()
    stages = getattr(program, "stages", None) or {}
    for stage in stages.values() if isinstance(stages, dict) else stages:
        entry = getattr(stage, "entry_point", None)
        name = getattr(entry, "name", None)
        if isinstance(name, str) and name:
            names.add(_base_name(name))
    return names


# The targets whose generator inlines storage-buffer helpers, aligning calls that carry extra scratch arguments.
_SPIRV_TARGETS = frozenset({"vulkan", "spirv"})


def _takes_storage_buffer(parameters):
    """Whether a parameter of ``parameters`` is a storage buffer, as the SPIR-V inliner's helpers take."""
    for parameter in parameters:
        type_node = getattr(parameter, "param_type", getattr(parameter, "vtype", None))
        base_name = _type_base_name(type_node)
        if base_name and base_name.lower() in RESOURCE_BUFFER_TYPE_NAMES:
            return True
    return False


def _overload_shape(function):
    """``(required, total, generic, storage_buffer)`` of ``function``: defaults may be omitted."""
    parameters = (
        getattr(function, "parameters", None) or getattr(function, "params", None) or []
    )
    required = sum(
        1
        for parameter in parameters
        if getattr(parameter, "default_value", getattr(parameter, "value", None))
        is None
    )
    generic = getattr(function, "generic_params", None) or []
    return required, len(parameters), len(generic), _takes_storage_buffer(parameters)


def _declared_callables(program):
    """``(overloads, type_names, value_names)``: overload shapes by user function name, and the other names.

    A call of a name in ``type_names`` or ``value_names`` is a constructor or callable-value spelling, not a call
    of the function. Entry points are the host's, so a name an entry point carries is not read at all.
    """
    entry_names = _entry_names(program)
    overloads = {}
    type_names = set(BUILTIN_TYPE_NAMES)
    value_names = set()
    for node in _nodes(program):
        _add_declared_type_name(node, type_names)
        name = getattr(node, "name", None)
        if not isinstance(name, str) or not name:
            continue
        base = _base_name(name)
        if isinstance(node, A.FunctionNode):
            if base in entry_names:
                continue
            shape = _overload_shape(node)
            for key in {base, _short(base)}:
                overloads.setdefault(key, []).append(shape)
        elif isinstance(node, (A.VariableNode, A.ConstantNode, A.ParameterNode)):
            value_names.update({base, _short(base)})
    for name in entry_names:
        overloads.pop(name, None)
    return overloads, type_names, value_names


def _is_type_argument(argument, type_names, value_names):
    """Whether ``argument`` spells a type, as the leading ``vec2`` of ``bump(vec2, w, w)`` does.

    A variable in scope is a value, not a type argument: ``inc(x, x, x)`` must not read ``x`` as ``T``.
    """
    if isinstance(argument, A.TypeNode):
        return True
    name = argument.name if isinstance(argument, A.IdentifierNode) else argument
    if not isinstance(name, str):
        return False
    base = _base_name(name)
    return (base in type_names or _short(base) in type_names) and (
        base not in value_names and _short(base) not in value_names
    )


def _accepted_counts(shapes):
    """``(plain, generic)`` argument counts the overloads of ``shapes`` take.

    ``generic`` holds the counts that name the type arguments ahead of the values, which a call of that count
    only takes when its leading arguments spell types.
    """
    plain = set()
    generic_counts = set()
    for required, total, generic, _storage_buffer in shapes:
        plain.update(range(required, total + 1))
        if generic:
            generic_counts.add(total + generic)
    return plain, generic_counts


def _call_accepted(shapes, arguments, type_names, value_names):
    """Whether an overload of ``shapes`` takes a call with ``arguments``."""
    count = len(arguments)
    for required, total, generic, _storage_buffer in shapes:
        if required <= count <= total:
            return True
        # A call may name the type arguments ahead of the values: ``bump(vec2, w, w)``.
        if (
            generic
            and count == total + generic
            and all(
                _is_type_argument(argument, type_names, value_names)
                for argument in arguments[:generic]
            )
        ):
            return True
    return False


def _inliner_aligned(shapes, count):
    """Whether the SPIR-V storage-buffer inliner may align a call of ``count`` arguments with ``shapes``.

    Only extra arguments are skipped, and only for a helper an overload of which takes a storage-buffer
    parameter, so the count must lie above every overload's parameter list.
    """
    return count > max(total for _required, total, _generic, _buffer in shapes) and any(
        storage_buffer for _required, _total, _generic, storage_buffer in shapes
    )


def wrong_argument_count_calls(program, target=None, entry_point=None):
    """``(name, count, accepted, generic, builtin, call)`` for each call no overload of a user function takes.

    ``accepted`` and ``generic`` are the argument counts the declared overloads of ``name`` take, plain and with
    the type arguments named first, and ``builtin`` the counts the built-in of that name takes, or ``None`` when
    no built-in of that name fixes them. The bodies a translation for ``target`` never writes are skipped, as the
    undeclared-function check skips them (:func:`~.declared_functions.undeclared_function_calls`).
    """
    overloads, type_names, value_names = _declared_callables(program)
    if not overloads:
        return []
    calls = []
    skip = _unwritten_body_ids(program, target, entry_point)
    for node in _nodes(program, skip):
        if not isinstance(node, A.FunctionCallNode):
            continue
        name = _callee_name(node)
        if (
            name is None
            or name not in overloads
            or name in type_names
            or name in value_names
        ):
            continue
        arguments = (
            getattr(node, "arguments", None) or getattr(node, "args", None) or []
        )
        count = len(arguments)
        if _call_accepted(overloads[name], arguments, type_names, value_names):
            continue
        if str(target or "").lower() in _SPIRV_TARGETS and _inliner_aligned(
            overloads[name], count
        ):
            # The SPIR-V storage-buffer inliner skips the extra scratch arguments of such a call.
            continue
        accepted, generic_counts = _accepted_counts(overloads[name])
        builtin_counts = None
        if name in BUILTIN_FUNCTION_NAMES and not name.startswith(RESERVED_NAME_PREFIX):
            builtin_counts = CORE_BUILTIN_ARGUMENT_COUNTS.get(name)
            if builtin_counts is None or count in builtin_counts:
                # A count only a built-in of this name takes reaches the built-in.
                continue
        calls.append((name, count, accepted, generic_counts, builtin_counts, node))
    return calls


def refuse_wrong_argument_count_calls(program, target, entry_point=None):
    """Raise :class:`WrongArgumentCountError` for the first call no overload of a user function takes."""
    for (
        name,
        count,
        accepted,
        generic_counts,
        builtin_counts,
        node,
    ) in wrong_argument_count_calls(program, target, entry_point):
        raise WrongArgumentCountError(
            target,
            name,
            count,
            accepted,
            generic_counts,
            builtin_counts,
            source_location=getattr(node, "source_location", None),
        )
