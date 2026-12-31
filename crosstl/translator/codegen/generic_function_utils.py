"""Helpers for monomorphizing generic functions in C-style shader outputs."""

import re
from copy import deepcopy

from ..ast import (
    AssignmentNode,
    BinaryOpNode,
    BlockNode,
    BufferNode,
    ConstructorNode,
    ExpressionNode,
    ExpressionStatementNode,
    ForNode,
    FunctionCallNode,
    FunctionNode,
    IdentifierNode,
    IfNode,
    LiteralNode,
    MatchNode,
    MemberAccessNode,
    PointerAccessNode,
    ReturnNode,
    UnaryOpNode,
    VariableNode,
)
from ..explicit_specializations import (
    explicit_specialization_for,
    explicit_specialization_index,
)
from ..refusals import TargetRefusal
from ..semantics.builtin_type_names import BUILTIN_TYPE_NAMES
from ..semantics.declared_types import declared_type_names
from ..semantics.scalar_brace_values import zero_empty_scalars_of
from .builtin_result_types import swizzle_access_type
from .enum_utils import (
    generic_type_parts,
    sanitize_type_name,
    substitute_generic_type_name,
)
from .generic_argument_conflicts import is_conflicting_argument
from .generic_body_types import substitute_body_types
from .generic_call_collection_keys import (
    collected_generic_call_key,
    remember_collected_generic_call_key,
    reset_collected_generic_call_keys,
)
from .generic_call_dependencies import (
    begin_generic_callee_recording,
    end_generic_callee_recording,
    record_generic_callee,
    reset_generic_callees,
)
from .generic_call_results import (
    generic_call_argument_type_name,
    generic_call_result_type_name,
    generic_calls_read_by,
)
from .generic_concrete_call_results import (
    concrete_call_result_type_name,
    record_concrete_function_overloads,
)
from .generic_emission_order import (
    reject_late_generic_specialization,
    reset_generic_function_emission,
)
from .generic_operator_results import (
    joined_type_name,
    operand_typed_arguments,
    operator_result_type_name,
    unary_result_type_name,
)
from .generic_pointer_deduction import structured_buffer_element_type
from .generic_prototypes import (
    reject_undefined_generic_instantiation,
    without_forward_generic_prototypes,
)
from .generic_result_types import reject_expression_result_type
from .generic_specialization_names import (
    reserve_program_names,
    unique_specialization_name,
)
from .generic_value_arguments import substitute_value_parameters
from .generic_vector_deduction import (
    bind_generic_vector_parameter,
    generic_vector_signature_name,
    substituted_generic_type,
    substituted_generic_type_name,
)
from .image_access_contracts import (
    IMAGE_ATOMIC_INTRINSIC_NAMES,
    RESOURCE_QUERY_SAMPLES_INTRINSIC_NAMES,
    RESOURCE_QUERY_SIZE_INTRINSIC_NAMES,
    TEXTURE_RESOURCE_INTRINSIC_NAMES,
)
from .standard_constant_types import standard_constant_type
from .type_query_memo import scoped_type_query

BUFFER_RESOURCE_INTRINSIC_NAMES = frozenset(
    {
        "buffer_load",
        "buffer_load2",
        "buffer_load3",
        "buffer_load4",
        "buffer_store",
        "buffer_store2",
        "buffer_store3",
        "buffer_store4",
        "buffer_append",
        "buffer_consume",
        "buffer_dimensions",
        "buffer_increment_counter",
        "buffer_decrement_counter",
    }
)

# ``buffer_load(buffer, index)`` on these yields the single generic element type.
TYPED_BUFFER_TYPE_NAMES = frozenset(
    {
        "Buffer",
        "RWBuffer",
        "StructuredBuffer",
        "RWStructuredBuffer",
        "RasterizerOrderedBuffer",
        "RasterizerOrderedStructuredBuffer",
    }
)

IMAGE_RESOURCE_INTRINSIC_NAMES = frozenset(
    {
        "imageLoad",
        "imageStore",
        "imageSize",
        "imageSamples",
    }
) | frozenset(IMAGE_ATOMIC_INTRINSIC_NAMES)

RESERVED_GENERIC_FUNCTION_BUILTIN_NAMES = (
    BUFFER_RESOURCE_INTRINSIC_NAMES
    | IMAGE_RESOURCE_INTRINSIC_NAMES
    | frozenset(RESOURCE_QUERY_SAMPLES_INTRINSIC_NAMES)
    | frozenset(RESOURCE_QUERY_SIZE_INTRINSIC_NAMES)
    | frozenset(TEXTURE_RESOURCE_INTRINSIC_NAMES)
)


# Words that qualify a whole type spelling without naming part of the type a
# parameter deduces: address spaces and top level qualifiers.
_TYPE_QUALIFIER_PREFIXES = frozenset(
    {
        "const",
        "volatile",
        "restrict",
        "constant",
        "device",
        "thread",
        "threadgroup",
        "threadgroup_imageblock",
        "object_data",
        "ray_data",
        "global",
        "shared",
        "local",
        "private",
        "workgroup",
        "groupshared",
    }
)


class GenericMemberCallSpecializationError(ValueError):
    """A target call reached code generation before member specialization."""

    project_diagnostic_code = "project.translate.generic-member-call-unresolved"
    missing_capabilities = ("generic.member-call-specialization",)

    def __init__(
        self,
        message,
        *,
        target_name,
        receiver,
        method_name,
        generic_arguments,
        source_location=None,
    ):
        super().__init__(message)
        self.target_name = target_name
        self.receiver = receiver
        self.method_name = method_name
        self.generic_arguments = tuple(generic_arguments)
        self.suggested_action = (
            "materialize the concrete member-template specialization before "
            f"{target_name} generation"
        )
        self.source_location = source_location


def reject_unresolved_generic_member_call(expr, target_name):
    """Reject a structured generic member call that was not materialized."""
    generic_args = list(getattr(expr, "generic_args", []) or [])
    generic_suffix_present = getattr(expr, "generic_suffix_present", None)
    if generic_suffix_present is None:
        generic_suffix_present = bool(generic_args)
    if not generic_suffix_present:
        return

    function = getattr(expr, "function", getattr(expr, "name", None))
    if isinstance(function, MemberAccessNode):
        access_operator = "."
        receiver_expr = getattr(
            function, "object_expr", getattr(function, "object", None)
        )
    elif isinstance(function, PointerAccessNode):
        access_operator = "->"
        receiver_expr = getattr(function, "pointer_expr", None)
    else:
        return

    receiver = _generic_member_expression_text(receiver_expr)
    method_name = str(getattr(function, "member", "") or "<unknown>")
    generic_arguments = [
        _generic_member_expression_text(argument) for argument in generic_args
    ]
    signature = (
        f"{receiver}{access_operator}{method_name}" f"<{', '.join(generic_arguments)}>"
    )
    raise GenericMemberCallSpecializationError(
        f"{target_name} generation cannot lower generic member call "
        f"'{signature}' because no concrete member specialization was "
        "materialized",
        target_name=target_name,
        receiver=receiver,
        method_name=method_name,
        generic_arguments=generic_arguments,
        source_location=getattr(expr, "source_location", None)
        or getattr(function, "source_location", None),
    )


def _generic_member_expression_text(value):
    if value is None:
        return "<unknown>"
    if isinstance(value, str):
        return value
    if isinstance(value, MemberAccessNode):
        owner = getattr(value, "object_expr", getattr(value, "object", None))
        return f"{_generic_member_expression_text(owner)}.{value.member}"
    if isinstance(value, PointerAccessNode):
        return f"{_generic_member_expression_text(value.pointer_expr)}->{value.member}"
    if isinstance(value, BinaryOpNode):
        return (
            f"{_generic_member_expression_text(value.left)} "
            f"{value.operator} {_generic_member_expression_text(value.right)}"
        )
    name = getattr(value, "name", None)
    if name is not None:
        nested_args = list(getattr(value, "generic_args", []) or [])
        if nested_args:
            rendered = ", ".join(
                _generic_member_expression_text(argument) for argument in nested_args
            )
            return f"{name}<{rendered}>"
        return str(name)
    literal = getattr(value, "value", None)
    if literal is not None:
        return str(literal)
    return str(value)


def prepare_generic_function_specializations(
    generator,
    functions,
    global_types=None,
    *,
    ast=None,
    declared_types=None,
):
    """Collect concrete generic function instantiations used by ``functions``.

    ``global_types`` maps global and stage-scope declarations to the type spelling the generator
    gives them while it emits code, so a call such as ``twice(scale)`` on a uniform binds its type
    parameter here as it does during emission.
    """
    generator.generic_collection_global_types = dict(global_types or {})
    generator.generic_program_block_names = collect_program_block_names(ast)
    definitions = {}
    definition_ordinals = {}
    for func in without_forward_generic_prototypes(
        functions, generic_function_parameters
    ):
        func_name = getattr(func, "name", None)
        if (
            not func_name
            or not generic_function_parameters(func)
            or is_reserved_generic_function_builtin_name(func_name)
        ):
            continue
        definition_ordinals[id(func)] = len(definitions.setdefault(func_name, []))
        definitions[func_name].append(func)
    if declared_types is not None:
        generator.declared_type_names = frozenset(declared_types)
    elif ast is not None:
        # Only explicit arguments to a generic definition need the types declared anywhere in the tree.
        # A reused generator must also forget the declarations of an earlier program.
        generator.declared_type_names = (
            declared_type_names(ast) if definitions else frozenset()
        )
    elif getattr(generator, "declared_type_names", None) is None:
        generator.declared_type_names = frozenset()
    generator.generic_function_definitions = definitions
    generator.generic_function_definition_ordinals = definition_ordinals
    generator.explicit_generic_specializations = explicit_specialization_index(
        generator, functions
    )
    generator.concrete_function_names = {
        func.name
        for func in functions or []
        if getattr(func, "name", None) and not generic_function_parameters(func)
    }
    record_concrete_function_overloads(
        generator, functions, generic_function_parameters
    )
    reserve_program_names(
        generator, functions, generator.generic_collection_global_types
    )
    generator.generic_function_specializations = {}
    generator.generic_function_specialized_names = {}
    generator.generic_function_resolved_call_ids = set()
    reset_collected_generic_call_keys(generator)
    reset_generic_callees(generator)
    reset_generic_function_emission(generator)

    if not definitions:
        return {}

    pending = []
    generator.collecting_generic_function_specializations = True
    try:
        for func in functions or []:
            if generic_function_parameters(func):
                continue
            pending.extend(_collect_from_function(generator, func, {}))

        seen_analysis = set()
        while pending:
            key = pending.pop(0)
            clone = generator.generic_function_specializations.get(key)
            if clone is None or key in seen_analysis:
                continue
            seen_analysis.add(key)
            substitutions = dict(getattr(clone, "_generic_substitutions", {}) or {})
            pending.extend(_collect_from_function(generator, clone, substitutions))
    finally:
        generator.collecting_generic_function_specializations = False

    return generator.generic_function_specializations


def generic_function_parameters(func):
    return [
        getattr(param, "name", None)
        for param in getattr(func, "generic_params", []) or []
        if getattr(param, "name", None)
    ]


def generic_function_parameter_defaults(generator, func):
    defaults = {}
    for param in getattr(func, "generic_params", []) or []:
        name = getattr(param, "name", None)
        default_type = getattr(param, "default_type", None)
        if not name or default_type is None:
            continue
        rendered = generator.type_name_string(default_type)
        if rendered:
            defaults[name] = rendered
    return defaults


def iter_function_nodes(ast_node):
    """Yield every function node reachable from an AST object."""
    visited = set()

    def visit(value):
        if value is None or isinstance(value, (str, bytes, int, float, bool)):
            return

        value_id = id(value)
        if value_id in visited:
            return
        visited.add(value_id)

        if isinstance(value, FunctionNode):
            yield value

        if isinstance(value, dict):
            children = value.values()
        elif isinstance(value, (list, tuple, set, frozenset)):
            children = value
        elif hasattr(value, "__dict__"):
            children = vars(value).values()
        else:
            return

        for child in children:
            yield from visit(child)

    yield from visit(ast_node)


def reject_unsupported_generic_functions(
    ast_node,
    target_name,
    specializations=None,
    referenced_generic_names=None,
):
    """Reject generic functions before emitting non-specialized target code."""
    specialized_source_names = {
        key[0] for key in specializations or {} if isinstance(key, tuple) and key
    }
    for func in iter_function_nodes(ast_node):
        generic_params = generic_function_parameters(func)
        if not generic_params:
            continue
        if getattr(func, "name", None) in specialized_source_names:
            continue
        if (
            referenced_generic_names is not None
            and getattr(func, "name", None) not in referenced_generic_names
        ):
            continue
        suffix = f" ({', '.join(generic_params)})" if generic_params else ""
        raise TargetRefusal(
            f"{target_name} codegen does not support generic functions{suffix}; "
            f"specialize the function before {target_name} generation"
        )


def generic_call_roots(generator, ast):
    """The functions to check for unresolved calls, including the bodies created by specialization."""
    if not getattr(generator, "generic_function_definitions", None):
        return ()
    return (
        *iter_function_nodes(ast),
        *(generator.generic_function_specializations or {}).values(),
    )


def collect_unresolved_generic_function_call_names(generator, functions):
    """Return generic helpers called from emitted functions without a specialization."""
    definitions = getattr(generator, "generic_function_definitions", {}) or {}
    if not definitions:
        return []

    unresolved = []
    seen_names = set()
    visited = set()
    # Calls that specialization resolved with their function's local types, which this walk does not track.
    resolved_call_ids = getattr(generator, "generic_function_resolved_call_ids", set())

    def visit(value):
        if value is None or isinstance(value, (str, bytes, int, float, bool)):
            return

        value_id = id(value)
        if value_id in visited:
            return
        visited.add(value_id)

        if isinstance(value, FunctionNode) and generic_function_parameters(value):
            return

        if isinstance(value, FunctionCallNode):
            func_name = _function_call_name(value)
            args = list(getattr(value, "arguments", getattr(value, "args", [])) or [])
            for arg in args:
                visit(arg)
            explicit_call = explicit_generic_call_target(generator, func_name)
            definition_name = func_name if explicit_call is None else explicit_call[0]
            # A call that a concrete overload of the same name can take is not
            # unresolved: it falls back to that overload instead of the generic.
            concrete_names = getattr(generator, "concrete_function_names", None) or ()
            if (
                definition_name in definitions
                and definition_name not in concrete_names
                and id(value) not in resolved_call_ids
                and generic_function_call_name(generator, func_name, args) is None
                and definition_name not in seen_names
            ):
                seen_names.add(definition_name)
                unresolved.append(definition_name)
            return

        if isinstance(value, dict):
            children = value.values()
        elif isinstance(value, (list, tuple, set, frozenset)):
            children = value
        elif hasattr(value, "__dict__"):
            children = vars(value).values()
        else:
            return

        for child in children:
            visit(child)

    for func in functions or []:
        if generic_function_parameters(func):
            continue
        visit(func)

    return unresolved


def generic_function_emission_list(generator, func):
    """Return concrete specializations to emit for ``func`` instead of the generic."""
    if not generic_function_parameters(func):
        return [func]

    specializations = getattr(generator, "generic_function_specializations", {}) or {}
    return [
        clone
        for clone in specializations.values()
        if getattr(clone, "_generic_source_function_id", None) == id(func)
    ]


def generic_function_call_name(generator, func_name, args):
    """Return a specialized callee name for a generic call, when inferable."""
    key = generic_function_call_key(generator, func_name, args)
    specialized_names = (
        getattr(generator, "generic_function_specialized_names", {}) or {}
    )
    if key is not None:
        return specialized_names.get(key)
    return _compatible_existing_specialized_call_name(generator, func_name, args)


def generic_function_specialization_named(generator, specialized_name):
    """Return the specialized clone emitted as ``specialized_name``, if any."""
    for func in (
        getattr(generator, "generic_function_specializations", {}) or {}
    ).values():
        if getattr(func, "name", None) == specialized_name:
            return func
    return None


def raise_unresolved_generic_function_call(generator, func_name, target_name):
    """Raise when a target cannot infer a concrete generic helper call."""
    candidates = (getattr(generator, "generic_function_definitions", {}) or {}).get(
        func_name,
        [],
    )
    if not candidates:
        return

    func = candidates[0]
    generic_params = generic_function_parameters(func)
    suffix = f" ({', '.join(generic_params)})" if generic_params else ""
    raise TargetRefusal(
        f"{target_name} codegen cannot infer concrete template arguments for "
        f"generic function '{func_name}'{suffix}; specialize the function before "
        f"{target_name} generation"
    )


def reject_unresolved_generic_function_call(generator, func_name, target_name):
    """Raise for a call that names only generic helpers when none of them was specialized for it.

    Covers ``helper(x)`` and ``helper<int>(x)``. The generic helper itself is never emitted, so such a call would
    name an undeclared function. A concrete function of the same name may still take a call without explicit
    generic arguments.
    """
    explicit_call = explicit_generic_call_target(generator, func_name)
    if explicit_call is not None:
        raise_unresolved_generic_function_call(generator, explicit_call[0], target_name)
        return
    if func_name in (getattr(generator, "concrete_function_names", None) or ()):
        return
    raise_unresolved_generic_function_call(generator, func_name, target_name)


def generic_function_value_arguments(generator, func_name, args):
    """Return value arguments after any leading explicit generic type arguments.

    ``bump(vec2, w, w)`` names ``T`` with its first argument; the specialization takes only ``(w, w)``. The
    overload chosen is the one ``generic_function_call_key`` resolves the call to.
    """
    args = list(args or [])
    if is_reserved_generic_function_builtin_name(func_name):
        return args
    definitions = getattr(generator, "generic_function_definitions", {}) or {}
    candidates = definitions.get(func_name) or []
    matches = [
        match
        for match in (
            _generic_function_candidate_call_match(generator, func, func_name, args)
            for func in candidates
        )
        if match is not None
    ]
    if not getattr(generator, "collecting_generic_function_specializations", False):
        specializations = (
            getattr(generator, "generic_function_specializations", {}) or {}
        )
        matches = [
            match
            for match in matches
            if not match["leading_type_arguments"] or match["key"] in specializations
        ]
    if not matches:
        return args
    matches.sort(key=lambda match: match["rank"], reverse=True)
    return list(matches[0]["value_arguments"])


def generic_function_call_key(generator, func_name, args):
    if is_reserved_generic_function_builtin_name(func_name):
        return None
    if not getattr(generator, "collecting_generic_function_specializations", False):
        collected = collected_generic_call_key(generator, func_name, args)
        if collected is not None:
            return collected

    definitions = getattr(generator, "generic_function_definitions", {}) or {}
    explicit_types = None
    explicit_call = explicit_generic_call_target(generator, func_name)
    if explicit_call is not None:
        func_name, explicit_types = explicit_call
    candidates = definitions.get(func_name) or []
    if not candidates:
        return None

    matches = []
    for func in candidates:
        match = _generic_function_candidate_call_match(
            generator,
            func,
            func_name,
            args,
            explicit_types,
        )
        if match is None:
            continue
        matches.append(match)

    if not matches:
        return None

    matches.sort(key=lambda match: match["rank"], reverse=True)
    if explicit_types is not None and not getattr(
        generator, "collecting_generic_function_specializations", False
    ):
        # Explicit arguments bind without the call's argument types, so a walk
        # of an unspecialized generic body would instantiate ``helper<T>`` for
        # the parameter ``T`` itself. Every reachable explicit call is
        # instantiated while specializations are collected; later passes only
        # look them up.
        return matches[0]["key"]
    if not getattr(generator, "collecting_generic_function_specializations", False):
        # Leading arguments read as types (``inc(w, w)``) are only trusted while
        # specializations are collected, when the call's variables are in scope;
        # later passes may lack that scope, so they only look such calls up.
        specializations = (
            getattr(generator, "generic_function_specializations", {}) or {}
        )
        matches = [
            match
            for match in matches
            if not match["leading_type_arguments"] or match["key"] in specializations
        ]
        if not matches:
            return None
    for match in matches:
        _ensure_generic_function_specialization(
            generator,
            match["function"],
            match["key"],
            match["substitutions"],
        )
    return matches[0]["key"]


def _compatible_existing_specialized_call_name(generator, func_name, args):
    specializations = getattr(generator, "generic_function_specializations", {}) or {}
    specialized_names = (
        getattr(generator, "generic_function_specialized_names", {}) or {}
    )
    explicit_types = ()
    explicit_call = explicit_generic_call_target(generator, func_name)
    if explicit_call is not None:
        func_name, explicit_types = explicit_call[0], tuple(explicit_call[1])
    matches = []
    for key, specialized_func in specializations.items():
        if not isinstance(key, tuple) or not key or key[0] != func_name:
            continue
        if tuple(key[1][: len(explicit_types)]) != explicit_types:
            continue
        if _specialized_function_accepts_call(generator, specialized_func, args):
            specialized_name = specialized_names.get(key)
            if specialized_name:
                matches.append(specialized_name)
    unique_matches = sorted(set(matches))
    if len(unique_matches) == 1:
        return unique_matches[0]
    return None


def _generic_function_call_arity_range(param_list):
    """``(minimum, maximum)`` argument counts a call to ``param_list`` may carry.

    Parameters with a default value may be omitted, so the minimum counts
    only parameters without one; the maximum is the full parameter list.
    """
    required = 0
    for param in param_list:
        default = getattr(param, "default_value", getattr(param, "value", None))
        if default is None:
            required += 1
    return required, len(param_list)


def _specialized_function_accepts_call(generator, func, args):
    param_list = list(getattr(func, "parameters", getattr(func, "params", [])) or [])
    minimum_args, maximum_args = _generic_function_call_arity_range(param_list)
    if not minimum_args <= len(args or []) <= maximum_args:
        return False

    saw_informative_argument = False
    saw_unknown_argument = False
    for param, arg in zip(param_list, args or []):
        expected_type = generator.type_name_string(
            getattr(param, "param_type", getattr(param, "vtype", None))
        )
        actual_type = _safe_call_argument_type_name(generator, arg)
        if not expected_type or not actual_type:
            saw_unknown_argument = True
            continue
        if actual_type == "auto":
            saw_unknown_argument = True
            continue
        saw_informative_argument = True
        if _call_argument_type_accepts_expected(generator, expected_type, actual_type):
            continue
        return False
    return saw_informative_argument or saw_unknown_argument


def _raw_generic_signature_type_name(generator, type_value, generic_params=()):
    generic_vector = generic_vector_signature_name(type_value, generic_params)
    if generic_vector is not None:
        return generic_vector
    saved_substitutions = getattr(
        generator,
        "current_generic_function_substitutions",
        {},
    )
    generator.current_generic_function_substitutions = {}
    try:
        return generator.type_name_string(type_value)
    finally:
        generator.current_generic_function_substitutions = saved_substitutions


def _call_argument_type_accepts_expected(generator, expected_type, actual_type):
    expected_normalized = _normalize_signature_type_name(generator, expected_type)
    actual_normalized = _normalize_signature_type_name(generator, actual_type)
    if expected_normalized == actual_normalized:
        return True
    if _types_compatible(generator, expected_type, actual_type):
        return True

    expected_base, _expected_args = generic_type_parts(expected_type)
    actual_base, actual_args = generic_type_parts(actual_type)
    return expected_base == actual_base and not actual_args


def _passed_value_type(type_name):
    """The type that a parameter ``T x`` deduces from an argument: that of a copy, without where the argument is.

    ``constant int& n`` gives ``int`` (C++ [temp.deduct.call]/2). A pointer's address space is a part of its type.
    """
    text = str(type_name).strip()
    if "*" in text or "[" in text:
        return type_name  # An array becomes a pointer into its own memory.
    return _DECLARED_PLACE.sub("", text.rstrip("&").rstrip())


def _generic_function_candidate_call_match(
    generator, func, func_name, args, explicit_types=None
):
    generic_params = generic_function_parameters(func)
    if not generic_params:
        return None

    call_args = list(args or [])
    substitutions = {}
    generic_param_set = set(generic_params)
    param_list = list(getattr(func, "parameters", getattr(func, "params", [])) or [])
    if explicit_types is not None:
        # ``helper<int>(x)`` fixes the leading parameters; the remaining ones
        # are deduced from the arguments and only then take their defaults.
        if len(explicit_types) > len(generic_params):
            return None
        substitutions.update(zip(generic_params, explicit_types))
        value_args = call_args
    else:
        explicit_substitutions, value_args = _explicit_generic_call_parts(
            generator,
            generic_params,
            param_list,
            call_args,
        )
        if explicit_substitutions is not None:
            substitutions.update(explicit_substitutions)
        else:
            value_args = call_args

    # A generic overload matches a call only when the argument count lies
    # between its parameters without defaults and all its parameters; a
    # count no parameter list allows must not specialize this overload.
    minimum_args, maximum_args = _generic_function_call_arity_range(param_list)
    if not minimum_args <= len(value_args) <= maximum_args:
        return None

    matched_params = len(substitutions)
    exact_matches = 0
    compatible_params = 0
    conflicts = 0

    def conflicting(argument, expected_type, actual_type):
        deduced = {}
        _collect_type_parameter_bindings(
            expected_type, actual_type, deduced, generic_param_set
        )
        return is_conflicting_argument(
            argument,
            substitute_generic_type_name(expected_type, substitutions),
            actual_type,
            substitutions,
            deduced,
            lambda name: _normalize_signature_type_name(generator, name),
        )

    for param, arg in zip(param_list, value_args):
        expected_type = _raw_generic_signature_type_name(
            generator,
            getattr(param, "param_type", getattr(param, "vtype", None)),
            generic_param_set,
        )
        actual_type = _safe_call_argument_type_name(generator, arg)
        if not actual_type:
            actual_type = getattr(
                generator,
                "current_generic_function_substitutions",
                {},
            ).get(expected_type)
        if not actual_type:
            conflicts += conflicting(arg, expected_type, actual_type)
            continue
        if expected_type in generic_param_set:
            actual_type = _passed_value_type(actual_type)

        before = dict(substitutions)
        _collect_type_parameter_bindings(
            expected_type,
            actual_type,
            substitutions,
            generic_param_set,
        )
        if substitutions != before:
            matched_params += 1

        conflicts += conflicting(arg, expected_type, actual_type)
        concrete_expected = substitute_generic_type_name(
            expected_type,
            substitutions,
        )
        expected_normalized = _normalize_signature_type_name(
            generator,
            concrete_expected,
        )
        actual_normalized = _normalize_signature_type_name(generator, actual_type)
        if expected_normalized == actual_normalized:
            exact_matches += 1
        elif _types_compatible(generator, concrete_expected, actual_type):
            compatible_params += 1

    if any(param not in substitutions for param in generic_params):
        defaults = generic_function_parameter_defaults(generator, func)
        if defaults:
            for param in generic_params:
                if param in substitutions or param not in defaults:
                    continue
                substitutions[param] = substitute_generic_type_name(
                    defaults[param],
                    substitutions,
                )

    if any(param not in substitutions for param in generic_params):
        return None

    concrete_args = tuple(substitutions[param] for param in generic_params)
    ordinal = (
        getattr(generator, "generic_function_definition_ordinals", {}) or {}
    ).get(
        id(func),
        0,
    )
    overload_count = len(
        (getattr(generator, "generic_function_definitions", {}) or {}).get(
            func_name,
            [],
        )
    )
    key = (
        (func_name, concrete_args, ordinal)
        if overload_count > 1
        else (func_name, concrete_args)
    )
    args_count = len(value_args)
    arity_distance = abs(args_count - len(param_list))
    return {
        "function": func,
        "key": key,
        "substitutions": substitutions,
        "leading_type_arguments": (
            explicit_types is None and value_args is not call_args
        ),
        "value_arguments": value_args,
        "rank": (
            -conflicts,
            matched_params,
            exact_matches,
            compatible_params,
            -arity_distance,
            len(param_list),
            -ordinal,
        ),
    }


def explicit_generic_call_target(generator, func_name):
    """``(definition name, type arguments)`` for a call spelled ``helper<int, T>(...)``.

    The CrossGL parser keeps an identifier call's explicit generic arguments in the callee name. They bind the
    definition's leading generic parameters; arguments that name an enclosing generic parameter take its current
    substitution. Returns ``None`` when ``func_name`` does not name a generic definition that way.
    """
    definitions = getattr(generator, "generic_function_definitions", {}) or {}
    text = str(func_name or "").strip()
    if not definitions or text in definitions or "<" not in text:
        return None
    base, arguments = generic_type_parts(text)
    if not arguments or base not in definitions:
        return None
    current = getattr(generator, "current_generic_function_substitutions", {}) or {}
    return base, [
        substitute_generic_type_name(argument, current) for argument in arguments
    ]


def generic_function_definition_name(generator, func_name):
    """The generic definition a call names, without any explicit ``<...>`` arguments."""
    explicit_call = explicit_generic_call_target(generator, func_name)
    return func_name if explicit_call is None else explicit_call[0]


def reject_unresolved_explicit_generic_call(generator, func_name, target_name):
    """Raise for ``helper<int>(x)`` that no specialization of ``helper`` accepts.

    The generic definition itself is never emitted, so the call must not be emitted verbatim.
    """
    explicit_call = explicit_generic_call_target(generator, func_name)
    if explicit_call is not None:
        raise_unresolved_generic_function_call(generator, explicit_call[0], target_name)


def _explicit_generic_call_parts(generator, generic_params, param_list, args):
    generic_count = len(generic_params)
    if generic_count == 0 or len(args) != len(param_list) + generic_count:
        return None, args

    substitutions = {}
    current_substitutions = getattr(
        generator,
        "current_generic_function_substitutions",
        {},
    )
    for param_name, arg in zip(generic_params, args[:generic_count]):
        type_name = _type_argument_name(generator, arg)
        if not type_name:
            return None, args
        substitutions[param_name] = substitute_generic_type_name(
            type_name,
            current_substitutions,
        )

    return substitutions, args[generic_count:]


def generate_numeric_trait_method_call(generator, func_expr, args):
    """Lower simple numeric trait-style methods to shader operators."""
    member = getattr(func_expr, "member", None)
    operator = {
        "add": "+",
        "sub": "-",
        "mul": "*",
        "div": "/",
    }.get(member)
    if operator is None or len(args or []) != 1:
        return None

    object_expr = getattr(func_expr, "object", getattr(func_expr, "object_expr", None))
    if object_expr is None:
        return None

    left = generator.generate_expression_with_expected(object_expr, None)
    right = generator.generate_expression_with_expected(args[0], None)
    return f"({left} {operator} {right})"


def numeric_trait_method_result_type(generator, call):
    """Infer the result type of simple numeric trait-style methods."""
    func_expr = getattr(call, "function", getattr(call, "name", None))
    member = getattr(func_expr, "member", None)
    if member not in {"add", "sub", "mul", "div"}:
        return None

    object_expr = getattr(func_expr, "object", getattr(func_expr, "object_expr", None))
    if object_expr is None:
        return None
    return _safe_expression_result_type(generator, object_expr)


def generate_static_generic_numeric_call(generator, func_name):
    """Lower ``T::zero()`` and ``T::one()`` inside concrete specializations."""
    if "::" not in str(func_name):
        return None

    type_param, method = str(func_name).split("::", 1)
    if method not in {"zero", "one"}:
        return None

    substitutions = getattr(generator, "current_generic_function_substitutions", {})
    concrete_type = substitutions.get(type_param)
    if not concrete_type:
        return None

    mapped_type = generator.map_type(concrete_type)
    mapped_type_key = str(mapped_type).lower()
    value = 1 if method == "one" else 0
    if (
        "float" in mapped_type_key
        or "half" in mapped_type_key
        or mapped_type_key == "double"
    ):
        return f"{value}.0"
    return str(value)


def _declared_address_space(generator, node, type_value, initial_value=None):
    """The address space a parameter or local declaration points into, or ``None``.

    The type spelling a generator keeps for a declaration drops the address
    space, so collection records it beside the local types: a generic call
    that receives the variable deduces the qualified pointer type from it.
    """
    address_space = getattr(type_value, "address_space", None)
    if address_space:
        return str(address_space).strip().lower() or None
    qualifiers = {
        str(qualifier).lower()
        for qualifier in list(getattr(node, "qualifiers", []) or []) + list(
            getattr(type_value, "qualifiers", []) or []
        )
    }
    for space in (
        "constant",
        "device",
        "threadgroup_imageblock",
        "threadgroup",
        "object_data",
        "ray_data",
        "thread",
    ):
        if space in qualifiers:
            return space
    if isinstance(type_value, str):
        word = type_value.strip().split(" ", 1)[0]
        if word in _TYPE_QUALIFIER_PREFIXES and word != "const":
            return word
    type_name = generator.type_name_string(type_value)
    if type_name and not str(type_name).strip().endswith(("*", "&")):
        if str(type_name).strip() != "auto":
            return None
    argument_address_space = getattr(generator, "argument_address_space", None)
    if initial_value is not None and callable(argument_address_space):
        try:
            return argument_address_space(initial_value)
        except (AttributeError, TypeError, ValueError):
            return None
    return None


def _record_collected_address_space(generator, name, address_space):
    spaces = getattr(generator, "current_address_space_variables", None)
    if isinstance(spaces, dict) and name:
        if address_space:
            spaces[name] = address_space
        else:
            spaces.pop(name, None)


def _collect_from_function(generator, func, substitutions):
    previous_local_variable_types = getattr(generator, "local_variable_types", {})
    previous_expected_type = getattr(
        generator, "current_expression_expected_type", None
    )
    previous_generic_function_substitutions = getattr(
        generator,
        "current_generic_function_substitutions",
        {},
    )
    previous_address_space_variables = getattr(
        generator, "current_address_space_variables", None
    )
    generator.local_variable_types = dict(
        getattr(generator, "generic_collection_global_types", None) or {}
    )
    if isinstance(previous_address_space_variables, dict):
        # Program scope buffers keep the address spaces recorded for them;
        # this function's parameters and locals override names they shadow.
        generator.current_address_space_variables = dict(
            previous_address_space_variables
        )
    generator.current_expression_expected_type = None
    generator.current_generic_function_substitutions = substitutions
    try:
        for param in getattr(func, "parameters", getattr(func, "params", [])) or []:
            param_type = getattr(param, "param_type", getattr(param, "vtype", None))
            generator.local_variable_types[param.name] = substituted_generic_type_name(
                generator,
                param_type,
                substitutions,
            )
            _record_collected_address_space(
                generator,
                param.name,
                _declared_address_space(generator, param, param_type),
            )
        before = set(getattr(generator, "generic_function_specializations", {}) or {})
        recording = begin_generic_callee_recording(generator)
        try:
            _analyze_statement(generator, getattr(func, "body", None), substitutions)
        finally:
            end_generic_callee_recording(generator, func, recording)
        # The new keys in creation order: a set difference would order them by hash seed.
        after = getattr(generator, "generic_function_specializations", {}) or {}
        return [key for key in after if key not in before]
    finally:
        generator.local_variable_types = previous_local_variable_types
        generator.current_expression_expected_type = previous_expected_type
        generator.current_generic_function_substitutions = (
            previous_generic_function_substitutions
        )
        if isinstance(previous_address_space_variables, dict):
            generator.current_address_space_variables = previous_address_space_variables


def _analyze_statement(generator, stmt, substitutions):
    if stmt is None:
        return
    if isinstance(stmt, list):
        for child in stmt:
            _analyze_statement(generator, child, substitutions)
        return
    if isinstance(stmt, BlockNode):
        for child in getattr(stmt, "statements", []) or []:
            _analyze_statement(generator, child, substitutions)
        return
    if hasattr(stmt, "statements") and not isinstance(stmt, FunctionCallNode):
        for child in getattr(stmt, "statements", []) or []:
            _analyze_statement(generator, child, substitutions)
        return
    if isinstance(stmt, VariableNode):
        initial_value = getattr(stmt, "initial_value", None)
        _analyze_expression(generator, initial_value, substitutions)
        declared_value = getattr(stmt, "var_type", None)
        if generator.type_name_string(declared_value) is None:
            declared_value = _safe_expression_result_type(generator, initial_value)
        if generator.type_name_string(declared_value):
            generator.local_variable_types[stmt.name] = substituted_generic_type_name(
                generator,
                declared_value,
                substitutions,
            )
            _record_collected_address_space(
                generator,
                stmt.name,
                _declared_address_space(
                    generator,
                    stmt,
                    getattr(stmt, "var_type", None) or declared_value,
                    initial_value,
                ),
            )
        return
    if isinstance(stmt, AssignmentNode):
        _analyze_expression(generator, getattr(stmt, "value", None), substitutions)
        _analyze_expression(generator, getattr(stmt, "target", None), substitutions)
        return
    if isinstance(stmt, ReturnNode):
        _analyze_expression(generator, getattr(stmt, "value", None), substitutions)
        return
    if isinstance(stmt, ExpressionStatementNode):
        _analyze_expression(generator, getattr(stmt, "expression", None), substitutions)
        return
    if isinstance(stmt, IfNode):
        _analyze_expression(generator, getattr(stmt, "condition", None), substitutions)
        _analyze_statement(generator, getattr(stmt, "then_branch", None), substitutions)
        _analyze_statement(generator, getattr(stmt, "else_branch", None), substitutions)
        return
    if isinstance(stmt, ForNode):
        _analyze_statement(generator, getattr(stmt, "init", None), substitutions)
        _analyze_expression(generator, getattr(stmt, "condition", None), substitutions)
        _analyze_expression(generator, getattr(stmt, "update", None), substitutions)
        _analyze_statement(generator, getattr(stmt, "body", None), substitutions)
        return
    if isinstance(stmt, MatchNode):
        _analyze_expression(generator, getattr(stmt, "expression", None), substitutions)
        for arm in getattr(stmt, "arms", []) or []:
            _analyze_expression(generator, getattr(arm, "guard", None), substitutions)
            _analyze_statement(generator, getattr(arm, "body", None), substitutions)
        return

    _analyze_expression(generator, stmt, substitutions)


def _analyze_expression(generator, expr, substitutions):
    if expr is None or isinstance(expr, (str, int, float, bool)):
        return
    if isinstance(expr, FunctionCallNode):
        func_name = _function_call_name(expr)
        args = list(getattr(expr, "arguments", getattr(expr, "args", [])) or [])
        for arg in args:
            _analyze_expression(generator, arg, substitutions)
        key = (
            generic_function_call_key(generator, func_name, args)
            if func_name is not None
            else None
        )
        if key is not None:
            # Remember the call: later passes walk it without its function's local types.
            generator.generic_function_resolved_call_ids.add(id(expr))
            remember_collected_generic_call_key(generator, func_name, args, key)
            record_generic_callee(generator, key)
        return
    if isinstance(expr, ConstructorNode):
        for arg in getattr(expr, "arguments", []) or []:
            _analyze_expression(generator, arg, substitutions)
        for arg in (getattr(expr, "named_arguments", {}) or {}).values():
            _analyze_expression(generator, arg, substitutions)
        return
    if isinstance(expr, MatchNode):
        _analyze_expression(generator, getattr(expr, "expression", None), substitutions)
        for arm in getattr(expr, "arms", []) or []:
            _analyze_expression(generator, getattr(arm, "guard", None), substitutions)
            _analyze_statement(generator, getattr(arm, "body", None), substitutions)
        return
    if hasattr(expr, "__dict__"):
        # Some nodes hold one child under two names (``object`` and ``object_expr``): walking it twice doubles the
        # work at every level of ``f(g(a.b).c).d``.
        walked = set()
        for child in vars(expr).values():
            if isinstance(child, (str, int, float, bool)) or id(child) in walked:
                continue
            walked.add(id(child))
            _analyze_statement(generator, child, substitutions)


def _ensure_generic_function_specialization(generator, func, key, substitutions):
    specializations = generator.generic_function_specializations
    if key in specializations:
        return
    explicit = explicit_specialization_for(generator, key)
    if explicit is not None:
        # The specialization is a concrete function of the program; calls name it instead of a clone.
        specializations[key] = explicit
        generator.generic_function_specialized_names[key] = explicit.name
        return
    reject_late_generic_specialization(generator, func, key)
    reject_undefined_generic_instantiation(func, key)

    clone = deepcopy(func)
    overload_ordinal = key[2] if len(key) > 2 else None
    clone.name = unique_specialization_name(
        generator,
        generic_function_specialization_name(key[0], key[1], overload_ordinal),
    )
    clone.generic_params = []
    clone.return_type = substituted_generic_type(
        generator,
        getattr(func, "return_type", "void"),
        substitutions,
    )
    reject_expression_result_type(func, key, clone.return_type)
    for param in getattr(clone, "parameters", getattr(clone, "params", [])) or []:
        # ``T values[N]``: the size of an array parameter is a value.
        substitute_value_parameters(param, substitutions, key[0])
        concrete_type = substituted_generic_type(
            generator,
            getattr(param, "param_type", getattr(param, "vtype", None)),
            substitutions,
        )
        if hasattr(param, "param_type"):
            param.param_type = concrete_type
        if hasattr(param, "vtype"):
            param.vtype = concrete_type
    # Values first: a local array's size (``T values[N]``) is part of the type substituted next.
    substitute_value_parameters(getattr(clone, "body", None), substitutions, key[0])
    substitute_body_types(generator, getattr(clone, "body", None), substitutions)
    zero_empty_scalars_of(getattr(clone, "body", None))
    clone._generic_source_name = key[0]
    clone._generic_source_function_id = id(func)
    clone._generic_substitutions = dict(substitutions)
    specializations[key] = clone
    generator.generic_function_specialized_names[key] = clone.name


def generic_function_specialization_name(
    func_name,
    concrete_args,
    overload_ordinal=None,
):
    suffix = "_".join(sanitize_type_name(arg) for arg in concrete_args)
    parts = [sanitize_type_name(func_name)]
    if suffix:
        parts.append(suffix)
    if overload_ordinal is not None:
        parts.append(f"overload{overload_ordinal}")
    return "_".join(parts)


def is_reserved_generic_function_builtin_name(func_name):
    return str(func_name) in RESERVED_GENERIC_FUNCTION_BUILTIN_NAMES


def _outer_array_parts(type_name):
    """The element type and the extent of ``float[4][2]``, ``("float[2]", "4")``, or ``(None, None)``."""
    match = re.fullmatch(r"([^\[\]]*[^\[\]\s])\s*\[([^\[\]]*)\](.*)", type_name.strip())
    if match is None:
        return None, None
    return match.group(1) + match.group(3), match.group(2).strip()


_ARRAY_SPELLING = re.compile(r"([^\[\]]+?)\s*((?:\[[^\[\]]*\]\s*)+)")
_ARRAY_SIZE = re.compile(r"\[([^\[\]]*)\]")
_UNDERSCORED_ARRAY = re.compile(r"array_(.+)_(\d+)")


def _bracketed_array_type(type_name):
    """``float[2][3]`` for the SPIR-V generator's ``array_array_float_3_2``; other spellings are returned as is."""
    sizes = []
    element = type_name.strip()
    while (match := _UNDERSCORED_ARRAY.fullmatch(element)) is not None:
        element = match.group(1)
        sizes.append(f"[{match.group(2)}]")
    return element + "".join(sizes) if sizes else type_name


def array_type_spelling(type_name):
    """``(element, sizes)`` of an array type in either spelling, such as ``("float", "[3]")``, or ``None``."""
    match = _ARRAY_SPELLING.fullmatch(_bracketed_array_type(str(type_name)).strip())
    return (
        None if match is None else (match.group(1), re.sub(r"\s+", "", match.group(2)))
    )


def _collect_type_parameter_bindings(
    expected_type,
    actual_type,
    substitutions,
    generic_params,
):
    if expected_type is None or actual_type is None:
        return

    expected_type = str(expected_type)
    actual_type = str(actual_type)
    expected_inner = _strip_reference_wrappers(expected_type)
    actual_inner = _strip_reference_wrappers(actual_type)
    if expected_inner != expected_type or actual_inner != actual_type:
        _collect_type_parameter_bindings(
            expected_inner,
            actual_inner,
            substitutions,
            generic_params,
        )
        return

    if expected_type in generic_params:
        substitutions.setdefault(expected_type, actual_type)
        return

    # The parameter names a shape inside the type, so an address space or a
    # top level qualifier on either side is not part of what is deduced:
    # ``T*`` and ``constant T*`` both deduce ``T`` from ``constant Light*``
    # as ``Light``, and a body local of type ``T`` stays a value. A parameter
    # that is the whole type was bound above and keeps the qualified type.
    expected_type = _strip_type_qualifier_prefix(expected_type)
    actual_type = _strip_type_qualifier_prefix(actual_type)
    expected_array = _ARRAY_SPELLING.fullmatch(expected_type.strip())
    if expected_array is not None:
        actual_type = _bracketed_array_type(actual_type)
    actual_array = _ARRAY_SPELLING.fullmatch(actual_type.strip())
    if expected_array is not None and actual_array is not None:
        expected_sizes = _ARRAY_SIZE.findall(expected_array.group(2))
        actual_sizes = _ARRAY_SIZE.findall(actual_array.group(2))
        if len(expected_sizes) != len(actual_sizes):
            return
        for expected_size, actual_size in zip(expected_sizes, actual_sizes):
            if expected_size.strip() in generic_params and actual_size.strip():
                substitutions.setdefault(expected_size.strip(), actual_size.strip())
        _collect_type_parameter_bindings(
            expected_array.group(1),
            actual_array.group(1),
            substitutions,
            generic_params,
        )
        return

    expected_pointee = _pointer_pointee_type(expected_type)
    actual_pointee = _pointer_pointee_type(actual_type)
    if expected_pointee is not None and actual_pointee is None:
        actual_pointee = structured_buffer_element_type(
            actual_type
        ) or _array_element_type(actual_type)
    if expected_pointee is not None and actual_pointee is not None:
        _collect_type_parameter_bindings(
            expected_pointee,
            actual_pointee,
            substitutions,
            generic_params,
        )
        return

    expected_element, expected_extent = _outer_array_parts(expected_type)
    actual_element, actual_extent = _outer_array_parts(actual_type)
    if expected_element is not None or (
        expected_pointee is not None and actual_element is not None
    ):
        # An array parameter takes an array or a pointer to its elements, and an array argument decays to a pointer.
        if expected_extent in generic_params and actual_extent:
            substitutions.setdefault(expected_extent, actual_extent)
        _collect_type_parameter_bindings(
            expected_pointee if expected_element is None else expected_element,
            actual_pointee if actual_element is None else actual_element,
            substitutions,
            generic_params,
        )
        return

    expected_base, expected_args = generic_type_parts(expected_type)
    actual_base, actual_args = generic_type_parts(actual_type)
    if expected_base != actual_base or len(expected_args) != len(actual_args):
        bind_generic_vector_parameter(
            expected_type,
            actual_type,
            lambda expected_element, actual_element: _collect_type_parameter_bindings(
                expected_element,
                actual_element,
                substitutions,
                generic_params,
            ),
        )
        return

    for expected_arg, actual_arg in zip(expected_args, actual_args):
        _collect_type_parameter_bindings(
            expected_arg,
            actual_arg,
            substitutions,
            generic_params,
        )


@scoped_type_query
def _safe_expression_result_type(generator, expr):
    try:
        result_type = generator.expression_result_type(expr)
    except (AttributeError, TypeError, ValueError):
        result_type = None
    fallback_type = _fallback_expression_result_type(generator, expr)
    if fallback_type:
        return fallback_type
    if isinstance(expr, ConstructorNode):
        inferred_type = _infer_generic_constructor_type_name(generator, expr)
        if inferred_type:
            return inferred_type
    if result_type:
        return result_type
    inferred_type = _infer_generic_constructor_type_name(generator, expr)
    if inferred_type or not isinstance(expr, FunctionCallNode):
        return inferred_type
    return concrete_call_result_type_name(
        generator,
        expr,
        _safe_call_argument_type_name,
        _normalize_signature_type_name,
    )


def _fallback_expression_result_type(generator, expr):
    if expr is None:
        return None

    if isinstance(expr, LiteralNode):
        return generator.type_name_string(getattr(expr, "literal_type", None))

    if isinstance(expr, IdentifierNode):
        name = getattr(expr, "name", None)
        if not name:
            return None
        declared = (getattr(generator, "local_variable_types", {}) or {}).get(name) or (
            getattr(generator, "variable_types", {}) or {}
        ).get(name)
        if declared is None and standard_constant_type(name) == "float":
            return "float"  # ``M_PI`` without a suffix has the type of the source language.
        return declared

    if isinstance(expr, ConstructorNode):
        return _constructor_result_type(generator, expr)

    if isinstance(expr, MemberAccessNode):
        return _member_access_result_type(generator, expr)

    if isinstance(expr, FunctionCallNode):
        return _function_call_result_type(generator, expr)

    if isinstance(expr, BinaryOpNode):
        return _binary_expression_result_type(generator, expr)

    if isinstance(expr, UnaryOpNode):
        operand_type = _safe_expression_result_type(generator, expr.operand)
        if expr.operator == "*":
            element = structured_buffer_element_type(
                generator.type_name_string(operand_type)
            )
            if element:
                return element
        return unary_result_type_name(
            expr.operator, generator.type_name_string(operand_type)
        )

    return None


def _constructor_result_type(generator, expr):
    constructor_type = _constructor_type_name(generator, expr)
    if constructor_type in {"vec2", "vec3", "vec4", "mat2", "mat3", "mat4"}:
        return constructor_type
    if constructor_type in {"float2", "float3", "float4"}:
        return constructor_type
    return _infer_generic_constructor_type_name(generator, expr)


def _member_access_result_type(generator, expr):
    member = str(getattr(expr, "member", "") or "")
    if not member:
        return None

    object_expr = getattr(expr, "object", getattr(expr, "object_expr", None))
    object_type = generator.type_name_string(
        _safe_expression_result_type(generator, object_expr)
    )
    if not object_type:
        return None

    member_type = _struct_member_type_name(generator, object_type, member)
    if member_type:
        return member_type

    if set(member) <= set("xyzwrgba") and len(member) <= 4:
        component_type = _scalar_component_type_name(generator, object_type)
        if not component_type:
            # A vector spelled in its target family (``int3.xy`` is ``int2``).
            return swizzle_access_type(object_type, len(member))
        if len(member) == 1:
            return component_type
        return _vector_type_name(component_type, len(member))

    return None


def _struct_member_type_name(generator, object_type, member):
    base_name, generic_args = generic_type_parts(object_type)
    struct_node = _generic_constructor_struct_node(generator, base_name)
    field_types = _generic_constructor_field_types(generator, base_name, struct_node)
    if not field_types:
        return None

    generic_params = _generic_constructor_struct_parameters(
        generator,
        base_name,
        struct_node,
    )
    substitutions = dict(zip(generic_params, generic_args))
    for field_name, field_type in field_types:
        if field_name != member:
            continue
        return substitute_generic_type_name(
            generator.type_name_string(field_type),
            substitutions,
        )
    return None


def _function_call_result_type(generator, expr):
    func_expr = getattr(expr, "function", getattr(expr, "name", None))
    member = getattr(func_expr, "member", None)
    if member in {"add", "sub", "mul", "div"}:
        object_expr = getattr(
            func_expr, "object", getattr(func_expr, "object_expr", None)
        )
        return generator.type_name_string(
            _safe_expression_result_type(generator, object_expr)
        )

    func_name = _function_call_name(expr)
    args = list(getattr(expr, "arguments", getattr(expr, "args", [])) or [])
    if func_name is None:
        return None
    func_name = str(func_name)
    if generic_calls_read_by(generator, expr):
        return generic_call_result_type_name(generator, expr, generic_function_call_key)

    if "::" in func_name:
        type_param, method = func_name.split("::", 1)
        if method in {"zero", "one"}:
            return (
                getattr(generator, "current_generic_function_substitutions", {}) or {}
            ).get(type_param)

    if func_name in {"vec2", "vec3", "vec4", "mat2", "mat3", "mat4"}:
        return func_name
    if func_name == "buffer_load" and len(args) == 2:
        buffer_base, buffer_args = generic_type_parts(
            generator.type_name_string(
                _fallback_expression_result_type(generator, args[0])
            )
        )
        if buffer_base in TYPED_BUFFER_TYPE_NAMES and len(buffer_args) == 1:
            return buffer_args[0]
    if func_name in {"float2", "float3", "float4"}:
        return func_name

    if func_name in {"dot", "length", "distance"} and args:
        arg_type = generator.type_name_string(
            _safe_expression_result_type(generator, args[0])
        )
        return _scalar_component_type_name(generator, arg_type) or "float"

    operands = args[: operand_typed_arguments(func_name)]
    if operands:
        result = joined_type_name(
            [
                generator.type_name_string(_safe_expression_result_type(generator, arg))
                for arg in operands
            ]
        )
        # The target library can promote an operand before applying the builtin.
        builtin_result = getattr(generator, "generic_builtin_result_type", None)
        if result and builtin_result is not None:
            return builtin_result(func_name, result)
        return result
    return None


def _binary_expression_result_type(generator, expr):
    left_type = generator.type_name_string(
        _safe_expression_result_type(generator, getattr(expr, "left", None))
    )
    right_type = generator.type_name_string(
        _safe_expression_result_type(generator, getattr(expr, "right", None))
    )
    result = operator_result_type_name(expr.operator, left_type, right_type)
    return result or left_type or right_type


def _scalar_component_type_name(generator, type_name):
    if not type_name:
        return None
    try:
        component_type = generator.scalar_component_type(type_name)
    except (AttributeError, TypeError, ValueError):
        component_type = None
    if component_type:
        return generator.type_name_string(component_type)

    type_text = str(type_name)
    if type_text.startswith("vec") and len(type_text) == 4 and type_text[-1].isdigit():
        return "float"
    if type_text.startswith("float") and type_text[-1:] in {"2", "3", "4"}:
        return "float"
    if type_text.startswith("double") and type_text[-1:] in {"2", "3", "4"}:
        return "double"
    if type_text.startswith("int") and type_text[-1:] in {"2", "3", "4"}:
        return "int"
    if type_text.startswith("uint") and type_text[-1:] in {"2", "3", "4"}:
        return "uint"
    return None


def _vector_type_name(component_type, size):
    if component_type == "float":
        return f"vec{size}"
    return f"{component_type}{size}"


def _infer_generic_constructor_type_name(generator, expr):
    if not isinstance(expr, ConstructorNode):
        return None

    constructor_type = _constructor_type_name(generator, expr)
    if not constructor_type:
        return None

    base_name, explicit_args = generic_type_parts(constructor_type)
    if explicit_args:
        return constructor_type

    struct_node = _generic_constructor_struct_node(generator, base_name)
    generic_params = _generic_constructor_struct_parameters(
        generator, base_name, struct_node
    )
    if not generic_params:
        return constructor_type

    field_types = _generic_constructor_field_types(generator, base_name, struct_node)
    if not field_types:
        return None

    substitutions = {}
    generic_param_set = set(generic_params)
    named_args = getattr(expr, "named_arguments", {}) or {}
    positional_args = list(getattr(expr, "arguments", []) or [])
    for index, (field_name, field_type) in enumerate(field_types):
        arg = named_args.get(field_name)
        if arg is None and index < len(positional_args):
            arg = positional_args[index]
        if arg is None:
            continue
        actual_type = generator.type_name_string(
            _safe_expression_result_type(generator, arg)
        )
        if not actual_type:
            continue
        _collect_type_parameter_bindings(
            generator.type_name_string(field_type),
            actual_type,
            substitutions,
            generic_param_set,
        )

    if any(param not in substitutions for param in generic_params):
        return None
    return f"{base_name}<{', '.join(substitutions[param] for param in generic_params)}>"


def _constructor_type_name(generator, expr):
    return generator.type_name_string(
        getattr(expr, "constructor_type", None)
        or getattr(expr, "vtype", None)
        or getattr(expr, "expression_type", None)
    )


def _generic_constructor_struct_node(generator, base_name):
    for attr_name in ("structs_by_name", "user_structs_by_name", "struct_declarations"):
        structs = getattr(generator, attr_name, {}) or {}
        struct_node = structs.get(base_name)
        if struct_node is not None:
            return struct_node
    return None


def _generic_constructor_struct_parameters(generator, base_name, struct_node):
    if struct_node is not None:
        return [
            getattr(param, "name", None)
            for param in getattr(struct_node, "generic_params", []) or []
            if getattr(param, "name", None)
        ]
    return list(
        (getattr(generator, "generic_struct_type_params", {}) or {}).get(base_name)
        or []
    )


def _generic_constructor_field_types(generator, base_name, struct_node):
    if struct_node is not None:
        fields = []
        for member in getattr(struct_node, "members", []) or []:
            field_name = getattr(member, "name", None)
            field_type = getattr(member, "member_type", getattr(member, "vtype", None))
            if field_name and field_type is not None:
                fields.append((field_name, field_type))
        return fields
    return list(
        ((getattr(generator, "struct_types", {}) or {}).get(base_name) or {}).items()
    )


@scoped_type_query
def _safe_call_argument_type_name(generator, expr):
    fallback_type = generator.type_name_string(
        _fallback_expression_result_type(generator, expr)
    )
    try:
        call_argument_type_name = getattr(generator, "call_argument_type_name")
    except AttributeError:
        call_argument_type_name = None
    generic_calls = generic_calls_read_by(generator, expr)
    if generic_calls:
        actual_type = _safe_generator_argument_type_name(
            generator, call_argument_type_name, expr
        )
        return generic_call_argument_type_name(
            generator, generic_calls, fallback_type, actual_type
        )
    if call_argument_type_name is not None:
        try:
            actual_type = call_argument_type_name(expr)
        except (AttributeError, TypeError, ValueError):
            actual_type = None
        if actual_type:
            actual_type = generator.type_name_string(actual_type)
            if _is_more_specific_generic_type(fallback_type, actual_type):
                return fallback_type
            return actual_type

    if fallback_type:
        return fallback_type
    return generator.type_name_string(_safe_expression_result_type(generator, expr))


def _safe_generator_argument_type_name(generator, call_argument_type_name, expr):
    if call_argument_type_name is not None:
        try:
            actual_type = generator.type_name_string(call_argument_type_name(expr))
        except (AttributeError, TypeError, ValueError):
            actual_type = None
        if actual_type:
            return actual_type
        # A generator that names only some argument forms, such as Metal
        # naming pointer arguments with their address space, leaves the
        # rest to the expression typing below.
    return generator.type_name_string(_safe_expression_result_type(generator, expr))


_DECLARED_PLACE = re.compile(
    r"^(?:(?:const|constant|device|thread|threadgroup|volatile)\s+)+"
)
_ARRAY_SUFFIXES = re.compile(r"(?:\s*\[[^\[\]]*\])+\Z")


def _base_type_name(name):
    text = str(name or "").strip()
    if not text:
        return ""
    while text.endswith(("*", "&")):
        text = text[:-1].strip()
    text = _ARRAY_SUFFIXES.sub("", text).strip()
    if "<" in text:
        text = generic_type_parts(text)[0].strip()
    if "::" in text:
        text = text.rsplit("::", 1)[-1].strip()
    return text


def collect_program_block_names(ast):
    """Constant-buffer and buffer block names declared in ``ast``."""
    if ast is None:
        return frozenset()
    names = set()

    def add_name(name):
        if isinstance(name, str) and name:
            names.add(name)

    for cbuffer in getattr(ast, "cbuffers", None) or []:
        add_name(getattr(cbuffer, "name", None))
    for buf in getattr(ast, "buffers", None) or []:
        add_name(getattr(buf, "name", None))
    for stage in (getattr(ast, "stages", None) or {}).values():
        for cbuffer in getattr(stage, "local_cbuffers", None) or []:
            add_name(getattr(cbuffer, "name", None))
        for buf in getattr(stage, "buffers", None) or []:
            add_name(getattr(buf, "name", None))
    for node in list(getattr(ast, "global_variables", None) or []) + list(
        getattr(ast, "structs", None) or []
    ):
        if isinstance(node, BufferNode):
            add_name(getattr(node, "name", None))
    return frozenset(names)


def _is_known_type_name(generator, name):
    base_name = _base_type_name(name)
    if not base_name:
        return False
    if base_name in BUILTIN_TYPE_NAMES:
        return True
    if base_name in (
        getattr(generator, "declared_type_names", None) or ()
    ) and base_name not in (
        getattr(generator, "generic_program_block_names", None) or ()
    ):
        return True
    if base_name in (
        getattr(generator, "current_generic_function_substitutions", None) or {}
    ):
        return True
    if base_name in (getattr(generator, "current_generic_function_params", None) or ()):
        return True
    return False


def _type_argument_name(generator, expr):
    if isinstance(expr, str):
        if _fallback_expression_result_type(generator, IdentifierNode(expr)):
            return None
        return expr if _is_known_type_name(generator, expr) else None
    if isinstance(expr, IdentifierNode):
        # A variable in scope is a value, not a type argument: ``inc(w, w)`` must not read ``w`` as ``T``.
        if _fallback_expression_result_type(generator, expr):
            return None
        return expr.name if _is_known_type_name(generator, expr.name) else None
    if isinstance(expr, ExpressionNode):
        # A call, member, element, literal or operator is a value too, as ``sel(w, w)`` in ``sel(sel(w, w), w)``.
        return None
    return generator.type_name_string(expr)


def _is_more_specific_generic_type(candidate_type, current_type):
    if not candidate_type or not current_type:
        return False
    candidate_base, candidate_args = generic_type_parts(candidate_type)
    current_base, current_args = generic_type_parts(current_type)
    return candidate_base == current_base and candidate_args and not current_args


def _normalize_signature_type_name(generator, type_name):
    try:
        normalize = getattr(generator, "normalize_signature_type_name")
    except AttributeError:
        normalize = None
    if normalize is not None:
        return normalize(type_name)
    type_name = generator.type_name_string(type_name)
    return str(type_name).replace(" ", "") if type_name is not None else None


def _types_compatible(generator, expected_type, actual_type):
    try:
        compatible = getattr(generator, "storage_buffer_parameter_type_is_compatible")
    except AttributeError:
        compatible = None
    if compatible is not None:
        try:
            is_storage_buffer = getattr(
                generator, "is_storage_buffer_resource_type_name", None
            )
            if is_storage_buffer is not None and (
                is_storage_buffer(expected_type) or is_storage_buffer(actual_type)
            ):
                return compatible(expected_type, actual_type)
        except (AttributeError, TypeError, ValueError):
            pass

    try:
        scalar_or_vector = getattr(generator, "scalar_or_vector_type_compatible")
    except AttributeError:
        scalar_or_vector = None
    if scalar_or_vector is not None:
        try:
            return scalar_or_vector(expected_type, actual_type)
        except (AttributeError, TypeError, ValueError):
            return False
    return False


def _function_call_name(call):
    func_expr = getattr(call, "function", getattr(call, "name", None))
    return getattr(func_expr, "name", func_expr) if func_expr is not None else None


def _strip_reference_wrappers(type_text):
    type_text = str(type_text or "").strip()
    while type_text.startswith("&"):
        type_text = type_text[1:].strip()
    while type_text.endswith("&"):
        type_text = type_text[:-1].strip()
    return type_text


def _array_element_type(type_text):
    """The element type of an array, which it is a pointer to where a function takes one, or ``None``."""
    array = _ARRAY_SPELLING.fullmatch(_bracketed_array_type(type_text).strip())
    if array is None:
        return None
    inner = array.group(2)[array.group(2).index("]") + 1 :]
    return f"{array.group(1).strip()}{inner}"


def _pointer_pointee_type(type_text):
    type_text = _strip_reference_wrappers(type_text)
    base, arguments = generic_type_parts(type_text)
    if base == "ptr" and len(arguments) == 1:
        return arguments[0]
    if not type_text.endswith("*"):
        return None
    pointee_type = type_text[:-1].strip()
    return pointee_type or None


def _strip_type_qualifier_prefix(type_text):
    """``type_text`` without leading address space and qualifier words."""
    text = str(type_text or "").strip()
    while True:
        word, separator, rest = text.partition(" ")
        if not separator or word not in _TYPE_QUALIFIER_PREFIXES:
            return text
        text = rest.strip()
