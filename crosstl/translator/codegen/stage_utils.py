"""Utilities for normalizing and matching shader stage qualifiers."""

from ..host_workgroup_size import (  # noqa: F401
    function_entry_execution_config,
    require_static_workgroup_size,
)
from ..refusals import TargetRefusal
from ..stage_utils import (
    STAGE_QUALIFIER_NAMES,
    normalize_stage_name,
    requested_stage_name,
)


def stage_matches(target_stage, stage):
    """Return whether a stage should be emitted for the target stage."""
    target_stage = requested_stage_name(target_stage)
    stage = normalize_stage_name(stage)
    return target_stage is None or stage == target_stage


def should_emit_qualified_function(target_stage, qualifier):
    """Return whether a qualified function belongs in the target output."""
    target_stage = requested_stage_name(target_stage)
    qualifier = normalize_stage_name(qualifier)
    return not (
        target_stage is not None
        and qualifier in STAGE_QUALIFIER_NAMES
        and qualifier != target_stage
    )


def function_stage_name(func):
    qualifiers = getattr(func, "qualifiers", []) or []
    qualifier = qualifiers[0] if qualifiers else getattr(func, "qualifier", None)
    stage_name = normalize_stage_name(qualifier)
    if stage_name in STAGE_QUALIFIER_NAMES:
        return stage_name

    for attr in getattr(func, "attributes", []) or []:
        attr_name = normalize_stage_name(getattr(attr, "name", attr))
        if attr_name in STAGE_QUALIFIER_NAMES:
            return attr_name

    spirv_stage_name = normalize_stage_name(
        getattr(func, "spirv_execution_model", None)
    )
    if spirv_stage_name in STAGE_QUALIFIER_NAMES:
        return spirv_stage_name

    return stage_name


def is_parameter_direction(parameter, direction):
    target = normalize_layout_direction(direction)
    return any(
        normalize_layout_direction(qualifier) == target
        for qualifier in getattr(parameter, "qualifiers", []) or []
    )


def is_stencil_reference(value, semantic_key):
    # SV_StencilRef has one legal index. Both compilers accept an explicit zero.
    return value is not None and semantic_key(value).rstrip("0") == "sv_stencilref"


def exports_stencil_reference(codegen, return_type, semantic, parameters, semantic_key):
    """Check only the fragment entry's output types, including nested structures."""

    if is_stencil_reference(semantic, semantic_key):
        return True
    pending = [return_type]
    for param in parameters:
        if not (
            is_parameter_direction(param, "out")
            or is_parameter_direction(param, "inout")
        ):
            continue
        if is_stencil_reference(codegen.semantic_from_node(param), semantic_key):
            return True
        pending.append(
            codegen.type_name_string(
                getattr(param, "param_type", getattr(param, "vtype", None))
            )
        )

    seen = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        struct = codegen.structs_by_name.get(name)
        for member in getattr(struct, "members", ()):
            if is_stencil_reference(codegen.semantic_from_node(member), semantic_key):
                return True
            member_type = getattr(member, "member_type", getattr(member, "vtype", None))
            pending.append(codegen.type_name_string(member_type))
    return False


def is_fragment_output_semantic(semantic):
    if semantic is None:
        return False

    semantic_name = str(semantic)
    lower_name = semantic_name.lower()
    upper_name = semantic_name.upper()
    return (
        lower_name == "gl_fragdepth"
        or lower_name == "gl_fragcolor"
        or (
            lower_name.startswith("gl_fragcolor")
            and lower_name[len("gl_fragcolor") :].isdigit()
        )
        or upper_name == "SV_DEPTH"
        or upper_name == "SV_TARGET"
        or (
            upper_name.startswith("SV_TARGET")
            and upper_name[len("SV_TARGET") :].isdigit()
        )
    )


def is_fragment_output_parameter(stage_name, parameter, semantic):
    return (
        normalize_stage_name(stage_name) == "fragment"
        and is_parameter_direction(parameter, "out")
        and is_fragment_output_semantic(semantic)
    )


def collect_stage_entry_records(
    ast,
    target_stage,
    stage_entry_types,
    include_qualified_function=should_emit_qualified_function,
    include_stage=stage_matches,
):
    entries = []

    for func in getattr(ast, "functions", []) or []:
        stage_name = function_stage_name(func)
        if stage_name in stage_entry_types and include_qualified_function(
            target_stage, stage_name
        ):
            entries.append((id(func), stage_name, func))

    for stage_type, stage in getattr(ast, "stages", {}).items():
        stage_name = normalize_stage_name(stage_type)
        if not include_stage(target_stage, stage_name):
            continue

        entry_point = getattr(stage, "entry_point", None)
        if entry_point is not None:
            entries.append((id(entry_point), stage_name, entry_point))

    return entries


def collect_stage_entry_reserved_function_names(
    ast,
    target_stage,
    stage_entry_types,
    include_qualified_function=should_emit_qualified_function,
    include_stage=stage_matches,
):
    names = set()

    for func in getattr(ast, "functions", []) or []:
        stage_name = function_stage_name(func)
        is_entry = stage_name in stage_entry_types and include_qualified_function(
            target_stage, stage_name
        )
        if is_entry:
            continue

        name = getattr(func, "name", None)
        if name:
            names.add(name)

    for stage_type, stage in getattr(ast, "stages", {}).items():
        stage_name = normalize_stage_name(stage_type)
        if not include_stage(target_stage, stage_name):
            continue

        for func in getattr(stage, "local_functions", []) or []:
            name = getattr(func, "name", None)
            if name:
                names.add(name)

    return names


def collect_stage_local_variables(ast, target_stage=None, predicate=None):
    """Return stage-local variable declarations for matching stages."""
    variables = []
    for stage_type, stage in getattr(ast, "stages", {}).items():
        stage_name = normalize_stage_name(stage_type)
        if not stage_matches(target_stage, stage_name):
            continue
        for variable in getattr(stage, "local_variables", []) or []:
            if predicate is not None and not predicate(variable):
                continue
            variables.append(variable)
    return variables


def collect_stage_local_structs(ast, target_stage=None):
    """Return stage-local struct declarations for matching stages."""
    structs = []
    for stage_type, stage in getattr(ast, "stages", {}).items():
        stage_name = normalize_stage_name(stage_type)
        if not stage_matches(target_stage, stage_name):
            continue
        structs.extend(getattr(stage, "local_structs", []) or [])
    return structs


def collect_stage_local_cbuffers(ast, target_stage=None):
    """Return stage-local cbuffer declarations for matching stages."""
    cbuffers = []
    for stage_type, stage in getattr(ast, "stages", {}).items():
        stage_name = normalize_stage_name(stage_type)
        if not stage_matches(target_stage, stage_name):
            continue
        cbuffers.extend(getattr(stage, "local_cbuffers", []) or [])
    return cbuffers


def stage_layout_qualifiers(stage, direction=None):
    """Return stage-level layout qualifiers, optionally filtered by direction."""
    layouts = list(getattr(stage, "layout_qualifiers", []) or [])
    if direction is None:
        return layouts

    direction = normalize_layout_direction(direction)
    return [
        layout
        for layout in layouts
        if normalize_layout_direction(getattr(layout, "direction", None)) == direction
    ]


def stage_layout_entries(stage, direction=None):
    """Return all entries from matching stage-level layout qualifiers."""
    entries = []
    for layout in stage_layout_qualifiers(stage, direction):
        entries.extend(getattr(layout, "entries", []) or [])
    return entries


def stage_layout_entry(stage, name, direction=None):
    """Return the first matching stage layout entry by name."""
    target_name = normalize_layout_entry_name(name)
    for entry in stage_layout_entries(stage, direction):
        if normalize_layout_entry_name(getattr(entry, "name", None)) == target_name:
            return entry
    return None


def stage_layout_entry_arguments(stage, name, direction=None):
    """Return arguments for the first matching stage layout entry."""
    entry = stage_layout_entry(stage, name, direction)
    return list(getattr(entry, "arguments", []) or []) if entry is not None else []


def stage_layout_entry_value(stage, name, direction=None, default=None):
    """Return the first argument value for a named stage layout entry."""
    arguments = stage_layout_entry_arguments(stage, name, direction)
    if not arguments:
        return default
    return layout_argument_value(arguments[0])


def normalize_layout_direction(direction):
    if direction is None:
        return None
    return str(direction).split(".")[-1].lower()


def normalize_layout_entry_name(name):
    if name is None:
        return None
    return str(name).lower()


def layout_argument_value(argument):
    op = getattr(argument, "op", None)
    if op is not None and hasattr(argument, "left") and hasattr(argument, "right"):
        left = layout_argument_value(argument.left)
        right = layout_argument_value(argument.right)
        return f"{left} {op} {right}"
    if op is not None and hasattr(argument, "operand"):
        operand = layout_argument_value(argument.operand)
        if getattr(argument, "is_postfix", False):
            return f"{operand}{op}"
        return f"{op}{operand}"
    value = getattr(argument, "value", None)
    if value is not None:
        return str(value)
    name = getattr(argument, "name", None)
    if name is not None:
        return str(name)
    return str(argument)


def deduplicate_named_declarations(nodes, kind):
    """Deduplicate named declarations and reject conflicting same-name entries."""
    declarations = []
    declarations_by_name = {}

    for node in nodes:
        name = getattr(node, "name", getattr(node, "variable_name", None))
        if not name:
            declarations.append(node)
            continue

        signature = declaration_signature(node)
        existing = declarations_by_name.get(name)
        if existing is None:
            declarations_by_name[name] = signature
            declarations.append(node)
            continue

        if existing != signature:
            raise TargetRefusal(f"Conflicting {kind} declaration for '{name}'")

    return declarations


_SIGNATURE_SKIPPED_FIELDS = frozenset({"parent", "source_location", "annotations"})


def structural_signature(value):
    """A hashable key of an AST value built from every field, not from ``repr``.

    Several AST ``__repr__`` methods print only a node's name (``AttributeNode`` omits its arguments), so two
    declarations that differ in ``binding = 0`` and ``binding = 1`` had the same ``repr`` and one was dropped as a
    duplicate. Metadata (parent links, source locations, annotations) and private caches are not part of the key.
    """
    if isinstance(value, (list, tuple)):
        return (type(value).__name__,) + tuple(
            structural_signature(item) for item in value
        )
    if isinstance(value, dict):
        return ("dict",) + tuple(
            (repr(key), structural_signature(item))
            for key, item in sorted(value.items(), key=lambda entry: repr(entry[0]))
        )
    fields = getattr(value, "__dict__", None)
    if fields is None or not hasattr(value, "accept"):
        return repr(value)
    return (type(value).__name__,) + tuple(
        (key, structural_signature(child))
        for key, child in sorted(fields.items())
        if key not in _SIGNATURE_SKIPPED_FIELDS and not key.startswith("_")
    )


def declaration_signature(node):
    """Build a structural signature for named declaration deduplication.

    Types and attributes are compared field by field, so same-name declarations that differ in an attribute
    argument (a binding, a location, a set) conflict instead of collapsing into one.
    """
    node_type = node.__class__.__name__
    declared_type = getattr(
        node,
        "var_type",
        getattr(node, "vtype", getattr(node, "param_type", None)),
    )
    members = getattr(node, "members", None)
    attributes = getattr(node, "attributes", None)

    if members is not None:
        member_signature = tuple(
            (
                getattr(member, "name", None),
                structural_signature(
                    getattr(
                        member,
                        "member_type",
                        getattr(
                            member,
                            "vtype",
                            getattr(member, "element_type", None),
                        ),
                    )
                ),
                structural_signature(getattr(member, "attributes", None)),
                structural_signature(getattr(member, "semantic", None)),
            )
            for member in members
        )
    else:
        member_signature = None

    return (
        node_type,
        structural_signature(declared_type),
        structural_signature(attributes),
        member_signature,
    )


def assign_stage_entry_names(
    entries,
    reserved_names,
    base_name_for_entry,
    single_entry_default=None,
):
    if (
        single_entry_default is not None
        and len(entries) <= 1
        and single_entry_default not in reserved_names
    ):
        return {}

    names = {}
    used_names = set(reserved_names)
    for func_id, stage_name, func in entries:
        base_name = base_name_for_entry(stage_name, func)
        candidate = base_name
        suffix = 2
        while candidate in used_names:
            candidate = f"{base_name}_{suffix}"
            suffix += 1
        names[func_id] = candidate
        used_names.add(candidate)

    return names


def order_functions_by_dependencies(
    functions,
    walk_nodes,
    function_call_name,
    function_call_node_type,
    include_overloads=False,
    keep_overload_family_order=False,
    extra_callee_names=None,
):
    """Order ``functions`` so that callees precede their callers.

    With ``include_overloads`` a call depends on every overload of its callee's
    name; otherwise only on a callee whose name is unique. With
    ``keep_overload_family_order`` a call from one overload to another of the
    same name adds no dependency, so the overloads of one name keep their
    source order relative to each other. Without resolving the call, a
    dependency on the whole family could otherwise move an overload ahead of
    the one it calls. ``extra_callee_names(func)`` names further callees of
    ``func`` that its call nodes do not spell, such as the specializations a
    generic call resolves to.
    """
    ordered = []
    visiting = set()
    visited = set()
    function_list = list(functions)
    function_names = [getattr(func, "name", None) for func in function_list]
    if include_overloads:
        functions_by_name = {}
        for func in function_list:
            name = getattr(func, "name", None)
            if name:
                functions_by_name.setdefault(name, []).append(func)
    else:
        unique_names = {
            name for name in function_names if name and function_names.count(name) == 1
        }
        functions_by_name = {
            func.name: [func]
            for func in function_list
            if getattr(func, "name", None) in unique_names
        }

    def visit(func):
        func_id = id(func)
        if func_id in visited or func_id in visiting:
            return

        visiting.add(func_id)
        for node in walk_nodes(getattr(func, "body", [])):
            if not isinstance(node, function_call_node_type):
                continue

            dependencies = functions_by_name.get(function_call_name(node), ())
            for dependency in dependencies:
                if dependency is func:
                    continue
                if keep_overload_family_order and dependency.name == getattr(
                    func, "name", None
                ):
                    continue
                visit(dependency)
        for name in extra_callee_names(func) if extra_callee_names else ():
            for dependency in functions_by_name.get(name, ()):
                if dependency is not func:
                    visit(dependency)

        visiting.remove(func_id)
        visited.add(func_id)
        ordered.append(func)

    for func in function_list:
        visit(func)

    return ordered


def compute_local_size(execution_config=None):
    """Return a three-component workgroup size from execution metadata."""
    config = execution_config or {}
    for key in ("local_size", "workgroup_size", "numthreads"):
        value = config.get(key)
        if isinstance(value, (list, tuple)) and len(value) >= 3:
            return tuple(compute_local_size_value(item) for item in value[:3])

    require_static_workgroup_size(config)
    return (
        compute_local_size_value(config.get("local_size_x", 1)),
        compute_local_size_value(config.get("local_size_y", 1)),
        compute_local_size_value(config.get("local_size_z", 1)),
    )


def compute_local_size_value(value):
    if hasattr(value, "value"):
        return str(value.value)
    return str(value)


EARLY_FRAGMENT_TEST_NAMES = frozenset({"early_fragment_tests", "earlydepthstencil"})


def requests_early_fragment_tests(function, stage) -> bool:
    """Whether a fragment entry asks for depth and stencil tests before it runs.

    CrossGL spells the request as the stage layout ``layout(early_fragment_tests) in;`` (GLSL 4.60 section 4.4.1.3),
    which the MSL ``[[early_fragment_tests]]`` and HLSL ``[earlydepthstencil]`` imports produce; a function attribute
    of either name counts as well.
    """
    for attribute in getattr(function, "attributes", None) or []:
        if normalize_layout_entry_name(getattr(attribute, "name", None)) in (
            EARLY_FRAGMENT_TEST_NAMES
        ):
            return True
    return any(
        stage_layout_entry(stage, name, "in") is not None
        for name in EARLY_FRAGMENT_TEST_NAMES
    )


def requests_post_depth_coverage(layouts) -> bool:
    """Whether a fragment stage with these layout qualifiers asks for the coverage mask after the depth test."""
    return any(
        normalize_layout_direction(getattr(layout, "direction", None)) == "in"
        and normalize_layout_entry_name(getattr(entry, "name", None))
        == "post_depth_coverage"
        for layout in layouts or []
        for entry in getattr(layout, "entries", None) or []
    )
