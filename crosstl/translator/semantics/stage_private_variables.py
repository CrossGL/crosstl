"""Stage-scope private variables become module-scope ``static`` variables.

A mutable CrossGL variable declared at stage scope without a storage, interface or resource qualifier has one copy
per invocation of the stage, which every function of the stage reads and writes: SPIR-V ``Private`` storage, a WGSL
``var<private>``. CrossGL spells the same storage at module scope as ``static``, which is what the HLSL and GLSL
importers write, and the GLSL (a plain global), HLSL and Slang (``static``) and Metal (a ``thread`` variable passed
to the functions that use it) generators carry that form. A stage-scope declaration was instead dropped by the GLSL
and HLSL generators, declared as a uniform by the Slang generator, and made a local of the entry point that the
stage's helpers cannot see by the Metal generator.

For those targets :func:`hoist_stage_private_variables` moves each such declaration to module scope as a ``static``
variable. For Metal, only declarations that a helper of the stage uses move, because the Metal generator already
gives the entry point its own copy of the others. A name that another declaration at module or stage scope uses,
or that a function of the stage redeclares, is replaced by a fresh one in that stage's functions and initializers.
An initializer that is not a constant expression of module-scope values becomes an assignment at the start of the
entry point, where stage-scope initializers take effect, so it can still read the stage's other values; GLSL
requires module-scope initializers to be constant expressions (GLSL 4.60 section 4.3). A type named through a
program or stage ``typedef`` (``real scratch;`` for ``typedef float real;``) is judged, and declared at module scope,
as the type the alias names. Declarations whose types are not plain values (opaque types, pointers, unsized arrays,
stage-local structures, aliases carrying a qualifier) are left to the generators.

A stage-scope constant (``const``, ``static const`` or MSL's ``constant``, with an initializer) was dropped by the
same generators, and declared as a uniform by the Slang one. It moves as well, as a module-scope ``constant``, which
each generator declares as its constant (a GLSL ``const``, an HLSL and Slang ``static const``, an MSL ``constant``).
Its initializer may read the program's constants and the stage constants declared before it. A constant whose
initializer reads anything else moves as a private variable that the entry point assigns first, which is the value
every function of the stage then reads.
"""

from __future__ import annotations

import re
from copy import deepcopy

from .. import ast as A
from ..float_limit_constants import float_limit_constant
from .computed_constants import (
    constant_buffer_names,
    functions_without_constants,
    passes_a_built_array,
)
from .hub_types import call_name, iter_functions, type_from_name
from .rewrite import child_slots, get_child
from .static_locals import (
    _constant_names,
    _declared_names,
    _fresh_name,
    _is_constant,
    _Renamer,
)

__all__ = [
    "TARGETS",
    "assign_global_values_in_entry_points",
    "assign_stage_values_in_entry_points",
    "hoist_stage_private_variables",
]

_HELPER_ONLY_TARGETS = frozenset({"metal"})
TARGETS = (
    frozenset(
        {
            "opengl",
            "glsl",
            "webgl",
            "gles",
            "essl",
            "directx",
            "hlsl",
            "dx11",
            "dx12",
            "d3d11",
            "d3d12",
            "slang",
            "cuda",
            "hip",
        }
    )
    | _HELPER_ONLY_TARGETS
)

# Targets whose generators keep a stage's variables where they are, but whose module-scope initializers are constant
# expressions (WGSL section 7.3, SPIR-V section 2.4: ``Initializer`` is a constant instruction).
_CONSTANT_INITIALIZER_TARGETS = frozenset({"wgsl", "vulkan", "spirv"})

# Targets that write a private variable before the functions its initializer may call.
_DECLARED_FIRST_TARGETS = TARGETS - _HELPER_ONLY_TARGETS - {"slang", "cuda", "hip"}

# Targets that write a private variable before the constant buffers its initializer may read.
_BLOCKS_LAST_TARGETS = frozenset({"directx", "hlsl", "dx11", "dx12", "d3d11", "d3d12"})

_SCALAR_NAMES = frozenset(
    "bool int uint float half double f16 f32 f64 i8 i16 i32 i64 u8 u16 u32 u64".split()
)
_SIZED_SCALAR = re.compile(r"u?int(?:8|16|32|64)_t|float(?:16|32|64)_t")
_PRIVATE_QUALIFIERS = frozenset({"static"})
_CONSTANT_QUALIFIERS = frozenset({"const", "constant"})


def hoist_stage_private_variables(program, target) -> int:
    """Move stage-scope private variables to module scope for ``target``; returns how many moved."""
    target = str(target or "").lower()
    if not isinstance(program, A.ShaderNode) or target not in TARGETS:
        return 0
    stages = _stages(program)
    structs = {
        getattr(struct, "name", None): struct
        for struct in getattr(program, "structs", None) or []
    }
    program_aliases = _aliases(getattr(program, "global_variables", None), {})
    module_names = _module_names(program)
    constants = _constant_names(program)
    taken = _declared_names(program)
    hoisted_names = set()
    hoisted = []
    plans = []
    for stage in stages:
        entry = getattr(stage, "entry_point", None)
        if entry is None:
            continue
        functions = [entry] + list(getattr(stage, "local_functions", None) or [])
        aliases = _aliases(getattr(stage, "local_variables", None), program_aliases)
        candidates = [
            variable
            for variable in getattr(stage, "local_variables", None) or []
            if (
                _is_private(variable, structs, aliases)
                or _is_constant_value(variable, structs, aliases)
            )
            and (
                target not in _HELPER_ONLY_TARGETS
                or _helpers_use(functions[1:], variable.name)
            )
        ]
        for variable in candidates:
            variable.var_type = variable.vtype = _without_aliases(
                variable.var_type, aliases, frozenset()
            )
        if candidates:
            plans.append((stage, entry, functions, candidates))
    other_names = _stage_declaration_names(
        stages, {id(c) for *_, candidates in plans for c in candidates}
    )
    for stage, entry, functions, candidates in plans:
        initializations = []
        for variable in candidates:
            name = variable.name
            if (
                name in module_names
                or name in hoisted_names
                or name in other_names
                or any(_redeclares(function, name) for function in functions)
            ):
                new_name = _fresh_name(f"{_stage_name(stage)}_{name}", taken)
                _rename(stage, functions, name, new_name)
                variable.name = new_name
            hoisted_names.add(variable.name)
            value = getattr(variable, "initial_value", None)
            constant = bool(_qualifiers(variable) & _CONSTANT_QUALIFIERS)
            if value is not None and not _is_constant(value, constants):
                # The entry point computes the value before any function of the stage reads it, so a constant
                # whose initializer reads the stage's values becomes a private variable nothing else writes.
                variable.initial_value = None
                variable.is_mutable = True
                constant = False
                initializations.append(
                    A.AssignmentNode(A.IdentifierNode(variable.name), value, "=")
                )
            if constant:
                # CrossGL's module-scope constant, which every generator declares as one.
                variable.qualifiers = ["constant"]
                constants.add(variable.name)
            else:
                variable.qualifiers = ["static"]
            variable.parent = program
            hoisted.append(variable)
        candidate_ids = {id(variable) for variable in candidates}
        stage.local_variables = [
            variable
            for variable in stage.local_variables
            if id(variable) not in candidate_ids
        ]
        if initializations:
            _prepend(entry, initializations)
    if hoisted:
        program.global_variables = list(
            getattr(program, "global_variables", None) or []
        )
        program.global_variables.extend(hoisted)
    return len(hoisted)


def assign_stage_values_in_entry_points(program, target) -> int:
    """Move initializers that read other values into the entry point, for WGSL and SPIR-V; returns how many moved.

    ``float b = a * 3.0;`` at stage scope, where ``a`` is a variable, a built-in input or the result of a function of
    the program, is a variable that the entry point assigns first. A constant initialized so becomes a variable that
    nothing else writes. A constant expression, calls of built-in functions included, stays where it is.
    """
    target = str(target or "").lower()
    if (
        not isinstance(program, A.ShaderNode)
        or target not in _CONSTANT_INITIALIZER_TARGETS
    ):
        return 0
    structs = {
        getattr(struct, "name", None): struct
        for struct in getattr(program, "structs", None) or []
    }
    program_aliases = _aliases(getattr(program, "global_variables", None), {})
    functions = {function.name for function in iter_functions(program)}
    program_constants = _constant_names(program)
    moved = 0
    for stage in _stages(program):
        entry = getattr(stage, "entry_point", None)
        if entry is None:
            continue
        aliases = _aliases(getattr(stage, "local_variables", None), program_aliases)
        constants = set(program_constants)
        assignments = []
        for variable in getattr(stage, "local_variables", None) or []:
            value = getattr(variable, "initial_value", None)
            constant = _is_constant_value(variable, structs, aliases)
            if value is None or not (
                constant or _is_private(variable, structs, aliases)
            ):
                continue
            if not _reads_values(value, constants, functions):
                if constant:
                    constants.add(variable.name)
                continue
            variable.initial_value = None
            variable.is_mutable = True
            variable.qualifiers = [
                qualifier
                for qualifier in variable.qualifiers
                if str(qualifier).lower() not in _CONSTANT_QUALIFIERS
            ]
            assignments.append(
                A.AssignmentNode(A.IdentifierNode(variable.name), value, "=")
            )
        if assignments:
            _prepend(entry, assignments)
            moved += len(assignments)
    return moved


def assign_global_values_in_entry_points(program, target) -> int:
    """Move module-scope initializers a target cannot run into every entry point; returns how many moved.

    ``static float g = init(1);`` calls a function that HLSL and GLSL output declares after ``g``, and WGSL and SPIR-V
    take no call or variable in such an initializer at all. Each entry point first calls a function that assigns the
    values instead, in the order of the declarations, and so does a hull shader's patch constant function, which runs on its own. A
    variable whose initializer reads a moved one moves with it.

    ``static const float2 texel = 1.0 / size;`` for a member ``size`` of a constant buffer is a constant only in HLSL:
    it becomes such a variable for every target.

    Metal output writes the other initializers itself. Only one that passes an array it builds,
    ``f(float[2](1.0, 2.0))``, needs a statement ahead of it, so such values move there.
    """
    target = str(target or "").lower()
    if not isinstance(program, A.ShaderNode):
        return 0
    constant_only = target in _CONSTANT_INITIALIZER_TARGETS
    # The other generators initialize a private variable where the entry point starts, but not a constant.
    constants_only = not constant_only and target not in _DECLARED_FIRST_TARGETS
    passed_only = target in _HELPER_ONLY_TARGETS
    first = _first_functions(program)
    if not first:
        # Nothing in a library would set the values, so the generators answer for its initializers.
        return 0
    structs = {
        getattr(struct, "name", None): struct
        for struct in getattr(program, "structs", None) or []
    }
    variables = getattr(program, "global_variables", None) or []
    aliases = _aliases(variables, {})
    functions = functions_without_constants(program, target)
    # The names an initializer may read where it stands.
    readable = _constant_names(program)
    runtime = _runtime_names(program, readable)
    if constants_only and not passed_only and not runtime:
        return 0
    if not constant_only:
        # The generators write the constant buffers behind the variables.
        readable |= _module_names(program) - constant_buffer_names(program)
    if target in _BLOCKS_LAST_TARGETS:
        readable -= _constant_block_names(program)
    assignments = []
    for variable in variables:
        value = getattr(variable, "initial_value", None)
        constant = _is_constant_value(variable, structs, aliases)
        if value is None or not (
            constant
            or ("static" in _qualifiers(variable))
            and _is_private(variable, structs, aliases)
        ):
            continue
        # Rust emits an unwritten static as a module constant. If its value
        # reads per-invocation data, initialize it alongside the other globals.
        reads_runtime = (constant or target == "rust") and _names_any(value, runtime)
        if (
            constants_only
            and not reads_runtime
            and not assignments
            and not (passed_only and passes_a_built_array(value))
        ):
            continue
        if not reads_runtime and not _reads_values(value, readable, functions):
            continue
        variable.initial_value = None
        variable.is_mutable = True
        variable.qualifiers = ["static"]
        readable.discard(variable.name)
        runtime.add(variable.name)
        assignments.append(
            A.ExpressionStatementNode(
                A.AssignmentNode(A.IdentifierNode(variable.name), value, "=")
            )
        )
    if assignments:
        # A function of its own, because a parameter of an entry point may have a variable's name.
        name = _fresh_name("set_global_values", _declared_names(program))
        for function in first:
            call = A.FunctionCallNode(A.IdentifierNode(name), [])
            _prepend(function, [A.ExpressionStatementNode(call)])
        program.functions = list(program.functions or [])
        program.functions.append(
            A.FunctionNode(name, A.PrimitiveType("void"), [], A.BlockNode(assignments))
        )
    return len(assignments)


def _first_functions(program):
    """The entry points of ``program`` and the patch constant functions its hull shaders name."""
    entries = [
        stage.entry_point
        for stage in _stages(program)
        if getattr(stage, "entry_point", None) is not None
    ]
    named = {
        str(getattr(argument, "value", getattr(argument, "name", ""))).strip("\"'")
        for entry in entries
        for attribute in getattr(entry, "attributes", None) or []
        if str(attribute.name).lower() == "patchconstantfunc"
        for argument in attribute.arguments or []
    }
    return entries + [
        function
        for function in iter_functions(program)
        if function.name in named and all(function is not entry for entry in entries)
    ]


def _runtime_names(program, constants):
    """The variables, blocks and block members of ``program`` that are no ``constants``, with the functions that read
    one of them."""
    functions = [
        function
        for function in iter_functions(program)
        if getattr(function, "name", None)
    ]
    declared = {
        getattr(node, "name", None)
        for field in ("constants", "structs")
        for node in getattr(program, field, None) or []
    }
    names = _module_names(program) - constants - declared
    names -= {function.name for function in functions}
    if not names:
        return names
    pending = True
    while pending:
        pending = [
            function
            for function in functions
            if function.name not in names
            and _names_any(getattr(function, "body", None), names)
        ]
        names.update(function.name for function in pending)
    return names


def _names_any(node, names):
    """Whether an identifier in ``node`` is one of ``names``."""
    return node is not None and any(
        isinstance(inner, A.IdentifierNode) and inner.name in names
        for inner in _walk(node)
    )


def _reads_values(node, constants, functions):
    """Whether ``node`` names a value other than ``constants`` or calls one of ``functions``."""
    if isinstance(node, A.IdentifierNode):
        return node.name not in constants and float_limit_constant(node.name) is None
    if isinstance(node, A.FunctionCallNode):
        # The callee is an identifier too, and names no value.
        return call_name(node) in functions or any(
            _reads_values(argument, constants, functions)
            for argument in node.arguments or []
        )
    return isinstance(node, A.ASTNode) and any(
        _reads_values(get_child(node, field, key), constants, functions)
        for field, key in child_slots(node)
    )


def _stages(program):
    stages = getattr(program, "stages", None) or {}
    return list(stages.values()) if isinstance(stages, dict) else list(stages)


def _stage_name(stage):
    value = getattr(stage, "stage", None)
    return str(getattr(value, "value", value) or "stage").lower()


def _qualifiers(node):
    return {str(q).lower() for q in getattr(node, "qualifiers", None) or []}


def _is_private(variable, structs, aliases):
    """A mutable stage-scope value with no storage, interface or resource qualifier."""
    if type(variable) is not A.VariableNode or not getattr(variable, "name", None):
        return False
    if not getattr(variable, "is_mutable", True):
        return False
    if not _qualifiers(variable) <= _PRIVATE_QUALIFIERS:
        return False
    if (
        getattr(variable, "semantic", None)
        or getattr(variable, "attributes", None)
        or getattr(variable, "resource_qualifiers", None)
        or getattr(variable, "is_type_alias", False)
    ):
        return False
    return _is_value_type(getattr(variable, "var_type", None), structs, aliases, set())


def _is_constant_value(variable, structs, aliases):
    """A stage-scope constant of a value type: ``const``, ``static const`` or ``constant`` with an initializer."""
    if type(variable) is not A.VariableNode or not getattr(variable, "name", None):
        return False
    qualifiers = _qualifiers(variable)
    if not qualifiers & _CONSTANT_QUALIFIERS or not qualifiers <= (
        _PRIVATE_QUALIFIERS | _CONSTANT_QUALIFIERS
    ):
        return False
    if getattr(variable, "initial_value", None) is None or (
        getattr(variable, "semantic", None)
        or getattr(variable, "attributes", None)
        or getattr(variable, "resource_qualifiers", None)
        or getattr(variable, "is_type_alias", False)
    ):
        return False
    return _is_value_type(getattr(variable, "var_type", None), structs, aliases, set())


def _is_value_type(type_node, structs, aliases, visiting):
    if isinstance(type_node, A.PrimitiveType) and type_node.name in _SCALAR_NAMES:
        return True
    if isinstance(type_node, A.PrimitiveType):
        # ``vec2<real>`` reads its element type as a primitive named ``real``.
        aliased = (
            None if type_node.name in visiting else _aliased_type(type_node, aliases)
        )
        return aliased is not None and _is_value_type(
            aliased, structs, aliases, visiting | {type_node.name}
        )
    if isinstance(type_node, (A.VectorType, A.MatrixType)):
        return _is_value_type(type_node.element_type, structs, aliases, visiting)
    if isinstance(type_node, A.ArrayType):
        return type_node.size is not None and _is_value_type(
            type_node.element_type, structs, aliases, visiting
        )
    if isinstance(type_node, A.NamedType) and not type_node.generic_args:
        if _SIZED_SCALAR.fullmatch(type_node.name):
            return True
        if type_node.name in visiting:
            return False
        visiting = visiting | {type_node.name}
        struct = structs.get(type_node.name)
        if struct is None:
            if type_node.name not in aliases:
                # Explicit-width vectors such as f16vec2 arrive as named types.
                value = type_from_name(type_node.name)
                return value is not None and value.lanes > 1
            aliased = _aliased_type(type_node, aliases)
            return aliased is not None and _is_value_type(
                aliased, structs, aliases, visiting
            )
        # A program structure sees the program's aliases, never a stage's.
        program_aliases = aliases.get(_PROGRAM_ALIASES, aliases)
        return all(
            _is_value_type(_member_type(member), structs, program_aliases, visiting)
            for member in getattr(struct, "members", None) or []
        )
    return False


_PROGRAM_ALIASES = object()


def _aliases(declarations, program_aliases):
    """Alias names to their declarations, extending ``program_aliases`` (``{}`` for the program's own)."""
    aliases = dict(program_aliases)
    for node in declarations or []:
        if type(node) is A.VariableNode and getattr(node, "is_type_alias", False):
            aliases[node.name] = node
    aliases[_PROGRAM_ALIASES] = program_aliases.get(_PROGRAM_ALIASES, aliases)
    return aliases


def _aliased_type(type_node, aliases):
    """The type a plain alias name stands for, or ``None`` when it names no alias without qualifiers."""
    if isinstance(type_node, A.NamedType) and type_node.generic_args:
        return None
    if not isinstance(type_node, (A.NamedType, A.PrimitiveType)):
        return None
    alias = aliases.get(type_node.name)
    if alias is None or any(
        getattr(alias, field, None)
        for field in ("qualifiers", "attributes", "semantic", "resource_qualifiers")
    ):
        return None
    return getattr(alias, "var_type", None)


def _without_aliases(type_node, aliases, visiting):
    """``type_node`` with every alias it names, directly or as an element type, replaced by the aliased type."""
    aliased = _aliased_type(type_node, aliases)
    if aliased is not None and type_node.name not in visiting:
        return _without_aliases(deepcopy(aliased), aliases, visiting | {type_node.name})
    if isinstance(type_node, (A.VectorType, A.MatrixType, A.ArrayType)):
        type_node.element_type = _without_aliases(
            type_node.element_type, aliases, visiting
        )
    return type_node


def _member_type(member):
    for field in ("member_type", "var_type", "vtype"):
        value = getattr(member, field, None)
        if isinstance(value, A.TypeNode):
            return value
    return None


def _constant_block_names(program):
    """The names of ``program``'s constant buffers and their members, which hold a value only while a shader runs."""
    blocks = list(getattr(program, "cbuffers", None) or [])
    for stage in _stages(program):
        blocks.extend(getattr(stage, "local_cbuffers", None) or [])
    return {
        name
        for block in blocks
        for node in (block, *(getattr(block, "members", None) or []))
        if (name := getattr(node, "name", None))
    }


def _module_names(program):
    names = _constant_block_names(program)
    for field in ("global_variables", "constants", "functions", "structs"):
        for node in getattr(program, field, None) or []:
            names.add(getattr(node, "name", None))
    names.discard(None)
    return names


def _stage_declaration_names(stages, excluded_ids):
    """Names every stage declares, other than the declarations that move."""
    names = set()
    for stage in stages:
        entry = getattr(stage, "entry_point", None)
        if entry is not None:
            names.add(getattr(entry, "name", None))
        for field in ("local_variables", "local_functions", "local_structs"):
            for node in getattr(stage, field, None) or []:
                if id(node) not in excluded_ids:
                    names.add(getattr(node, "name", None))
        for cbuffer in getattr(stage, "local_cbuffers", None) or []:
            names.add(getattr(cbuffer, "name", None))
            names.update(
                getattr(member, "name", None)
                for member in getattr(cbuffer, "members", None) or []
            )
    names.discard(None)
    return names


def _parameters(function):
    return list(getattr(function, "parameters", None) or [])


def _redeclares(function, name):
    if any(getattr(p, "name", None) == name for p in _parameters(function)):
        return True
    return any(
        isinstance(node, A.VariableNode) and node.name == name
        for node in _walk(getattr(function, "body", None))
    )


def _helpers_use(helpers, name):
    return any(
        isinstance(node, A.IdentifierNode) and node.name == name
        for helper in helpers
        for node in _walk(getattr(helper, "body", None))
    )


def _walk(body):
    roots = body if isinstance(body, list) else [body]
    for root in roots:
        if isinstance(root, A.ASTNode):
            yield from root.walk()


def _rename(stage, functions, old, new):
    """Rename the uses of a stage variable in the stage's functions and stage-scope initializers."""
    renamer = _Renamer(None, old, new)
    for function in functions:
        if any(getattr(p, "name", None) == old for p in _parameters(function)):
            continue
        body = getattr(function, "body", None)
        if isinstance(body, list):
            renamer._sequence(body, active=True)
        elif isinstance(body, A.ASTNode):
            renamer._node(body, active=True)
    for variable in getattr(stage, "local_variables", None) or []:
        value = getattr(variable, "initial_value", None)
        if isinstance(value, A.ASTNode):
            renamer._node(value, active=True)


def _prepend(entry, statements):
    body = getattr(entry, "body", None)
    if isinstance(body, list):
        body[:0] = statements
    elif isinstance(body, A.BlockNode):
        body.statements[:0] = statements
    else:
        entry.body = A.BlockNode(list(statements) + ([body] if body else []))
