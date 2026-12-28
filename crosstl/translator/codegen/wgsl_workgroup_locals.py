"""Workgroup variables that a CrossGL entry point declares in its body, which WGSL declares at module scope.

MSL declares threadgroup memory as a variable of the kernel function's scope, ``threadgroup float tile[256];``
(MSL section 4.4, ``threadgroup`` address space), and the CrossGL importer keeps the declaration there with its
``threadgroup`` qualifier. WGSL declares ``var<workgroup>`` at module scope only (WGSL section 7.3, ``var``
declarations); a function-scope ``var`` holds one value per invocation, so a local emitted in place would give every
invocation a private array and lose each write that another invocation of the workgroup makes.

:func:`hoist_workgroup_locals` moves each workgroup local of an entry point to the program's module-scope
variables, keeping its name when no other declaration of the program uses it and taking a fresh one otherwise, and
renames the entry's references. :class:`WGSLWorkgroupLocalError` refuses what the move cannot keep:

- a workgroup local of a helper function, which one module-scope variable would share between calls;
- one with an initializer, which a workgroup variable cannot have (WGSL section 7.3);
- one whose name the entry declares more than once, or uses for a module-scope variable as well, whose references the
  move could not tell apart;
- one whose type names a value the entry declares, which module scope cannot see. A ``const`` local with an integer
  literal is written as the literal.
"""

from __future__ import annotations

from collections import Counter

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from ..semantics.hub_types import call_name
from ..semantics.structured_layouts import _substitute

__all__ = [
    "WGSLWorkgroupLocalError",
    "hoist_workgroup_locals",
    "workgroup_array_storage",
]

WORKGROUP_QUALIFIERS = frozenset({"threadgroup", "workgroup", "shared", "groupshared"})
_DECLARATIONS = (
    A.VariableNode,
    A.ParameterNode,
    A.FunctionNode,
    A.StructNode,
    A.ConstantNode,
)


class WGSLWorkgroupLocalError(TranslationDiagnostic):
    """A function-scope workgroup variable that WGSL output cannot move to module scope."""

    def __init__(self, name, function, reason, detail):
        self.variable_name = name
        self.function_name = function
        self.refusal = reason
        self.missing_capabilities = ("wgsl.function-scope-workgroup-variable",)
        super().__init__(
            f"WGSL target cannot declare workgroup variable '{name}' of '{function}' at module scope, where WGSL "
            f"declares workgroup memory: {detail}",
            target="wgsl",
            code=f"{CODE_PREFIX}wgsl-workgroup-local-{reason}",
        )


def _stages(program):
    stages = getattr(program, "stages", None) or {}
    return list(stages.values()) if hasattr(stages, "values") else list(stages)


def _is_workgroup_local(node) -> bool:
    return isinstance(node, A.VariableNode) and any(
        str(qualifier).lower() in WORKGROUP_QUALIFIERS
        for qualifier in getattr(node, "qualifiers", None) or []
    )


def _walk(node):
    return node.walk() if hasattr(node, "walk") else ()


def _declared_names(node) -> Counter:
    return Counter(
        found.name
        for found in _walk(node)
        if isinstance(found, _DECLARATIONS) and isinstance(found.name, str)
    )


def _functions(program, entry_stage):
    """Every function of ``program``, each with whether it is a stage's entry point or a top-level entry."""
    found = [
        (function, bool(entry_stage(function)))
        for function in getattr(program, "functions", None) or []
    ]
    for stage in _stages(program):
        entry = getattr(stage, "entry_point", None)
        for function in getattr(stage, "local_functions", None) or []:
            found.append((function, function is entry))
        if entry is not None and all(function is not entry for function, _ in found):
            found.append((entry, True))
    return [
        (function, is_entry)
        for function, is_entry in found
        if isinstance(function, A.FunctionNode)
    ]


def _remove_statement(body, statement) -> None:
    for block in _walk(body):
        statements = getattr(block, "statements", None)
        if isinstance(statements, list) and any(
            item is statement for item in statements
        ):
            statements[:] = [item for item in statements if item is not statement]
            return


def _fresh_name(base, taken) -> str:
    index = 1
    while f"{base}_{index}" in taken:
        index += 1
    name = f"{base}_{index}"
    taken.add(name)
    return name


def _check_hoistable(local, function, entry_names, module_names) -> None:
    name = local.name
    if local.initial_value is not None:
        raise WGSLWorkgroupLocalError(
            name,
            function.name,
            "initializer",
            "a workgroup variable has no initializer",
        )
    if entry_names[name] > 1 or (
        name in module_names and not _hides_the_module(local, function)
    ):
        raise WGSLWorkgroupLocalError(
            name,
            function.name,
            "ambiguous-name",
            "another declaration of the name would be renamed with it",
        )
    referenced = {
        found.name
        for found in _walk(local.var_type)
        if isinstance(found, A.IdentifierNode)
    }
    local_names = sorted(name for name in referenced if entry_names[name])
    if local_names:
        raise WGSLWorkgroupLocalError(
            name,
            function.name,
            "local-dimension",
            "its type names "
            + ", ".join(local_names)
            + ", which the entry point declares",
        )


def _hides_the_module(local, function) -> bool:
    """Whether every use of the name of ``local`` in ``function`` means ``local``, not a variable of the module."""
    for statement in getattr(function.body, "statements", None) or []:
        if statement is local:
            return True
        if any(
            isinstance(found, A.IdentifierNode) and found.name == local.name
            for found in _walk(statement)
        ):
            return False
    return False


def _constant_locals(function) -> dict:
    """The integer literals of the function's ``const`` locals, by name, for a name with one declaration."""
    names = _declared_names(function)
    return {
        node.name: node.initial_value
        for node in _walk(function.body)
        if isinstance(node, A.VariableNode)
        and names[node.name] == 1
        and isinstance(node.initial_value, A.LiteralNode)
        and type(node.initial_value.value) is int  # noqa: E721 - not bool
        and _is_constant(node)
    }


def _is_constant(node) -> bool:
    return not node.is_mutable or "const" in (node.qualifiers or [])


def _rename(body, old, new) -> None:
    for found in _walk(body):
        if isinstance(found, A.IdentifierNode) and found.name == old:
            found.name = new


def hoist_workgroup_locals(program, entry_stage) -> int:
    """Move the workgroup locals of ``program``'s entry points to module scope, in place; return the count.

    ``entry_stage(function)`` names the stage a top-level function is the entry point of, or returns ``None``.
    """
    if program is None:
        return 0
    functions = _functions(program, entry_stage)
    hoisted = []
    for function, is_entry in functions:
        locals_ = [node for node in _walk(function.body) if _is_workgroup_local(node)]
        if locals_ and not is_entry:
            raise WGSLWorkgroupLocalError(
                locals_[0].name,
                function.name,
                "helper-function",
                "only an entry point's workgroup locals have one instance per workgroup",
            )
        if locals_:
            hoisted.append((function, locals_))
    if not hoisted:
        return 0
    declared = _declared_names(program)
    in_functions = Counter()
    for function, _ in functions:
        in_functions.update(_declared_names(function))
    module_names = {
        name for name, total in declared.items() if total > in_functions[name]
    }
    taken = set(declared)
    count = 0
    for function, locals_ in hoisted:
        entry_names = _declared_names(function)
        constants = _constant_locals(function)
        for local in locals_:
            local.var_type = local.vtype = _substitute(local.var_type, constants)
            _check_hoistable(local, function, entry_names, module_names)
        for local in locals_:
            name = local.name
            if declared[name] > 1:
                local.name = _fresh_name(name, taken)
                _rename(function.body, name, local.name)
            _remove_statement(function.body, local)
            program.global_variables.append(local)
            count += 1
    return count


def _literal_integer(expr, value):
    number = expr.value if isinstance(expr, A.LiteralNode) else expr
    return (type(number) is int and number == value) or number == str(value)


def _single_invocation(program, generator):
    """Only one compute entry, with no way to specialize the size at dispatch."""
    stages = _stages(program)
    if len(stages) != 1 or stages[0].stage != A.ShaderStage.COMPUTE:
        return False
    stage = stages[0]
    return (
        stage.entry_point is not None
        and not generator.workgroup_size_constants()
        and generator.stage_workgroup_size_values(stage) == ("1", "1", "1")
        and all(
            not entry or function is stage.entry_point
            for function, entry in _functions(program, generator._function_stage_name)
        )
    )


def _small_fixed_array(value):
    """Avoid moving large tiles into per-invocation storage."""
    count = 1
    while isinstance(value, A.ArrayType):
        size = value.size
        if isinstance(size, A.LiteralNode):
            size = size.value
        if type(size) is not int or not 1 <= size <= 16:
            return False
        count *= size
        value = value.element_type
    return 1 < count <= 16


def _requires_workgroup_address(node, generator):
    if isinstance(node, A.UnaryOpNode):
        return node.operator == "&"
    if isinstance(node, A.FunctionCallNode):
        return generator.semantic_key(call_name(node)) == "workgroupuniformload"
    if isinstance(node, A.ParameterNode):
        return isinstance(node.param_type, A.PointerType) or any(
            str(q).lower() in {"out", "inout", "ref"} for q in node.qualifiers
        )
    return False


def workgroup_array_storage(program, generator, variables):
    """Pick scalar and private representations for small shared arrays.

    A shared scalar preserves the element's address and sharing when every
    access selects element zero. In a fixed one-invocation workgroup a
    private array has the same lifetime and zero initialization, including
    across calls to helpers. Both avoid invalid ArrayStride decorations on
    Workgroup arrays in Naga's SPIR-V output.
    """
    candidates = {
        var.name: var
        for var in variables
        if _is_workgroup_local(var)
        and all(str(q).lower() in WORKGROUP_QUALIFIERS for q in var.qualifiers)
        and not var.resource_qualifiers
        and isinstance(var.var_type, A.ArrayType)
        and var.initial_value is None
        and not var.attributes
    }
    if not candidates:
        return set(), set()
    scalar = {
        name
        for name, var in candidates.items()
        if _literal_integer(var.var_type.size, 1)
        and isinstance(var.var_type.element_type, A.PrimitiveType)
        and var.var_type.element_type.name in {
            "float",
            "int",
            "uint",
            "f32",
            "i32",
            "u32",
        }
    }
    private = {
        name
        for name, var in candidates.items()
        if _small_fixed_array(var.var_type)
        and not generator.declares_atomic_memory(None, name, var.var_type)
    }
    if private and not _single_invocation(program, generator):
        private.clear()
    if not scalar and not private:
        return set(), set()

    indexed = set()
    for parent in _walk(program):
        if isinstance(parent, A.IdentifierNode):
            continue
        if private and _requires_workgroup_address(parent, generator):
            private.clear()
        name = getattr(parent, "name", None)
        if isinstance(name, str) and candidates.get(name) is not parent:
            candidates.pop(name, None)
        for child in parent.child_nodes():
            if not isinstance(child, A.IdentifierNode) or child.name not in candidates:
                continue
            if isinstance(parent, A.ArrayAccessNode) and parent.array_expr is child:
                indexed.add(child.name)
                if not _literal_integer(parent.index_expr, 0):
                    scalar.discard(child.name)
            else:
                del candidates[child.name]
        if not candidates or not (scalar or private):
            break
    indexed.intersection_update(candidates)
    return scalar & indexed, private & indexed
