"""Program-scope variables that a function writes, as private storage where HLSL would make them constant.

An unqualified CrossGL variable of a plain value type at program scope has one copy per invocation, as SPIR-V's
``Private`` storage and a WGSL ``var<private>`` have. HLSL reads a module variable without ``static`` as a member of the
constant buffer ``$Globals`` (HLSL specification, "Storage Class Modifiers"), so ``float counter;`` with
``counter += 1.0;`` in a function is rejected by DXC: "cannot assign to variable 'counter' with const-qualified type".

For the HLSL targets :func:`declare_written_globals` gives each such variable that a function writes the ``static``
qualifier. One that nothing writes keeps its form: the host may set it through ``$Globals``.
"""

from __future__ import annotations

from .. import ast as A
from .stage_varyings import stages
from .structured_layouts import HLSL_TARGETS
from .written_stage_inputs import _declared_names, _written_names

__all__ = ["declare_written_globals", "is_plain_value", "written_global_names"]

_VALUE_TYPES = (A.PrimitiveType, A.VectorType, A.MatrixType)


def is_plain_value(type_node, structs) -> bool:
    """Whether a value of ``type_node`` is numbers only: no resource, pointer or unsized array."""
    if isinstance(type_node, A.ArrayType):
        return type_node.size is not None and is_plain_value(
            type_node.element_type, structs
        )
    if isinstance(type_node, A.NamedType) and type_node.name in structs:
        rest = {name: node for name, node in structs.items() if name != type_node.name}
        return all(
            is_plain_value(getattr(member, "member_type", None), rest)
            for member in structs[type_node.name].members or []
        )
    return isinstance(type_node, _VALUE_TYPES)


def _functions(program):
    """``(function, functions visible to it)`` for every function of ``program``."""
    shared = [f for f in program.functions or [] if isinstance(f, A.FunctionNode)]
    for function in shared:
        yield function, shared
    for stage in stages(program):
        local = [
            f
            for f in getattr(stage, "local_functions", None) or []
            if isinstance(f, A.FunctionNode)
        ]
        entry = getattr(stage, "entry_point", None)
        for function in [*local, entry]:
            if isinstance(function, A.FunctionNode):
                yield function, [*shared, *local]


def declare_written_globals(program, target) -> None:
    """Qualify the written, unqualified program-scope values of ``program`` with ``static`` for HLSL."""
    if str(target or "").lower() not in HLSL_TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return
    structs = {
        struct.name: struct
        for struct in program.structs or []
        if isinstance(struct, A.StructNode)
    }
    variables = {
        variable.name: variable
        for variable in program.global_variables or []
        if isinstance(variable, A.VariableNode)
        and not getattr(variable, "qualifiers", None)
        and not getattr(variable, "attributes", None)
        and getattr(variable, "initial_value", None) is None
        and is_plain_value(variable.var_type, structs)
    }
    if not variables:
        return
    for name in written_global_names(program) & set(variables):
        variables[name].qualifiers = ["static"]


def written_global_names(program) -> set[str]:
    """Names that a function of ``program`` writes and does not declare itself."""
    written = set()
    for function, visible in _functions(program):
        by_name = {}
        for candidate in visible:
            by_name.setdefault(candidate.name, []).append(candidate)
        body = getattr(function, "body", None)
        if body is not None:
            written |= _written_names(body, by_name) - _declared_names(function)
    return written
