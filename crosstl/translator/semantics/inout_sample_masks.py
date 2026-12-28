"""A fragment entry point's sample mask parameters, as the input, the local variable and the output of the target.

HLSL lets a pixel shader take ``inout uint coverage : SV_Coverage``, which starts as the coverage of the pixel and
leaves as the mask it writes. GLSL, SPIR-V and Slang have two variables for it, the input ``gl_SampleMaskIn`` and the
output ``gl_SampleMask``. The entry point takes both. Its body works on a local variable that starts as the input, and
writes the output where it returns.

GLSL's two variables are arrays of ``int`` (GLSL 4.60 section 7.1.5), while HLSL's mask is a ``uint`` and rust-gpu's a
``[u32; 1]``. For GLSL the parameter is therefore a local variable of its own type, which starts as word 0 of
``gl_SampleMaskIn`` unless it is ``out``, and is written to word 0 of ``gl_SampleMask`` where the entry point returns
unless it is an input.

HLSL and Slang expose a single uint on SV_Coverage. Keep an output array local
to the entry point, then copy word zero to that scalar at every return.
"""

from __future__ import annotations

import copy

from .. import ast as A
from ..codegen.generic_pointer_spaces import program_function_nodes
from ..refusals import DirectXRefusal, SlangRefusal
from .hlsl_unsigned_system_values import TARGETS as HLSL_TARGETS
from .hub_types import call_name
from .rewrite import call, child_slots, get_child, set_child
from .stage_varyings import stage_name
from .storage_blocks import _walk

__all__ = [
    "entry_local_names",
    "place_slang_mask_word",
    "separate_inout_sample_masks",
    "write_at_returns",
]

_TARGETS = frozenset({"vulkan", "slang"})
_GLSL_TARGETS = frozenset({"opengl", "glsl", "gles", "essl", "webgl"})
_NAMES = frozenset({"gl_samplemask", "sv_coverage"})
_INPUT_NAMES = frozenset({"gl_samplemaskin", "sample_mask_in"})


def _write_before_returns(statement, written):
    if isinstance(statement, A.BlockNode):
        statement.statements = [
            node
            for child in statement.statements
            for node in (
                (*copy.deepcopy(written), child)
                if isinstance(child, A.ReturnNode)
                else (child,)
            )
        ]
    for field, key in list(child_slots(statement)):
        child = get_child(statement, field, key)
        if isinstance(child, A.ReturnNode) and not isinstance(statement, A.BlockNode):
            child = A.BlockNode([*copy.deepcopy(written), child])
            set_child(statement, field, key, child)
        elif isinstance(child, A.ASTNode):
            _write_before_returns(child, written)


def write_at_returns(body, written) -> None:
    """Put the statements ``written`` wherever the entry point's ``body`` returns, its end included."""
    _write_before_returns(body, written)
    if not body.statements or not isinstance(body.statements[-1], A.ReturnNode):
        body.statements.extend(written)


def entry_local_names(function, name, *suffixes) -> list[str]:
    """``name`` with each of ``suffixes``, as names that the entry point ``function`` does not use."""
    taken = {p.name for p in function.parameters} | {
        getattr(node, "name", None) for node in _walk(function.body)
    }
    names = []
    for suffix in suffixes:
        made = f"{name}{suffix}"
        while made in taken:
            made += "_"
        names.append(made)
    return names


def _changes(value, local, functions):
    """Whether ``value`` passes ``local`` to a parameter that a function of the program may write."""
    for node in _walk(value) if isinstance(value, A.ASTNode) else ():
        declared = functions.get(call_name(node)) if _is_call(node) else None
        for parameter, argument in zip(
            getattr(declared, "parameters", None) or [],
            getattr(node, "arguments", None) or [],
        ):
            qualifiers = {str(q).lower() for q in parameter.qualifiers or []}
            passes = any(getattr(n, "name", None) == local for n in _walk(argument))
            if passes and qualifiers & {"out", "inout"}:
                return True
    return False


def _is_call(node):
    return isinstance(node, A.FunctionCallNode)


def _hold_changing_results(statement, local, function, functions):
    """Evaluate a returned value that changes ``local`` before the return, where the mask can be written after it."""
    for field, key in list(child_slots(statement)):
        child = get_child(statement, field, key)
        if isinstance(child, A.ReturnNode) and _changes(child.value, local, functions):
            (name,) = entry_local_names(function, local, "_result")
            held = A.VariableNode(
                name, copy.deepcopy(function.return_type), child.value
            )
            child.value = A.IdentifierNode(name)
            if isinstance(statement, A.BlockNode):
                statement.statements.insert(statement.statements.index(child), held)
            else:
                set_child(statement, field, key, A.BlockNode([held, child]))
        elif isinstance(child, A.ASTNode):
            _hold_changing_results(child, local, function, functions)


def _separate(function, index, parameter, attribute):
    local = parameter.name
    given_name, parameter.name = entry_local_names(function, local, "_in", "_out")
    given = A.ParameterNode(
        given_name,
        parameter.param_type,
        attributes=[A.AttributeNode("gl_SampleMaskIn", [])],
    )
    attribute.name = "gl_SampleMask"
    parameter.qualifiers = [
        "out" if str(q).lower() == "inout" else q for q in parameter.qualifiers
    ]
    function.parameters.insert(index, given)
    written = A.AssignmentNode(
        A.IdentifierNode(parameter.name), A.IdentifierNode(local), "="
    )
    write_at_returns(function.body, [A.ExpressionStatementNode(written)])
    declared = A.VariableNode(
        local, copy.deepcopy(parameter.param_type), A.IdentifierNode(given_name)
    )
    function.body.statements.insert(0, declared)


def _is_scalar(type_node, name=None):
    spelled = getattr(type_node, "name", None)
    return isinstance(type_node, A.PrimitiveType) and spelled in (
        (name,) if name else ("int", "uint")
    )


def _place_in_local(function, index, parameter, attribute, reads, writes):
    """Make the mask ``parameter`` of ``function`` a local variable that GLSL's mask arrays start and receive."""
    local, declared_type = parameter.name, parameter.param_type
    element = declared_type
    if isinstance(declared_type, A.ArrayType):
        element = declared_type.element_type

    def word():
        name = A.IdentifierNode(local)
        if element is declared_type:
            return name
        return A.ArrayAccessNode(name, A.LiteralNode(0, A.PrimitiveType("int")))

    leading = [A.VariableNode(local, copy.deepcopy(declared_type))]
    if reads:
        (parameter.name,) = entry_local_names(function, local, "_in")
        parameter.param_type = A.PrimitiveType("int")
        parameter.qualifiers = []
        attribute.name = "gl_SampleMaskIn"
        given = call(element.name, [A.IdentifierNode(parameter.name)])
        start = A.AssignmentNode(word(), given, "=")
        leading.append(A.ExpressionStatementNode(start))
    else:
        del function.parameters[index]
    if writes:
        mask = A.ArrayAccessNode(
            A.IdentifierNode("gl_SampleMask"),
            A.LiteralNode(0, A.PrimitiveType("int")),
        )
        written = A.AssignmentNode(mask, call("int", [word()]), "=")
        write_at_returns(function.body, [A.ExpressionStatementNode(written)])
    function.body.statements[:0] = leading


def _place_glsl_mask(function, index, parameter, attribute):
    qualifiers = {str(q).lower() for q in parameter.qualifiers or []}
    writes = bool(qualifiers & {"out", "inout"})
    reads = not writes or "inout" in qualifiers
    declared_type = parameter.param_type
    if isinstance(declared_type, A.ArrayType):
        size = getattr(declared_type.size, "value", declared_type.size)
        placed = str(size) == "1" and _is_scalar(declared_type.element_type)
    else:
        # The generator writes a scalar input and an ``out int`` itself.
        placed = _is_scalar(declared_type) and writes
        placed = placed and (reads or not _is_scalar(declared_type, "int"))
    if placed:
        _place_in_local(function, index, parameter, attribute, reads, writes)


def place_slang_mask_word(function, parameter):
    """Expose one uint on SV_Coverage and keep the original word array inside the entry."""
    array = parameter.param_type
    if not isinstance(array, A.ArrayType):
        return
    _place_mask_word(function, parameter, array, "slang")


def _place_mask_word(function, parameter, array, target):
    size = getattr(array.size, "value", array.size)
    if str(size) != "1" or not _is_scalar(array.element_type):
        reason = "SV_Coverage requires a single 32-bit integer mask word"
        if target == "slang":
            raise SlangRefusal(f"Slang {reason}")
        raise DirectXRefusal(f"DirectX {reason}")

    local = parameter.name
    (name,) = entry_local_names(function, local, "_word")
    parameter.name = name
    parameter.param_type = A.PrimitiveType("uint")
    qualifiers = {str(q).lower() for q in parameter.qualifiers or []}
    writes = bool(qualifiers & {"out", "inout"})
    signed = _is_scalar(array.element_type, "int")

    def word():
        return A.ArrayAccessNode(
            A.IdentifierNode(local), A.LiteralNode(0, A.PrimitiveType("int"))
        )

    leading = [A.VariableNode(local, array)]
    if not writes or "inout" in qualifiers:
        value = A.IdentifierNode(name)
        start = A.AssignmentNode(word(), call("int", [value]) if signed else value, "=")
        leading.append(A.ExpressionStatementNode(start))
    if writes:
        value = call("uint", [word()]) if signed else word()
        store = A.AssignmentNode(A.IdentifierNode(name), value, "=")
        write_at_returns(function.body, [A.ExpressionStatementNode(store)])
    function.body.statements[:0] = leading


def separate_inout_sample_masks(program, target) -> None:
    """Split the sample masks of ``program``'s fragment entry points for a ``target`` with two variables."""
    glsl = target in _GLSL_TARGETS
    hlsl = target in HLSL_TARGETS
    if not glsl and not hlsl and target not in _TARGETS:
        return
    names = _NAMES | _INPUT_NAMES if glsl or target == "slang" else _NAMES
    functions = None
    for stage in (getattr(program, "stages", None) or {}).values():
        if hlsl and stage_name(stage) != "fragment":
            continue
        function = getattr(stage, "entry_point", None)
        if not isinstance(getattr(function, "body", None), A.BlockNode):
            continue
        for parameter in list(function.parameters or []):
            attribute = next(
                (a for a in parameter.attributes or [] if str(a.name).lower() in names),
                None,
            )
            if attribute is None:
                continue
            if hlsl and not (
                isinstance(parameter.param_type, A.ArrayType)
                and "out" in {str(q).lower() for q in parameter.qualifiers or []}
            ):
                continue
            if functions is None:
                functions = {f.name: f for f in program_function_nodes(program)}
            _hold_changing_results(function.body, parameter.name, function, functions)
            if hlsl:
                _place_mask_word(function, parameter, parameter.param_type, target)
                continue
            index = function.parameters.index(parameter)
            if glsl:
                _place_glsl_mask(function, index, parameter, attribute)
                continue
            if target == "slang":
                place_slang_mask_word(function, parameter)
            if "inout" in {str(q).lower() for q in parameter.qualifiers or []}:
                _separate(function, index, parameter, attribute)
