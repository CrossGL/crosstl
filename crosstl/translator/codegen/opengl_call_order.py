"""Capture local values before later call arguments overwrite them.

GLSL 4.60 §6.1.1 evaluates arguments once from left to right. Some drivers
defer a simple load (including an inout copy-in or out subscript) until after
the evaluation of the last argument. Declare scratch locals at function entry
but perform the assignments in a comma expression at the call itself, including
in loops and conditional expressions.
"""

from ..ast import (
    ArrayAccessNode,
    AssignmentNode,
    FunctionCallNode,
    IdentifierNode,
    LiteralNode,
    UnaryOpNode,
)
from ..semantics.hub_types import call_name
from .array_utils import format_c_style_array_declaration
from .opengl_values import OpenGLMappedOverloadError


def declare_call_captures(gen, code, index):
    if not gen.current_glsl_precise_captures and not gen.current_glsl_call_captures:
        return code
    declarations = "".join(
        f"    precise {format_c_style_array_declaration(capture_type, name)};\n"
        for capture_type, name in gen.current_glsl_precise_captures or ()
    )
    declarations += "".join(
        f"    {value_type} {name};\n"
        for value_type, name in gen.current_glsl_call_captures
    )
    return code[:index] + declarations + code[index:]


def _writes(gen, node):
    """Direct writes to identifiers, excluding indirect and ambiguous calls."""
    if isinstance(node, FunctionCallNode):
        name = call_name(node)
        functions = gen.glsl_function_overloads_by_name.get(name, ())
        if not functions:
            return
        if len(functions) == 1:
            function = functions[0]
        else:
            try:
                function = gen.resolve_glsl_function_overload(
                    name, node.args, call_node=node
                )
            except OpenGLMappedOverloadError:
                # The argument was already rendered, e.g. as a specialized
                # intrinsic. Never infer its writes from an ambiguous name.
                return
        parameters = getattr(function, "parameters", ())
        for param, arg in zip(parameters, node.args):
            if isinstance(arg, IdentifierNode) and {"out", "inout"}.intersection(
                gen.glsl_parameter_qualifiers(param)
            ):
                yield arg.name
        return
    if isinstance(node, UnaryOpNode) and node.operator in {"++", "--"}:
        target = node.operand
    elif isinstance(node, AssignmentNode):
        target = node.target
    else:
        return
    if isinstance(target, IdentifierNode):
        yield target.name


def _temporary(gen, value_type):
    name = gen.glsl_precise_synthetic_name("crossglArgument")
    captures = gen.current_glsl_precise_captures
    if captures is None:
        captures = gen.current_glsl_call_captures
    captures.append((value_type, name))
    return name


def ordered_call(gen, callee, function, arguments, rendered):
    """Stabilize leading local reads only, never move one past an earlier effect."""
    if (
        len(arguments) < 2
        or len(arguments) != len(rendered)
        or gen.current_glsl_call_captures is None
        or not isinstance(arguments[0], (IdentifierNode, ArrayAccessNode, LiteralNode))
    ):
        return None
    if function is None and callee not in {"min", "max", "clamp"}:
        # Only these built-ins are known here to take values. Never turn
        # an atomic target into a copy of the memory being updated.
        return None
    writes = {
        name: i
        for i, node in enumerate(arguments)
        if i and isinstance(node, (FunctionCallNode, AssignmentNode, UnaryOpNode))
        for name in _writes(gen, node)
    }
    if not writes:
        return None
    if function is None:
        modes = [()] * len(arguments)
    else:
        parameters = getattr(function, "parameters", ())
        if len(parameters) != len(arguments):
            return None
        modes = [gen.glsl_parameter_qualifiers(param) for param in parameters]

    captures = []
    writeback = None
    result = None
    for i, arg in enumerate(arguments[:-1]):
        if isinstance(arg, LiteralNode):
            continue
        # For an out argument only the location is evaluated at its turn.
        index = (
            "out" in modes[i]
            and isinstance(arg, ArrayAccessNode)
            and isinstance(arg.array, IdentifierNode)
        )
        value = arg.index if index else arg
        if not isinstance(value, IdentifierNode):
            break
        if "out" in modes[i] and not index:
            continue
        name = value.name
        if writes.get(name, -1) <= i or name not in gen.local_variable_types:
            continue
        info = gen.glsl_value_type_info(gen.local_variable_types[name])
        if not info or info["narrow"]:
            continue
        source = gen.generate_expression(value)
        if not source.isidentifier():
            break
        if index:
            base = gen.generate_expression(arg.array)
            if not base.isidentifier() or rendered[i] != f"{base}[{source}]":
                continue
        elif rendered[i] != source:
            continue

        if "inout" in modes[i]:
            # A second writeback could alias this one. Leave the copy-out
            # order to GLSL unless this is the sole output.
            if sum(bool({"out", "inout"}.intersection(mode)) for mode in modes) != 1:
                continue
            return_type = gen.type_name_string(function.return_type)
            if return_type != "void":
                returned = gen.glsl_value_type_info(return_type)
                if not returned or returned["narrow"]:
                    continue
                result = _temporary(gen, returned["mapped"])
        saved = _temporary(gen, info["mapped"])
        captures.append(f"{saved} = {source}")
        rendered[i] = f"{base}[{saved}]" if index else saved
        if "inout" in modes[i]:
            writeback = f"{source} = {saved}"

    if not captures:
        return None
    call = f"{callee}({', '.join(rendered)})"
    captures.append(f"{result} = {call}" if result else call)
    if writeback:
        captures.append(writeback)
    if result:
        captures.append(result)
    return f"({', '.join(captures)})"
