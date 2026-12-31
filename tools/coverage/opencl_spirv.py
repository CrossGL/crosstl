"""Storage arguments of anonymous GLSL blocks imported from SPIR-V."""

from __future__ import annotations

import re

from . import opencl_from_gles, opencl_named, scalar_operators

_ARGUMENTS = ("_", "cgl_0", "cgl_1")
_INDEX = "    i = ((uint)(get_global_id(0)));\n"
_LOCALS = re.compile(r"(?:    \w+ \w+(?:\[\d+\])*;\n)+")
_ALIASES = re.compile(r"\b(?:_|cgl_\d+)\b")


def bindings(assembly, names):
    """Return the source bindings in OpVariable order, without consulting the translation."""
    from tests.conformance import vulkan_resources
    from tests.conformance.interface import InterfaceChanged

    from . import execution

    if names not in (["fin"], ["iin"], ["fin", "iin"]):
        return ()
    count = len(names) + 1
    # Only the one-invocation GLSL templates made of scalar runtime arrays.
    modes = re.findall(r"OpExecutionMode(?:Id)? %\S+ (.+)", assembly)
    strides = re.findall(r"OpDecorate %\S+ ArrayStride (.+)", assembly)
    offsets = re.findall(r"OpMemberDecorate %\S+ 0 Offset (.+)", assembly)
    if (
        modes != ["LocalSize 1 1 1"]
        or strides != ["4"] * count
        or offsets != ["0"] * count
    ):
        return ()
    try:
        slots = vulkan_resources.buffer_bindings(assembly)
    except InterfaceChanged:
        return ()
    if slots != {(0, binding): "inout" for binding in range(count)}:
        return ()
    # Reject duplicate views of one descriptor and any uniform or image resource.
    definitions, buffers = execution._spirv_buffers(assembly)
    resources = [
        operands[1]
        for opcode, operands in definitions.values()
        if opcode == "OpVariable"
        and len(operands) > 1
        and operands[1]
        in {"StorageBuffer", "Uniform", "UniformConstant", "PushConstant", "Workgroup"}
    ]
    if resources != ["StorageBuffer"] * count or len(buffers) != count:
        return ()
    for element, name in zip(buffers, [*names, "outp"]):
        expected = (
            ("OpTypeInt", ["32", "1"]) if name == "iin" else ("OpTypeFloat", ["32"])
        )
        if definitions[element] != expected:
            return ()
    return tuple(binding for _, binding in slots)


def bounded(source, names, order, name):
    """Check the kernel signature and addresses against the source's resource order."""
    if names not in (["fin"], ["iin"], ["fin", "iin"]):
        return False
    roles = [*names, "outp"]
    if (
        not isinstance(order, (tuple, list))
        or any(type(slot) is not int for slot in order)
        or sorted(order) != list(range(len(roles)))
    ):
        return False
    if not source.startswith(opencl_from_gles._HEADER):
        return False
    aliases = {param: roles[slot] for param, slot in zip(_ARGUMENTS, order)}
    parameters = ", ".join(
        f"__global {'int' if role == 'iin' else 'float'}* {param}"
        for param, role in aliases.items()
    )
    entry = f"{opencl_from_gles._ENTRY}({parameters}) {{\n"
    helpers, found, kernel = source[len(opencl_from_gles._HEADER) :].partition(entry)
    declarations, indexed, body = kernel.partition(_INDEX)
    if not (found and indexed and _LOCALS.fullmatch(declarations)):
        return False
    if declarations.count("    uint i;\n") != 1 or _ALIASES.search(
        helpers + declarations
    ):
        return False
    if re.search(r"\b(?:fin|iin|outp)\b", body):
        return False
    # Use logical names only in the address proof. PoCL compiles the original.
    body = _ALIASES.sub(lambda m: aliases.get(m[0], "#"), body)
    body = scalar_operators.block_stores(body, name, unsuffixed=True)
    return opencl_named._private(helpers, body, opencl_named._TARGET)
