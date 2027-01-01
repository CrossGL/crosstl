"""Write the fixed-sampler records of :mod:`..semantics.fixed_samplers` into a generated artifact.

Each record names a sampler that replaced a fixed sampler state, with the state the host must give it. The generator
adds the register (HLSL, Slang), descriptor set and binding (SPIR-V, Slang) or group and binding (WGSL) it emitted for that sampler, read back from its own
output, and writes the records the artifact uses as its ``crosstl-fixed-samplers`` header. A sampler the artifact
uses but does not declare under its recorded name is refused, because a host could not bind its state.
"""

from __future__ import annotations

import json
import re

from ..artifact_contracts import FIXED_SAMPLER_PREFIX, with_artifact_contract_header
from ..ast import FunctionNode, IdentifierNode
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from ..semantics.fixed_samplers import ANNOTATION, fixed_sampler_header
from ..semantics.rewrite import child_slots, get_child
from .glsl_vulkan_descriptor_sets import opengl_binding_pattern, opengl_binding_value

__all__ = [
    "FixedSamplerBindingError",
    "fixed_sampler_records",
    "parse_fixed_sampler_contract",
    "with_glsl_fixed_samplers",
    "with_hlsl_fixed_samplers",
    "with_slang_fixed_samplers",
    "with_spirv_fixed_samplers",
    "with_wgsl_fixed_samplers",
]


class FixedSamplerBindingError(TranslationDiagnostic):
    """A fixed sampler the artifact uses without a declaration the host could bind its state to."""

    def __init__(self, target, name):
        self.missing_capabilities = (f"{target}.fixed-sampler-binding",)
        super().__init__(
            f"fixed sampler '{name}' is used but not declared under that name, so its state cannot be bound",
            target=target,
            code=f"{CODE_PREFIX}{target}-fixed-sampler-binding-missing",
        )


def fixed_sampler_records(ast):
    """The fixed-sampler records ``ast`` carries, copied so a generator can complete them."""
    annotations = getattr(ast, "annotations", None) or {}
    return [dict(record) for record in annotations.get(ANNOTATION) or []]


def _referenced_names(ast, functions=None):
    """The identifiers ``ast`` reads, only in the functions named ``functions`` unless that is ``None``."""
    names, stack, seen = set(), [ast], set()
    while stack:
        node = stack.pop()
        if isinstance(node, list):
            stack.extend(node)
            continue
        if node is None or id(node) in seen or not hasattr(node, "__dict__"):
            continue
        seen.add(id(node))
        if isinstance(node, IdentifierNode):
            names.add(node.name)
        elif isinstance(node, FunctionNode) and not (
            functions is None or node.name in functions
        ):
            continue
        stack.extend(get_child(node, field, key) for field, key in child_slots(node))
    return names


def _used(records, ast, functions=None):
    if type(records) is list and not records:
        return []
    names = _referenced_names(ast, functions)
    return [record for record in records if record["name"] in names]


def _readers(ast, name):
    """The functions of ``ast`` that read ``name`` themselves."""
    return sorted(
        function.name
        for function in getattr(ast, "functions", None) or []
        if name in _referenced_names(function)
    )


def with_hlsl_fixed_samplers(code, records, ast):
    """``code`` with a ``// crosstl-fixed-samplers:`` header for each fixed sampler it uses."""
    resolved = []
    for record in _used(records, ast):
        name = re.escape(record["name"])
        match = re.search(
            rf"\b(?:SamplerState|SamplerComparisonState)\s+{name}\s*:\s*register\(\s*(s\d+)"
            r"\s*(?:,\s*space(\d+)\s*)?\)",
            code,
        )
        if match is None:
            raise FixedSamplerBindingError("directx", record["name"])
        record.update(register=match.group(1), space=int(match.group(2) or 0))
        resolved.append(record)
    if not resolved:
        return code
    return with_artifact_contract_header(code, fixed_sampler_header(resolved))


def with_slang_fixed_samplers(code, records, ast):
    """Slang ``code`` with the header: the register of each sampler for Direct3D, its set and binding for Vulkan."""
    resolved = []
    for record in _used(records, ast):
        match = re.search(
            r"\[\[vk::binding\((\d+), (\d+)\)\]\]\s*(?:SamplerState|SamplerComparisonState)\s+"
            rf"{re.escape(record['name'])}\s*:\s*register\((s\d+)(?:, space(\d+))?\)",
            code,
        )
        if match is None:
            raise FixedSamplerBindingError("slang", record["name"])
        binding, group, register, space = match.groups()
        record.update(binding=int(binding), set=int(group))
        record.update(register=register, space=int(space or 0))
        resolved.append(record)
    if not resolved:
        return code
    return with_artifact_contract_header(code, fixed_sampler_header(resolved))


def with_wgsl_fixed_samplers(code, records, ast, name_of):
    """WGSL ``code`` with the header: the group and binding of each sampler, which ``name_of`` spells in WGSL."""
    resolved = []
    for record in _used(records, ast):
        name = name_of(record["name"])
        match = re.search(
            rf"@group\((\d+)\) @binding\((\d+)\)\s*var {re.escape(name)}: sampler(?:_comparison)?;",
            code,
        )
        if match is None:
            raise FixedSamplerBindingError("wgsl", record["name"])
        record.update(name=name, group=int(match.group(1)), binding=int(match.group(2)))
        resolved.append(record)
    if not resolved:
        return code
    return with_artifact_contract_header(code, fixed_sampler_header(resolved))


def with_glsl_fixed_samplers(code, records, pairs, ast, functions=None, name_of=str):
    """GLSL ``code`` with a ``// crosstl-fixed-samplers:`` header naming the combined uniforms of each sampler.

    OpenGL GLSL has no separate samplers: each texture read through a sampler state is a combined uniform
    (:mod:`.sampler_pairs`), and the host binds a sampler object with that state to the uniform's texture unit
    (OpenGL 4.6 section 8.2). Each record lists those uniforms, with the unit the declaration names. A sampler that no
    function in ``functions``, those the entry points reach, reads belongs to no uniform and needs no state.

    A program without an entry point (``functions`` is ``None``) has functions that take the combined sampler from their
    caller. Its record names those functions instead, as ``name_of`` spells them: the caller's uniform needs the state.
    """
    resolved = []
    for record in _used(records, ast, functions):
        uniforms = []
        for pair in pairs or ():
            if pair.get("sampler") != record["name"] or pair["uniform"] in (
                entry["uniform"] for entry in uniforms
            ):
                continue
            # The layout may name the unit through the Vulkan/OpenGL binding macro of a non-zero descriptor set.
            match = re.search(
                rf"layout\((?:[^()]|\([^()]*\))*?{opengl_binding_pattern()}"
                rf"(?:[^()]|\([^()]*\))*\)\s*uniform\s+\w+\s+"
                rf"{re.escape(pair['uniform'])}\b",
                code,
            )
            uniforms.append(
                {
                    "uniform": pair["uniform"],
                    "texture": pair["texture"],
                    "unit": opengl_binding_value(match) if match else None,
                }
            )
        if not uniforms and functions is None:
            record.update(functions=[*map(name_of, _readers(ast, record["name"]))])
        elif not uniforms:
            raise FixedSamplerBindingError("opengl", record["name"])
        record.update(uniforms=uniforms)
        resolved.append(record)
    if not resolved:
        return code
    return with_artifact_contract_header(code, fixed_sampler_header(resolved))


def with_spirv_fixed_samplers(code, records, ast):
    """SPIR-V assembly ``code`` with an ``OpSourceExtension "crosstl-fixed-samplers: ..."`` for its fixed samplers.

    A debug instruction rather than a comment, so the record survives assembly into the module; it has no semantic
    effect (SPIR-V 1.0 section 3.32.2) and sits before the first ``OpName``, in the debug section.
    """
    resolved = []
    for record in _used(records, ast):
        named = re.search(rf'OpName (%\w+) "{re.escape(record["name"])}"', code)
        identifier = re.escape(named.group(1)) if named else None
        found = {}
        for decoration in ("DescriptorSet", "Binding"):
            match = identifier and re.search(
                rf"OpDecorate {identifier} {decoration} (\d+)\b", code
            )
            if match:
                found[decoration] = int(match.group(1))
        if "Binding" not in found:
            raise FixedSamplerBindingError("vulkan", record["name"])
        record.update(set=found.get("DescriptorSet", 0), binding=found["Binding"])
        resolved.append(record)
    if not resolved:
        return code
    payload = fixed_sampler_header(resolved)[len("// ") :]
    literal = payload.replace("\\", "\\\\").replace('"', '\\"')
    lines = code.split("\n")
    index = next(
        i for i, line in enumerate(lines) if line.lstrip().startswith("OpName ")
    )
    indent = lines[index][: len(lines[index]) - len(lines[index].lstrip())]
    lines.insert(index, f'{indent}OpSourceExtension "{literal}"')
    return "\n".join(lines)


def parse_fixed_sampler_contract(source):
    """The fixed-sampler records of an artifact, or ``[]`` without any."""
    prefix = FIXED_SAMPLER_PREFIX[len("// ") :]
    for line in source.splitlines():
        text = line.strip()
        if text.startswith(FIXED_SAMPLER_PREFIX):
            return json.loads(text[len(FIXED_SAMPLER_PREFIX) :])["samplers"]
        if text.startswith(f'OpSourceExtension "{prefix}'):
            literal = text[len('OpSourceExtension "') : -1]
            payload = re.sub(r"\\(.)", r"\1", literal)
            return json.loads(payload[len(prefix) :])["samplers"]
    return []
