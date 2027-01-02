"""SPIR-V input probes: the SPIR-V glslang compiles a feature's GLSL probe to, disassembled, or DXC its HLSL probe.

SPIR-V has no source language of its own to write a probe in, and glslang is the reference GLSL compiler, so its
output is the SPIR-V a GLSL project would hand to CrossTL. A function probe counts only when the module calls the
feature's own GLSL.std.450 instruction, or has its own core instruction, and the round trip is correct only when its
module still does, or calls what the specification defines it as: ``NClamp`` is ``NMin(NMax(x, minVal), maxVal)``. The NaN-aware
instructions have no GLSL built-in; their probe is the one of the instruction with the same operands, renamed in the
assembly.

A construct GLSL cannot spell, such as a hull shader's spacing, winding or point mode, which GLSL declares only on the
evaluation shader, or a generic function, is probed with the SPIR-V DXC compiles its HLSL probe to: the SPIR-V an HLSL
project would hand to CrossTL. DXC keeps the resources the probe declares, as the execution harness has it do. A
construct neither language spells, such as a pointer local or pointer arithmetic, is probed with the SPIR-V slangc
compiles its Slang probe to (:data:`FALLBACKS`).

The NaN-aware instructions and the ones they are renamed from agree on every input but NaN, and the inputs of
:mod:`.execution` hold none, so a SPIR-V translation of one must also call it, or test an operand for NaN with
``OpIsNan`` or by comparing its bits with the exponent mask.

GLSL.std.450 encodes ``frexp`` and ``modf`` twice, with an out pointer (``Frexp``, ``Modf``) or a struct result
(``FrexpStruct``, ``ModfStruct``). glslang, like DXC, writes the struct forms, so they are probed with the GLSL call,
and a round trip that writes the other form still makes the call. The pointer probes rewrite glslang's call to
write the out variable directly, as other SPIR-V producers do. The struct probes keep both members and require
the struct instruction itself in the output row.
"""

from __future__ import annotations

import dataclasses
import re
from contextlib import contextmanager
from contextvars import ContextVar

from . import constructs, lanes, lowering, probes, semantic, validators
from .dialect import ProbeError
from .features.spirv import NAN_AWARE, STRUCT_FORMS, is_core
from .model import Feature

# The language whose probe, compiled by DXC, stands in for a construct GLSL has no spelling for.
FALLBACK = "hlsl"
# The languages whose probes stand in for such a construct, in order: slangc compiles the Slang probe of one that HLSL
# cannot spell either.
FALLBACKS = (FALLBACK, "slang")
_STAND_INS = {"NMin": "FMin", "NMax": "FMax", "NClamp": "FClamp"}
# The sets of instructions a round trip may write for a feature's own.
_ENCODINGS = {
    "Frexp": ({"Frexp"}, {"FrexpStruct"}),
    "FrexpStruct": ({"Frexp"}, {"FrexpStruct"}),
    "Modf": ({"Modf"}, {"ModfStruct"}),
    "ModfStruct": ({"Modf"}, {"ModfStruct"}),
    "NClamp": ({"NClamp"}, {"NMin", "NMax"}),
}
_EXTENDED = re.compile(r"(\bOpExtInst\s+%\w+\s+%\w+\s+)(\w+)\b")
# The vertex stream instructions, which need the GeometryStreams capability. glslang declares it only for a shader
# that declares an output stream, so the module a probe of them compiles to declares it here.
_STREAMS = re.compile(r"\bOp(?:EmitStreamVertex|EndStreamPrimitive)\b")
_GEOMETRY = re.compile(r"^( *)OpCapability Geometry$", re.MULTILINE)
# A float is a NaN when its bits, sign masked off, exceed the exponent mask: 0x7F800000 for binary32, 0x7FF00000 in
# the high word of binary64 (IEEE 754-2019 section 3.4).
_MAGNITUDE_MASK, _EXPONENT_MASKS = "2147483647", {"2139095040", "2146435072"}
_INTEGER_CONSTANT = re.compile(r"^\s*(%\w+) = OpConstant %\w+ (\d+)\s*$", re.M)
_SPLAT = re.compile(r"^\s*(%\w+) = OpCompositeConstruct %\w+((?: %\w+)+)\s*$", re.M)
_MASKED = re.compile(r"^\s*(%\w+) = OpBitwiseAnd %\w+ (%\w+) (%\w+)\s*$", re.M)
_ABOVE = re.compile(r"^\s*%\w+ = OpUGreaterThan %\w+ (%\w+) (%\w+)\s*$", re.M)
# Each pointer form, with the struct form glslang writes for the GLSL call.
_POINTER_FORMS = {"Frexp": "FrexpStruct", "Modf": "ModfStruct"}


def _uses(assembly: str, ident: str) -> int:
    return len(re.findall(rf"{re.escape(ident)}\b", assembly))


def _pointer_form(assembly: str, instruction: str) -> str:
    """``assembly`` with its struct-form call rewritten to ``instruction``, the pointer form.

    glslang writes ``%r = OpExtInst %Res %ext FrexpStruct %x``, stores member 1 of ``%r`` into the out variable and
    reads member 0. The rewrite passes the out variable as the pointer operand, gives the call member 0's id, and
    drops the two extracts and the store. Raises :class:`ProbeError` for a module of any other shape.
    """
    struct_form = _POINTER_FORMS[instruction]
    call = re.search(
        rf"^( *)(%\w+) = OpExtInst %\w+ (%\w+) {struct_form} (%\w+)$",
        assembly,
        re.MULTILINE,
    )
    shape = ProbeError(f"glslang's {struct_form} call has an unexpected shape")
    if call is None or assembly.count(f" {struct_form} ") != 1:
        raise shape
    indent, result, ext, operand = call.groups()
    member = {
        match[3]: match
        for match in re.finditer(
            rf"^ *(%\w+) = OpCompositeExtract (%\w+) {result} (\d+)$",
            assembly,
            re.MULTILINE,
        )
    }
    if set(member) != {"0", "1"} or _uses(assembly, result) != 3:
        raise shape
    stored = member["1"][1]
    store = re.search(
        rf"^ *OpStore (%\w+) {re.escape(stored)}$", assembly, re.MULTILINE
    )
    if store is None or _uses(assembly, stored) != 2:
        raise shape
    value, kind = member["0"][1], member["0"][2]
    rewritten = assembly.replace(
        call[0],
        f"{indent}{value} = OpExtInst {kind} {ext} {instruction} {operand} {store[1]}",
    )
    for line in (member["0"][0], member["1"][0], store[0]):
        rewritten = rewritten.replace(line + "\n", "", 1)
    return rewritten


def source_language(feature: Feature) -> str:
    """The language whose probe of ``feature`` is compiled to its SPIR-V input probe: GLSL, or for a construct GLSL
    has no spelling for, the first of :data:`FALLBACKS` that has one."""
    if constructs.is_construct(feature) and not constructs.spells(feature.name, "glsl"):
        for language in FALLBACKS:
            if constructs.spells(feature.name, language):
                return language
    return "glsl"


# Only the generated GLSL input is common across targets. Every translation
# still checks its own spelling, required instruction and target compiler.
_ASSEMBLIES = ContextVar("glsl_assemblies", default=None)


@contextmanager
def reuse_glsl():
    """Keep successful assemblies local to one serial run or one worker batch."""
    token = _ASSEMBLIES.set({})
    try:
        yield
    finally:
        _ASSEMBLIES.reset(token)


def _lowered(
    feature: Feature, language: str, uniforms: bool = False
) -> tuple[str, probes.Probe]:
    """The disassembled SPIR-V of ``feature``'s probe in ``language``, uniform-shaped with ``uniforms``
    (:mod:`.uniform_probes`), and the probe; raises :class:`ProbeError` when the reference compiler rejects it.
    """
    probe = probes.build(feature, language, uniforms=uniforms)
    assemblies = _ASSEMBLIES.get() if language == "glsl" else None
    if assemblies is not None:
        # The stage also fixes glslang's target environment. Keep the exact
        # input text, entry and storage shape, even for equally named probes.
        key = (feature.stage, probe.entry, uniforms, probe.source)
        if key in assemblies:
            return assemblies[key], probe
    # DXC and slangc drop the resources a shader never reads unless told to keep them, as the execution harness has
    # them do. slangc's debug instructions are no part of the SPIR-V a project ships.
    assembly, log = lowering.lower(
        language,
        probe.source,
        probe.entry,
        feature.stage,
        raw_ids=False,
        keep_bindings=language in FALLBACKS,
        debug=False,
    )
    if not assembly:
        compiler = "glslang" if language == "glsl" else validators.TOOLS[language]
        raise ProbeError(
            f"{compiler} rejects the {language.upper()} probe: {validators.first_error(log)}"
        )
    if assemblies is not None:
        assemblies[key] = assembly
    if language == FALLBACK:
        assembly = lowering.without_unused_counters(assembly)
    return assembly, probe


def build(feature: Feature, *, uniforms: bool = False) -> probes.Probe:
    """The SPIR-V input probe of ``feature``, lowered from a uniform-shaped probe with ``uniforms``
    (:mod:`.uniform_probes`); raises :class:`ProbeError` when there is none."""
    language = source_language(feature)
    if language in FALLBACKS:
        if not lowering.can_lower(language):
            raise ProbeError(
                f"{validators.TOOLS[language]} or spirv-dis is not installed"
            )
        assembly, probe = _lowered(
            dataclasses.replace(feature, language=language), language, uniforms
        )
        return probes.Probe("spirv", assembly, probe.entry, ".spvasm")
    if not lowering.can_lower("glsl"):
        raise ProbeError("glslangValidator or spirv-dis is not installed")
    instruction = "" if constructs.is_construct(feature) else feature.name
    glsl = dataclasses.replace(feature, language="glsl")
    struct_form = _POINTER_FORMS.get(instruction, instruction)
    if instruction in STRUCT_FORMS:
        spelling, signature = STRUCT_FORMS[instruction]
        glsl = dataclasses.replace(glsl, signature=signature, spelling=spelling)
    elif instruction == "OpControlBarrier" and lanes.checked_group_barrier(feature):
        # Use the GLSL exchange itself. A spelling override on the generic
        # void-call probe would launch one invocation and always write zero.
        glsl = dataclasses.replace(glsl, name="barrier", spelling="")
    elif instruction:
        if feature.signature is None:
            raise ProbeError(feature.note or "the feature list gives no signature")
        spelling = (
            NAN_AWARE[instruction][0]
            if instruction in NAN_AWARE
            else feature.spelling or feature.crossgl
        )
        glsl = dataclasses.replace(glsl, spelling=spelling)
    assembly, probe = _lowered(glsl, "glsl", uniforms)
    if instruction and is_core(feature):
        # The probe must contain the instruction itself, not an instruction of the same meaning (semantic._ALIASES),
        # so that each encoding the importer reads has a probe of its own.
        if not _calls(feature, assembly, exact=True):
            raise ProbeError(f"glslang does not lower {glsl.spelling} to {instruction}")
        if _STREAMS.search(assembly) and "OpCapability GeometryStreams" not in assembly:
            assembly = _GEOMETRY.sub(
                r"\g<0>\n\1OpCapability GeometryStreams", assembly, 1
            )
    elif instruction:
        stand_in = _STAND_INS.get(instruction, struct_form)
        emitted = sorted({match[2] for match in _EXTENDED.finditer(assembly)})
        if stand_in not in emitted:
            raise ProbeError(
                f"glslang lowers {glsl.spelling} to {', '.join(emitted) or 'no extended instruction'}, "
                f"not {stand_in}"
            )
        if instruction in _POINTER_FORMS:
            assembly = _pointer_form(assembly, instruction)
        elif stand_in != instruction:
            assembly = _EXTENDED.sub(
                lambda m: m[1] + (instruction if m[2] == stand_in else m[2]), assembly
            )
    return probes.Probe(
        "spirv",
        assembly,
        probe.entry,
        ".spvasm",
        glsl_source=(
            probe.source
            if feature.stage == "compute" and not instruction and not uniforms
            else ""
        ),
    )


def dropped(feature: Feature, assembly: str) -> str:
    """Why the round-tripped ``assembly`` no longer calls ``feature``'s instruction; empty when it does.

    The reason names nothing but the feature, so the instructions one importer rewrites the same way are one bug.
    """
    if constructs.is_construct(feature) or _calls(feature, assembly):
        return ""
    return f"the round trip no longer calls {feature.name}"


def missing_struct_result(feature: Feature, assembly: str) -> str:
    """A pointer call can round-trip a struct call, but cannot demonstrate output of the struct instruction."""
    if (
        feature.name in STRUCT_FORMS
        and f"GLSL.std.450:{feature.name}" not in semantic.instructions(assembly)
    ):
        return f"the translation does not call {feature.name}"
    return ""


def ignores_nan(feature: Feature, assembly: str) -> str:
    """Why the SPIR-V translation ``assembly`` of a NaN-aware ``feature`` may ignore NaN; empty when it cannot."""
    if feature.name not in NAN_AWARE or _calls(feature, assembly):
        return ""
    if re.search(r"\bOpIsNan\b", assembly) or _tests_nan_bits(assembly):
        return ""
    return f"the translation calls no {feature.name} and tests no operand for NaN"


def _tests_nan_bits(assembly: str) -> bool:
    """Whether ``assembly`` compares a float's magnitude bits with its exponent mask.

    Vulkan lets a driver assume no operand is a NaN unless the entry point declares ``SignedZeroInfNanPreserve``,
    and some fold ``OpIsNan`` to false, so a generator may test the bits instead.
    """
    constants = {m[1]: m[2] for m in _INTEGER_CONSTANT.finditer(assembly)}
    for splat in _SPLAT.finditer(assembly):
        components = set(splat[2].split())
        if len(components) == 1 and (value := constants.get(components.pop())):
            constants[splat[1]] = value
    masked = {
        m[1]
        for m in _MASKED.finditer(assembly)
        if _MAGNITUDE_MASK in (constants.get(m[2]), constants.get(m[3]))
    }
    return any(
        left in masked and constants.get(right) in _EXPONENT_MASKS
        for left, right in _ABOVE.findall(assembly)
    )


def _calls(feature: Feature, assembly: str, exact: bool = False) -> bool:
    """Whether ``assembly`` calls ``feature``'s instruction. Unless ``exact``, a core instruction is also called by an
    instruction of the same meaning, so a round trip may write OpSubgroupAllKHR as OpGroupNonUniformAll.
    """
    if is_core(feature):
        # Semantic tokens carry constant operands and group operations after the opcode: OpControlBarrier(2,2,264).
        tokens = semantic.instructions(assembly, aliases=not exact)
        name = feature.name if exact else semantic.canonical(feature.name)
        return any(re.match(rf"{name}\b", token) for token in tokens)
    called = {match[2] for match in _EXTENDED.finditer(assembly)}
    return any(
        encoding <= called
        for encoding in _ENCODINGS.get(feature.name, ({feature.name},))
    )
