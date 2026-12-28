"""SPIR-V instructions from the GLSL.std.450 and core grammars (KhronosGroup/SPIRV-Headers).

An instruction is reached from CrossGL through the GLSL built-in function of the same operation: ``FAbs`` and
``SAbs`` are ``abs`` on float and int operands. The probe signature is the GLSL specification's overload with the
instruction's operand count and operand type.

The core instructions measured are the ones a GLSL built-in function compiles to (:data:`CORE`), and the
``OpGroupNonUniform*`` instructions, which the functions of the GLSL subgroup extensions compile to as their
specifications list (:func:`.glsl_subgroup.instructions`). Their probe is the GLSL function's, on the overload whose
operands select the instruction, and they are grouped by the core grammar's instruction class. A non-uniform
instruction that no function of those extensions compiles to is listed without a probe. Core instructions that only
GLSL operators, declarations or statements reach are measured as language-level features (:mod:`..constructs`) or not
at all.
"""

from __future__ import annotations

import dataclasses
import json
import re

from ..model import Feature, Param, Signature, Type
from ..objects import UNIFORMS
from . import glsl, glsl_subgroup
from .common import pick

# Instructions whose GLSL name does not follow from the opname by dropping the type prefix.
RENAMED = {
    "Atan2": "atan",
    "InverseSqrt": "inversesqrt",
    "MatrixInverse": "inverse",
    "SmoothStep": "smoothstep",
    "FaceForward": "faceforward",
    "FindILsb": "findLSB",
    "FindSMsb": "findMSB",
    "FindUMsb": "findMSB",
}
# Instructions that are not operations of their own, with the reason.
UNREACHABLE = {
    "IMix": "reserved by the GLSL.std.450 specification, not a valid instruction",
}
# GLSL 4.60 section 8.3. Both members of the GLSL.std.450 result fit in a single vec4
# for the two-component overload. The pointer forms keep the usual three-component probe.
_VEC2, _IVEC2 = Type("float", (2,)), Type("int", (2,))
STRUCT_FORMS = {
    "FrexpStruct": ("frexp", Signature(_VEC2, (Param(_VEC2), Param(_IVEC2, "out")))),
    "ModfStruct": ("modf", Signature(_VEC2, (Param(_VEC2), Param(_VEC2, "out")))),
}
# NaN-aware instructions, which no GLSL built-in lowers to: the GLSL built-in whose signature the probe uses, and the
# CrossGL spelling. CrossGL's fmin and fmax return the operand that is not NaN, as C's and MSL's do, and GLSL.std.450
# defines NClamp as NMin(NMax(x, minVal), maxVal).
NAN_AWARE = {
    "NMin": ("min", "fmin"),
    "NMax": ("max", "fmax"),
    "NClamp": ("clamp", "fmin(fmax({}, {}), {})"),
}
# Core instructions and the GLSL built-in function that compiles to each. Where the function's overloads compile to
# different instructions, the second item is the scalar or opaque type of the first operand that selects this one.
CORE = {
    "OpAll": ("all", ""),
    "OpAny": ("any", ""),
    "OpAtomicAnd": ("atomicAnd", ""),
    "OpAtomicCompareExchange": ("atomicCompSwap", ""),
    "OpAtomicExchange": ("atomicExchange", ""),
    "OpAtomicIAdd": ("atomicAdd", ""),
    "OpAtomicOr": ("atomicOr", ""),
    "OpAtomicSMax": ("atomicMax", "int"),
    "OpAtomicSMin": ("atomicMin", "int"),
    "OpAtomicUMax": ("atomicMax", "uint"),
    "OpAtomicUMin": ("atomicMin", "uint"),
    "OpAtomicXor": ("atomicXor", ""),
    "OpBitCount": ("bitCount", ""),
    "OpBitFieldInsert": ("bitfieldInsert", ""),
    "OpBitFieldSExtract": ("bitfieldExtract", "int"),
    "OpBitFieldUExtract": ("bitfieldExtract", "uint"),
    "OpBitReverse": ("bitfieldReverse", ""),
    "OpBitcast": ("floatBitsToInt", ""),
    "OpControlBarrier": ("barrier", ""),
    "OpDPdx": ("dFdx", ""),
    "OpDPdxCoarse": ("dFdxCoarse", ""),
    "OpDPdxFine": ("dFdxFine", ""),
    "OpDPdy": ("dFdy", ""),
    "OpDPdyCoarse": ("dFdyCoarse", ""),
    "OpDPdyFine": ("dFdyFine", ""),
    "OpDot": ("dot", ""),
    "OpEmitStreamVertex": ("EmitStreamVertex", ""),
    "OpEmitVertex": ("EmitVertex", ""),
    "OpEndPrimitive": ("EndPrimitive", ""),
    "OpEndStreamPrimitive": ("EndStreamPrimitive", ""),
    "OpFMod": ("mod", ""),
    "OpFOrdEqual": ("equal", "float"),
    "OpFOrdGreaterThan": ("greaterThan", "float"),
    "OpFOrdGreaterThanEqual": ("greaterThanEqual", "float"),
    "OpFOrdLessThan": ("lessThan", "float"),
    "OpFOrdLessThanEqual": ("lessThanEqual", "float"),
    "OpFUnordNotEqual": ("notEqual", "float"),
    "OpFwidth": ("fwidth", ""),
    "OpFwidthCoarse": ("fwidthCoarse", ""),
    "OpFwidthFine": ("fwidthFine", ""),
    "OpIAddCarry": ("uaddCarry", ""),
    "OpIEqual": ("equal", "int"),
    "OpINotEqual": ("notEqual", "int"),
    "OpISubBorrow": ("usubBorrow", ""),
    "OpImageDrefGather": ("textureGather", "sampler2DShadow"),
    "OpImageFetch": ("texelFetch", ""),
    "OpImageGather": ("textureGather", ""),
    "OpImageQueryLevels": ("textureQueryLevels", ""),
    "OpImageQueryLod": ("textureQueryLod", ""),
    "OpImageQuerySamples": ("textureSamples", ""),
    "OpImageQuerySize": ("imageSize", ""),
    "OpImageQuerySizeLod": ("textureSize", ""),
    "OpImageRead": ("imageLoad", ""),
    "OpImageSampleDrefExplicitLod": ("textureLod", "sampler2DShadow"),
    "OpImageSampleDrefImplicitLod": ("texture", "sampler2DShadow"),
    "OpImageSampleExplicitLod": ("textureLod", ""),
    "OpImageSampleImplicitLod": ("texture", ""),
    "OpImageSampleProjDrefExplicitLod": ("textureProjLod", "sampler2DShadow"),
    "OpImageSampleProjDrefImplicitLod": ("textureProj", "sampler2DShadow"),
    "OpImageSampleProjExplicitLod": ("textureProjLod", ""),
    "OpImageSampleProjImplicitLod": ("textureProj", ""),
    "OpImageWrite": ("imageStore", ""),
    "OpIsInf": ("isinf", ""),
    "OpIsNan": ("isnan", ""),
    "OpLogicalEqual": ("equal", "bool"),
    "OpLogicalNot": ("not", ""),
    "OpLogicalNotEqual": ("notEqual", "bool"),
    "OpMemoryBarrier": ("memoryBarrier", ""),
    "OpOuterProduct": ("outerProduct", ""),
    "OpSGreaterThan": ("greaterThan", "int"),
    "OpSGreaterThanEqual": ("greaterThanEqual", "int"),
    "OpSLessThan": ("lessThan", "int"),
    "OpSLessThanEqual": ("lessThanEqual", "int"),
    "OpSMulExtended": ("imulExtended", ""),
    # glslang compiles GLSL 4.60's vote functions to the SPV_KHR_subgroup_vote instructions. The core
    # OpGroupNonUniformAll, Any and AllEqual are probed with GL_KHR_shader_subgroup_vote's subgroupAll, subgroupAny
    # and subgroupAllEqual, as that specification maps them, so an importer is measured on both encodings.
    "OpSubgroupAllEqualKHR": ("allInvocationsEqual", ""),
    "OpSubgroupAllKHR": ("allInvocations", ""),
    "OpSubgroupAnyKHR": ("anyInvocation", ""),
    "OpTranspose": ("transpose", ""),
    "OpUGreaterThan": ("greaterThan", "uint"),
    "OpUGreaterThanEqual": ("greaterThanEqual", "uint"),
    "OpULessThan": ("lessThan", "uint"),
    "OpULessThanEqual": ("lessThanEqual", "uint"),
    "OpUMulExtended": ("umulExtended", ""),
}
# The group of a core instruction is this prefix and its grammar class, as ``core-relational-and-logical``.
CORE_GROUP = "core-"
NON_UNIFORM = "OpGroupNonUniform"
_TYPED = re.compile(r"(F|S|U)([A-Z]\w*)")
_PREFIX_SCALAR = {"F": "float", "S": "int", "U": "uint"}


def _retyped(signature: Signature, scalar: str) -> Signature:
    def convert(kind: Type) -> Type:
        return (
            kind.with_scalar(scalar)
            if not kind.opaque and kind.scalar in ("float", "int", "uint")
            else kind
        )

    return Signature(
        convert(signature.result),
        tuple(Param(convert(p.type), p.direction) for p in signature.params),
    )


def _match(opname: str, operands: int, functions: dict) -> tuple[str, str]:
    """The GLSL function and operand scalar type an instruction corresponds to."""
    if opname in NAN_AWARE:
        return NAN_AWARE[opname][0], "float"
    if opname in RENAMED:
        prefix = (
            "U"
            if opname.startswith("FindU")
            else ("S" if opname.startswith("Find") else "")
        )
        return RENAMED[opname], _PREFIX_SCALAR.get(prefix, "")
    typed = _TYPED.fullmatch(opname)
    if typed:
        name = typed.group(2)[0].lower() + typed.group(2)[1:]
        if name in functions:
            return name, _PREFIX_SCALAR[typed.group(1)]
    return opname[0].lower() + opname[1:], ""


def parse(grammar_text: str, glsl_text: str) -> list[Feature]:
    grammar = json.loads(grammar_text)
    functions = glsl.overloads(glsl_text)
    features = []
    for instruction in grammar["instructions"]:
        opname = instruction["opname"]
        group = "glsl-std-450"
        if opname in STRUCT_FORMS:
            name, signature = STRUCT_FORMS[opname]
            features.append(
                Feature(
                    "spirv", "function", opname, signature, group=group, crossgl=name
                )
            )
            continue
        if opname in UNREACHABLE:
            features.append(
                Feature(
                    "spirv",
                    "function",
                    opname,
                    None,
                    group=group,
                    note=UNREACHABLE[opname],
                )
            )
            continue
        operands = sum(1 for o in instruction["operands"] if o["kind"] == "IdRef")
        name, scalar = _match(opname, operands, functions)
        if name not in functions:
            features.append(
                Feature(
                    "spirv",
                    "function",
                    opname,
                    None,
                    group=group,
                    note=f"no GLSL built-in named {name}",
                )
            )
            continue
        section, signatures = functions[name]
        candidates = [s for s in signatures if len(s.params) == operands]
        if scalar:
            # Prefer an overload already on the instruction's operand type; otherwise retype the float one.
            exact = [
                s for s in candidates if s.params and s.params[0].type.scalar == scalar
            ]
            candidates = exact or [
                _retyped(s, scalar)
                for s in candidates
                if s.params and s.params[0].type.scalar == "float"
            ]
        if not candidates:
            features.append(
                Feature(
                    "spirv",
                    "function",
                    opname,
                    None,
                    group=group,
                    note=f"no {name} overload with {operands} operands",
                )
            )
            continue
        features.append(
            Feature(
                "spirv",
                "function",
                opname,
                pick(candidates),
                group=group,
                crossgl=NAN_AWARE[opname][1] if opname in NAN_AWARE else name,
                stage=glsl.STAGES.get(section, "compute"),
            )
        )
    return sorted(features, key=lambda f: f.name)


def is_core(feature: Feature) -> bool:
    """Whether ``feature`` is a core instruction of :data:`CORE`."""
    return feature.language == "spirv" and feature.group.startswith(CORE_GROUP)


def core(grammar_text: str, glsl_text: str, *subgroup_texts: str) -> list[Feature]:
    """The core instructions of :data:`CORE` and the non-uniform instructions, each probed like the GLSL function that
    compiles to it. ``subgroup_texts`` are the specifications of :data:`.glsl_subgroup.SOURCES`.
    """
    grammar = json.loads(grammar_text)["instructions"]
    classes = {
        instruction["opname"]: instruction.get("class", "") for instruction in grammar
    }
    # A specification may name an instruction by an alias, as GL_NV_shader_subgroup_partitioned names
    # OpGroupNonUniformPartitionNV, which the grammar now lists as OpGroupNonUniformPartitionEXT.
    canonical = {
        alias: instruction["opname"]
        for instruction in grammar
        for alias in instruction.get("aliases", ())
    }
    functions = glsl.overloads(glsl_text) | glsl_subgroup.functions(*subgroup_texts)
    native = {
        feature.name: feature
        for feature in glsl.parse(glsl_text) + glsl_subgroup.parse(*subgroup_texts)
    }
    mapping = dict(CORE)
    for opname, pair in glsl_subgroup.instructions(*subgroup_texts).items():
        mapping.setdefault(canonical.get(opname, opname), pair)
    features = []
    for opname, (name, operand) in sorted(mapping.items()):
        if opname not in classes:
            raise ValueError(
                f"{opname} is not an instruction of the pinned core grammar"
            )
        if name not in native:
            raise ValueError(f"the GLSL specification has no {name} for {opname}")
        feature = native[name]
        signature = feature.signature
        if operand:
            selected = [
                s
                for s in functions[name][1]
                if s.params
                and operand in (s.params[0].type.scalar, s.params[0].type.opaque)
            ]
            if not selected:
                raise ValueError(
                    f"GLSL {name} has no overload on {operand} for {opname}"
                )
            signature = pick(selected, UNIFORMS["glsl"])
        features.append(
            dataclasses.replace(
                feature,
                language="spirv",
                name=opname,
                signature=signature,
                group=_group(classes[opname]),
                spelling=name,
            )
        )
    features += [
        Feature(
            "spirv",
            "function",
            opname,
            None,
            group=_group(kind),
            note="no function of a GLSL subgroup extension compiles to it",
        )
        for opname, kind in sorted(classes.items())
        if opname.startswith(NON_UNIFORM) and opname not in mapping
    ]
    return features


def _group(kind: str) -> str:
    return CORE_GROUP + kind.lower().replace("_", "-")
