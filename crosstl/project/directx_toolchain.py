"""DirectX compiler requirements derived from generated HLSL."""

from __future__ import annotations

import ntpath
import re
import shutil
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from crosstl.translator.codegen.hlsl_specialization_macros import (
    HLSL_SPECIALIZATION_MACRO_RE,
)
from crosstl.translator.codegen.host_workgroup_size_ids import (
    HOST_WORKGROUP_SIZE_MACROS,
)
from crosstl.translator.semantics.vulkan_hlsl import SPIRV_GUARD

_HLSL_NATIVE_16_BIT_TYPE_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:float16_t|int16_t|uint16_t)(?:[1-4])?" r"(?![A-Za-z0-9_])"
)
_HLSL_GROUP_SHARED_LIMIT_RE = re.compile(r"\[\s*GroupSharedLimit\s*\(")
_HLSL_EXACT_WAVE_SIZE_RE = re.compile(
    r"\[\s*WaveSize\s*\(\s*[^,\]]+\s*\)\s*\]",
    re.IGNORECASE,
)
# Compute, mesh and amplification shaders have derivatives from Shader Model 6.6.
_HLSL_DERIVATIVE_RE = re.compile(
    r"\b(?:dd[xy](?:_fine|_coarse)?|fwidth)\s*\("
    r"|\.(?:Sample(?:Bias|Cmp|CmpBias)?|CalculateLevelOfDetail(?:Unclamped)?)\s*\("
)
# Base vertex and instance are vertex input semantics from Shader Model 6.8.
_HLSL_DRAW_BASE_RE = re.compile(
    r"(?<!:):\s*SV_Start(?:Vertex|Instance)Location0?\b", re.IGNORECASE
)
# A sampler reads the integers of a texture from Shader Model 6.7.
_HLSL_INTEGER_TEXTURE_RE = re.compile(
    r"\bTexture(?:1D|2D|3D|Cube)(?:Array)?\s*<\s*(?:min16)?u?int(?:16_t|32_t)?[1-4]?\s*>\s*(\w+)"
)
_HLSL_SAMPLED_RE = re.compile(
    r"(?<!\.)\b(\w+)\s*(?:\[[^\]]*\]\s*)*\.\s*Sample(?:Level|Bias|Grad)?\s*\("
)
# Explicit comparison levels arrived in 6.7. Gradients and bias followed in 6.8.
_HLSL_DEPTH_TEXTURE_RE = re.compile(
    r"\bTexture(?:1D|2D|Cube)(?:Array)?\b(?:\s*<[^<>;{}]+>)?\s*(\w+)"
)
_HLSL_COMPARISON_RE = re.compile(r"\.\s*SampleCmp(Level|Grad|Bias)\s*\(")
# Stages that need Direct3D 12: DXR libraries (Shader Model 6.3) and mesh
# shading (Shader Model 6.5). The dx10/dx11 HLSL profiles refuse them.
_HLSL_DIRECTX_12_STAGE_RE = re.compile(
    r"\[\s*shader\s*\(\s*\"(?:raygeneration|intersection|anyhit|closesthit|miss"
    r"|callable|mesh|amplification)\"\s*\)\s*\]",
    re.IGNORECASE,
)
# Wave and quad intrinsics (Shader Model 6.0 to 6.7) and the WaveSize
# attribute, which Direct3D 11 lacks. Matched by name so that user functions
# such as WaveHeight keep both profiles.
_HLSL_WAVE_INTRINSICS = (
    "WaveGetLaneCount",
    "WaveGetLaneIndex",
    "WaveIsFirstLane",
    "WaveActiveAnyTrue",
    "WaveActiveAllTrue",
    "WaveActiveBallot",
    "WaveReadLaneAt",
    "WaveReadLaneFirst",
    "WaveActiveAllEqual",
    "WaveActiveCountBits",
    "WaveActiveSum",
    "WaveActiveProduct",
    "WaveActiveBitAnd",
    "WaveActiveBitOr",
    "WaveActiveBitXor",
    "WaveActiveMin",
    "WaveActiveMax",
    "WavePrefixCountBits",
    "WavePrefixSum",
    "WavePrefixProduct",
    "WaveMatch",
    "WaveMultiPrefixSum",
    "WaveMultiPrefixProduct",
    "WaveMultiPrefixCountBits",
    "WaveMultiPrefixBitAnd",
    "WaveMultiPrefixBitOr",
    "WaveMultiPrefixBitXor",
    "QuadReadLaneAt",
    "QuadReadAcrossX",
    "QuadReadAcrossY",
    "QuadReadAcrossDiagonal",
    "QuadAny",
    "QuadAll",
    "WaveSize",
)
_HLSL_WAVE_INTRINSIC_RE = re.compile(
    r"(?<![A-Za-z0-9_.])(?:" + "|".join(_HLSL_WAVE_INTRINSICS) + r")\s*\("
)
_DXC_PROFILE_RE = re.compile(r"^(?P<stage>[a-z]+)_(?P<major>\d+)_(?P<minor>\d+)$")
_DXC_NATIVE_16_BIT_MINIMUM_PROFILE = (6, 2)
_DXC_EXACT_WAVE_SIZE_MINIMUM_PROFILE = (6, 6)
_DXC_GROUP_SHARED_LIMIT_MINIMUM_PROFILE = (6, 10)
_DXC_INTEGER_SAMPLING_MINIMUM_PROFILE = (6, 7)
_DXC_DRAW_BASE_MINIMUM_PROFILE = (6, 8)
_DXC_COMPUTE_DERIVATIVES_MINIMUM_PROFILE = (6, 6)
_DXC_NATIVE_16_BIT_ARGUMENTS = ("-enable-16bit-types",)
_DIRECTX_TARGET_PROFILES = ("directx-11", "directx-12")
_DIRECTX_12_TARGET_PROFILES = ("directx-12",)


def dxc_file_path(path: Path) -> str:
    """Use extended-length Windows paths without relocating compiler inputs."""

    value = str(path)
    if sys.platform != "win32" or value.startswith(("\\\\?\\", "\\\\.\\")):
        return value
    absolute = ntpath.abspath(value)
    if len(absolute.encode("utf-16-le")) // 2 < 260:
        return value
    if absolute.startswith("\\\\"):
        return "\\\\?\\UNC\\" + absolute[2:]
    return "\\\\?\\" + absolute


def dxc_long_path_command(command: list[str], source_path: Path) -> list[str]:
    """Use DXC's include API when Windows CLI paths need normalization."""

    if sys.platform != "win32":
        return command
    paths = [str(source_path)] + [
        command[index + 1]
        for index, value in enumerate(command[:-1])
        if value in ("-I", "-Fo")
    ]
    if not any(len(value.encode("utf-16-le")) // 2 >= 260 for value in paths):
        return command
    if shutil.which(command[0]) is None:
        return command
    source = dxc_file_path(source_path)
    output_index = command.index("-Fo")
    source_index = command.index(source)
    arguments = [
        value
        for index, value in enumerate(command)
        if index not in (0, source_index, output_index, output_index + 1)
    ]
    return [
        sys.executable,
        str(Path(__file__).with_name("dxc_compiler.py")),
        "--compiler",
        command[0],
        "--source",
        str(source_path),
        "--output",
        command[output_index + 1],
        "--",
        *arguments,
    ]


def dxc_library_command_tool(command: list[str]) -> str | None:
    """Identify the compiler in a recorded long-path bridge invocation."""

    if (
        len(command) < 9
        or any(not isinstance(value, str) or not value for value in command)
        or command[2:9:2] != ["--compiler", "--source", "--output", "--"]
        or not command[1]
        .replace("\\", "/")
        .endswith("/crosstl/project/dxc_compiler.py")
        or re.fullmatch(
            r"python(?:\d+(?:\.\d+)*)?(?:\.exe)?",
            ntpath.basename(command[0]),
            re.IGNORECASE,
        )
        is None
    ):
        return None
    return command[3]


def _mask_hlsl_comments_and_literals(source: str) -> str:
    """Replace comments and quoted literals with whitespace."""

    text = str(source or "")
    masked = list(text)
    index = 0

    def mask(position: int) -> None:
        if text[position] not in "\r\n":
            masked[position] = " "

    while index < len(text):
        if text.startswith("//", index):
            while index < len(text) and text[index] not in "\r\n":
                mask(index)
                index += 1
            continue

        if text.startswith("/*", index):
            mask(index)
            mask(index + 1)
            index += 2
            while index < len(text):
                if text.startswith("*/", index):
                    mask(index)
                    mask(index + 1)
                    index += 2
                    break
                mask(index)
                index += 1
            continue

        quote = text[index]
        if quote not in {'"', "'"}:
            index += 1
            continue

        mask(index)
        index += 1
        while index < len(text):
            character = text[index]
            mask(index)
            index += 1
            if character == quote:
                break
            if character != "\\" or index >= len(text):
                continue
            if (
                text[index] == "\r"
                and index + 1 < len(text)
                and text[index + 1] == "\n"
            ):
                mask(index)
                mask(index + 1)
                index += 2
            else:
                mask(index)
                index += 1

    return "".join(masked)


def hlsl_requires_native_16bit_types(source: str) -> bool:
    """Return whether HLSL uses native-width 16-bit scalar or vector types."""

    code = _mask_hlsl_comments_and_literals(source)
    return _HLSL_NATIVE_16_BIT_TYPE_RE.search(code) is not None


def samples_integers(code: str) -> bool:
    """Whether HLSL source without comments and literals samples a texture of integers."""
    textures = set(_HLSL_INTEGER_TEXTURE_RE.findall(code))
    return bool(textures) and not textures.isdisjoint(_HLSL_SAMPLED_RE.findall(code))


def _texture_before_dot(code: str, dot: int) -> str:
    """Read the receiver name past any descriptor indices, including nested subscripts."""
    index = dot - 1
    depth = 0
    while index >= 0:
        char = code[index]
        if char == "]":
            depth += 1
        elif char == "[" and depth:
            depth -= 1
        elif not depth and not char.isspace():
            break
        index -= 1
    end = index + 1
    while index >= 0 and (code[index].isalnum() or code[index] == "_"):
        index -= 1
    return code[index + 1 : end]


def _comparison_shader_model(code: str) -> tuple[int, int] | None:
    """Minimum model for comparisons on declared textures, excluding ordinary SampleCmp and SampleCmpLevelZero."""
    if "SampleCmp" not in code:
        return None
    textures = set(_HLSL_DEPTH_TEXTURE_RE.findall(code))
    minimum = None
    for call in _HLSL_COMPARISON_RE.finditer(code):
        if _texture_before_dot(code, call.start()) not in textures:
            continue
        if call.group(1) in {"Grad", "Bias"}:
            return (6, 8)
        minimum = (6, 7)
    return minimum


def minimum_shader_model(source: str, stage: str = "lib") -> tuple[int, int] | None:
    """Minimum model required by features of a stage or the complete library."""

    code = _mask_hlsl_comments_and_literals(source)
    minimum_profile = None
    if _HLSL_NATIVE_16_BIT_TYPE_RE.search(code) is not None:
        minimum_profile = _DXC_NATIVE_16_BIT_MINIMUM_PROFILE
    if _HLSL_EXACT_WAVE_SIZE_RE.search(code) is not None:
        minimum_profile = max(
            minimum_profile or _DXC_EXACT_WAVE_SIZE_MINIMUM_PROFILE,
            _DXC_EXACT_WAVE_SIZE_MINIMUM_PROFILE,
        )
    if _HLSL_GROUP_SHARED_LIMIT_RE.search(code) is not None:
        minimum_profile = max(
            minimum_profile or (0, 0), _DXC_GROUP_SHARED_LIMIT_MINIMUM_PROFILE
        )
    if samples_integers(code):
        minimum_profile = max(
            minimum_profile or (0, 0), _DXC_INTEGER_SAMPLING_MINIMUM_PROFILE
        )
    comparison = _comparison_shader_model(code)
    if comparison is not None:
        minimum_profile = max(minimum_profile or (0, 0), comparison)
    # A file can contain both vertex and fragment entries. Only vertex
    # shaders and libraries can consume the draw parameters.
    if stage in {"vs", "lib"} and _HLSL_DRAW_BASE_RE.search(code):
        minimum_profile = max(minimum_profile or (0, 0), _DXC_DRAW_BASE_MINIMUM_PROFILE)
    # The derivatives in a file with a pixel shader may all be that shader's.
    if (
        stage in {"cs", "ms", "as"}
        and _HLSL_DERIVATIVE_RE.search(code)
        and "SV_Target" not in code
    ):
        minimum_profile = max(
            minimum_profile or (0, 0), _DXC_COMPUTE_DERIVATIVES_MINIMUM_PROFILE
        )
    return minimum_profile


def dxc_profile_for_source(profile: str, source: str) -> str:
    """Raise a DXC profile to satisfy generated HLSL feature requirements."""

    match = _DXC_PROFILE_RE.fullmatch(str(profile or "").strip().lower())
    if match is None:
        return profile
    minimum_profile = minimum_shader_model(source, match.group("stage"))
    if minimum_profile is None:
        return profile
    version = int(match.group("major")), int(match.group("minor"))
    if version >= minimum_profile:
        return profile
    return f"{match.group('stage')}_{minimum_profile[0]}_{minimum_profile[1]}"


# The thread-group size a compile check gives an entry whose size the host chooses
# (crosstl/translator/codegen/hlsl_host_workgroup_size.py): one invocation,
# which every compute, mesh and amplification stage accepts.
HOST_WORKGROUP_SIZE_CHECK_VALUE = 1


def dxc_host_workgroup_size_check_arguments(source: str) -> tuple[str, ...]:
    """``-D`` arguments that size a host-sized entry for a compile check only.

    The host defines the size macros with the size it dispatches with; a check
    that compiles the artifact without dispatching it defines them as one
    invocation. Runtime compilation must not use these arguments.
    """
    text = str(source or "")
    if not any(f"defined({macro})" in text for macro in HOST_WORKGROUP_SIZE_MACROS):
        return ()
    arguments: list[str] = []
    for macro in HOST_WORKGROUP_SIZE_MACROS:
        arguments += ["-D", f"{macro}={HOST_WORKGROUP_SIZE_CHECK_VALUE}"]
    return tuple(arguments)


# The values a compile check gives specialization constants that only the host knows: with a step or a count of 0, DXC
# finds loops that do not end.
SPECIALIZATION_CHECK_FLAG = 0
SPECIALIZATION_CHECK_NUMBER = 1


def dxc_specialization_check_arguments(source: str) -> tuple[str, ...]:
    """``-D`` arguments for specialization constants without a default, for a compile check only.

    The host defines the macros of :mod:`crosstl.translator.codegen.hlsl_specialization_macros` with the values of the
    variant it builds. Runtime compilation must not use these arguments: the ``#error`` guard then names the value the
    host did not give.
    """
    types = {
        match["macro"]: match["type"]
        for match in HLSL_SPECIALIZATION_MACRO_RE.finditer(str(source or ""))
    }
    arguments: list[str] = []
    for macro, declared in sorted(types.items()):
        value = (
            SPECIALIZATION_CHECK_FLAG
            if declared == "bool"
            else SPECIALIZATION_CHECK_NUMBER
        )
        arguments += ["-D", f"{macro}={value}"]
    return tuple(arguments)


def dxc_specialization_arguments(
    source: str, values: Mapping[int | None, Any]
) -> tuple[str, ...]:
    """``-D`` arguments that give the constants without a default of ``source`` the host's ``values``, by constant id.

    A constant the host gave no value keeps its ``#error`` guard.
    """
    arguments: list[str] = []
    for match in HLSL_SPECIALIZATION_MACRO_RE.finditer(str(source or "")):
        value = values.get(int(match["id"]))
        if value is None:
            continue
        if isinstance(value, bool):
            value = int(value)
        arguments += ["-D", f"{match['macro']}={value}"]
    return tuple(arguments)


def dxc_compiler_arguments_for_source(source: str) -> tuple[str, ...]:
    """Return compiler arguments required by generated HLSL types."""

    if hlsl_requires_native_16bit_types(source):
        return _DXC_NATIVE_16_BIT_ARGUMENTS
    return ()


def is_vulkan_hlsl(source: str) -> bool:
    """Whether the generated source starts with the SPIR-V-only profile guard."""
    prefix = (source or "").lstrip("\ufeff \t\r\n")[
        : len(SPIRV_GUARD) + SPIRV_GUARD.count("\n")
    ]
    return prefix.replace("\r\n", "\n").startswith(SPIRV_GUARD)


def dxc_validation_arguments_for_source(source: str) -> tuple[str, ...]:
    """Validation may target SPIR-V. Native DirectX compilation must still produce DXIL."""
    arguments = dxc_compiler_arguments_for_source(source)
    if is_vulkan_hlsl(source):
        return ("-spirv", "-fspv-target-env=vulkan1.1", *arguments)
    return arguments


def _has_directx_12_stage_attribute(source: str, code: str) -> bool:
    # The stage name is a string literal, which masking blanks out, so match
    # the raw source and keep only attributes that masking left in place.
    return any(
        code[match.start()] == "["
        for match in _HLSL_DIRECTX_12_STAGE_RE.finditer(str(source or ""))
    )


def directx_target_profiles_for_source(source: str) -> tuple[str, ...]:
    """Return DirectX API profiles compatible with the generated source."""

    if is_vulkan_hlsl(source):
        return ()
    code = _mask_hlsl_comments_and_literals(source)
    if (
        _HLSL_NATIVE_16_BIT_TYPE_RE.search(code) is not None
        or _HLSL_EXACT_WAVE_SIZE_RE.search(code) is not None
        or _HLSL_GROUP_SHARED_LIMIT_RE.search(code) is not None
        or _HLSL_DRAW_BASE_RE.search(code) is not None
        or _has_directx_12_stage_attribute(source, code)
        or samples_integers(code)
        or _comparison_shader_model(code) is not None
        or _HLSL_WAVE_INTRINSIC_RE.search(code) is not None
    ):
        return _DIRECTX_12_TARGET_PROFILES
    return _DIRECTX_TARGET_PROFILES
