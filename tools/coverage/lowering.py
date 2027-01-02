"""How each language's reference compiler lowers a probe to SPIR-V, which :mod:`.semantic`, :mod:`.decorations`,
:mod:`.execution` and :mod:`.spirv_input` compare and run, and the parts of that SPIR-V a host must not see: the
capabilities and extensions rust-gpu declares and the counter buffers DXC declares that the module never uses.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from itertools import groupby
from pathlib import Path

from . import validators
from .validators import (
    GLSL_STAGES,
    HLSL_PROFILES,
    SLANG_STAGES,
    SLANG_TARGET,
    SPIRV_1_4_ENVIRONMENT,
    SPIRV_1_4_STAGES,
    SPIRV_ENVIRONMENT,
    SUFFIX,
    TIMEOUT,
)

# How each language's reference compiler lowers a probe to SPIR-V; ``{source}``, ``{entry}``, ``{stage}``, the HLSL
# ``{profile}`` and the Vulkan ``{environment}`` are filled in.
SPIRV_COMPILERS = {
    "glsl": (
        "glslangValidator",
        ("-V", "--target-env", "{environment}", "{source}", "-o", "probe.spv"),
    ),
    "hlsl": (
        "dxc",
        (
            "-spirv",
            "-T",
            "{profile}",
            "-E",
            "{entry}",
            "-HV",
            "2021",
            "-enable-16bit-types",
            "-O0",
            "-fspv-target-env={environment}",
            "{source}",
            "-Fo",
            "probe.spv",
        ),
    ),
    "slang": (
        "slangc",
        (
            "{source}",
            "-target",
            SLANG_TARGET,
            "-entry",
            "{entry}",
            "-stage",
            "{stage}",
            "-O0",
            "-o",
            "probe.spv",
        ),
    ),
    "wgsl": ("naga", ("{source}", "probe.spv")),
    # rust-gpu names the module after the crate, which is named after the file.
    "rust": ("rust-gpu", ("{source}", "--out-dir", ".")),
}
# slangc removes unused locals even at -O0; with debug information it keeps them, so the baseline probe keeps the
# argument reads the call's probe has. Debug instructions never join an id. A SPIR-V input probe is lowered without
# it, as a project ships its SPIR-V.
DEBUG_INFO = {"slang": ("-g2",)}
# The flags that make a compiler keep the resources a shader declares but never reads, so its SPIR-V keeps the
# bindings the source gives them. glslang and naga keep them without one.
KEEP_BINDINGS = {"hlsl": ("-fspv-preserve-bindings",), "slang": ("-preserve-params",)}
# The flag that lowers HLSL with Direct3D's memory layout rather than Vulkan's: a structured buffer's elements are
# packed as Direct3D packs them, so a float3 element takes 12 bytes where Vulkan's std430 rules give it 16, and a
# constant buffer's members are packed into Direct3D's 16-byte registers (DXC, docs/SPIR-V.rst, "Memory layout
# rules"). Such a module needs Vulkan's scalar block layout, which it declares with :data:`SCALAR_LAYOUT`.
DX_LAYOUT = {"hlsl": ("-fvk-use-dx-layout",)}
# The flags that give HLSL's samplers bindings of their own. A Direct3D program may bind a sampler to s0 and a writable
# buffer to u0, but DXC numbers a Vulkan binding after the register alone, so the two share binding 0 unless one
# register class is shifted (DXC, docs/SPIR-V.rst, "HLSL global variables and Vulkan binding").
SAMPLER_SHIFT = {"hlsl": ("-fvk-s-shift", "1000", "all")}
# How a module says that its blocks rely on Vulkan's scalar block layout, as glslang writes it for
# GL_EXT_scalar_block_layout; the conformance harness validates such a module with spirv-val --scalar-block-layout.
SCALAR_LAYOUT = 'OpSourceExtension "GL_EXT_scalar_block_layout"'
# The first debug or annotation instruction of a disassembled module, before which a source extension may go.
_DEBUG_OR_ANNOTATION = re.compile(
    r"^[ \t]*(?:%\S+ = )?Op(?:String|Source\w*|Name|MemberName|ModuleProcessed|Decorate\w*|MemberDecorate\w*)\b",
    re.M,
)
# The flags that let glslang lower OpenGL GLSL, whose stage inputs and outputs may have no location, for Vulkan.
AUTO_LOCATIONS = {"glsl": ("--auto-map-locations",)}
# GLSL for Vulkan has no gl_VertexID or gl_InstanceID: it names the vertex and instance index gl_VertexIndex and
# gl_InstanceIndex (GL_KHR_vulkan_glsl), so OpenGL GLSL is lowered with those names. gl_InstanceIndex also counts the
# draw's first instance, so the vertex capture worker always starts each draw at instance zero.
VULKAN_NAMES = {"gl_VertexID": "gl_VertexIndex", "gl_InstanceID": "gl_InstanceIndex"}
_OPENGL_NAME = re.compile(rf"\b(?:{'|'.join(VULKAN_NAMES)})\b")


def vulkan_glsl(source: str) -> str:
    """OpenGL GLSL ``source`` with the vertex and instance index given their Vulkan names (:data:`VULKAN_NAMES`)."""
    return _OPENGL_NAME.sub(lambda match: VULKAN_NAMES[match[0]], source)


def can_lower(language: str) -> bool:
    compiler = SPIRV_COMPILERS.get(language)
    return bool(
        compiler and validators.command(compiler[0]) and validators.command("spirv-dis")
    )


def lower(
    language: str,
    source: str,
    entry: str = "main",
    stage: str = "compute",
    *,
    raw_ids: bool = True,
    keep_bindings: bool = False,
    auto_locations: bool = False,
    capture_position: bool = False,
    debug: bool = True,
    dx_layout: bool = False,
    shift_samplers: bool = False,
    shift_scene: bool = False,
    hlsl_target: str = "",
    rust_profile: str = "",
) -> tuple[str, str]:
    """Compile a probe to SPIR-V and disassemble it: ``(assembly, "")`` on success, ``("", log)`` if not.

    ``raw_ids`` numbers every id instead of naming it after its debug name, so assemblies compare by instruction.
    ``keep_bindings`` keeps the resources the probe never reads (:data:`KEEP_BINDINGS`), ``auto_locations``
    numbers the stage inputs and outputs that have no location (:data:`AUTO_LOCATIONS`), ``debug`` adds the
    compiler's debug information (:data:`DEBUG_INFO`), ``dx_layout`` lays HLSL's resources out as Direct3D does
    (:data:`DX_LAYOUT`), and ``shift_samplers`` keeps HLSL's samplers off its buffers' bindings
    (:data:`SAMPLER_SHIFT`). ``shift_scene`` separates an explicit t0 scene and u0 result in a ray generator.
    ``hlsl_target`` and ``rust_profile`` select the same compiler and profile used in validation.
    GLSL is lowered with the Vulkan names of its vertex and
    instance index (:func:`vulkan_glsl`), and WGSL as naga reads it (:func:`.validators.naga_source`). A translation
    whose host chooses its workgroup size gets a size of one in each dimension, as its validation does. Call only
    when :func:`can_lower` is true.
    """
    tool, arguments = SPIRV_COMPILERS[language]
    profile = HLSL_PROFILES.get(stage, "")
    if language == "hlsl" and hlsl_target:
        (tool,) = validators.toolchain(language, hlsl_target)
        if not validators.command(tool):
            return "", f"{tool} is not installed"
        profile = validators.hlsl_profile(stage, hlsl_target)
    name = "probe" + (
        f".{GLSL_STAGES[stage]}" if language == "glsl" else SUFFIX[language]
    )
    fields = {
        "source": name,
        "entry": entry,
        "stage": SLANG_STAGES.get(stage, stage),
        "profile": profile,
        "environment": (
            SPIRV_1_4_ENVIRONMENT if stage in SPIRV_1_4_STAGES else SPIRV_ENVIRONMENT
        ),
    }
    with tempfile.TemporaryDirectory(prefix="crosstl-coverage-") as scratch:
        if language == "glsl":
            source, error = validators.gles_patch_source(source, stage, scratch)
            if error:
                return "", error.log
            source = vulkan_glsl(source)
        elif language == "wgsl":
            # Naga accepts subgroup builtins without the directive, but its
            # default SPIR-V 1.0 cannot declare GroupNonUniform capabilities.
            read = validators.naga_source(source)
            if read != source:
                arguments = (*arguments, "--spirv-version", "1.3")
            source = read
        elif language == "rust":
            source = validators.host_sized_rust(source)
        Path(scratch, name).write_text(source)
        filled = [a.format(**fields) for a in arguments]
        if language in ("hlsl", "slang"):
            filled += validators.host_workgroup_defines(source)
        elif language == "wgsl":
            filled += validators.host_workgroup_overrides(source)
        if language == "slang":
            filled += validators.slang_conformance(source)
        if capture_position and language == "wgsl" and stage == "vertex":
            # Naga normally flips clip-space Y for the Vulkan viewport.
            # The geometry reader captures Position before that conversion.
            filled += ["--keep-coordinate-space"]
        if keep_bindings:
            filled += KEEP_BINDINGS.get(language, ())
        if auto_locations:
            filled += AUTO_LOCATIONS.get(language, ())
        if debug:
            filled += DEBUG_INFO.get(language, ())
        if shift_samplers:
            filled += SAMPLER_SHIFT.get(language, ())
        if shift_scene:
            if language not in ("hlsl", "slang") or stage != "ray-generation":
                return "", "The scene binding shift is only for DirectX ray generators"
            filled += ["-fvk-t-shift", "1", "0"]
        relaxed = dx_layout and language in DX_LAYOUT
        if relaxed:
            filled += DX_LAYOUT[language]
        if tool == "rust-gpu":
            compiled = validators.compile_rust(stage, rust_profile, filled, scratch)
        else:
            compiled = validators.run([*validators.command(tool), *filled], scratch)
        if not compiled.accepted:
            return "", compiled.log
        try:
            result = subprocess.run(
                [
                    *validators.command("spirv-dis"),
                    *(["--raw-id"] if raw_ids else []),
                    "probe.spv",
                ],
                capture_output=True,
                text=True,
                timeout=TIMEOUT,
                cwd=scratch,
            )
        except subprocess.TimeoutExpired:
            return "", f"spirv-dis timed out after {TIMEOUT} s"
        if result.returncode != 0:
            return "", result.stderr.strip()[-2000:]
        return (with_scalar_layout(result.stdout) if relaxed else result.stdout), ""


def with_scalar_layout(assembly: str) -> str:
    """``assembly`` declaring that its blocks rely on the scalar block layout (:data:`SCALAR_LAYOUT`).

    The declaration is a debug instruction, so it goes before the module's first debug or annotation instruction.
    """
    if SCALAR_LAYOUT in assembly:
        return assembly
    found = _DEBUG_OR_ANNOTATION.search(assembly)
    at = found.start() if found else len(assembly)
    return f"{assembly[:at]}{SCALAR_LAYOUT}\n{assembly[at:]}"


_CAPABILITY = re.compile(r"^[ \t]*OpCapability (\w+)[ \t]*\n", re.M)


# Although lavapipe can create a pipeline after capability trimming,
# vkCreateShaderModule also requires the device to enable each declared
# extension (VUID-VkShaderModuleCreateInfo-pCode-08742). Only consider
# rust-gpu features with a known capability requirement. Never infer that
# debug instructions or the Vulkan memory model are unused.
_EXTENSION = re.compile(r'^[ \t]*OpExtension "(\w+)"[ \t]*\n', re.M)
_EXTENSION_CAPABILITIES = {
    "SPV_EXT_shader_atomic_float_add": {"AtomicFloat32AddEXT", "AtomicFloat64AddEXT"},
    "SPV_EXT_shader_atomic_float_min_max": {
        "AtomicFloat16MinMaxEXT",
        "AtomicFloat32MinMaxEXT",
        "AtomicFloat64MinMaxEXT",
    },
    "SPV_EXT_shader_stencil_export": {"StencilExportEXT"},
    "SPV_KHR_fragment_shader_barycentric": {"FragmentBarycentricKHR"},
    "SPV_KHR_post_depth_coverage": {"SampleMaskPostDepthCoverage"},
    "SPV_KHR_ray_query": {"RayQueryKHR", "RayTraversalPrimitiveCullingKHR"},
    "SPV_KHR_ray_tracing": {"RayTracingKHR", "RayTraversalPrimitiveCullingKHR"},
    "SPV_KHR_ray_tracing_position_fetch": {
        "RayQueryPositionFetchKHR",
        "RayTracingPositionFetchKHR",
    },
    "SPV_KHR_shader_clock": {"ShaderClockKHR"},
}


def _retire_extensions(candidate: str, removed: set[str]) -> str:
    """Drop a declaration only with its last capability in the same validation batch."""
    # Both kinds of declaration precede the memory model. Avoid scanning
    # or rewriting any instructions and source strings after it.
    header, model, body = candidate.partition("OpMemoryModel")
    remaining = set(_CAPABILITY.findall(header))
    unused = {
        name
        for name, required in _EXTENSION_CAPABILITIES.items()
        if removed & required and not remaining & required
    }
    if not unused:
        return candidate
    header = _EXTENSION.sub(lambda m: "" if m[1] in unused else m[0], header)
    return header + model + body


def without_unused_capabilities(assembly: str) -> str:
    """``assembly`` without unused capabilities and their optional Rust extensions.

    rust-gpu compiles every probe with all of ``rustgpu.CAPABILITIES`` enabled and removes only the ones it knows how
    to prove unused. A Vulkan module may only declare capabilities the device enables (Vulkan 1.4,
    VUID-VkShaderModuleCreateInfo-pCode-08740), and lavapipe will not create a pipeline from one that declares more.
    spirv-val requires every capability an instruction, type, decoration or built-in of the module needs, so what it
    accepts is what the module uses. Validate dropping a corresponding extension in the same batch.
    Leave invalid inputs intact for the final validation diagnostic.
    """
    target = validators.spirv_environment([assembly])
    assemble, validate = validators.command("spirv-as"), validators.command("spirv-val")
    with tempfile.TemporaryDirectory(prefix="crosstl-coverage-") as scratch:

        def valid(text: str) -> bool:
            Path(scratch, "probe.spvasm").write_text(text)
            steps = (
                [*assemble, "--target-env", target, "probe.spvasm", "-o", "probe.spv"],
                [*validate, "--target-env", target, "probe.spv"],
            )
            return all(validators.run(step, scratch).accepted for step in steps)

        def trim(batch: list[re.Match[str]]) -> None:
            nonlocal assembly
            # Always visit later lines first, so removing one preserves all remaining offsets.
            candidate = assembly
            for found in batch:
                candidate = candidate[: found.start()] + candidate[found.end() :]
            # Extension declarations follow all capabilities, so retiring
            # them cannot move a capability still to be checked.
            candidate = _retire_extensions(candidate, {found[1] for found in batch})
            if valid(candidate):
                assembly = candidate
            elif len(batch) > 1:
                middle = len(batch) // 2
                trim(batch[:middle])
                trim(batch[middle:])

        capabilities = [m for m in _CAPABILITY.finditer(assembly) if m[1] != "Shader"]
        # Never turn an invalid module into a passing probe by deleting a declaration.
        if not capabilities or not valid(assembly):
            return assembly
        if len(capabilities) <= 3:
            # Splitting a failed batch this small can cost more than testing its members.
            for found in reversed(capabilities):
                trim([found])
            return assembly
        # Narrow arithmetic often needs Int8 or Int16. Trying to drop either inside a long batch
        # forces repeated subdivision. These hints only choose boundaries. Still try each hinted
        # deletion and validate it, even when a width appears only in a debug string.
        separate = {"VulkanMemoryModel"}
        for width in ("8", "16"):
            if f"OpTypeInt {width} " in assembly:
                separate.add(f"Int{width}")
        for _, batch in groupby(
            reversed(capabilities), lambda m: m[1] if m[1] in separate else None
        ):
            trim(list(batch))
    return assembly


# DXC declares a counter buffer, of this type, for every RWStructuredBuffer a function takes as a parameter, and
# -fspv-preserve-bindings keeps it, with a binding of its own, when nothing uses it.
_COUNTER = re.compile(r'^\s*OpName (%\S+) "type\.ACSBuffer\.counter"$', re.M)
# One instruction that defines an id: the id, the opcode and the operands.
DEFINITION = re.compile(r"^\s*(%\S+) = (Op\w+)((?: \S+)*)\s*$")
# Instructions that name or decorate an id without using it.
_ANNOTATIONS = frozenset({"OpName", "OpDecorate"})


def unused_buffers(
    variables: set[str], lines: list[str], *, ignore_debug: bool = False
) -> set[str]:
    """The SPIR-V variables named only by their declaration, metadata or entry-point interface.

    Slang's debug records do not read a buffer. Ignore them only when checking reads.
    Removing a buffer that a debug instruction still names would invalidate the module.
    """
    unused = variables.copy()
    debug = set()
    for line in lines:
        words = line.split()
        if ignore_debug and words[1:] == [
            "=",
            "OpExtInstImport",
            '"NonSemantic.Shader.DebugInfo.100"',
        ]:
            debug.add(words[0])
        if (
            debug
            and len(words) > 5
            and words[1:3] == ["=", "OpExtInst"]
            and words[4] in debug
            and words[5] == "DebugGlobalVariable"
        ):
            continue
        if words[:1] == ["OpEntryPoint"] or (
            words and words[0] in variables and words[1:3] == ["=", "OpVariable"]
        ):
            continue
        unused.difference_update(words[2:] if _annotates(words) else words)
        if not unused:
            break
    return unused


def without_unused_counters(assembly: str) -> str:
    """``assembly`` without the counter buffers DXC declares that nothing uses.

    The source declares no such buffer and the shader never reads it, so it is no resource the host binds.
    """
    types = set(_COUNTER.findall(assembly))
    if not types:
        return assembly
    lines = assembly.splitlines(keepends=True)
    defined = [DEFINITION.match(line) for line in lines]
    pointers = {
        found[1]
        for found in defined
        if found and found[2] == "OpTypePointer" and found[3].split()[-1] in types
    }
    counters = {
        found[1]
        for found in defined
        if found and found[2] == "OpVariable" and found[3].split()[0] in pointers
    }
    unused = unused_buffers(counters, lines)
    kept = []
    for line, found in zip(lines, defined):
        words = line.split()
        if (found and found[1] in unused) or (_annotates(words) and words[1] in unused):
            continue
        if words[:1] == ["OpEntryPoint"]:
            line = re.sub(
                r"[ \t]+(%\S+)", lambda m: "" if m[1] in unused else m[0], line
            )
        kept.append(line)
    return "".join(kept)


# How far :func:`with_image_bindings` moves an image, past the bindings of the samplers :data:`SAMPLER_SHIFT` moves.
IMAGE_SHIFT = 2000
_IMAGE_TYPES = frozenset({"OpTypeImage", "OpTypeSampledImage"})


def with_image_bindings(assembly: str) -> str:
    """``assembly``, which DXC wrote, with bindings of their own for its textures and typed buffers.

    A Direct3D program may bind a texture to t0 and a writable buffer to u0, and DXC gives both binding 0, as it does a
    sampler at s0 (:data:`SAMPLER_SHIFT`). Its flags move a whole register class, and a structured buffer in the same
    class as the texture must keep the binding the host gives it, so the images move here.
    """
    defined = {
        found[1]: (found[2], found[3].split())
        for found in map(DEFINITION.match, assembly.splitlines())
        if found
    }

    def image(name: str) -> bool:
        opcode, operands = defined.get(name, ("", []))
        if opcode in ("OpTypeArray", "OpTypeRuntimeArray"):
            return image(operands[0])
        return opcode in _IMAGE_TYPES

    images = {
        name
        for name, (opcode, operands) in defined.items()
        if opcode == "OpVariable"
        and operands[1] == "UniformConstant"
        and image(defined[operands[0]][1][1])
    }
    return _BINDING.sub(
        lambda found: (
            f"{found[1]}{int(found[3]) + IMAGE_SHIFT}"
            if found[2] in images
            else found[0]
        ),
        assembly,
    )


_BINDING = re.compile(r"^(\s*OpDecorate (%\S+) Binding )(\d+)", re.M)


def _annotates(words: list[str]) -> bool:
    return bool(words) and words[0] in _ANNOTATIONS
