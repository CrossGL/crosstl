"""Native checks of translated corpus artifacts, per target and stage.

Each target's own checker decides validity: ``xcrun metal`` for MSL, DXC with validation (signed DXIL) for HLSL,
or DXC writing validated Vulkan SPIR-V for HLSL that calls the printf intrinsic, glslang for desktop GLSL and GLSL ES,
and spirv-as plus spirv-val for SPIR-V. Translated programs keep several
stages in one artifact, so every entry point found in the artifact is checked and all of them must pass.
"""

from __future__ import annotations

import re
import tempfile
from dataclasses import replace
from pathlib import Path

from crosstl.project.directx_toolchain import samples_integers
from crosstl.project.host_reflection import hlsl_graphics_source
from crosstl.translator.codegen.host_workgroup_size_ids import (
    HOST_WORKGROUP_SIZE_MACROS,
)
from tools.coverage.validators import webgl_checked_source

from ..process import run
from ..toolchains import tool
from ..validators import dxil_is_signed, hlsl_arguments, spirv_layout_flags
from .manifest import GLSLANG_STAGE, RAY_TRACING
from .metal_entries import HIT_STAGES, has_hit_entry

TIMEOUT = 120
COMMENTS = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
DXC_PREFIX = {
    "compute": "cs",
    "vertex": "vs",
    "fragment": "ps",
    "geometry": "gs",
    "tess_control": "hs",
    "tess_eval": "ds",
    "mesh": "ms",
    "task": "as",
}
HLSL_SHADER_ATTRIBUTE = {
    "vertex": "vertex",
    "pixel": "fragment",
    "fragment": "fragment",
    "compute": "compute",
    "geometry": "geometry",
    "hull": "tess_control",
    "domain": "tess_eval",
    "mesh": "mesh",
    "amplification": "task",
}
HLSL_CONVENTIONAL = {
    "VSMain": "vertex",
    "PSMain": "fragment",
    "CSMain": "compute",
    "GSMain": "geometry",
    "HSMain": "tess_control",
    "DSMain": "tess_eval",
    "MSMain": "mesh",
    "ASMain": "task",
}
GLSL_GUARDS = {
    "GL_VERTEX_SHADER": "vertex",
    "GL_FRAGMENT_SHADER": "fragment",
    "GL_COMPUTE_SHADER": "compute",
    "GL_GEOMETRY_SHADER": "geometry",
    "GL_TESS_CONTROL_SHADER": "tess_control",
    "GL_TESS_EVALUATION_SHADER": "tess_eval",
}
ENTRY_PATTERNS = {
    "metal": re.compile(
        r"\b(?:kernel|vertex|fragment)\s+(?:(?:const|static|inline)\s+)*[\w:]+(?:\s*<[^;{}]*?>)?[\s*&]+\w+\s*\("
        r"|\[\[\s*(?:kernel|vertex|fragment|mesh|object|visible)\s*(?:\]\]|,)|\[\[host_name\("
    ),
    "glsl": re.compile(r"\bvoid\s+main\s*\("),
    "essl": re.compile(r"\bvoid\s+main\s*\("),
    "spirv": re.compile(r"^\s*OpEntryPoint\b", re.M),
}
SPIRV_ENVIRONMENT = {"1.4": "vulkan1.2", "1.5": "vulkan1.2", "1.6": "vulkan1.3"}


def count_entries(text, target, *, stages=(), entry=None):
    """Entry points an artifact declares; an artifact without one is not a usable translation."""
    if target == "metal" and len(stages) == 1 and stages[0] in HIT_STAGES:
        return int(has_hit_entry(text, stages[0], entry))
    if target == "hlsl":
        # A compute function can have a shader attribute, a numthreads
        # attribute and a conventional name. DXC sees just one entry.
        # Keep counting a bare main when the caller supplied no stage.
        return len(hlsl_entries(text, stages or (None,)))
    if target != "spirv":
        text = COMMENTS.sub(" ", text)
    return len(ENTRY_PATTERNS[target].findall(text))


def _verdict(results, **extra):
    statuses = [result.status for result in results]
    for status in ("unavailable", "harness-error", "timeout", "rejected"):
        if status in statuses:
            verdict = status
            break
    else:
        verdict = "accepted"
    failing = next((r for r in results if r.status != "accepted"), None)
    return {
        "verdict": verdict,
        "commands": [" ".join(result.command) for result in results],
        "log": (failing.log if failing else "")[-1500:],
        **extra,
    }


def _missing(*names):
    for name in names:
        if not tool(name).available:
            return {"verdict": "unavailable", "commands": [], "log": tool(name).reason}
    return None


def check_metal(path, scratch):
    return _missing("metal") or _verdict(
        [
            run(
                [*tool("metal").command, "-c", path, "-o", Path(scratch) / "unit.air"],
                timeout=TIMEOUT,
            )
        ]
    )


def hlsl_entries(text, stages):
    """Return each HLSL entry's name and stage for the DXC checks."""
    text, graphics = hlsl_graphics_source(text)
    return _hlsl_entries(text, stages, graphics)


def _hlsl_entries(text, stages, graphics):
    function = r"(?:\[[^\]]*\]\s*)*[\w<>,\s:]+?\s+(\w+)\s*\("
    entries = dict(graphics)
    for match in re.finditer(r"\[\s*numthreads\s*\([^)]*\)\s*\]\s*" + function, text):
        entries[match.group(1)] = "compute"
    for match in re.finditer(
        r"\[\s*shader\s*\(\s*\"(\w+)\"\s*\)\s*\]\s*" + function, text
    ):
        entries[match.group(2)] = HLSL_SHADER_ATTRIBUTE.get(
            match.group(1).lower(), match.group(1).lower()
        )
    for name, stage in HLSL_CONVENTIONAL.items():
        # A helper may own PSMain when the actual entry is PSMain_2.
        if stage in graphics.values():
            continue
        if name not in entries and re.search(rf"\b{name}\s*\(", text):
            entries[name] = stage
    if not entries and len(stages) == 1 and re.search(r"\bmain\s*\(", text):
        entries["main"] = stages[0]
    return sorted(entries.items())


# DXIL has no print operation: DXC rejects the printf intrinsic there ("use of unsupported identifier") and compiles it
# only for Vulkan SPIR-V, as NonSemantic.DebugPrintf, validating the module as it writes it. An HLSL artifact that calls
# the intrinsic is therefore checked as SPIR-V; one that declares its own printf function is still checked as DXIL.
HLSL_SPIRV_ARGUMENTS = ("-spirv", "-fspv-target-env=vulkan1.1")
HIT_OBJECT = re.compile(r"\bdx\s*::\s*(?:HitObject|MaybeReorderThread)\b")
TRIANGLE_CORNERS = re.compile(r"\b(?:Candidate|Committed)?TriangleObjectPositions\b")
GROUP_MEMORY_LIMIT = re.compile(r"\[\s*GroupSharedLimit\s*\(")
PRINTF_CALL = re.compile(r"\bprintf\s*\(")
PRINTF_DECLARATION = re.compile(r"\b(?!return\b|else\b|case\b)\w+[\s*&]+printf\s*\(")


def calls_printf_intrinsic(text):
    """Whether HLSL source calls the printf intrinsic, not a printf function it declares."""
    text = COMMENTS.sub(" ", text)
    return bool(PRINTF_CALL.search(text)) and not PRINTF_DECLARATION.search(text)


def hlsl_shader_model(text):
    """The source profile is 6.6, 6.7 for integer sampling and 6.9 for hit objects.

    Only 6.10 has the corners of a hit triangle and a shader's own limit for group memory.
    """
    text = COMMENTS.sub(" ", text)
    if TRIANGLE_CORNERS.search(text) or GROUP_MEMORY_LIMIT.search(text):
        return "6_10"
    if HIT_OBJECT.search(text):
        return "6_9"
    return "6_7" if samples_integers(text) else "6_6"


def check_hlsl(path, scratch, stages):
    text = Path(path).read_text(errors="replace")
    spirv = calls_printf_intrinsic(text)
    model = hlsl_shader_model(text)
    # Only DXC's preview knows Shader Model 6.10.
    compiler = "dxc-preview" if model == "6_10" else "dxc"
    missing = _missing(compiler)
    if missing:
        return missing
    # Native 16-bit scalars, vectors (float16_t3) and matrices need -enable-16bit-types.
    extra = hlsl_arguments(path)
    entries = hlsl_entries(text, stages)
    jobs = [
        (
            (name, f"{DXC_PREFIX[stage]}_{model}", ["-E", name])
            if stage in DXC_PREFIX
            else (name, f"lib_{model}", ["-default-linkage", "external"])
        )
        for name, stage in entries
    ] or [("library", f"lib_{model}", ["-default-linkage", "external"])]
    results = []
    for index, (name, profile, arguments) in enumerate(jobs):
        output = Path(scratch) / f"entry{index}.{'spv' if spirv else 'dxil'}"
        result = run(
            [
                *tool(compiler).command,
                *(HLSL_SPIRV_ARGUMENTS if spirv else ()),
                path,
                "-T",
                profile,
                *arguments,
                "-HV",
                "2021",
                *extra,
                "-Fo",
                output,
            ],
            timeout=TIMEOUT,
        )
        if (
            not spirv
            and result.status == "accepted"
            and not (output.is_file() and dxil_is_signed(output))
        ):
            result = type(result)(
                result.command,
                "rejected",
                result.returncode,
                result.log + "\nunsigned DXIL",
            )
        results.append(result)
        if result.status != "accepted":
            break
    return _verdict(results, entries=[name for name, _, _ in jobs])


# Stages the GLSL generator writes with an extension defined only for SPIR-V generation.
# "object" is the name of the task stage in Metal, which translated artifacts keep.
VULKAN_ONLY_STAGES = RAY_TRACING | {"mesh", "task", "object"}


# An input of a fragment stage that a mesh stage writes for each primitive.
PER_PRIMITIVE = re.compile(r"\bperprimitiveEXT\b")

# A buffer reference block, whose pointers GLSL output writes as addresses of device memory.
BUFFER_REFERENCE = re.compile(r"\blayout\s*\(\s*buffer_reference\b")


def glsl_environment(stages, text=""):
    """glslang options for the API a GLSL artifact's stages, and the features of its ``text``, exist in.

    Ray tracing stages exist only in Vulkan: GL_EXT_ray_tracing is defined for SPIR-V generation, and glslang
    rejects the extension under OpenGL rules. So do the mesh and task stages the GLSL generator writes with
    GL_EXT_mesh_shader, which glslang accepts only when it generates SPIR-V 1.4 or later ("not supported for current
    targeted SPIR-V version" under OpenGL rules); OpenGL has only GL_NV_mesh_shader. They are checked with Vulkan
    1.2 rules, the first Vulkan whose SPIR-V (1.5) includes the 1.4 that SPV_KHR_ray_tracing and SPV_EXT_mesh_shader
    require. GL_EXT_buffer_reference is defined for Vulkan alone too, so an artifact that declares a buffer reference
    is checked with the same rules. Every other artifact is checked with the OpenGL or OpenGL ES rules its
    ``#version`` selects.
    """
    if (
        BUFFER_REFERENCE.search(text)
        or PER_PRIMITIVE.search(text)
        or (stages and set(stages) <= VULKAN_ONLY_STAGES)
    ):
        return ["--target-env", "vulkan1.2"]
    return []


def _glsl_command(path, stage, scratch, text):
    environment = glsl_environment([stage], text)
    # Vulkan rules make glslang write SPIR-V, by default to ``<stage>.spv`` in the working directory.
    output = ["-o", str(Path(scratch) / f"{stage}.spv")] if environment else []
    return [
        *tool("glslangValidator").command,
        *environment,
        *output,
        "-S",
        GLSLANG_STAGE[stage],
        path,
    ]


# A specialization constant without a default reads its source-path value from a macro that the host defines after
# #version (crosstl/translator/codegen/glsl_specialization_macros.py), as an MSL host passes MTLFunctionConstantValues.
# The check defines each macro with the value the artifact's SPIR-V path encodes, as spirv-val checks a SPIR-V module
# under its default specialization.
SPECIALIZATION_MACRO = re.compile(
    r"encoding_default=([^;\s]+);[\s*]*source_macro=(\w+)"
)
GLSL_VERSION_LINE = re.compile(r"^[ \t]*#[ \t]*version\b[^\n]*\n", re.M)
# A workgroup size the source's host chooses reads its source-path value from three macros
# (crosstl/translator/codegen/glsl_host_workgroup_size.py); the check gives them the size of one invocation that
# the artifact's SPIR-V path encodes as their default.
HOST_WORKGROUP_SIZE_DEFAULT = "1"


def glsl_specialized_source(path, text, scratch):
    """``path``, or a copy in ``scratch`` that defines the artifact's specialization macros after ``#version``."""
    macros = {
        match.group(2): match.group(1) for match in SPECIALIZATION_MACRO.finditer(text)
    }
    if any(f"defined({macro})" in text for macro in HOST_WORKGROUP_SIZE_MACROS):
        macros.update(
            dict.fromkeys(HOST_WORKGROUP_SIZE_MACROS, HOST_WORKGROUP_SIZE_DEFAULT)
        )
    version = GLSL_VERSION_LINE.search(text)
    if not macros or version is None:
        return path
    following_line = text.count("\n", 0, version.end()) + 1
    defines = "".join(
        f"#define {name} {value}\n" for name, value in sorted(macros.items())
    )
    copy = Path(scratch) / Path(path).name
    copy.write_text(
        f"{text[: version.end()]}{defines}#line {following_line}\n{text[version.end() :]}"
    )
    return str(copy)


def _graphics_to_link(guarded, stages, text, webgl):
    if not guarded:
        return set()
    declared = set(stages) | set(guarded)
    graphics = {"vertex", "fragment"}
    if webgl:
        # GLSL ES 3.00 can leave both guarded bodies inactive under -S.
        return declared & graphics
    # The desktop source can also hold a separate compute shader. Only
    # link a direct vertex-to-fragment pair under OpenGL rules.
    if declared - {"compute"} == graphics and not glsl_environment(graphics, text):
        return graphics
    return set()


def _link_graphics(source, stages, scratch):
    """Link the same graphics stages the host selects from a combined artifact."""
    from crosstl.project.pipeline import _filter_glslang_guarded_stage_source

    text = Path(source).read_text(encoding="utf-8", errors="replace")
    paths = []
    for guard, stage in GLSL_GUARDS.items():
        if stage in stages:
            path = Path(scratch) / f"probe.{GLSLANG_STAGE[stage]}"
            path.write_text(
                _filter_glslang_guarded_stage_source(text, guard), encoding="utf-8"
            )
            paths.append(path)
    result = run([*tool("glslangValidator").command, "-l", *paths], timeout=TIMEOUT)
    # Keep the stage and line stable in repeated issue reports.
    log = result.log
    for path in paths:
        log = log.replace(str(path), path.name)
    return replace(result, log=log)


def check_glsl(path, stages, *, webgl=False):
    """glslang with the rules of the API the stages exist in (:func:`glsl_environment`)."""
    missing = _missing("glslangValidator")
    if missing:
        return missing
    text = Path(path).read_text(errors="replace")
    guarded = [
        stage
        for guard, stage in GLSL_GUARDS.items()
        if re.search(rf"#\s*if(?:def)?\s+(?:defined\s*\(\s*)?{guard}\b", text)
    ]
    selected = guarded or list(stages)
    results = []
    with tempfile.TemporaryDirectory(prefix="crosstl-glslang-") as scratch:
        source = glsl_specialized_source(path, text, scratch)
        for stage in selected:
            result = run(_glsl_command(source, stage, scratch, text), timeout=TIMEOUT)
            results.append(result)
            if result.status != "accepted":
                break
        else:
            # Syntax alone cannot prove that each stage defines main or
            # that its interface agrees with the next stage.
            if graphics := _graphics_to_link(guarded, stages, text, webgl):
                results.append(_link_graphics(source, graphics, scratch))
    return _verdict(results, entries=selected)


def spirv_environment(text):
    match = re.search(r"^; Version: (\d+\.\d+)", text, re.M)
    return SPIRV_ENVIRONMENT.get(match.group(1), "vulkan1.1") if match else "vulkan1.1"


# An entry whose size the pipeline specializes, next to entries of other sizes, is sized by LocalSizeId, which Vulkan
# accepts when the device enables VK_KHR_maintenance4 (crosstl/translator/codegen/spirv_entry_workgroup_sizes.py).
LOCAL_SIZE_ID = re.compile(r"^\s*OpExecutionModeId\s+%\S+\s+LocalSizeId\b", re.M)


def spirv_features(path, text):
    """spirv-val options for the device features the module requires."""
    sizes = ["--allow-localsizeid"] if LOCAL_SIZE_ID.search(text) else []
    return [*sizes, *spirv_layout_flags(path)]


def check_spirv(path, scratch):
    missing = _missing("spirv-as", "spirv-val")
    if missing:
        return missing
    text = Path(path).read_text(errors="replace")
    environment = spirv_environment(text)
    binary = Path(scratch) / "unit.spv"
    results = [
        run(
            [
                *tool("spirv-as").command,
                "--target-env",
                environment,
                path,
                "-o",
                binary,
            ],
            timeout=TIMEOUT,
        )
    ]
    if results[0].status == "accepted":
        results.append(
            run(
                [
                    *tool("spirv-val").command,
                    "--target-env",
                    environment,
                    *spirv_features(path, text),
                    binary,
                ],
                timeout=TIMEOUT,
            )
        )
    return _verdict(results, environment=environment)


# GLSL ES requires #version before anything else, comments included (GLSL ES 3.00 section 3.4).
ESSL_VERSION = re.compile(r"\A#[ \t]*version[ \t]+300[ \t]+es\b")


def check_essl(path, stages):
    """WebGL 2 compiles GLSL ES 3.00 only; glslang would judge a desktop ``#version`` by desktop rules instead."""
    text = Path(path).read_text(errors="replace")
    if not ESSL_VERSION.match(text):
        return {
            "verdict": "rejected",
            "commands": [],
            "log": "the WebGL 2 artifact does not begin with #version 300 es",
        }
    checked = webgl_checked_source(text)
    if checked == text:
        return check_glsl(path, stages, webgl=True)
    with tempfile.TemporaryDirectory(prefix="crosstl-webgl-") as scratch:
        copy = Path(scratch) / Path(path).name
        copy.write_text(checked)
        return check_glsl(copy, stages, webgl=True)


def check(path, target, stages):
    """Validate one artifact; returns verdict (accepted, rejected, timeout, unavailable, harness-error) and log."""
    with tempfile.TemporaryDirectory() as scratch:
        if target == "metal":
            return check_metal(path, scratch)
        if target == "hlsl":
            return check_hlsl(path, scratch, stages)
        if target == "essl":
            return check_essl(path, stages)
        if target == "glsl":
            return check_glsl(path, stages)
        if target == "spirv":
            return check_spirv(path, scratch)
    raise ValueError(f"Unknown corpus target {target!r}")
