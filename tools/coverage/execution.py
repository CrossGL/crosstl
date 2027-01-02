"""Run supported probes on a device and compare their outputs with the native probe.

A translation the reference tool accepts can still compute something else. Where Core's conformance harness
(``tests/conformance``) has a runtime for a language, the native probe and CrossTL's translation run there on the
same inputs, and a translation that writes other results, writes outside its output buffer, binds other resources
than the native probe, or that the runtime rejects is wrong. The diagnostic of a rejected translation quotes the first
lines of the runtime's message. The harness binds both probes the way it finds the native probe's buffers bound, so a
translation that turns those buffers into something else, such as pointers in a uniform block, cannot run in the native
probe's place.

Slang, WGSL and Rust normally run as the SPIR-V that the language's reference compiler (slangc, naga or rust-gpu)
writes for them, on the harness's Vulkan runtime. Selected WGSL probes run directly on WebGPU. A WGSL workgroup
reference that naga 30 cannot lower to valid SPIR-V can also run there while its translation runs on Vulkan.
HLSL probes on a
host without the harness's Direct3D 12 runtime run as the SPIR-V DXC writes. The two go through the same compiler, so a
difference between them comes from the translation. A probe the compiler cannot
lower keeps its validation result. On Vulkan, compare binary16 operations only after the host verifies
the native words. These checks include the half square, conversions, HLSL reinterpretations, Slang unpack
and sign copying, and the distinct HLSL and Slang dot products. Other probes whose SPIR-V declares a
16-bit float keep their validation result because lavapipe can skip rounding through it.
rust-gpu leaves out the dummy storage buffer of calls that read no arguments. In a matrix
comparison, the other module can prove that this input is unused while both outputs stay at binding 1.
DXC declares a counter buffer for each RWStructuredBuffer a function takes as a parameter; the source declares no such
buffer, so one that nothing uses is left out of the SPIR-V instead of asking the host for a binding.
The harness assembles and validates that SPIR-V for the oldest Vulkan version whose SPIR-V version is at least the
one the compiler wrote: slangc writes SPIR-V 1.5, which Vulkan 1.1 does not accept.

Where the selected runtimes include the harness's Direct3D 12 WARP, HLSL probes run there as HLSL instead, with the
entry point :func:`validators.hlsl_entry` names, compiled by DXC for the harness's shader model
(``tests.conformance.validators.HLSL_PROFILE``). A probe that DXC rejects there only because it calls an operation of
Shader Model 6.7 or 6.8 is compiled again at that model (``tests.conformance.validators.later_profiles``). The native
multisample UAV probes start at 6.7 and require the device's optional writable multisample support. A probe that
needs Shader Model 6.9, which the WARP device cannot create pipelines for, fails to compile and keeps its validation
result, and so does one that queries a ray query. The Windows coverage job runs them so, and
``tools.coverage merge`` adds those verdicts to the rows the Linux job measured (:mod:`.report`).

GLSL runs on llvmpipe's OpenGL, which lacks extensions such as the explicit arithmetic types. When it rejects a native
probe, or a translation that it compiles at a lower version than the translation declares, both probes run again as
the SPIR-V glslang writes for them, on the Vulkan runtime, and that run decides the result.

A Vulkan draw checks the descriptor-free fragment templates on two oppositely wound quads. Every color component
must match its native counterpart, after checking the native image against the expected pixel values.

Most probes run :data:`THREADS` invocations, each in a workgroup of its own. A subgroup operation runs them as
one workgroup (:mod:`.lanes`). HLSL buffer methods run once per affected element (:mod:`.storage_probes`).
The harness binds input buffers in declaration order at slots 0 through n-1, followed by the output at slot n.
A SPIR-V module's names are debug information without semantic impact, which a producer may drop (SPIR-V 1.6,
section 3.42.2, ``OpName``), and CrossTL's generator renames a buffer block's member. So the inputs of a SPIR-V
probe are its storage buffers in binding order, each known by the scalar type of its runtime array, and the last
binding is the output. A probe whose call takes no argument declares one input it never reads. When the native probe
also declares one uniform or constant buffer, the harness fills it with :data:`CONSTANTS` for both probes, so the
translation must declare that block too. Probes with different ordered inputs keep their validation result, and so does
one that reads a clock or queries a ray query, because two runs of it need not agree.
Integer inputs are small and non-negative, except for the signed overflow case of Rust saturating division.
No probe shifts, extracts or inserts bits outside what every language defines. An atomic operation works on the
output element. The harness starts it at the fill word, except for the GLSL and WGSL functions returning
the old word, where distinct starting values expose reads from the wrong lane. Atomic operands include
the fill word and values on each side of it (:data:`_ATOMIC_WORDS`) to exercise both comparison outcomes.

The two probes must write the same words. When the native output buffer holds only floats, NaNs may differ in their
payloads. An integer such as -1 has the bits of a NaN too, so integer and mixed outputs keep every bit.
There are three further exceptions, each where the native probe's compiler or runtime
computes another value than the function the languages define. CrossGL's ``fmod`` is the exact remainder of C and
MSL, which the HLSL documentation also gives (``x = i * y + f``). SPIR-V's ``OpFRem`` need not compute it: the Vulkan
specification's precision table gives ``OpFRem`` the error inherited from ``x - y * trunc(x / y)``, and lavapipe
computes that expression. DXC lowers HLSL's ``fmod`` to DXIL as ``frac(abs(x / y)) * y``, the fraction taking the
sign of ``x / y``, which inherits the division's error too. So where the native probe of a CrossGL ``fmod`` runs as SPIR-V that uses
``OpFRem``, or as HLSL that calls ``fmod``, a translated word matches when it is the native probe's word or the exact
remainder of the probe's arguments (:func:`remainders`). CrossGL's ``frexp`` returns the mantissa of C's ``frexp``,
which keeps the sign of ``x``, as GLSL, MSL and the HLSL documentation (``x = mantissa * 2^exp``) do. DXC lowers HLSL's
``frexp`` to DXIL as ``(bits & 0x007fffff) | 0x3f000000``, which drops the sign (its SPIR-V keeps it). So where the
native probe runs as HLSL that calls ``frexp``, a translated word also matches when it is C's mantissa of the probe's
argument (:func:`mantissas`). rust-gpu sets the overflow flag of a signed add or subtract when its other operand is
0, so its ``i32::saturating_add_unsigned`` and ``saturating_sub_unsigned``, and glam's vector methods that call them,
saturate where the sum is exact. Where a Rust native probe calls one of them, a translated word also matches when it
is the exact saturated sum or difference (:func:`saturations`). For checked vector sums the same flag turns a valid
result into ``None``, so both the components and the tag must equal the exact checked result (:func:`checked_sums`).
rust-gpu also lowers ``f32``'s ``cbrt``, ``exp_m1``,
``ln_1p`` and ``powi`` to less precise instructions that are undefined for a negative base, so a translated word matches
there when it is the function's exact value within :data:`_FUNCTION_ERROR` (:func:`functions`). For a negative
base, ``cbrt`` and ``powi`` must meet this bound even when the native probe writes the same word.

The two probes of a translation matrix cell come from different compilers, which may compute a function that need not
round correctly, such as ``normalize``, in other steps, and may lose the sign of a zero. Vulkan allows both, so a cell's
floats match within a few rounding errors there (:func:`rounding`).

A cell of the translation matrix (:mod:`.pairs`) translates a native probe in one language into another. The two run
on the same device in a matrix cell only as SPIR-V (:func:`runs_pair`): each through its own language's reference compiler, as DXC
for HLSL and glslang for GLSL and GLSL ES, on the Vulkan runtime. A translation out of Metal, CUDA, HIP, OpenCL C or Mojo has no
native probe that runs there. The target's probe stands in when it has the same semantics, with CUDA and OpenCL C numeric
widths supplied independently of the Vulkan device (:func:`stands_in`). Those languages, apart from Metal,
leave the binding of a kernel's buffers to CrossTL, so a translation that binds them elsewhere is not wrong and only
stays unrun. A function's probe has no stand-in, because two languages need not round a function alike. A cell into a
language that does not lower to SPIR-V keeps its validation result.
"""

from __future__ import annotations

import hashlib
import os
import re
import struct
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

from . import (
    atomic_results,
    bit_queries,
    executed,
    float_predicates,
    float_results,
    gles_compute,
    gles_from_opencl,
    gles_opencl_calls,
    gles_shared,
    gles_vulkan,
    gles_vulkan_pairs,
    glsl_opencl_desktop,
    half_words,
    hlsl_barrier,
    hlsl_multisample,
    hlsl_texels,
    hlsl_texture_table,
    lanes,
    lowering,
    memory_fences,
    nearest_even,
    opencl_compute,
    opencl_from_gles,
    opengl_pairs,
    opengl_sampler_pairs,
    ray_addresses,
    rounded_sums,
    rust_fences,
    rust_matrices,
    rust_runtime_arrays,
    scalar_operators,
    slang_dst,
    tint,
    validators,
    vulkan_draws,
    vulkan_to_opencl,
    webgl,
    webgl_from_gles,
    webgl_from_vulkan,
    webgl_pairs,
    wgsl_samples,
    workgroup_barrier,
)
from .model import DEFAULT_WORKERS, PAIR, Feature, Param, Result, Signature, Type
from .rust_vector_options import is_checked_vector, seed_checked_inputs
from .slang_heaps import SlangHeapProbe
from .storage_probes import (
    BufferProbe,
    CounterProbe,
    RepeatedProbe,
    SlangWordProbe,
    alternate_read,
    buffer_probe,
    dimension_reference,
)
from .storage_writes import expected as expected_storage_write
from .storage_writes import image_store, image_update, seed_image_store

# Row comparators with their own native host. Each decides which two-source probes
# it can dispatch, then yields indexed verdicts from run(items, scratch, workers).
_DIRECT = {"gles": gles_compute, "opencl": opencl_compute, "webgl": webgl}

# Mixed direct comparators need both devices, in the recorded direction.
DIRECT_PAIRS = {
    ("opencl", "gles"): gles_from_opencl,
    ("gles", "opencl"): opencl_from_gles,
    ("gles", "webgl"): webgl_from_gles,
    **{(source, "webgl"): webgl_from_vulkan for source in webgl_from_vulkan.LANGUAGES},
    **{(origin, "opencl"): vulkan_to_opencl for origin in vulkan_to_opencl.LANGUAGES},
}

# The languages the harness runs, with the suffix it reads each one's sources from (tests/conformance/cases.py).
SUFFIXES = {"glsl": ".comp", "hlsl": ".hlsl", "metal": ".metal", "spirv": ".spvasm"}
# The languages that run as the SPIR-V their reference compiler lowers them to, HLSL only where the selected runtimes
# have none for HLSL itself.
VIA_SPIRV = frozenset({"hlsl", "rust", "slang", "wgsl"})
# A GLSL ES compute probe can run beside its translation on Vulkan. Its direct ES
# rows use the ES context unless they require a Vulkan-only resource.
_STAND_IN_TARGETS = VIA_SPIRV | {"glsl", "spirv"}
_ON_VULKAN = _STAND_IN_TARGETS | {"gles"}
# The source languages without a native probe that runs there, whose cells compare a construct's translation with the
# target's own probe of it. Of these, only Metal states the binding of each buffer in the kernel's signature.
_STOOD_IN = frozenset({"cuda", "hip", "metal", "mojo", "opencl"})
_STATES_BINDINGS = frozenset({"metal"})
THREADS = 64
# Output words one thread may write: a 4x4 float matrix is the largest result a probe stores.
WORDS = 16
# Input elements one thread may read past its own: three 4x4 matrix arguments.
SPAN = 48
_INPUT = re.compile(r"\b(fin|iin|uin)\b")
# The output declarations of the native compute probes that run without lowering to SPIR-V.
_FLOAT_OUTPUT = {
    "glsl": re.compile(r"\b(?:float|vec[234]|mat[234](?:x[234])?)\s+outp\s*\["),
    "hlsl": re.compile(
        r"\bRWStructuredBuffer<\s*float(?:[234](?:x[234])?)?\s*>\s+outp\b"
    ),
    "metal": re.compile(
        r"\bfloat(?:[234](?:x[234])?)?\s*\*\s*(?:__restrict\s+)?outp\b"
    ),
}
_SPIRV_ENTRY = re.compile(r"^\s*OpEntryPoint\b", re.M)
_IMAGE_1D = re.compile(r"\bOpTypeImage\s+%\S+\s+1D\b")
_BINDING = re.compile(r"^\s*OpDecorate (%\S+) Binding (\d+)\s*$", re.M)
# The input each scalar type of a SPIR-V storage buffer gets.
_SCALAR_INPUTS = {
    "OpTypeFloat 32": "fin",
    "OpTypeInt 32 1": "iin",
    "OpTypeInt 32 0": "uin",
}
# The bytes of the constants block a probe declares: sixteen 32-bit floats, four 16-byte std140 rows. A probe reads the
# first row, the first word of each row, or all four rows as a 4x4 matrix. The words differ so that a translation
# reading another offset computes something else.
CONSTANTS = struct.pack(
    "<16f",
    *(2.5, -1.75, 3.25, 0.5),
    *(1.5, -0.25, 4.0, 0.75),
    *(-2.0, 1.25, 0.125, -3.5),
    *(2.75, 0.375, -1.0, 5.0),
)
# llvmpipe implements OpenGL 4.5, so GLSL written for 4.60 runs as GLSL 4.50. A native probe that needs 4.60 is then
# rejected by the driver and keeps its validation result, and so does a translation that declares 4.60, since it may
# use what 4.60 adds.
_GLSL_460 = re.compile(r"^#version 460\b.*$", re.M)
# GLSL 4.60 took its group vote functions from ARB_shader_group_vote, which llvmpipe implements. At 4.50 they need
# that extension, which names them with an ARB suffix.
_GROUP_VOTE = re.compile(
    r"\b(anyInvocation|allInvocations|allInvocationsEqual)(?=\s*\()"
)
# Its atomic counter operations beyond increment and decrement came from ARB_shader_atomic_counter_ops, which llvmpipe
# implements and which also names them with an ARB suffix.
_COUNTER_OPS = re.compile(
    r"\b(atomicCounter(?:Add|Subtract|Min|Max|And|Or|Xor|Exchange|CompSwap))(?=\s*\()"
)
# Its vertex shader draw parameters came from ARB_shader_draw_parameters, which llvmpipe implements and which also names
# them with an ARB suffix.
_DRAW_PARAMETERS = re.compile(r"\b(gl_DrawID|gl_BaseVertex|gl_BaseInstance)\b")
# lavapipe drops a conversion of a 32-bit float to 16 bits that is converted straight back, so a native probe that
# rounds through a 16-bit float can write its unrounded input. Require an independent check in _half_reference.
_FLOAT16 = re.compile(r"\bOpTypeFloat 16\b")
# VK_KHR_shader_abort reports a fault to the host. No buffer readback can compare its messages.
_ABORT = re.compile(r"^\s*OpAbortKHR\b", re.MULTILINE)
# Two runs of a probe need not agree when it reads a clock, or queries a ray query: the harness binds no acceleration
# structure, so the query is never initialized and SPV_KHR_ray_query leaves what it returns undefined. Such probes
# keep their validation result.
_UNREPEATABLE = re.compile(r"\b(OpReadClockKHR|OpTypeRayQueryKHR)\b")
# The same in HLSL source, which reads no clock DXIL can express.
_UNREPEATABLE_HLSL = re.compile(r"\bRayQuery\s*<")
# The SPIR-V remainder whose precision Vulkan inherits from x - y * trunc(x / y).
_INEXACT_REMAINDER = re.compile(r"\bOpFRem\b")
# The SPIR-V instructions Vulkan does not ask to round correctly: products of vectors and matrices, which inherit the
# errors of their additions and multiplications, and functions a driver approximates. One compiler may keep the
# instruction where the other, or CrossTL, expands it, and the two round differently.
_INEXACT = re.compile(
    r"\b(?:OpDot|OpVectorTimesMatrix|OpMatrixTimesVector|OpMatrixTimesMatrix)\b|\bOpExtInst\s+%\S+\s+%\S+\s+"
    r"(?:Length|Distance|Cross|Normalize|FaceForward|Reflect|Refract|Determinant|MatrixInverse|Sin|Cos|Tan|Asin|Acos"
    r"|Atan|Atan2|Sinh|Cosh|Tanh|Asinh|Acosh|Atanh|Pow|Exp|Log|Exp2|Log2|Sqrt|InverseSqrt)\b"
)
# How far apart two such results may be: 2^-20 of the larger, and of 64 at least, the largest product of two
# four-component vectors whose components are inputs, which are smaller than 4. That is 16 rounding errors.
_ROUNDING = 2.0**-20
_LARGEST_DOT = 64.0
# The word the harness fills an output buffer with, which a probe that does not write there leaves.
_UNWRITTEN = 0xA5A5A5A5
# The elements of every eight of an atomic probe's integer input that hold a word chosen for what the probe works on, an
# output element that starts as :data:`_UNWRITTEN`: that word itself, so a compare-exchange finds it, and the two that
# an unsigned maximum and a signed minimum keep instead of it, all in some of the invocations.
_ATOMIC_WORDS = {0: _UNWRITTEN, 2: 0xFFFFFFF0, 5: 0x80000000}
# The HLSL calls DXC lowers to DXIL as another value than the function's definition: an inexact remainder, and a
# mantissa without the argument's sign.
_DXIL_REMAINDER = re.compile(r"\bfmod\s*\(")
_DXIL_MANTISSA = re.compile(r"\bfrexp\s*\(")
# rust-gpu computes the overflow flag of a signed add as (rhs < 0) == (result > lhs) and of a signed subtract as
# (rhs < 0) == (result < lhs) (rustc_codegen_spirv, builder/builder_methods.rs, checked_binop), which is true when rhs
# is 0. So i32's saturating_add_unsigned and saturating_sub_unsigned, which glam's methods of the same names call per
# component, return i32::MAX and i32::MIN where the unsigned operand is 0. The sign each one adds that operand with.
_RUST_GPU_SATURATIONS = {"saturating_add_unsigned": 1, "saturating_sub_unsigned": -1}
# The f32 functions rust-gpu 0.11 lowers to GLSL.std.450 Exp, Log and Pow (rustc_codegen_spirv,
# builder/libm_intrinsics.rs), which lose the precision near zero that expm1 and log1p exist for, and give NaN for a
# negative base, where Rust defines cbrt and powi. How far from the exact value, relative to it, a translation's may be:
# powi multiplies up to 15 times, and each product rounds.
_RUST_GPU_FUNCTIONS = frozenset({"cbrt", "exp_m1", "ln_1p", "powi"})
_FUNCTION_ERROR = 1e-6
# The same flag makes i32's checked_add and checked_sub, and glam's methods that call them, return None where the second
# operand is 0.
_RUST_GPU_CHECKED = {
    "checked_add": 1,
    "checked_sub": -1,
    "checked_add_unsigned": 1,
    "checked_sub_unsigned": -1,
}
DIVERGED = "computes different results from the native probe"
REBOUND = "binds other resources than the native probe"
LOST_INVARIANCE = "drops the native position invariance guarantee"
LOST_CONSERVATIVE_DEPTH = "drops the native depth_greater guarantee"
LOST_BARRIER = "drops workgroup synchronization before the shared read"
LOST_FENCE = "drops required memory ordering before the store"
LOST_SUBGROUP = "drops required subgroup synchronization before the store"
WITHHELD = frozenset({LOST_BARRIER, LOST_FENCE, LOST_SUBGROUP})
# How the detail of a matrix cell's failed run says that :func:`stands_in` chose its native probe.
STAND_IN = "The native probe is the target's own probe of the construct"
REJECTED = "is rejected by the runtime"
# An execution failure leaves the compiler verdict intact. Validation can time out as well, so only
# record these statuses when they come from the execution worker after a successful native run.
RUNTIME_FAILURES = frozenset({"timeout", "runtime-error"})
# Harness outcomes of a translation that ran, or failed to, where its native probe ran.
_BROKEN = {
    "memory-corruption": "writes outside its output buffer or into its input buffer",
    "driver-rejected": REJECTED,
    "diverged": DIVERGED,
}
# How much of the runtime's message for a rejected translation its diagnostic quotes, after the first line.
_QUOTED_LINES = 6
_QUOTED_CHARS = 600
# Harness outcomes of a probe the runtime would not compile.
_UNCOMPILED = frozenset({"invalid", "driver-rejected"})


def failure(detail: str) -> str:
    """What the translation of a wrong result does when it runs, as the diagnostic ``detail`` says it, or an empty string
    when the diagnostic does not come from running it."""
    first = detail.partition("\n")[0]
    if not first.startswith("on "):
        return ""
    # Older Dawn diagnostics included the failing lane or pipeline rejection on this line.
    webgpu = "on webgpu-vulkan, the translation computes different results:"
    if first.startswith(webgpu):
        reason = first.removeprefix(webgpu).strip()
        return (
            REJECTED if reason.startswith("invalid WebGPU translation:") else DIVERGED
        )
    said = (
        DIVERGED,
        REBOUND,
        LOST_INVARIANCE,
        LOST_CONSERVATIVE_DEPTH,
        LOST_BARRIER,
        LOST_FENCE,
        LOST_SUBGROUP,
        *_BROKEN.values(),
    )
    return next((text for text in said if f"the translation {text}" in first), "")


def found(detail: str) -> bool:
    """Whether the diagnostic ``detail`` of a wrong result comes from running its probe."""
    return bool(failure(detail))


def _said(record: dict) -> str:
    """What the harness ``record`` says went wrong: the runtime's message, the harness's own message for a
    ``harness-error``, or the log of the first validation step that did not accept the artifact.
    """
    message = (record.get("execution") or {}).get("message") or record.get("message")
    if message:
        return str(message)
    failed = next(
        (
            step
            for step in record.get("validation") or ()
            if isinstance(step, dict) and step.get("status") != "accepted"
        ),
        None,
    )
    return str(failed.get("log") or "") if failed else ""


def _quoted(record: dict) -> str:
    """The first lines of what the runtime said when it rejected the artifact of the harness ``record``."""
    return _excerpt(_said(record))


def _excerpt(message: str) -> str:
    """Bound compiler and runtime diagnostics before publishing them with each feature."""
    lines = [line.rstrip() for line in message.splitlines() if line.strip()]
    text = "\n".join(lines[:_QUOTED_LINES])
    if len(text) > _QUOTED_CHARS:
        text = text[: _QUOTED_CHARS - 1].rstrip() + "…"
    return text


def input_buffers(source: str) -> tuple[str, ...]:
    """Probe input names in declaration order, before their uses in the entry point, or in binding order for SPIR-V."""
    if _SPIRV_ENTRY.search(source):
        return _spirv_inputs(source)
    return tuple(dict.fromkeys(_INPUT.findall(source)))


def _spirv_buffers(assembly: str) -> tuple[dict, list[str]]:
    """The definitions of a SPIR-V module, each identifier's opcode and operands, and the element types of the
    variables it binds to a block of one runtime array, in binding order."""
    defined = {}
    for line in assembly.splitlines():
        found = lowering.DEFINITION.match(line)
        if found:
            defined[found[1]] = (found[2], found[3].split())

    def operand(ident: str, opcode: str, position: int) -> str:
        op, words = defined.get(ident, ("", []))
        return words[position] if op == opcode and words else ""

    buffers = []
    for variable, slot in _BINDING.findall(assembly):
        block = operand(operand(variable, "OpVariable", 0), "OpTypePointer", -1)
        op, members = defined.get(block, ("", []))
        array = members[0] if op == "OpTypeStruct" and len(members) == 1 else ""
        element = operand(array, "OpTypeRuntimeArray", 0)
        if element in defined:
            buffers.append((int(slot), element))
    return defined, [element for _, element in sorted(buffers)]


def _spirv_inputs(assembly: str) -> tuple[str, ...]:
    """The inputs of a SPIR-V module: its buffers without the last one, the output. Each is named for the array's scalar
    type as :func:`inputs` fills it, or for the instruction that declares any other element type.
    """
    defined, buffers = _spirv_buffers(assembly)
    kinds = [" ".join((defined[e][0], *defined[e][1])) for e in buffers[:-1]]
    return tuple(_SCALAR_INPUTS.get(kind, kind) for kind in kinds)


def _writes_floats(native: str, language: str = "spirv") -> bool:
    """Whether the native output holds only 32-bit floats, alone or in vectors or matrices."""
    if language != "spirv":
        return bool(_FLOAT_OUTPUT[language].search(native))
    defined, buffers = _spirv_buffers(native)
    op, words = defined[buffers[-1]] if buffers else ("", [])
    while op in ("OpTypeVector", "OpTypeMatrix", "OpTypeArray"):
        op, words = defined.get(words[0], ("", []))
    return (op, words) == ("OpTypeFloat", ["32"])


def executable(result: Result) -> bool:
    """Whether a native host can evaluate this row, or the compute harness can supply its input buffers.
    WebGL 2 runs graphics probes on its browser host. GLES draws selected graphics rows.

    A translation matrix cell runs both modules as SPIR-V (:func:`runs_pair`), so :func:`_execute` compares the
    inputs the two modules bind there (:func:`bound_inputs`) instead of the names in the sources. A translation need
    not keep the probe's names: SPIR-V names a storage buffer after its variable, which glslang leaves unnamed.
    """
    if result.outcome != "supported" or len(result.sources) != 2:
        return False
    if (
        gles_vulkan_pairs.accepts(result)
        or vulkan_draws.accepts(result)
        or wgsl_samples.accepts(result)
    ):
        return True
    if opengl_sampler_pairs.direct(result):
        return opengl_sampler_pairs.accepts(result)
    if opengl_pairs.applies(result):
        return opengl_pairs.accepts(result)
    if result.feature.language == "webgl":
        if result.into in webgl_pairs.DEVICES:
            return webgl_pairs.accepts(result)
        return not result.into and webgl.accepts(result)
    if result.feature.language == "gles" and result.into == "webgl":
        return webgl_from_gles.accepts(result)
    if (
        result.into == "webgl"
        and result.feature.language in webgl_from_vulkan.LANGUAGES
    ):
        return webgl_from_vulkan.accepts(result)
    if result.feature.language == "gles" and result.feature.stage in (
        "vertex",
        "geometry",
        "tessellation-control",
        "tessellation-evaluation",
        "fragment",
    ):
        from . import gles_feedback, gles_fragments

        draw = gles_fragments if result.feature.stage == "fragment" else gles_feedback
        return draw.accepts(result)
    if result.feature.stage != "compute" or ray_addresses.synthetic_address(
        result.feature
    ):
        return False
    if gles_vulkan.accepts(result):
        return input_buffers(result.sources[0]) == ("fin",)
    if host := DIRECT_PAIRS.get((result.feature.language, result.into)):
        return host.accepts(result)
    if not result.into and (host := _DIRECT.get(result.feature.language)):
        return host.accepts(result)
    if (
        result.feature.language == "glsl"
        and result.feature.name == "barrier"
        and not result.into
        and (THREADS != 64 or not _glsl_barrier(result))
    ):
        # Never fall through to an unchecked launch of a different exchange.
        return False
    native = input_buffers(result.sources[0])
    if not native or not set(_SCALAR_INPUTS.values()).issuperset(native):
        return False
    if rust_fences.direct(result):
        # Matching input declarations follow the usual interface rule. Only
        # the verified barrier probe can omit the unused fin in translation.
        if translated := input_buffers(result.sources[1]):
            return native == translated
        return (
            memory_fences.applies(result)
            and native == ("fin",)
            and "fin: &[f32]" in result.sources[0]
        )
    return _cell(result) or native == input_buffers(result.sources[1])


def _cell(result: Result) -> bool:
    """Whether ``result`` is a translation matrix result that runs as SPIR-V."""
    if (
        result.direction != PAIR
        or not result.into
        or result.into == result.feature.language
    ):
        return False
    return bool(result.reference) or runs_pair(result.feature.language, result.into)


def bound_inputs(texts: list[str]) -> str:
    """Why the native module and the translation in ``texts``, as SPIR-V assembly, cannot take the same inputs: an
    empty string when they bind the same storage inputs, in binding order with the same element types.

    A 32-bit word holds any of the scalars :func:`inputs` fills, so an array of ``uint`` takes every input. HLSL and
    Slang output loads a GLSL block's members from a ``ByteAddressBuffer``, which their compilers declare as one.
    """
    native, translated = (_spirv_inputs(text) for text in texts)
    if len(native) == len(translated) and all(
        after in (before, "uin") for before, after in zip(native, translated)
    ):
        return ""
    return (
        f"its translation binds the inputs ({', '.join(translated) or 'none'}) where its native probe binds "
        f"({', '.join(native)})"
    )


def _packed_float3(assembly: str, storage: str) -> bool:
    """A set-zero float input and a float3 output packed to twelve bytes per element."""
    bindings = _BINDING.findall(assembly)
    if sorted(slot for _, slot in bindings) != ["0", "1"]:
        return False
    defined, elements = _spirv_buffers(assembly)
    if len(elements) != 2:
        return False
    scalar, vector = elements
    if defined[scalar] != ("OpTypeFloat", ["32"]) or defined[vector] != (
        "OpTypeVector",
        [scalar, "3"],
    ):
        return False
    # DXC uses Uniform with BufferBlock. slangc uses StorageBuffer with Block.
    layout = "BufferBlock" if storage == "Uniform" else "Block"
    lines = {line.strip() for line in assembly.splitlines()}
    for variable, slot in bindings:
        _, (pointer, *address) = defined[variable]
        _, operands = defined[pointer]
        if address != [storage] or len(operands) != 2 or operands[0] != storage:
            return False
        block = operands[1]
        array = defined[block][1][0]
        stride = 12 if slot == "1" else 4
        required = {
            f"OpDecorate {variable} DescriptorSet 0",
            f"OpDecorate {block} {layout}",
            f"OpMemberDecorate {block} 0 Offset 0",
            f"OpDecorate {array} ArrayStride {stride}",
        }
        if not required <= lines:
            return False
    return True


def _slang_scalar_output(result: Result, texts: list[str]) -> bool:
    """slangc emits the requested 12-byte stride but omits the scalar layout marker."""
    return (
        result.feature.language == "hlsl"
        and result.into == "slang"
        and result.feature.category == "function"
        and result.feature.stage == "compute"
        and not result.reference
        and result.sources[1].startswith(
            "[[vk::binding(0, 0)]] RWStructuredBuffer<float> fin : register(u0);\n"
            "[[vk::binding(1, 0)]] RWStructuredBuffer<float3, ScalarDataLayout> outp : register(u1);\n"
        )
        and lowering.SCALAR_LAYOUT in texts[0].splitlines()
        and _packed_float3(texts[0], "Uniform")
        and _packed_float3(texts[1], "StorageBuffer")
    )


def _omitted_input(result: Result, texts: list[str]) -> str:
    """Which Rust module omits the unused input of a generated compute probe, if any.

    A probe that reads no arguments still declares ``fin`` at binding 0. Check the original
    source as well as the other module's SPIR-V. A missing read in the translation alone
    cannot establish that the native probe needs no input.
    """
    spoken = languages(result)
    if result.reference or spoken.count("rust") != 1:
        return ""
    rust = spoken.index("rust")
    kept = texts[1 - rust]
    if _spirv_inputs(kept) != ("fin",) or len(_spirv_buffers(texts[rust])[1]) != 1:
        return ""
    if spoken[0] != "spirv" and _INPUT.findall(result.sources[0]) != ["fin"]:
        return ""
    if spoken[0] == "rust" and "fin: &[f32]" not in result.sources[0]:
        return ""
    if spoken[0] == "slang" and "[[vk::binding(1, 0)]]" not in result.sources[0]:
        # Without an explicit output slot, dropping an unused parameter can change
        # implicit numbering without violating the source shader's interface.
        return ""
    # A SPIR-V source is itself the retained module. Identify the descriptor by binding,
    # since its debug name may be absent. Only metadata and the declaration may name it.
    variables = {name for name, slot in _BINDING.findall(kept) if slot == "0"}
    if len(variables) != 1 or not lowering.unused_buffers(
        variables, kept.splitlines(), ignore_debug=True
    ):
        return ""
    return ("native", "translated")[rust]


def runnable(language: str, source: str) -> str:
    """``source`` as the runtime for ``language`` compiles it."""
    if language != "glsl" or not _GLSL_460.search(source):
        return source
    version = "#version 450 core"
    for functions, extension in (
        (_GROUP_VOTE, "GL_ARB_shader_group_vote"),
        (_COUNTER_OPS, "GL_ARB_shader_atomic_counter_ops"),
        (_DRAW_PARAMETERS, "GL_ARB_shader_draw_parameters"),
    ):
        if functions.search(source):
            version += f"\n#extension {extension} : require"
            source = functions.sub(r"\1ARB", source)
    return _GLSL_460.sub(version, source, count=1)


def runs(language: str) -> bool:
    """Whether the harness runs probes in ``language``, directly or as SPIR-V."""
    return language in _DIRECT or language in SUFFIXES or language in VIA_SPIRV


def reserves_input_slot(language: str) -> bool:
    """Only fixed-slot hosts bind an unread input before the output.

    OpenCL dispatches by positional kernel arguments. Adding a buffer to a
    no-input probe would also change the signatures used by its device tests.
    """
    return language == "gles" or language in SUFFIXES or language in VIA_SPIRV


def languages(result: Result) -> tuple[str, str]:
    """The languages of ``result``'s native probe and of its translation: the feature's own for a row's result, and
    the cell's source and target for a translation matrix result (:mod:`.pairs`), whose native probe is the target's
    too where that stands in for the source's (:func:`stands_in`)."""
    own = result.feature.language
    return result.reference or own, result.into or own


def _compiler_languages(result: Result) -> tuple[str, ...]:
    """Include the intermediate compiler in reported versions and kept verdicts."""
    if slang_dst.accepts(result) or (
        result.into
        and vulkan_draws.slang_reference(result.feature.language, result.feature.name)
        and (gles_vulkan_pairs.accepts(result) or vulkan_draws.accepts(result))
    ):
        return "slang", "hlsl", result.into
    if (
        result.feature.language == "spirv"
        and result.into == "opencl"
        and result.direct
        and result.direct.glsl_source
    ):
        return "glsl", "spirv", result.into
    return languages(result)


def _can_keep(result: Result) -> bool:
    # An absent tool and an unreadable version both give an empty string.
    # Do not reuse the two-step reference in either case.
    return not slang_dst.accepts(result) or all(
        validators.version(validators.TOOLS[language])
        for language in _compiler_languages(result)
    )


def runs_pair(source: str, target: str) -> bool:
    """Whether the harness can run a native probe in ``source`` and its translation into ``target`` on one runtime.

    Both run on the Vulkan runtime as SPIR-V: a SPIR-V source as it is, and any other as its language's reference
    compiler lowers it. Two different runtimes, such as Metal's and Vulkan's, need not round a function alike, so a
    translation with either end in a language that does not lower to SPIR-V keeps its validation result.
    """
    return source != target and source in _ON_VULKAN and target in _ON_VULKAN


def stands_in(source: str, target: str) -> bool:
    """Whether the ``target``'s own probe of a construct stands in for the ``source``'s, which no runtime runs beside
    a translation into ``target``."""
    return source in _STOOD_IN and target in _STAND_IN_TARGETS


def _spirv_language(language: str) -> str:
    """GLSL ES compute shaders use glslang with their original ES version and precision."""
    return "glsl" if language == "gles" else language


def _can_lower(languages: set[str]) -> bool:
    return all(
        lowering.can_lower(_spirv_language(lang)) for lang in languages - {"spirv"}
    )


def reads_subgroup_size(feature: Feature) -> bool:
    """The two constructs that read the numeric width on its own."""
    return feature.name in {
        "subgroup-size",
        "subgroup-size-in-helper",
    }


def as_spirv(
    language: str,
    source: str,
    *,
    dx_layout: bool = False,
    rust_profile: str = "",
    diagnostics: list[str] | None = None,
) -> str:
    """The SPIR-V assembly ``language``'s reference compiler writes for a compute ``source``, or an empty string when
    it rejects the source. A SPIR-V ``source`` is its own assembly. ``dx_layout`` lowers HLSL with Direct3D's memory
    layout (:data:`.lowering.DX_LAYOUT`). Append any compiler error to ``diagnostics`` when supplied.
    ``rust_profile`` retains the selected Rust compiler flags.
    """
    if language == "spirv":
        return source
    language = _spirv_language(language)
    # GLSL's entry point is main, and naga and rust-gpu take none; HLSL and Slang name theirs after [numthreads(...)],
    # and Slang may mark it with [shader("compute")].
    if language in ("glsl", "rust", "wgsl"):
        entry = "main"
    elif language == "slang" and "[shader(" in source:
        entry = validators.slang_entry(source, "compute")
    else:
        entry = validators.hlsl_entry(source, "compute")
    assembly, log = lowering.lower(
        language,
        source,
        entry,
        keep_bindings=True,
        dx_layout=dx_layout,
        shift_samplers=True,
        **({"rust_profile": rust_profile} if rust_profile else {}),
    )
    if diagnostics is not None and not assembly and log.strip():
        diagnostics.append(log)
    if language == "hlsl":
        return lowering.with_image_bindings(lowering.without_unused_counters(assembly))
    if language == "rust" and assembly:
        return lowering.without_unused_capabilities(assembly)
    return assembly


_EMISSION_ERROR = re.compile(
    r"^error\[(E[0-9]{4,5})\]:[^\n]*"
    r"(?:\n[ \t]*--> probe(\.rs|\.slang):([1-9][0-9]{0,6}):([1-9][0-9]{0,5})$)?",
    re.MULTILINE,
)


def _missing_module(role: str, language: str, diagnostics: list[str]) -> str:
    """Identify an unmeasured shader without publishing paths, source lines or free-form compiler output."""
    match = _EMISSION_ERROR.search(diagnostics[0]) if diagnostics else None
    if not match:
        return role
    code, suffix, line, column = match.groups()
    location = (
        f", line {line}, column {column}"
        if suffix == validators.SUFFIX[language]
        else ""
    )
    return f"{role} ({code}{location})"


def inputs(buffer: str, atomic: bool = False):
    """The input every probe reading ``buffer`` gets, the same on every run; ``atomic`` for a probe of an atomic
    operation, whose input also holds the words of :data:`_ATOMIC_WORDS`, of which a float one takes the first.
    """
    import numpy as np

    count = THREADS + SPAN
    generator = np.random.default_rng(0)
    if buffer == "fin":
        data = generator.uniform(-4.0, 4.0, count).astype(np.float32)
    else:
        dtype = np.int32 if buffer == "iin" else np.uint32
        data = generator.integers(0, 16, count).astype(dtype)
    if atomic:
        words = data.view(np.uint32)
        for element, word in _ATOMIC_WORDS.items():
            if buffer != "fin" or word == _UNWRITTEN:
                words[element::8] = word
    return data


def direct_inputs(name: str, buffer: str):
    """Inputs for direct readbacks, including comparison ties and conditional writes."""
    import numpy as np

    if name == "short-circuit-logic":
        # Exercise zero divisors, both sides of || and both paths that leave the output untouched.
        if buffer == "fin":
            return np.resize(np.array([2, -1, 2, 2, 1, -1], np.float32), THREADS + SPAN)
        if buffer == "iin":
            return np.resize(np.array([1, 0, -1, 2, 0, 1], np.int32), THREADS + SPAN)
    values = inputs(buffer)
    if buffer == "iin" and name in scalar_operators.INPUTS:
        scalar_operators.seed(name, values, THREADS)
    return values


def short_circuit_writes(kind: str, words) -> bool:
    """Require the exact pattern, including untouched lanes 3 and 4 in each block of six."""
    import numpy as np

    one, two = np.array([1.0, 2.0], np.float32).view(np.uint32)
    expected = np.array([one, two, two, _UNWRITTEN, _UNWRITTEN, two], np.uint32)
    return kind == "float" and np.array_equal(words, np.resize(expected, THREADS))


def probe_inputs(feature: Feature, buffer: str):
    """The input shared by both shaders, within the operation's domain."""
    if is_checked_vector(feature):
        data = inputs(buffer)
        seed_checked_inputs(buffer, data)
        return data
    signature = feature.signature
    if buffer == "fin" and feature.language == "rust":
        from . import rust_rotations

        if (
            feature.name in rust_rotations.EXPRESSIONS
            or rust_rotations.needs_unit_input(feature)
        ):
            return rust_rotations.inputs(feature.name, inputs(buffer), THREADS)
    data = inputs(buffer, signature is not None and signature.atomic)
    if buffer == "iin" and scalar_operators.accepts(feature):
        scalar_operators.seed(feature.name, data, THREADS)
    if (
        buffer == "fin"
        and feature.language == "rust"
        and feature.name in ("Float::classify", "Float::integer_decode")
    ):
        import numpy as np

        # A uniform draw near zero gives only normal numbers. Exercise both signs of each category
        # and both sides of the subnormal/normal and finite/infinite boundaries as raw bits.
        cases = (0, 1, 0x007FFFFF, 0x00800000, 0x7F7FFFFF, 0x7F800000, 0x7FC00001)
        words = data.view(np.uint32)
        words[: len(cases)] = cases
        words[len(cases) : 2 * len(cases)] = words[: len(cases)] | np.uint32(0x80000000)
    if (
        buffer == "iin"
        and feature.language == "rust"
        and feature.name in ("IVec3::saturating_div", "IVec3::wrapping_div")
    ):
        # Both methods panic on division by zero. Invocation i reads its dividend at i..i+2
        # and divisor at i+3..i+5. Adjacent invocations share those words.
        divisors = data[3 : THREADS + 5]
        divisors[divisors == 0] = 1
        if feature.name == "IVec3::saturating_div":
            # Exercise the one quotient that saturates, a zero dividend and a negative quotient.
            data[:6] = (-(1 << 31), 0, -11, -1, 3, 2)
    if (
        buffer == "fin"
        and feature.language == "rust"
        and feature.name in {"Vec3::normalize_and_length", "Vec3::try_normalize"}
    ):
        # Invocation i reads i..i+2. Include zero, a length-five vector, and finite
        # vectors whose squared length underflows or overflows single precision.
        data[:13] = (0, 0, 0, 3, 4, 0, 0, 1e-30, 0, 0, 1e30, 0, 0)
    return data


def remainders(feature: Feature):
    """The output words a probe of ``feature`` writes when it computes the exact remainder of its arguments, or
    ``None`` when ``feature`` is not CrossGL's ``fmod`` of two float scalars or vectors.

    The probe reads its arguments in order from consecutive elements of the float input, so a ``floatN`` call takes
    ``x`` from ``fin[i]`` to ``fin[i + N - 1]`` and ``y`` from the next N elements, and stores the ``floatN`` result
    in the N words from ``N * i`` (:mod:`.probes`).
    """
    import numpy as np

    signature = feature.signature
    if feature.crossgl != "fmod" or signature is None:
        return None
    kinds = [param.type for param in signature.params]
    directions = {param.direction for param in signature.params}
    result = signature.result
    if (
        len(kinds) != 2
        or directions != {"in"}
        or any(kind != result for kind in kinds)
        or not _elementwise_float(result)
    ):
        return None
    x, y = _arguments(result, 2)
    return np.fmod(x, y).astype(np.float32).reshape(-1).view(np.uint32)


def mantissas(feature: Feature):
    """The output words a probe of ``feature`` writes when it returns C's ``frexp`` mantissa of its argument, which
    keeps the argument's sign, or ``None`` when ``feature`` is not CrossGL's ``frexp`` of a float scalar or vector.

    The probe reads the argument as :func:`remainders` describes, passes a local for the exponent, and stores the
    mantissa. The paired HLSL overload stores the exponents in the last two lanes of the same vector.
    """
    import numpy as np

    signature = feature.signature
    if feature.crossgl != "frexp" or signature is None:
        return None
    params = signature.params
    result = signature.result
    if (
        len(params) != 2
        or [param.direction for param in params] != ["in", "out"]
        or params[0].type != result
        or not _elementwise_float(result)
    ):
        return None
    [x] = _arguments(result, 1)
    fractions, powers = np.frexp(x)
    if feature.language == "hlsl" and float_results.accepts(feature):
        # The native check already requires these exact powers. Only the
        # mantissa sign can differ under DXC's DXIL lowering.
        fractions = np.column_stack((fractions, powers))
    return fractions.astype(np.float32).reshape(-1).view(np.uint32)


def saturations(feature: Feature):
    """The output words a Rust probe of ``feature`` writes when it computes the exact saturating sum or difference of
    a signed and an unsigned integer, or ``None`` when ``feature`` is not a ``saturating_add_unsigned`` or
    ``saturating_sub_unsigned`` method of a signed integer scalar or vector (:data:`_RUST_GPU_SATURATIONS`).

    The probe reads the signed receiver from ``iin[i]`` on and the unsigned operand from ``uin[i]`` on, one element
    per component, and stores the result as a 4-vector when it has three components: a storage buffer of glam's
    3-vectors lacks the 16-byte stride, so :class:`.rust.Rust` extends it with the element that the buffer holds.
    """
    import numpy as np

    signature = feature.signature
    sign = _RUST_GPU_SATURATIONS.get(feature.name.rpartition("::")[2])
    if feature.language != "rust" or sign is None or signature is None:
        return None
    result = signature.result
    params = signature.params
    if (
        [param.type.scalar for param in params] != ["int", "uint"]
        or {param.direction for param in params} != {"in"}
        or any(param.type.shape != result.shape for param in params)
        or result.scalar != "int"
        or result.opaque
        or result.count
        or len(result.shape) > 1
    ):
        return None
    width = result.shape[0] if result.shape else 1
    elements = np.arange(THREADS)[:, None] + np.arange(width)[None, :]
    lhs = inputs("iin")[elements].astype(np.int64)
    rhs = inputs("uin")[elements].astype(np.int64)
    bounds = np.iinfo(np.int32)
    exact = np.clip(lhs + sign * rhs, bounds.min, bounds.max).astype(np.int32)
    words = exact.view(np.uint32)
    if width == 3:
        words = np.pad(words, ((0, 0), (0, 1)), constant_values=_UNWRITTEN)
    return words.reshape(-1)


def checked_sums(feature: Feature):
    """The output words a Rust probe of ``feature`` writes when it computes the exact checked sum or difference of two
    integers, or ``None`` when ``feature`` is not one of :data:`_RUST_GPU_CHECKED` of a signed integer scalar or
    vector.

    The probe reads its operands as the one of :func:`saturations` does, and the second one after the first when both
    are signed. It stores the sum, or 0 in every component where one of them overflows.
    For checked three-vectors a fourth word distinguishes a valid zero sum from overflow.
    """
    import numpy as np

    signature = feature.signature
    sign = _RUST_GPU_CHECKED.get(feature.name.rpartition("::")[2])
    if feature.language != "rust" or sign is None or signature is None:
        return None
    kinds = [param.type for param in signature.params]
    if (
        len(kinds) != 2
        or kinds[0].scalar != "int"
        or kinds[1].scalar not in ("int", "uint")
        or kinds[0].shape != kinds[1].shape
        or any(kind.opaque or kind.count or len(kind.shape) > 1 for kind in kinds)
    ):
        return None
    width = kinds[0].shape[0] if kinds[0].shape else 1
    elements = np.arange(THREADS)[:, None] + np.arange(width)[None, :]
    lhs = probe_inputs(feature, "iin")[elements].astype(np.int64)
    signed = kinds[1].scalar == "int"
    rhs = probe_inputs(feature, "iin" if signed else "uin")[elements + width * signed]
    exact = lhs + sign * rhs.astype(np.int64)
    bounds = np.iinfo(np.int32)
    overflows = ((exact < bounds.min) | (exact > bounds.max)).any(axis=1)
    exact[overflows] = 0
    words = exact.astype(np.int32).view(np.uint32)
    if width == 3 and is_checked_vector(feature):
        return np.column_stack((words, (~overflows).astype(np.uint32))).reshape(-1)
    if width == 3:
        words = np.pad(words, ((0, 0), (0, 1)), constant_values=_UNWRITTEN)
    return words.reshape(-1)


def functions(feature: Feature):
    """The output words a Rust probe of ``feature`` writes when it computes the function's exact value, rounded to a
    float, or ``None`` when ``feature`` is not one of :data:`_RUST_GPU_FUNCTIONS` of an ``f32``.

    The probe reads the receiver from ``fin[i]`` and ``powi``'s exponent from ``iin[i]``, and stores the result in the
    word ``i``.
    """
    import numpy as np

    signature = feature.signature
    name = feature.name.rpartition("::")[2]
    if (
        feature.language != "rust"
        or name not in _RUST_GPU_FUNCTIONS
        or signature is None
        or signature.result != Type("float")
    ):
        return None
    x = probe_inputs(feature, "fin")[:THREADS].astype(np.float64)
    if name == "powi":
        exact = x ** probe_inputs(feature, "iin")[:THREADS]
    else:
        exact = {"cbrt": np.cbrt, "exp_m1": np.expm1, "ln_1p": np.log1p}[name](
            np.where((name == "ln_1p") & (x < -1.0), np.nan, x)
        )
    return exact.astype(np.float32).view(np.uint32)


def _negative_power_error(feature: Feature, translated, exact) -> str:
    """Require the mathematical result where rust-gpu's floating-point Pow has undefined behavior."""
    if feature.language != "rust" or feature.name not in ("Float::cbrt", "Float::powi"):
        return ""

    import numpy as np

    negative = probe_inputs(feature, "fin")[: len(exact)] < 0
    actual = translated[: len(exact)].view(np.float32)
    expected = exact.view(np.float32).astype(np.float64)
    wrong = negative & ~np.isclose(actual, expected, rtol=_FUNCTION_ERROR, atol=0)
    if not wrong.any():
        return ""
    word = int(np.argmax(wrong))
    return (
        f"{DIVERGED}'s mathematical definition\n"
        f"rust-gpu lowers {feature.name} to GLSL.std.450 Pow, undefined for a negative base. "
        f"At word {word} the translation writes {int(translated[word]):#010x}, "
        f"expected {int(exact[word]):#010x}."
    )


def _elementwise_float(kind: Type) -> bool:
    return (
        kind.scalar == "float"
        and not kind.opaque
        and not kind.count
        and len(kind.shape) <= 1
    )


def _arguments(kind: Type, count: int):
    """The ``count`` arguments of the type ``kind`` that each invocation of a probe reads, one row per invocation."""
    import numpy as np

    width = kind.shape[0] if kind.shape else 1
    data = inputs("fin")
    elements = np.arange(THREADS)[:, None] + np.arange(width)[None, :]
    return [data[elements + n * width] for n in range(count)]


def exact_words(feature: Feature, runs_as: str, native: str):
    """The words a translation of ``feature``'s native probe ``native`` may also write where the native probe's
    compiler computes another value than the function's definition, or ``None`` where it must write the native
    probe's words. ``runs_as`` is the language the runtime runs: ``spirv`` or ``hlsl`` (DXIL).
    """
    if runs_as == "spirv" and _INEXACT_REMAINDER.search(native):
        return remainders(feature)
    if runs_as == "hlsl" and _DXIL_REMAINDER.search(native):
        return remainders(feature)
    if runs_as == "hlsl" and _DXIL_MANTISSA.search(native):
        return mantissas(feature)
    if runs_as == "spirv" and feature.language == "rust":
        # rust-gpu lowered the native probe (:data:`_RUST_GPU_SATURATIONS`).
        found = (find(feature) for find in (saturations, checked_sums, functions))
        return next((words for words in found if words is not None), None)
    return None


def rounding(texts: list[str]) -> float | None:
    """How far apart a matrix cell's two modules ``texts``, as SPIR-V assembly, may round a float, for
    :func:`difference`, or ``None`` when they must write the same words.

    The two come from different compilers, which one row's probes do not. Without ``SignedZeroInfNanPreserve``, which
    no probe asks for, Vulkan lets a driver drop the sign of a zero, and lavapipe does so for ``x * 0.0`` where it sees
    the constant, which depends on whether the compiler unrolled a loop. Where either module holds an instruction that
    need not round correctly (:data:`_INEXACT`), the other may compute its result in other steps.
    """
    if not _writes_floats(texts[0]):
        return None
    return _ROUNDING if any(_INEXACT.search(text) for text in texts) else 0.0


def difference(
    native,
    translated,
    exact=None,
    within: float | None = None,
    exact_within: float = 0.0,
    *,
    floating: bool = True,
    checked_vector: bool = False,
) -> str:
    """How the output words ``translated`` differ from ``native``, or an empty string when they match.

    In a floating output, two NaNs match whatever their payload. ``exact``, when given, holds the words
    the exact result writes at the start of the output (:func:`exact_words`); a translated word there also matches
    when it is the exact one, or a float at most ``exact_within`` times the exact one from it. ``within``, when given, is
    the relative distance of :func:`rounding` at which two floats match. Zero allows zeros of either sign to match.

    For checked integer vectors the exact result, if available, is required. All words are compared bitwise,
    including integers whose bits would describe NaNs.
    """
    import numpy as np

    if checked_vector:
        expected = native
        if exact is not None:
            expected = native.copy()
            expected[: len(exact)] = exact
        return _disagreement(expected, translated, expected != translated, exact)

    differ = native != translated
    if floating:
        floats = (native.view(np.float32), translated.view(np.float32))
        differ &= ~(np.isnan(floats[0]) & np.isnan(floats[1]))
    if exact is not None:
        count = len(exact)
        written = translated[:count]
        differ[:count] &= written != exact
        if floating:
            differ[:count] &= ~(
                np.isnan(floats[1][:count]) & np.isnan(exact.view(np.float32))
            )
        if floating and exact_within:
            values = exact.view(np.float32).astype(np.float64)
            differ[:count] &= ~np.isclose(
                written.view(np.float32), values, rtol=exact_within, atol=0
            )
    if floating and within is not None:
        wide = [np.where(np.isfinite(f), f, np.nan).astype(np.float64) for f in floats]
        largest = np.fmax(np.fmax(np.abs(wide[0]), np.abs(wide[1])), _LARGEST_DOT)
        near = np.abs(wide[0] - wide[1]) <= within * largest
        differ &= ~near | (native == _UNWRITTEN) | (translated == _UNWRITTEN)
    return _disagreement(native, translated, differ)


def _disagreement(expected, translated, differ, exact=None) -> str:
    import numpy as np

    if not differ.any():
        return ""
    word = int(np.argmax(differ))
    checked = exact is not None and word < len(exact)
    reference = "the exact checked result is" if checked else "the native probe writes"
    detail = f"{DIVERGED}'s exact checked result" if checked else DIVERGED
    return (
        f"{detail}\n{int(differ.sum())} output words differ. The first, word {word}, is "
        f"{int(translated[word]):#010x}; {reference} {int(expected[word]):#010x}."
    )


def _half_square(result: Result, assembly: str, data):
    """Set any shared grid inputs and return the exact words of the half square. Ignore other 16-bit operations."""
    import numpy as np

    feature = result.feature
    if (
        feature.category != "type"
        or feature.name != "half"
        or feature.group != "Capability.Float16"
        or len(data) != 1
        or data[0].dtype != np.float32
    ):
        return None
    defined, buffers = _spirv_buffers(assembly)
    if [defined[b] for b in buffers] != [("OpTypeFloat", ["32"])] * 2:
        return None
    if not any(
        op == "OpFMul"
        and len(args) == 3
        and defined.get(args[0]) == ("OpTypeFloat", ["16"])
        for op, args in defined.values()
    ):
        return None
    values = data[0][:THREADS]
    if languages(result)[0] in ("hlsl", "slang"):
        # These native probes truncate to the 2^-8 grid before narrowing (templates.hlsl.HALF).
        # A target standing in for another language and CrossGL's Slang output square the input
        # directly. Give both programs exactly representable inputs only in those comparisons.
        grid = np.trunc(values * 256) / 256
        if result.reference or (
            feature.language == "slang" and result.direction == "output"
        ):
            values[:] = grid
        values = grid
    half = values.astype(np.float16)
    words = np.full(THREADS * WORDS, _UNWRITTEN, np.uint32)
    words[:THREADS] = (half * half).astype(np.float32).view(np.uint32)
    return words


def _half_unpack(result: Result, assembly: str, data):
    """Prepare Slang's exact binary16 lane expansion, never a normalized unpack."""
    import numpy as np

    feature = result.feature
    if (
        result.reference
        or feature.language != "slang"
        or feature.category != "function"
        or feature.name != "unpackHalf2x16ToHalf"
        or feature.stage != "compute"
        or feature.signature != Signature(Type("half", (2,)), (Param(Type("uint")),))
        or len(data) != 1
        or data[0].dtype != np.uint32
        or data[0].shape != (THREADS + SPAN,)
    ):
        return None
    defined, buffers = _spirv_buffers(assembly)
    if len(buffers) != 2 or defined[buffers[0]] != ("OpTypeInt", ["32", "0"]):
        return None
    op, vector = defined[buffers[1]]
    if (
        op != "OpTypeVector"
        or len(vector) != 2
        or vector[1] != "2"
        or defined.get(vector[0]) != ("OpTypeFloat", ["32"])
        or not any(
            op == "OpExtInst"
            and len(args) == 4
            and args[0] == buffers[1]
            and args[2] == "UnpackHalf2x16"
            and defined.get(args[1]) == ("OpExtInstImport", ['"GLSL.std.450"'])
            for op, args in defined.values()
        )
    ):
        return None
    # Every half already represents its widened value exactly. Cover both zero
    # signs, adjacent normals and the extremes without relying on denormal modes.
    lanes = (
        0x0000,
        0x8000,
        0x3C00,
        0xBC00,
        0x7BFF,
        0xFBFF,
        0x0400,
        0x8400,
        0x3555,
        0xB555,
        0x0401,
        0x8401,
        0x3BFF,
        0x3C01,
        0xBBFF,
        0xBC01,
    )
    for i in range(THREADS):
        part, low = divmod(i, len(lanes))
        high = (low + 1 + 4 * part) % len(lanes)
        data[0][i] = lanes[low] | lanes[high] << 16
    packed = data[0][:THREADS].astype("<u4")
    words = np.full(THREADS * WORDS, _UNWRITTEN, np.uint32)
    words[: 2 * THREADS] = packed.view("<f2").astype(np.float32).view(np.uint32)
    return words


_HLSL_HALF_CASTS = {"asfloat16": "half", "asint16": "int16", "asuint16": "uint16"}


def _hlsl_half_probe(result: Result) -> bool:
    """Whether this direct HLSL reference requires a binary16 operation."""
    feature = result.feature
    if (
        result.reference
        or feature.language != "hlsl"
        or feature.stage != "compute"
        or feature.spelling
    ):
        return False
    if feature.category == "type":
        return feature.name == "half" and feature.group == "Capability.Float16"
    if feature.category != "function" or feature.group != "intrinsics":
        return False
    kind = _HLSL_HALF_CASTS.get(feature.name)
    if not kind and feature.name != "dot2add":
        return False
    pair = Param(Type("half", (2,)))
    if kind:
        return feature.signature == Signature(Type(kind, (2,)), (pair,))
    return feature.signature == Signature(
        Type("float"), (pair, pair, Param(Type("float")))
    )


def _hlsl_half_grid(result: Result, assembly: str, data, span: int):
    """Read the original HLSL probe's float buffer on its exactly representable half grid."""
    import numpy as np

    if (
        not _hlsl_half_probe(result)
        or len(data) != 1
        or data[0].dtype != np.float32
        or data[0].shape != (THREADS + SPAN,)
    ):
        return None
    defined, buffers = _spirv_buffers(assembly)
    if (
        len(buffers) != 2
        or defined[buffers[0]] != ("OpTypeFloat", ["32"])
        or sorted(slot for _, slot in _BINDING.findall(assembly)) != ["0", "1"]
    ):
        return None

    # The cast to int truncates toward zero and discards the sign of zero.
    source = data[0][: THREADS + span]
    if not np.all(np.abs(source) <= 4):
        return None
    grid = (source * 256).astype(np.int32).astype(np.float32) / 256
    return defined, buffers[1], grid.astype(np.float16)


def _half_reinterpret(result: Result, assembly: str, data):
    """Check HLSL's half2 overloads on their existing grid of exactly representable inputs."""
    import numpy as np

    kind = _HLSL_HALF_CASTS.get(result.feature.name)
    if not kind:
        return None
    probe = _hlsl_half_grid(result, assembly, data, 1)
    if probe is None:
        return None
    defined, output, values = probe

    def converts(opcode, source, target):
        for op, args in defined.values():
            if (
                op != opcode
                or len(args) != 2
                or not half_words.vector2(defined, args[0], target)
            ):
                continue
            _, operand = defined.get(args[1], ("", []))
            if operand and half_words.vector2(defined, operand[0], source):
                return True
        return False

    # DXC widens the original half2 for asfloat16. The integer calls bitcast
    # its two lanes first, then sign- or zero-extend them into the output.
    half = ("OpTypeFloat", ["16"])
    if kind == "half":
        narrow, wide, extend = half, ("OpTypeFloat", ["32"]), "OpFConvert"
    else:
        sign = "1" if kind == "int16" else "0"
        narrow = ("OpTypeInt", ["16", sign])
        wide = ("OpTypeInt", ["32", sign])
        extend = "OpSConvert" if kind == "int16" else "OpUConvert"
        if not converts("OpBitcast", half, narrow):
            return None
    if not half_words.vector2(defined, output, wide) or not converts(
        extend, narrow, wide
    ):
        return None

    if kind == "half":
        lanes = values.astype(np.float32)
    elif kind == "int16":
        lanes = values.view(np.int16).astype(np.int32)
    else:
        lanes = values.view(np.uint16).astype(np.uint32)
    words = np.full(THREADS * WORDS, _UNWRITTEN, np.uint32)
    words[: 2 * THREADS : 2] = lanes[:-1].view(np.uint32)
    words[1 : 2 * THREADS : 2] = lanes[1:].view(np.uint32)
    return words


def _half_products(defined, output):
    """Recognize DXC's half2 multiply, widening, lane sum and float accumulation."""
    wide = ("OpTypeFloat", ["32"])
    if defined[output] != wide:
        return False
    products, widened, lanes, sums = set(), set(), {}, set()
    for ident, (op, args) in defined.items():
        if (
            op == "OpFMul"
            and len(args) == 3
            and half_words.vector2(defined, args[0], ("OpTypeFloat", ["16"]))
        ):
            products.add(ident)
        elif (
            op == "OpFConvert"
            and len(args) == 2
            and args[1] in products
            and half_words.vector2(defined, args[0], wide)
        ):
            widened.add(ident)
        elif (
            op == "OpCompositeExtract"
            and len(args) == 3
            and args[1] in widened
            and args[0] == output
        ):
            lanes[ident] = args[1:]
        elif op == "OpFAdd" and len(args) == 3 and args[0] == output:
            _, x, y = args
            if x in sums or y in sums:
                return True
            if x in lanes and y in lanes:
                left, i = lanes[x]
                right, j = lanes[y]
                if left == right and {i, j} == {"0", "1"}:
                    sums.add(ident)
    return False


def _half_dot(result: Result, assembly: str, data):
    """DXC on Vulkan rounds each product before summing. Slang can round the sum as well."""
    import numpy as np

    if result.feature.name != "dot2add" or result.into not in (
        "",
        "hlsl",
        "rust",
        "spirv",
        "wgsl",
        "glsl",
        "gles",
    ):
        return None
    probe = _hlsl_half_grid(result, assembly, data, 4)
    if probe is None:
        return None
    defined, output, grid = probe
    if not _half_products(defined, output):
        return None
    # Adjacent invocations share a product. The fifth input is an unrounded float.
    products = (grid[: THREADS + 1] * grid[2 : THREADS + 3]).astype(np.float32)
    values = products[:-1] + products[1:] + data[0][4 : THREADS + 4]
    words = np.full(THREADS * WORDS, _UNWRITTEN, np.uint32)
    words[:THREADS] = values.view(np.uint32)
    return words


def _half_reference(result: Result, assembly: str, data):
    """Exact words, diagnostic name, active length and rule for a checked binary16 probe."""
    if rule := half_words.rule(result):
        import numpy as np

        if sorted(slot for _, slot in _BINDING.findall(assembly)) != ["0", "1"]:
            return None
        expected = half_words.prepare(
            result.feature, *_spirv_buffers(assembly), data, THREADS, SPAN
        )
        if expected is None:
            return None
        words = np.full(THREADS * WORDS, _UNWRITTEN, np.uint32)
        words[: len(expected)] = expected
        return words, result.feature.name, len(expected), rule
    if (words := _half_square(result, assembly, data)) is not None:
        return words, "half square", THREADS, "binary16 input and product"
    if (words := _half_unpack(result, assembly, data)) is not None:
        return words, "half unpack", 2 * THREADS, "binary16 low and high lanes"
    if (words := _half_reinterpret(result, assembly, data)) is not None:
        return words, result.feature.name, 2 * THREADS, "binary16 input bits"
    if (words := _half_dot(result, assembly, data)) is not None:
        return words, "dot2add", THREADS, "binary16 products and binary32 sums"
    return None


def _case(
    identity: str,
    path: Path,
    language: str,
    data,
    constants,
    capture,
    group: int,
    *,
    interlocked=None,
    out_init=None,
    paired=None,
    bit_query=None,
    texture_slot=None,
    slots=None,
    omitted_input=False,
    word_reference=None,
    allow_zero_sign=False,
    receiver: BufferProbe | None = None,
    storage_write=None,
    storage_positions=(),
    update=None,
    classification=None,
):
    import numpy as np

    from tests.conformance.cases import Case

    reads_storage = storage_write is not None or update is not None
    if receiver and identity.endswith("-translated"):
        receiver, data = receiver.translated(data)
    cbv = None
    if isinstance(receiver, RepeatedProbe):
        translated = identity.endswith("-translated")
        cbv = receiver.binding(translated)
        constants = receiver.upload(constants, translated)

    def check(_, output):
        capture[identity] = np.array(output)
        if interlocked is not None:
            kind = "atomic" if out_init is not None else "interlocked"
            return atomic_results.check_native(
                interlocked, capture[identity], THREADS, kind
            )
        if bit_query is not None:
            return bit_queries.check_native(bit_query, capture[identity])
        if isinstance(word_reference, rounded_sums.Reference):
            return word_reference.check(capture[identity])
        if word_reference is not None:
            expected, operation, active, rule = word_reference
            if (
                capture[identity].shape != expected.shape
                or capture[identity].dtype != expected.dtype
            ):
                return False, {
                    "reason": f"the native {operation} has an incomplete readback"
                }
            different = output != expected
            if allow_zero_sign:
                # A module without SignedZeroInfNanPreserve may change the
                # sign of zero. Keep the actual words for the row comparison.
                different &= ((output | expected) & 0x7FFFFFFF) != 0
            wrong = np.flatnonzero(different)
            if len(wrong):
                i = wrong[0]
                if i >= active:
                    rule = "untouched padding"
                return False, {
                    "reason": (
                        f"the native {operation} wrote {int(output[i]):#010x} at word {i}, "
                        f"expected {int(expected[i]):#010x} ({rule})"
                    )
                }
        # For size queries, compare the upload first to report the precise
        # mismatch, then require the buffer fixture's independent check too.
        if receiver and identity.endswith("-native"):
            return receiver.check_native(output)
        if paired is not None:
            # Apply the matrix's existing bound for approximate functions to
            # the native reference only. Translation comparison stays unchanged.
            return float_results.check_native(
                paired,
                capture[identity],
                THREADS * WORDS,
                _UNWRITTEN,
                _ROUNDING * _LARGEST_DOT,
            )
        if classification is not None:
            return float_predicates.check_native(
                classification, capture[identity], _UNWRITTEN, THREADS, WORDS
            )
        if reads_storage:
            if output.shape != (out_count,):
                return False, {"reason": "the storage probe has an incomplete readback"}
            if len(changed := np.flatnonzero(output)):
                return False, {
                    "reason": (
                        f"the storage probe must also write zero to outp[{changed[0]}]"
                    )
                }
        return True, {}

    threads, out_count = THREADS, THREADS * WORDS
    if receiver:
        threads, out_count = receiver.threads, receiver.out_count
    elif reads_storage:
        # Only a function probe with a distinct coordinate per lane may write
        # more than one texel. Guard the output immediately after its zero words.
        threads = out_count = len(storage_positions) or 1
    return Case(
        id=identity,
        cls="coverage",
        title=identity,
        rule="coverage probe",
        inputs=data,
        out_dtype=np.uint32,
        threads=threads,
        group=group,
        out_count=out_count,
        out_init=out_init,
        writable_inputs=receiver.writable_inputs if receiver else (),
        d3d12_texture_slot=texture_slot,
        d3d12_queue=(
            receiver.uav(identity.endswith("-translated"))
            if language == "hlsl" and isinstance(receiver, CounterProbe)
            else None
        ),
        d3d12_cbv=cbv,
        address_word=receiver.operation if isinstance(receiver, SlangWordProbe) else "",
        slang_heap=(
            (receiver.operation, receiver.output and identity.endswith("-translated"))
            if isinstance(receiver, SlangHeapProbe)
            else None
        ),
        storage_write=storage_write,
        storage_positions=storage_positions,
        image_update=update,
        check=check,
        constants=constants,
        slots=slots,
        omitted_input=omitted_input,
        src=path,
        lang=language,
    )


def declares_constants(runs_as: str, path: Path, *, input_count: int = 1) -> bool:
    """Whether the probe at ``path`` declares the one constants block the harness can bind, besides its buffers."""
    from tests.conformance.interface import InterfaceChanged, interface

    try:
        interface(path, runs_as, 1, True, input_count=input_count)
    except InterfaceChanged:
        return False
    return True


def rebinding(
    runs_as: str,
    native: Path,
    translated: Path,
    constants: bool,
    *,
    input_count: int = 1,
    native_slots: tuple[int, ...] | None = None,
    translated_slots: tuple[int, ...] | None = None,
    translated_input_count: int | None = None,
    omitted: str = "",
    queue: CounterProbe | None = None,
    repeated: RepeatedProbe | None = None,
) -> str:
    """Why the harness cannot bind the ``translated`` probe the way it binds the ``native`` one, or an empty string
    when it can, or when it cannot bind the native probe or read either's workgroup size. ``constants`` says whether
    both get a constants block. ``input_count`` is the number of storage inputs the host supplies to both probes.
    ``translated_input_count`` replaces that count for a translation that binds just a queue's counter.
    Set ``omitted`` to the role with an unused input or ``"both"`` for a verified Rust barrier pair.
    A kernel's translated storage slots can differ from its stand-in's when the kernel declares global constants.
    """
    from tests.conformance.interface import (
        InterfaceChanged,
        WorkgroupSizeUnread,
        interface,
    )

    objections = []
    for role, path, slots in (
        ("native", native, native_slots),
        ("translated", translated, translated_slots),
    ):
        try:
            interface(
                path,
                runs_as,
                1,
                constants,
                input_count=(
                    translated_input_count
                    if role == "translated" and translated_input_count is not None
                    else input_count
                ),
                slots=slots,
                omitted_input=omitted in (role, "both"),
                d3d12_queue=queue.uav(role == "translated") if queue else None,
                d3d12_cbv=repeated.binding(role == "translated") if repeated else None,
            )
            objections.append("")
        except WorkgroupSizeUnread:
            return ""
        except InterfaceChanged as error:
            objections.append(str(error))
    return "" if objections[0] else objections[1]


_LOCAL_SIZE_ID = re.compile(
    r"^[ \t]*OpExecutionModeId[ \t]+%\S+[ \t]+LocalSizeId\b", re.M
)


def _assembly_environment(language: str, source: str) -> str:
    """The Vulkan environment for this module, including native SPIR-V input."""
    if language != "spirv":
        return validators.SPIRV_ENVIRONMENT
    target = validators.spirv_environment([source])
    # slangc emits LocalSizeId in a 1.5 module. This needs maintenance4, a Vulkan 1.3 core feature
    # enabled by vkrun. Never upgrade pre-1.4 interfaces, which need different entry point lists.
    if target == validators.SPIRV_1_4_ENVIRONMENT and _LOCAL_SIZE_ID.search(source):
        return "vulkan1.3"
    return target


def _glsl_barrier(result: Result) -> bool:
    """Only the two direct GLSL rows use this one-publisher workgroup."""
    return (
        not result.into
        and not result.reference
        and result.direction in ("input", "output")
        and result.feature == gles_shared.DESKTOP_BARRIER
    )


def _workgroup_order(
    result: Result, source: str, text: str, *, desktop: bool
) -> bool | None:
    """OpenGL checks the submitted source. Vulkan also checks the compiled ordering."""
    glsl = _glsl_barrier(result)
    if glsl:
        # On replay through Vulkan the GLSL still identifies the single in-bounds
        # publisher. On OpenGL the driver may need the lowered version directive.
        schedule = gles_shared.barrier_schedule(
            text if desktop else source, desktop=True
        )
        if desktop or schedule is None:
            return schedule
    compiled = workgroup_barrier.synchronized(
        text, _spirv_buffers(text)[0], THREADS, operation=result.feature.name
    )
    if glsl and compiled != schedule:
        return None
    return compiled


def _execute(
    language: str,
    chunk: list[tuple[int, Result]],
    selection,
    root: Path,
    via_spirv: bool,
):
    """Run one chunk of results, as SPIR-V when ``via_spirv``; return ``{index: (native record, translated record,
    outputs, lowered, rebound, via_spirv, exact, within, floating)}`` and ``{index: reason}`` for results it does not run.

    ``lowered`` says whether the runtime compiles the translation at a lower language version than it declares,
    ``rebound`` is :func:`rebinding`'s objection to the translation's resources, and ``exact`` holds the words of an
    exact result where the native probe's compiler computes another (:func:`exact_words`), or ``None``. ``within`` is
    how far apart the two may round (:func:`rounding`). ``floating`` says whether NaN payloads may differ.
    """
    from tests.conformance import runner

    runs_as = "spirv" if via_spirv else language
    runtime = selection[runs_as][0][0].id if selection.get(runs_as) else ""
    suffix, cases, outputs, lowered = SUFFIXES[runs_as], [], {}, set()
    rebound, comparisons, skipped = {}, {}, {}
    repeats = {}
    supplemental = {}
    receipts = {}
    # Each case's Vulkan environment, by the case's identity.
    environments = {}
    for index, result in chunk:
        omitted = ""
        dst_reference = None
        matrix_reference = None
        receiver = buffer_probe(result, via_spirv=via_spirv)
        texel = isinstance(receiver, hlsl_texels.BufferLoad)
        typed = via_spirv and hlsl_texels.typed_views(result, runtime)
        if texel and runtime != "vulkan-lavapipe":
            skipped[index] = "the typed Buffer.Load probe requires lavapipe"
            continue
        heap = isinstance(receiver, SlangHeapProbe)
        if heap and runtime != "vulkan-lavapipe":
            skipped[index] = "the descriptor probe requires lavapipe with storage-buffer array indexing"
            continue
        if (
            isinstance(receiver, SlangWordProbe)
            and selection["spirv"][0][0].id != "vulkan-lavapipe"
        ):
            skipped[index] = "the address probe requires lavapipe with device addresses"
            continue
        names = input_buffers(result.sources[0])
        data = (
            receiver.inputs()
            if receiver
            else tuple(probe_inputs(result.feature, name) for name in names)
        )
        bit_query = bit_queries.prepare(
            result, runtime, names, data, THREADS, WORDS, _UNWRITTEN
        )
        interlocked = out_init = None
        if not result.reference and atomic_results.accepts(result.feature):
            out_init, interlocked = atomic_results.prepare(
                result.feature, names, data, THREADS, WORDS, _UNWRITTEN
            )
            if interlocked is None:
                skipped[index] = (
                    "the interlocked probe requires its original scalar input"
                )
                continue
        paired = float_results.prepare(result, runtime, names, data, THREADS)
        classification = float_predicates.prepare(result, runtime, names, data, THREADS)
        write = update = None
        positions = ()
        if runs_as in ("spirv", "glsl") and image_store(result.feature):
            prepared = seed_image_store(result.feature, names, data)
            if prepared is None:
                skipped[index] = (
                    "its image store requires RGBA and signed coordinate inputs"
                )
                continue
            write, positions = prepared
        elif runs_as in ("spirv", "glsl") and (
            (expected := expected_storage_write(result.feature))
            or (update := image_update(result.feature))
        ):
            if names != ("fin",):
                skipped[index] = (
                    "its single-texel store requires a single float input buffer"
                )
                continue
            if update:
                data[0][0] = update[1]
            else:
                data[0][0], write = expected
        if via_spirv:
            # A matrix cell's native HLSL probe runs with the memory layout Direct3D gives its buffers, which is
            # what its translation must keep; the probes of a row share a language and so a layout. A probe that
            # stands in for another language's is compared under Direct3D's layout at both ends.
            cell = _cell(result)
            roles = ("native", "translated")
            errors = {"native": [], "translated": []}
            ends, sources = languages(result), result.sources
            if runtime == "vulkan-lavapipe" and (
                method := rust_matrices.operation(result)
            ):
                matrix_reference = rust_matrices.reference(
                    method, names, data, THREADS, WORDS, _UNWRITTEN
                )
                if matrix_reference is None:
                    skipped[index] = (
                        "its native Mat4 probe needs one float input buffer"
                    )
                    continue
            if runtime == "vulkan-lavapipe" and slang_dst.accepts(result):
                dst_reference = slang_dst.reference(
                    names, data, THREADS, WORDS, SPAN, _UNWRITTEN
                )
                if dst_reference is None:
                    skipped[index] = "its native dst probe needs one float input buffer"
                    continue
                # Slang 2026.20's direct SPIR-V emitter fails with E29000 for dst.
                # Compile the unchanged reference through the checked HLSL target.
                hlsl, reason = validators.checked_slang_hlsl(result.sources[0])
                if not hlsl:
                    skipped[index] = f"native dst via {slang_dst.COMPILERS}: {reason}"
                    continue
                ends, sources = ("hlsl", result.into), (hlsl, result.sources[1])
            texts = [
                as_spirv(
                    spoken,
                    text,
                    dx_layout=cell and (role == "native" or bool(result.reference)),
                    diagnostics=errors[role],
                    **(
                        {"rust_profile": result.rust_profile}
                        if spoken == "rust" and result.rust_profile
                        else {}
                    ),
                )
                for role, spoken, text in zip(roles, ends, sources)
            ]
            if not all(texts):
                if dst_reference is not None and not texts[0]:
                    skipped[index] = (
                        f"no native SPIR-V for dst via {slang_dst.COMPILERS}"
                    )
                    continue
                if cell and texts[0] and errors["translated"]:
                    # Only compilation is known here. The reference has not run yet.
                    compiler = validators.TOOLS[result.into]
                    skipped[index] = (
                        f"{compiler} writes no SPIR-V for the translation\n{_excerpt(errors['translated'][0])}"
                        + (f"\n{STAND_IN}." if result.reference else "")
                    )
                    continue
                failed = list(
                    dict.fromkeys(
                        validators.TOOLS[spoken]
                        for spoken, text in zip(languages(result), texts)
                        if not text
                    )
                )
                verb = "writes" if len(failed) == 1 else "write"
                skipped[index] = f"{' and '.join(failed)} {verb} no SPIR-V for it"
                if result.direction != PAIR:
                    # The same compiler builds both shaders of a row. Name each missing
                    # module without inferring that a shader compiled on its own has run.
                    missing = [
                        _missing_module(role, result.feature.language, errors[role])
                        for role, text in zip(roles, texts)
                        if not text
                    ]
                    skipped[index] += "\nMissing SPIR-V: " + " and ".join(missing)
                continue
            # If both programs were widened, agreement would bypass the native
            # half check below. Only the reference must use this representation.
            if (
                runtime == "vulkan-lavapipe"
                and _hlsl_half_probe(result)
                and not _FLOAT16.search(texts[0])
            ):
                skipped[index] = (
                    "its native HLSL probe lacks the required 16-bit float in SPIR-V"
                )
                continue
            if (
                cell
                and _slang_scalar_output(result, texts)
                and selection["spirv"][0][0].id == "vulkan-lavapipe"
            ):
                texts[1] = lowering.with_scalar_layout(texts[1])
            # A method probe can write a result before its receiver in binding order.
            # Validate the full explicit interface below instead of inferring the last buffer.
            mismatch = bound_inputs(texts) if cell and not receiver else ""
            if mismatch:
                omitted = _omitted_input(result, texts)
                if not omitted:
                    skipped[index] = mismatch
                    continue
        else:
            texts = [runnable(language, source) for source in result.sources]
            if texts[1] != result.sources[1]:
                lowered.add(index)
        if runs_as == "spirv" and any(_ABORT.search(text) for text in texts):
            skipped[index] = (
                "OpAbortKHR terminates shader execution with a message to the host"
            )
            continue
        half_reference = None
        # DXC can pack and unpack halves without declaring OpTypeFloat 16.
        # A widened Slang computation must not bypass its native check either.
        required = runtime == "vulkan-lavapipe" and half_words.rule(result)
        if runs_as == "spirv" and (
            required or any(_FLOAT16.search(text) for text in texts)
        ):
            if runtime == "vulkan-lavapipe":
                half_reference = _half_reference(result, texts[0], data)
            if half_reference is None:
                skipped[index] = (
                    "its native SPIR-V lacks a verified half conversion and buffer layout"
                    if required
                    else "its SPIR-V declares a 16-bit float, which lavapipe does not round through"
                )
                continue
        if runs_as == "spirv" and any(_UNREPEATABLE.search(text) for text in texts):
            skipped[index] = (
                "it reads a clock or a ray query, which no second run repeats"
            )
            continue
        if runs_as == "hlsl" and any(_UNREPEATABLE_HLSL.search(t) for t in texts):
            skipped[index] = "it reads a ray query, which no second run repeats"
            continue
        word_reference = dst_reference or half_reference or matrix_reference
        sample_query = hlsl_multisample.accepts(result, runtime)
        if sample_query:
            word_reference = hlsl_multisample.reference(
                result.feature, names, data, THREADS, WORDS, _UNWRITTEN
            )
            if word_reference is None:
                skipped[index] = "cannot verify the HLSL multisample probe inputs"
                continue
        dxil_barrier = None
        glsl_exchange = _glsl_barrier(result)
        fence = memory_fences.applies(result)
        if fence:
            operation = result.feature.name
            word_reference = memory_fences.reference(
                operation, THREADS, WORDS, _UNWRITTEN
            )
            if via_spirv and runtime == "vulkan-lavapipe":
                native, translated = (
                    memory_fences.spirv(text, operation, native=i == 0)
                    for i, text in enumerate(texts)
                )
                if not native or translated is None:
                    role = "its native probe" if not native else "the translation"
                    module = memory_fences.PROFILES[result.feature.language, runtime]
                    skipped[index] = memory_fences.unverified(role, operation, module)
                    continue
                if result.feature.language == "rust":
                    # Each submitted module has a single live storage buffer.
                    # Keep binding zero vacant and outp at its original slot.
                    omitted = "both"
                if not translated:
                    # The marker can match even when the barrier is missing.
                    # Require a real native readback before reporting the loss.
                    rebound[index] = _lost_fence(operation)
            elif runs_as != "hlsl" or runtime != "d3d12-warp":
                skipped[index] = (
                    "memory ordering needs the SPIR-V or DXIL of this dispatch"
                )
                continue
        elif glsl_exchange or lanes.checked_group_barrier(result.feature):
            desktop = (
                glsl_exchange and runs_as == "glsl" and runtime == "opengl-llvmpipe"
            )
            warp = (
                runs_as == "hlsl"
                and runtime == "d3d12-warp"
                and not result.into
                and result.feature.language == "hlsl"
            )
            vulkan = runs_as == "spirv" and runtime == "vulkan-lavapipe"
            if not (warp or vulkan or desktop) or result.reference:
                skipped[index] = "the shared word exchange needs its direct reference"
                continue
            word_reference = workgroup_barrier.reference(
                result.feature.name, names, data, THREADS, WORDS, _UNWRITTEN
            )
            cannot_verify = (
                "its native probe did not run (harness-error)\n"
                f"Cannot verify the {result.feature.name} workgroup write, barrier and read."
            )
            if word_reference is None:
                skipped[index] = cannot_verify
                continue
            if warp:
                # The D3D12 validator checks the signed DXIL just before dispatch.
                dxil_barrier = partial(
                    hlsl_barrier.synchronized,
                    operation=result.feature.name,
                    threads=THREADS,
                )
            else:
                native, translated = (
                    _workgroup_order(result, source, text, desktop=desktop)
                    for source, text in zip(result.sources, texts)
                )
                if glsl_exchange and native is None:
                    skipped[index] = "cannot verify the native GLSL workgroup exchange"
                    continue
                if not native:
                    skipped[index] = cannot_verify
                    continue
                if translated is None:
                    skipped[index] = "cannot verify synchronization in the translated shared word exchange"
                    continue
                if not translated:
                    # Do not dispatch a read that races another invocation's write.
                    # The native shader still has to pass an independent readback.
                    rebound[index] = LOST_BARRIER
        if word_reference is None and scalar_operators.accepts(
            result.feature, runtime=runtime
        ):
            name = result.feature.name
            expected_names = scalar_operators.input_names(result.feature)
            if names != expected_names:
                skipped[index] = (
                    f"the {name} probe needs a float input"
                    if expected_names == ("fin",)
                    else (
                        "the vector probe needs float and integer inputs"
                        if name in scalar_operators.MIXED_VECTORS
                        else "the scalar operator needs a single integer input"
                    )
                )
                continue
            word_reference = scalar_operators.reference(
                name,
                data if name in scalar_operators.MIXED_VECTORS else data[0],
                THREADS,
                WORDS,
                _UNWRITTEN,
                ordered_adds=runtime == "d3d12-warp",
                native=(
                    (result.sources[0], texts[0])
                    if runtime == "vulkan-lavapipe" and not result.reference
                    else None
                ),
            )
        read_again = alternate_read(result, runtime) if via_spirv else None
        extra = None
        texture_table = hlsl_texture_table.accepts(result, runtime)
        if texture_table:
            launches = hlsl_texture_table.readbacks(
                names, data, THREADS, WORDS, _UNWRITTEN
            )
            if launches is None:
                skipped[index] = "cannot verify the HLSL texture array selector"
                continue
            (data, word_reference), extra = launches
        if read_again:
            payload = read_again.inputs()
            reference = None
            if read_again.byte_offset is None:
                word_reference = dimension_reference(result, data, texts[0])
                reference = dimension_reference(result, payload, texts[0])
            extra = payload, reference
        if typed:
            readbacks = hlsl_texels.readbacks(
                result, names, data, THREADS, WORDS, _UNWRITTEN, texts[0]
            )
            if readbacks is None:
                skipped[index] = "cannot verify the typed buffer indices or texel count"
                continue
            word_reference, extra = readbacks
        # Validate the native vector result exactly. Keep its existing
        # floating-point policy for the translation on each runtime.
        if (
            word_reference is not None
            and result.feature.name not in scalar_operators.FLOAT_SUMMARIES
            and result.feature.name not in scalar_operators.NAMED_VECTOR_GROUPS
        ):
            within, floating = None, False
        elif _cell(result):
            # Approximate arithmetic introduced by a translation cannot relax
            # an exact word transfer, even when its output type is float.
            within = (
                None
                if bit_query is not None or interlocked is not None
                else rounding(texts)
            )
            floating = within is not None
        else:
            within = None
            floating = _writes_floats(texts[0], runs_as)
        # Preserve the existing translation comparison. This additional
        # check of the rounded sum applies only to the native readback.
        if result.feature.name in rounded_sums.INPUTS:
            if (
                not rounded_sums.accepts(result.feature)
                or names != rounded_sums.INPUTS[result.feature.name]
            ):
                skipped[index] = (
                    "the matrix-vector product needs one floating-point input"
                    if result.feature.name == rounded_sums.MATRIX
                    else (
                        "the vector index needs floating-point and signed inputs"
                        if result.feature.name == rounded_sums.DYNAMIC
                        else "the array of arrays needs floating-point and signed inputs"
                    )
                )
                continue
            word_reference = rounded_sums.reference(
                result.feature.name,
                data,
                THREADS,
                THREADS * WORDS,
                _UNWRITTEN,
                native=(
                    (result.sources[0], texts[0])
                    if runtime == "vulkan-lavapipe" and not result.reference
                    else None
                ),
            )
            if word_reference is None:
                skipped[index] = rounded_sums.unverified(result.feature.name)
                continue
        if nearest_even.accepts(result, runtime):
            extra = nearest_even.alternate(
                result.feature, names, data, THREADS, WORDS, _UNWRITTEN
            )
            if extra is None:
                skipped[index] = (
                    "cannot verify the halfway rounding probe's input layout"
                )
                continue
            if all(nearest_even.PRESERVES_ZERO.search(text) for text in texts):
                within = None
        comparisons[index] = (
            exact_words(result.feature, runs_as, texts[0]),
            within,
            floating,
        )
        paths = []
        for role, text in zip(("native", "translated"), texts):
            path = root / "sources" / f"{index:05d}-{role}{suffix}"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            paths.append(path)
        repeated = isinstance(receiver, RepeatedProbe)
        profiled = via_spirv and repeated
        checked_layout = (
            profiled
            or texel
            or typed
            or (via_spirv and rust_runtime_arrays.accepts(result))
        )
        if texel:
            native_error, changed = (
                receiver.layout_error(path, text, _spirv_buffers(text)[0], translated)
                for path, text, translated in zip(paths, texts, (False, True))
            )
        elif typed:
            native_error, changed = (
                hlsl_texels.layout_error(
                    path,
                    text,
                    _spirv_buffers(text)[0],
                    language=spoken,
                    storage=result.feature == hlsl_texels.RW_LOAD,
                    output=translated and result.direction == "output",
                )
                for path, text, spoken, translated in zip(
                    paths, texts, languages(result), (False, True)
                )
            )
        elif checked_layout:
            native_error, changed = (
                (
                    gles_vulkan.layout_error(
                        result.feature.name,
                        path,
                        text,
                        _spirv_buffers(text)[0],
                        output=translated and result.direction == "output",
                    )
                    if profiled
                    else rust_runtime_arrays.layout_error(
                        path, text, _spirv_buffers(text)[0], receiver.slots(translated)
                    )
                )
                for path, text, translated in zip(paths, texts, (False, True))
            )
        if checked_layout:
            if native_error:
                skipped[index] = f"its native probe did not run (harness-error)\nUnexpected Vulkan interface: {native_error}"
                continue
            if typed and changed:
                # Preserve the existing bounded comparison and its binding checks.
                # Its failure is still decisive. A pass cannot prove all 64 reads.
                extra = None
                checked_layout = False
            elif changed:
                # Reflected bindings could silently follow a misplaced block.
                # Establish a native verdict before reporting the static disagreement.
                rebound[index] = f"Translation not dispatched: {changed}"
        if heap:
            constants = receiver.constants()
            block = constants is not None
        else:
            block = (
                receiver.operation in gles_vulkan.OFFSETS
                if repeated
                else declares_constants(runs_as, paths[0], input_count=len(data))
            )
            constants = CONSTANTS if block else None
        # A subgroup operation's probes run as one workgroup (:mod:`.lanes`), every other probe one per invocation.
        group = THREADS if lanes.cooperative(result.feature) else 1
        native_slots = receiver.slots(False) if receiver else None
        slots = receiver.slots(True) if receiver else None
        if result.reference and result.storage_offset:
            start = result.storage_offset
            slots = tuple(range(start, start + len(data) + 1))
        for role, path, text in zip(("native", "translated"), paths, texts):
            if role == "translated" and index in rebound:
                continue
            identity = f"{index:05d}-{role}"
            texture_slot = None
            if texture_table:
                # DirectX output places the SRV after the two storage buffers.
                texture_slot = (
                    2 if role == "translated" and result.direction == "output" else 4
                )
            view = write
            if (
                role == "translated"
                and write
                and result.reference
                and result.storage_format
            ):
                # A raw uchar4 surface write and its normalized reference
                # must leave the same bytes, each in its own image view.
                shape, _, layer, texel = write
                view = (shape, result.storage_format, layer, texel)
            case = _case(
                identity,
                path,
                runs_as,
                data,
                constants,
                outputs,
                group,
                interlocked=interlocked if role == "native" else None,
                out_init=out_init,
                paired=paired if role == "native" else None,
                bit_query=bit_query if role == "native" else None,
                texture_slot=texture_slot,
                slots=slots if role == "translated" else native_slots,
                omitted_input=omitted in (role, "both"),
                word_reference=word_reference if role == "native" else None,
                receiver=receiver,
                storage_write=view,
                storage_positions=positions,
                update=update,
                classification=classification if role == "native" else None,
            )
            if sample_query:
                case.d3d12_sample_query = hlsl_multisample.binding(
                    result, role == "translated"
                )
            if fence and not via_spirv:
                case.dxil_barrier = partial(
                    hlsl_barrier.ordered,
                    operation=result.feature.name,
                    native=role == "native",
                )
            elif dxil_barrier is not None:
                case.dxil_barrier = partial(dxil_barrier, native=role == "native")
            # Supply the same texels when the target widens a 1D image to a single row.
            if (
                role == "translated"
                and result.into in {"wgsl", "gles"}
                and _IMAGE_1D.search(texts[0])
            ):
                case.row_texture_source = paths[0]
                case.row_texture_target = result.into
            cases.append(case)
            environments[identity] = _assembly_environment(
                language=runs_as, source=text
            )
            if repeated or heap:
                # A second payload catches hard-coded values or exchanged bindings.
                second = repeats[identity] = f"alternate-{identity}"
                probe, payload = receiver.alternate(constants)
                alternate = _case(
                    second,
                    path,
                    runs_as,
                    probe.inputs() if heap else data,
                    payload,
                    outputs,
                    group,
                    slots=case.slots,
                    receiver=probe,
                )
                if receiver.operation == gles_vulkan.SHARED_SAMPLER:
                    alternate.sampled_image_seed = gles_vulkan.SECOND_SEED
                elif receiver.operation in gles_vulkan.SPECIALIZATIONS:
                    alternate.specialize_group_x = (
                        receiver.operation == gles_vulkan.GROUP_X
                    )
                    alternate.spec_id_zero = gles_vulkan.SPECIALIZATIONS[
                        receiver.operation
                    ]
                cases.append(alternate)
                environments[second] = environments[identity]
            elif extra is not None:
                # Reuse the exact modules and bindings, retaining the entire
                # first dispatch. Only the native shader supplies a reference.
                prefix = "texels" if typed else "halfway"
                if texture_table:
                    prefix = "descriptor"
                if read_again:
                    prefix = (
                        "bytes" if read_again.byte_offset is not None else "dimensions"
                    )
                length = read_again.out_count if read_again else THREADS * WORDS
                second = f"{prefix}-{identity}"
                supplemental.setdefault(length, {})[identity] = second
                payload, reference = extra
                if typed or read_again or texture_table:
                    # Both launches must use the same compiled source. Verify
                    # the emitted bytes including Windows newlines, and each upload.
                    assembly = runner.digest(
                        path.read_bytes() if texture_table else text.encode()
                    )
                    for key, buffers in ((identity, data), (second, payload)):
                        receipts[key] = {
                            "sourceSHA256": assembly,
                            "artifactSHA256": assembly,
                            "inputSHA256": runner.input_digest(buffers),
                        }
                cases.append(
                    _case(
                        second,
                        path,
                        runs_as,
                        payload,
                        constants,
                        outputs,
                        group,
                        slots=case.slots,
                        texture_slot=texture_slot,
                        word_reference=reference if role == "native" else None,
                        receiver=read_again,
                        allow_zero_sign=not read_again
                        and not typed
                        and not texture_table
                        and not nearest_even.PRESERVES_ZERO.search(text),
                    )
                )
                environments[second] = environments[identity]
        if (
            texture_table
            or index in rebound
            or checked_layout
            or heap
            or sample_query
            or isinstance(receiver, SlangWordProbe)
        ):
            # Each job checks the Slang pointer, descriptor or multisample
            # probe interface before dispatch. Other layouts were checked above.
            continue
        rebound[index] = rebinding(
            runs_as,
            *paths,
            block,
            input_count=len(data),
            native_slots=native_slots,
            translated_slots=slots,
            translated_input_count=len(slots) - 1 if receiver and slots else None,
            queue=(
                receiver
                if not via_spirv and isinstance(receiver, CounterProbe)
                else None
            ),
            omitted=omitted,
            repeated=receiver if repeated else None,
        )
        if typed and changed and not rebound[index]:
            rebound[index] = f"{hlsl_texels.PARTIAL}\n{changed}"
    if not cases:
        return {}, skipped
    # Native SPIR-V probes also carry their compiler's version. Slang's pointer probes list storage buffers in
    # the SPIR-V 1.5 entry interface, which 1.3 rejects. Their translations can use BufferBlock, which 1.4 and
    # newer reject. Select each environment separately, keeping Vulkan 1.1 for assembly without a version.
    grouped: dict[str, list] = {}
    for case in cases:
        grouped.setdefault(environments[case.id], []).append(case)
    records = [
        record
        for environment, members in sorted(grouped.items())
        for record in runner.run_suite(
            members,
            [runs_as],
            ["strict"],
            selection,
            root,
            reference=True,
            environment=environment,
        )
    ]
    for length, launches in supplemental.items():
        records = nearest_even.combine(
            records, outputs, launches, length, receipts=receipts, runtime=runtime
        )
    if repeats:
        records = gles_vulkan.combine(records, outputs, repeats)
    found = {}
    for record in records:
        index, role = record["case"].split("-")
        found.setdefault(int(index), {})[role] = record
    return {
        index: (
            roles.get("native"),
            roles.get("translated"),
            outputs,
            index in lowered,
            rebound.get(index, ""),
            via_spirv,
            *comparisons[index],
        )
        for index, roles in found.items()
    }, skipped | {
        index: "the harness recorded no run of it"
        for index, _ in chunk
        if index not in found and index not in skipped
    }


def _lost_fence(operation):
    return LOST_SUBGROUP if operation in rust_fences.CONTROL else LOST_FENCE


def draw_compilers(spoken_languages, name):
    """Compiler names in the runtime diagnostic, in native-to-translation order."""
    return " and ".join(
        dict.fromkeys(
            compiler
            for spoken in spoken_languages
            if spoken != "spirv"
            for compiler in vulkan_draws.compilers(spoken, name)
        )
    )


def _judge(
    result: Result,
    native,
    translated,
    outputs,
    lowered: bool,
    rebound: str,
    via_spirv: bool,
    exact,
    within: float | None,
    index: int,
    *,
    floating: bool = False,
    webgpu_words=None,
) -> Result:
    """``result`` with the verdict of its run, or with the reason the run gave none in ``unrun``."""
    fence = memory_fences.applies(result)
    dxil = (
        not via_spirv
        and not result.into
        and not result.reference
        and result.feature.language == "hlsl"
        and (fence or lanes.checked_group_barrier(result.feature))
    )
    lost_fence = fence and via_spirv and rebound == _lost_fence(result.feature.name)
    glsl_exchange = _glsl_barrier(result)
    desktop = glsl_exchange and not via_spirv
    lost_barrier = rebound == LOST_BARRIER and (
        glsl_exchange
        or (
            (via_spirv or (result.feature.language == "spirv" and not result.into))
            and lanes.checked_group_barrier(result.feature)
        )
    )
    texel = via_spirv and hlsl_texels.accepts(result)
    device_runtime = (native or {}).get("runtime")
    typed = via_spirv and hlsl_texels.typed_views(result, device_runtime)
    read_again = alternate_read(result, device_runtime) if via_spirv else None
    partial_read = (
        rebound if typed and rebound and rebound.startswith(hlsl_texels.PARTIAL) else ""
    )
    if partial_read:
        rebound = ""
    withheld = rebound and (
        lost_barrier
        or lost_fence
        or gles_vulkan.accepts(result)
        or texel
        or (via_spirv and rust_runtime_arrays.accepts(result))
    )
    if not native or (not translated and not withheld):
        role = "its translation" if native else "its native probe"
        return replace(result, unrun=f"the harness recorded no run of {role}")
    if fence and dxil and native["outcome"] == "withheld":
        return replace(
            result,
            unrun=memory_fences.unverified(
                "its native probe",
                result.feature.name,
                memory_fences.PROFILES["hlsl", "d3d12-warp"],
            ),
        )
    if webgpu_words is None and native["outcome"] != "preserved":
        return replace(result, unrun=_unran("its native probe", native))
    sample_query = not via_spirv and hlsl_multisample.accepts(result, "d3d12-warp")
    if typed or read_again or sample_query:
        label = "multisample probe" if sample_query else "typed buffer"
        if read_again:
            label = (
                "byte-address buffer"
                if read_again.byte_offset is not None
                else "buffer dimension"
            )
        extent = (
            2 * read_again.out_count
            if read_again
            else THREADS * WORDS * (1 if sample_query or partial_read or rebound else 2)
        )
        for role, record in (("native", native), ("translated", translated)):
            if (
                record
                and record["outcome"] == "preserved"
                and not hlsl_texels.complete(
                    record,
                    f"{index:05d}-{role}",
                    outputs,
                    extent,
                    "d3d12-warp" if sample_query else "vulkan-lavapipe",
                )
            ):
                return replace(
                    result, unrun=f"missing verified {role} {label} readbacks"
                )
        if (
            translated
            and translated["outcome"] == "preserved"
            and native["execution"]["device"] != translated["execution"]["device"]
        ):
            return replace(result, unrun=f"conflicting {label} devices")
    if texel:
        for role, record in (("native", native), ("translated", translated)):
            if (
                record
                and record["outcome"] == "preserved"
                and not hlsl_texels.verified(record, f"{index:05d}-{role}", outputs)
            ):
                return replace(
                    result, unrun=f"missing verified {role} Buffer.Load readback"
                )
        if (
            translated
            and translated["outcome"] == "preserved"
            and (
                rebound
                or native["execution"]["device"] != translated["execution"]["device"]
            )
        ):
            return replace(result, unrun="conflicting Buffer.Load dispatch evidence")
        if translated and translated["outcome"] == "interface-changed":
            rebound = translated.get("message") or "Unexpected Buffer.Load interface"
        if rebound:
            # The translation was not launched. A different storage representation
            # may still be equivalent, so leave its checker verdict open.
            return replace(
                result, unrun=f"the translation did not run (harness-error)\n{rebound}"
            )
    if not via_spirv and hlsl_texture_table.accepts(result, "d3d12-warp"):
        if translated["outcome"] == "interface-changed":
            return replace(result, unrun=_unran("the translation", translated))
        if (
            translated["outcome"] == "preserved"
            and native["execution"]["device"] != translated["execution"]["device"]
        ):
            return replace(result, unrun="conflicting texture table devices")
    if glsl_exchange:
        host = "opengl-llvmpipe" if desktop else "vulkan-lavapipe"
        for role, record in (("native", native), ("translated", translated)):
            if (
                record
                and record["outcome"] == "preserved"
                and not workgroup_barrier.verified(record, f"{index:05d}-{role}", host)
            ):
                return replace(result, unrun=f"missing verified {role} GLSL exchange")
    if dxil or fence:
        host = "d3d12-warp" if dxil else "vulkan-lavapipe"
        for role, record in (("native", native), ("translated", translated)):
            if (
                record
                and record["outcome"] == "preserved"
                and (
                    (dxil and record.get("dxilBarrier") is not True)
                    or not workgroup_barrier.verified(
                        record, f"{index:05d}-{role}", host
                    )
                )
            ):
                check = "memory fence" if fence else "DXIL exchange"
                return replace(result, unrun=f"missing verified {role} {check}")
    if dxil:
        if (
            not rebound
            and translated["outcome"] == "withheld"
            and translated.get("case") == f"{index:05d}-translated"
            and translated.get("runtime") == "d3d12-warp"
            and translated.get("dxilBarrier") is False
            and "execution" not in translated
        ):
            translated = None
            lost_fence, lost_barrier = fence, not fence
        elif fence and translated["outcome"] == "withheld":
            return replace(
                result,
                unrun=memory_fences.unverified(
                    "the translation",
                    result.feature.name,
                    memory_fences.PROFILES["hlsl", "d3d12-warp"],
                ),
            )
    runtime = native["runtime"]
    if webgpu_words is not None:
        runtime = _MIXED + runtime
    if lowered and translated and translated["outcome"] == "driver-rejected":
        return replace(
            result,
            unrun="the runtime compiles the translation only at a lower version than it declares, and rejects it",
        )
    compilers = draw_compilers(
        languages(result) if webgpu_words is None else (result.into,),
        result.feature.name,
    )
    if runtime == "vulkan-lavapipe" and slang_dst.accepts(result):
        compilers = f"{slang_dst.COMPILERS} (native) and {validators.TOOLS[result.into]} (translation)"
    elif (
        via_spirv
        and result.feature.stage in ("tessellation-control", "tessellation-evaluation")
        and vulkan_draws.accepts(result)
    ):
        if vulkan_draws.slang_reference(result.feature.language, result.feature.name):
            compilers = slang_dst.COMPILERS
            if result.into:
                target = " and ".join(validators.toolchain(result.into))
                compilers += f" (native) and {target} (translation)"
        elif vulkan_draws.slang_reference(result.into, result.feature.name):
            compilers = f"dxc (native) and {slang_dst.COMPILERS} (translation)"
    where = f"on {runtime}" + (
        f" as SPIR-V from {compilers}" if via_spirv and compilers else ""
    )
    if lost_fence:
        if translated is not None:
            return replace(
                result,
                unrun="conflicting dispatch evidence for the translated memory fence",
            )
        module = "DXIL" if dxil else "SPIR-V"
        detail = (
            f"{where}, the translation {_lost_fence(result.feature.name)}\n"
            f"The native {result.feature.name} and its zero marker passed. The translated {module} "
            "lacks the required barrier before the store, so it was not dispatched."
        )
        return replace(result, outcome="wrong", detail=detail, withheld=runtime)
    if lost_barrier:
        if translated is not None or (
            not dxil
            and not glsl_exchange
            and not workgroup_barrier.verified(
                native, f"{index:05d}-native", "vulkan-lavapipe"
            )
        ):
            return replace(
                result, unrun="the shared word exchange lacks verified native results"
            )
        memory = (
            "combined workgroup and storage"
            if result.feature.name in workgroup_barrier.BOTH
            else (
                "storage"
                if result.feature.name in workgroup_barrier.STORAGE
                else "workgroup"
            )
        )
        code = "GLSL" if desktop else "DXIL" if dxil else "SPIR-V"
        detail = (
            f"{where}, the translation {LOST_BARRIER}\n"
            f"The native exchange matched every lane. The translated {code} lacks a "
            f"{memory} memory barrier between the write and read, so it was not dispatched."
        )
        # Only the native shader ran. Keep the diagnostic and replay host
        # without counting this as an executed pair.
        return replace(result, outcome="wrong", detail=detail, withheld=runtime)
    if translated and translated["outcome"] == "interface-changed":
        rebound = translated.get("message") or rebound
    stand_in = ""
    if result.reference:
        stand_in = f"\n{STAND_IN}, because no {result.feature.language} probe runs on this runtime."
        if reads_subgroup_size(result.feature):
            if result.feature.language == "cuda":
                stand_in += " It uses CUDA's warp size of 32."
            elif result.feature.language == "opencl":
                stand_in += " The OpenCL C probe requires one work-item per workgroup."
    if rebound:
        # A host format or typed store fixes the image view independently
        # of binding numbers. Require a successful reference readback and an
        # explicit conflicting declaration, never a guessed descriptor.
        format_changed = (
            result.storage_format
            and translated["outcome"] == "interface-changed"
            and translated.get("storageFormatMismatch") == result.storage_format
            and (native.get("execution") or {}).get("status") == "executed"
            and native.get("storageSHA256")
        )
        if (
            result.reference
            and result.feature.language not in _STATES_BINDINGS
            and not format_changed
        ):
            return replace(result, unrun=f"the translation {REBOUND}\n{rebound}")
        detail = f"{where}, the translation {REBOUND}\n{rebound}{stand_in}"
        return replace(result, outcome="wrong", detail=detail, runtime=runtime)
    if translated["outcome"] in _BROKEN:
        detail = f"{where}, the translation {_BROKEN[translated['outcome']]}"
        message = _quoted(translated)
        if message:
            detail += "\n" + message
        detail += stand_in
        return replace(result, outcome="wrong", detail=detail, runtime=runtime)
    if translated["outcome"] != "preserved":
        status = translated["outcome"]
        failed = (
            status in RUNTIME_FAILURES
            and translated.get("runtime") == native["runtime"]
            and (
                webgpu_words is not None
                or (native.get("execution") or {}).get("status") == "executed"
            )
            and (translated.get("execution") or {}).get("status") == status
        )
        return replace(
            result,
            unrun=_unran("the translation", translated),
            runtime_failures={runtime: status} if failed else {},
        )
    # These readbacks include additional buffers. Compare their mixed words exactly.
    receiver = buffer_probe(result, via_spirv=via_spirv)
    native_words = (
        webgpu_words if webgpu_words is not None else outputs[f"{index:05d}-native"]
    )
    if receiver:
        within = None
        native_words = receiver.comparable_words(native_words)
    found = difference(
        native_words,
        outputs[f"{index:05d}-translated"],
        exact,
        within,
        _FUNCTION_ERROR if functions(result.feature) is not None else 0.0,
        floating=floating,
        checked_vector=is_checked_vector(result.feature),
    )
    if exact is not None:
        found = (
            _negative_power_error(
                result.feature, outputs[f"{index:05d}-translated"], exact
            )
            or found
        )
    if found:
        first, _, rest = found.partition("\n")
        if receiver:
            rest += f"\nReadback words are {receiver.description}."
            if read_again:
                extra = (
                    f"start at byte {read_again.byte_offset}"
                    if read_again.byte_offset is not None
                    else f"describe {read_again.description}"
                )
                rest += f"\nWords {read_again.out_count} onward {extra}."
        elif typed and not partial_read:
            rest += f"\nWords {THREADS * WORDS} onward visit every texel once."
        elif (
            via_spirv
            and result.feature.name in vulkan_draws.DEPTH_DRAWS
            and (draw := translated.get("depth_receipt"))
        ):
            rest += f"\n{draw}"
        elif nearest_even.accepts(result, runtime):
            rest += (
                f"\nWords {THREADS * WORDS} onward are the halfway rounding dispatch."
            )
        detail = f"{where}, the translation {first}\n{rest}{stand_in}"
        return replace(result, outcome="wrong", detail=detail, runtime=runtime)
    if partial_read:
        return replace(result, unrun=partial_read)
    return replace(result, runtime=runtime)


def _unran(role: str, record: dict) -> str:
    """Why the harness ``record`` of ``role`` gives no verdict, with what the runtime said."""
    # A failing reference reached the device. Keep the failed check visible
    # without attributing a mismatch or execution failure to the translation.
    if (
        role == "its native probe"
        and (record.get("execution") or {}).get("status") == "executed"
    ):
        if record["outcome"] == "diverged" and record.get("numericalMatch") is False:
            comparison = record.get("comparison")
            reason = comparison.get("reason") if isinstance(comparison, dict) else None
            if isinstance(reason, str) and reason.strip():
                return f"{role} diverged from the expected output\n{_excerpt(reason)}"
        if record["outcome"] == "memory-corruption" and (
            record.get("inputUnchanged") is False
            or record.get("outputGuardIntact") is False
        ):
            return f"{role} changed an input or the output guard"
    message = _quoted(record)
    return f"{role} did not run ({record['outcome']})" + (
        f"\n{message}" if message else ""
    )


def _unjudged(native, translated, outputs, lowered: bool, *_) -> bool:
    """Whether a run on llvmpipe's OpenGL left no verdict because the runtime would not compile the native probe, or a
    translation it compiled at a lower version than the translation declares."""
    if not native or not translated:
        return False
    return native["outcome"] in _UNCOMPILED or (
        lowered and translated["outcome"] == "driver-rejected"
    )


def _pass(
    language: str,
    items: list[tuple[int, Result]],
    runtimes: str,
    root: Path,
    workers: int,
    via_spirv: bool,
):
    """Run ``items`` on the first available runtime; return ``({index: records}, runtime id, {index: reason})``, with
    an empty id when there is nothing to run or no runtime to run it on, and the reasons for the items it did not
    run."""
    from tests.conformance import runner

    lowered = {spoken for _, result in items for spoken in languages(result)}
    if not items or (via_spirv and not _can_lower(lowered)):
        return {}, "", {}
    runs_as = "spirv" if via_spirv else language
    selection = runner.select_runtimes(runtimes, [runs_as])
    available = [pair for pair in selection[runs_as] if pair[1].available]
    if not available:
        return {}, "", {}
    # One runtime per language keeps a result's verdict independent of how many devices the host has.
    selection = {runs_as: available[:1]}
    chunks = [items[n::workers] for n in range(workers) if items[n::workers]]
    found, skipped = {}, {}
    with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
        done = pool.map(
            lambda pair: _execute(
                language, pair[1], selection, root / str(pair[0]), via_spirv
            ),
            enumerate(chunks),
        )
        for records, reasons in done:
            found.update(records)
            skipped.update(reasons)
    return found, available[0][0].id, skipped


# naga 30 writes ArrayStride on these Workgroup arrays, which spirv-val rejects under
# VUID-StandaloneSpirv-None-10684. Both WGSL programs still have to pass naga and Tint.
# These six constructs have a WGSL reference with one input and one invocation per workgroup.
# Selected native Vulkan references can also check a WGSL translation.
_WGSL_SHARED_ARRAYS = frozenset(
    {
        "barrier-in-loop",
        "shared-2d-array",
        "shared-memory",
        "shared-memory-in-helper",
        "shared-struct-array",
        "shared-vector-array",
    }
)
_WGSL_WORKGROUP_ARRAYS = _WGSL_SHARED_ARRAYS | {"specialization-array-size"}


def _webgpu(result: Result) -> bool:
    """Compare two WGSL shaders directly on WebGPU."""
    feature = result.feature
    if feature.stage == "fragment":
        return wgsl_samples.accepts(result)
    if result.into:
        if not (
            result.into == result.reference == "wgsl"
            and stands_in(feature.language, result.into)
            and feature.name in _WGSL_SHARED_ARRAYS
        ):
            return False
    elif feature.language != "wgsl":
        return False
    return feature.name == "subgroupElect" or (
        feature.category == "compute"
        and feature.name in _WGSL_WORKGROUP_ARRAYS
        and len(input_buffers(result.sources[0])) == 1
    )


_WEBGPU = "webgpu-vulkan"


def _run_webgpu(result: Result) -> Result:
    runtime = _WEBGPU
    if wgsl_samples.accepts(result):
        matches, detail = wgsl_samples.compare(result)
    else:
        matches, detail = _workgroup_comparison(result)
    if matches is None:
        return replace(result, unrun=f"on {runtime}, {detail}")
    if matches:
        return replace(result, runtime=runtime)
    reason = REJECTED if detail.startswith("invalid WebGPU translation:") else DIVERGED
    if result.reference:
        detail += (
            f"\n{STAND_IN}. WebGPU runs both WGSL shaders here. "
            f"The {result.feature.language} source is translated without running it."
        )
    return replace(
        result,
        runtime=runtime,
        outcome="wrong",
        detail=f"on {runtime}, the translation {reason}\n{detail}",
    )


def _workgroup_comparison(result: Result) -> tuple[bool | None, str]:
    words = None
    if result.feature.name != "subgroupElect":
        # Every workgroup probe reads one scalar at i. Send its bits without rounding a
        # negative float or changing a signed word in the JSON transport.
        (name,) = input_buffers(result.sources[0])
        values = probe_inputs(result.feature, name)
        words = values[:THREADS].view("uint32").tolist()
    return tint.compare(result.sources, words)


# A mixed check reports one replayable runtime for the pair of devices.
_MIXED = _WEBGPU + "-to-"


def comparison_tools(results: list[Result]) -> set[str]:
    """Extra compilers and SPIR-V tools required by comparisons that reached the device."""
    comparisons = {
        (device, _compiler_languages(result))
        for result in results
        if result.direction == PAIR or _gles_vulkan_row(result)
        for device in (result.runtime, *result.runtime_failures)
        if device
    }
    tools = set()
    for device, ends in comparisons:
        if (
            device == _WEBGPU
            or device.startswith(_MIXED)
            or device.endswith("-to-" + _WEBGPU)
        ):
            tools.add("tint")
        if device != gles_vulkan_pairs.TO_VULKAN and not device.removeprefix(
            _MIXED
        ).startswith("vulkan-"):
            continue
        tools.update(validators.toolchain("spirv"))
        for language in ends:
            if language != "spirv":
                tools.update(("spirv-dis", validators.TOOLS[language]))
    return tools


def _mixed_wgsl(result: Result) -> bool:
    """One WGSL input buffer, one output word per invocation and a Vulkan translation."""
    return (
        result.feature.language == "wgsl"
        and result.into in _ON_VULKAN
        and result.into != "wgsl"
        and not result.reference
        and (
            (
                result.feature.category == "compute"
                and result.feature.name in _WGSL_WORKGROUP_ARRAYS
                and len(input_buffers(result.sources[0])) == 1
            )
            or (
                result.feature.category == "function"
                and result.feature.name == "subgroupElect"
                and _INPUT.findall(result.sources[0]) == ["fin"]
            )
        )
    )


def _wgsl_array_output(result: Result) -> bool:
    """Pairs with a known input buffer and workgroup size on both runtimes."""
    feature = result.feature
    if result.direction != PAIR or result.into != "wgsl" or result.reference:
        return False
    if (
        feature.language in {"glsl", "gles", "slang", "spirv"}
        and feature.category == "compute"
        and feature.name == "specialization-array-size"
        and input_buffers(result.sources[0]) == ("fin",)
    ):
        size = 1
    elif (
        feature.name == "workgroup_memory_barrier_with_group_sync"
        and lanes.rust_group_barrier(feature)
        and input_buffers(result.sources[0]) == ("uin",)
    ):
        size = THREADS
    else:
        return False
    # Dispatch only literal matching groups. A shader with another layout,
    # host overrides or nested block comments keeps the ordinary Vulkan check.
    source = re.sub(r"//[^\r\n]*", "", result.sources[1])
    sizes = re.findall(r"@\s*workgroup_size\s*\(([^)]*)\)", source)
    return bool(
        "/*" not in result.sources[1]
        and len(sizes) == 1
        and re.fullmatch(rf"\s*{size}[ui]?(?:\s*,\s*1[ui]?){{0,2}}\s*", sizes[0])
    )


def _missing_election(source: str) -> bool:
    """Only naga's known missing builtin allows a separate Vulkan layout check."""
    if not tint.command() or not lowering.can_lower("wgsl"):
        return False
    # naga can print a multi-line subgroup_uniformity warning before the error.
    # Read the compiler log before as_spirv shortens it for the published report.
    assembly, log = lowering.lower("wgsl", source)
    return not assembly and validators.first_error(log) == tint.NAGA_ELECTION_ERROR


def _election_reference(
    source: str, records, index: int
) -> tuple[list[int] | None, str]:
    """Require the same subgroup width and lane assignment before comparing elected lanes."""
    import numpy as np

    native, translated, outputs = records[:3]
    layout = outputs.get(f"{index:05d}-native")
    if (
        not native
        or not translated
        or native.get("outcome") != "preserved"
        or native.get("runtime") != "vulkan-lavapipe"
        or native["runtime"] != translated.get("runtime")
        or layout is None
    ):
        return None, "no matching Vulkan subgroup layout check"
    if (
        translated.get("outcome") == "preserved"
        and f"{index:05d}-translated" not in outputs
    ):
        return None, "the harness recorded no run of its translation"
    count = THREADS * WORDS
    readback, error = tint.election(source, count)
    if readback is None:
        return None, error
    values, webgpu_layout = readback[:count], readback[count:]
    width = webgpu_layout[0] >> 8
    if width not in (4, 8, 16, 32, 64, 128):
        return None, "unsupported WebGPU subgroup width"
    expected = [width * 256 + i % width for i in range(THREADS)] + [_UNWRITTEN] * (
        count - THREADS
    )
    if webgpu_layout != expected or not np.array_equal(layout, expected):
        return None, "the subgroup widths, lane assignments or layout guards differ"
    # Dawn checked active and inactive lanes and the tail. Check the number
    # of elected lanes independently for every participating subgroup.
    for start in range(0, THREADS, width):
        if values[start : start + width].count(1) != 1:
            return None, "invalid native subgroup election"
    return (
        values,
        f"Both devices measured {width} lanes per subgroup with matching lane assignments.",
    )


def _array_stride_rejection(diagnostic: str) -> bool:
    return all(
        text in diagnostic
        for text in ("[VUID-StandaloneSpirv-None-10684]", "Workgroup", "ArrayStride")
    )


def _judge_wgsl_output(result, records, index, floating) -> tuple[Result, bool]:
    """Compare a WGSL translation on Dawn only after its real Vulkan reference ran."""
    import numpy as np

    checked = _judge(result, *records, index, floating=floating)
    native, translated, outputs, _, rebound, via_spirv, exact, within = records
    diagnostic = (
        _quoted(translated)
        if translated and translated.get("outcome") == "invalid"
        else ""
    )
    if (
        checked.runtime
        or not via_spirv
        or rebound
        or not _array_stride_rejection(diagnostic.partition("\n")[0])
        or not native
        or native["outcome"] != "preserved"
        or native.get("case") != f"{index:05d}-native"
        or translated.get("case") != f"{index:05d}-translated"
        or (native.get("execution") or {}).get("status") != "executed"
        or not native["runtime"].startswith("vulkan-")
        or native["execution"].get("runtime") != native["runtime"]
        or native.get("inputUnchanged") is not True
        or native.get("outputGuardIntact") is not True
        or native["runtime"] != translated.get("runtime")
    ):
        return checked, False
    reference = outputs.get(f"{index:05d}-native")
    count = THREADS * WORDS
    if (
        not isinstance(reference, np.ndarray)
        or reference.shape != (count,)
        or reference.dtype != np.uint32
        or np.any(reference[:THREADS] == _UNWRITTEN)
        or np.any(reference[THREADS:] != _UNWRITTEN)
    ):
        return checked, False
    (name,) = input_buffers(result.sources[0])
    words = probe_inputs(result.feature, name).view(np.uint32)
    # runner.prepare hashes the raw bytes of the single input buffer. Even matching
    # Vulkan records can be stale relative to the words about to be sent to Dawn.
    digest = hashlib.sha256(words.tobytes()).hexdigest()
    if not (native.get("inputSHA256") == translated.get("inputSHA256") == digest):
        return checked, False
    bits = words.tolist()
    if lanes.rust_group_barrier(result.feature):
        # rust_sync.kernel gives each writer a distinct tag and reads the peer
        # half a workgroup away. A faulty reference cannot judge the translation.
        tagged = words[:THREADS] + np.arange(THREADS, dtype=np.uint32) * 16
        peer = np.roll(tagged ^ 1, THREADS // 2)
        if (
            floating
            or exact is not None
            or within is not None
            or not np.array_equal(reference[:THREADS], peer)
        ):
            return checked, False
        values, reason = tint.translation(
            result.sources[1], bits, count, single_group=True
        )
    else:
        values, reason = tint.translation(result.sources[1], bits, count)
    if values is None:
        missing = " (no Vulkan adapter)" if reason == "no Vulkan adapter" else ""
        return (
            replace(
                checked,
                unrun=f"{checked.unrun}\nNo usable WGSL translation readback on {_WEBGPU}{missing}.",
            ),
            False,
        )
    runtime = f"{native['runtime']}-to-{_WEBGPU}"
    if values[count:] != bits:
        found = _BROKEN["memory-corruption"]
    else:
        found = difference(
            reference,
            np.asarray(values[:count], np.uint32),
            exact,
            within,
            floating=floating,
        )
    compiler = "SPIR-V"
    if result.feature.language != "spirv":
        compiler += " from " + validators.TOOLS[result.feature.language]
    note = (
        f"The native probe ran as {compiler} on {native['runtime']}. "
        f"Dawn/Tint ran the WGSL translation on {_WEBGPU}. "
        f"spirv-val rejected naga's output.\n{diagnostic}"
    )
    return (
        replace(
            checked,
            outcome="wrong" if found else "supported",
            runtime=runtime,
            detail=(f"on {runtime}, the translation {found}\n" if found else "") + note,
            # This comparison cannot clear a separate failure on the SPIR-V route.
            unrun=f"on {native['runtime']}, {checked.unrun}",
        ),
        True,
    )


def _judge_wgsl_pair(result, records, index, floating) -> tuple[Result, bool]:
    """Return the judgment and whether Dawn supplied one of the readbacks.

    Keep the Vulkan translation and its verdict. For election, the Vulkan reference
    record measures the subgroup layout. For workgroup arrays it is the original probe.
    """
    import numpy as np

    if result.into == "wgsl":
        return _judge_wgsl_output(result, records, index, floating)
    native, translated = records[:2]
    if result.feature.name == "subgroupElect":
        values, evidence = _election_reference(result.sources[0], records, index)
        if values is None:
            return (
                replace(result, unrun=f"naga writes no SPIR-V for it\n{evidence}"),
                False,
            )
        diagnostic = (
            f"{evidence} naga rejected the WGSL election ({tint.NAGA_ELECTION_ERROR})."
        )
    else:
        diagnostic = (
            _quoted(native) if native and native["outcome"] == "invalid" else ""
        )
        if not translated or not _array_stride_rejection(diagnostic):
            return _judge(result, *records, index, floating=floating), False
        (name,) = input_buffers(result.sources[0])
        # Use the full buffers, including the Vulkan input span and every output guard.
        bits = probe_inputs(result.feature, name).view(np.uint32).tolist()
        values, error = tint.readback(result.sources[0], bits, THREADS * WORDS)
        if values is None:
            reason = _unran("its native probe", native)
            message = f"{reason}\nThe {_WEBGPU} reference was unavailable ({error})."
            return replace(result, unrun=message), False
        diagnostic = f"spirv-val rejected naga's native module.\n{diagnostic}"

    checked = _judge(
        result,
        *records,
        index,
        floating=floating,
        webgpu_words=np.asarray(values, dtype=np.uint32),
    )
    compiler = (
        "SPIR-V"
        if result.into == "spirv"
        else f"SPIR-V from {validators.TOOLS[result.into]}"
    )
    note = (
        f"Dawn/Tint ran the WGSL reference on {_WEBGPU}. "
        f"The translation uses {compiler} on {native['runtime']}. "
        f"{diagnostic}"
    )
    return (
        replace(checked, detail="\n".join(filter(None, (checked.detail, note)))),
        True,
    )


def _previous_vulkan_draw(result: Result) -> bool:
    """Identify a prior single-device draw even if the current profile is ineligible."""
    if (
        result.outcome != "supported"
        or result.feature.stage == "compute"
        or not result.runtime
    ):
        return False
    from tests.conformance.runtimes import RUNTIMES

    runtime = RUNTIMES.get(result.runtime)
    return runtime is not None and runtime.adapter == "vulkan"


def run(
    results: list[Result], runtimes: str = "available", workers: int = DEFAULT_WORKERS
):
    """Execute every :func:`executable` result where a runtime is available; return the results and the runtimes.

    ``runtimes`` is the harness's selection: ``available``, or a comma-separated list of runtime ids. A translation
    matrix result normally runs as SPIR-V with its native probe or the probe that stands in for it. A mixed
    WGSL pair also accepts the recorded pair of runtime names. A result the selected runtime did not run,
    or ran without a verdict, says why in ``unrun``.
    """
    runtimes = gles_vulkan_pairs.expand(runtimes)
    runtimes = opengl_pairs.expand(runtimes)
    gl_devices = runtimes == "available" or set(opengl_pairs.DEVICES.values()).issubset(
        runtimes.split(",")
    )
    # A recorded mixed runtime selects both the source and target devices on replay.
    runtimes = runtimes.replace(_MIXED, _WEBGPU + ",")
    runtimes = runtimes.replace("-to-" + _WEBGPU, "," + _WEBGPU)
    results = list(results)
    # Direct runtimes use their own device checks and do not share the conformance execution cache.
    selected = runtimes.split(",")
    direct = {
        language: []
        for language, host in _DIRECT.items()
        if runtimes == "available" or host.RUNTIME in selected
    }
    webgpu = runtimes == "available" or _WEBGPU in selected
    separate = {host.RUNTIME for host in _DIRECT.values()} | {_WEBGPU}
    separate.update(webgl_pairs.device(t) for t in webgl_pairs.DEVICES)
    separate.update(host.RUNTIME for host in DIRECT_PAIRS.values())
    separate.add(glsl_opencl_desktop.RUNTIME)
    compute_pairs = {}
    browser_pairs = []
    runtimes = ",".join(r for r in selected if r not in separate) or "none"
    kept = _kept(runtimes) if runtimes != "none" else None
    mixed = set()
    mixed_draws = []
    gl_pairs = []
    samplers = []
    draws = []
    by_language: dict[tuple[str, str], list[tuple[int, Result]]] = {}
    used = set()
    for index, result in enumerate(results):
        if (
            result.outcome == "supported"
            and opengl_pairs.counter_fence(result.feature)
            and opengl_pairs.applies(result)
        ):
            # An older replay can have lost its companion. Never reuse its verdict.
            result = replace(
                result, runtime="", linked="", withheld="", runtime_failures={}
            )
            results[index] = result
        if result.outcome == "supported" and (
            hlsl_texels.accepts(result)
            or (not result.into and gles_opencl_calls.direct(result.feature))
        ):
            result = replace(
                result, runtime="", withheld="", unrun="", runtime_failures={}
            )
            results[index] = result
            if (
                result.feature.name in gles_opencl_calls.WORKGROUPS
                and "opencl" in direct
                and result.direct
                and result.direct.error
            ):
                results[index] = replace(
                    result,
                    unrun=f"on {opencl_compute.RUNTIME}, cannot verify 4 by 2 workgroup: {result.direct.error[:350]}",
                )
                continue
        elif result.outcome == "supported" and rust_fences.direct(result):
            # A replay without the original pair or a selected runtime cannot
            # establish that either barrier still dominates its marker.
            result = replace(result, runtime="", withheld="", runtime_failures={})
            results[index] = result
            # Matching buffers alone cannot establish the barrier contract.
            if not memory_fences.applies(result):
                continue
        if not _attempted(result) or not executable(result):
            # Missing sources or an incompatible profile can skip the draw
            # queue entirely. Neither can attest to a previous comparison.
            if _previous_vulkan_draw(result):
                results[index] = replace(
                    result,
                    runtime="",
                    unrun=result.unrun or "the Vulkan draw is no longer executable",
                )
            elif result.outcome == "supported" and result.runtime in (
                webgl_from_gles.RUNTIME,
                webgl_from_vulkan.RUNTIME,
            ):
                results[index] = replace(
                    result,
                    runtime="",
                    runtime_failures={},
                    unrun=result.unrun
                    or (
                        "the Vulkan to WebGL pair is no longer executable"
                        if result.runtime == webgl_from_vulkan.RUNTIME
                        else "the OpenGL ES to WebGL pair is no longer executable"
                    ),
                )
            elif result.outcome == "supported" and ray_addresses.synthetic_address(
                result.feature
            ):
                results[index] = replace(
                    result, unrun="the acceleration structure address is synthetic"
                )
            continue
        if host := DIRECT_PAIRS.get((result.feature.language, result.into)):
            if (
                host is vulkan_to_opencl
                and result.feature.language == "glsl"
                and glsl_opencl_desktop.selected(selected)
            ):
                host = glsl_opencl_desktop
            result = replace(
                result, runtime="", linked="", unrun="", runtime_failures={}
            )
            if (
                "available" in selected
                or host.RUNTIME in selected
                or set(host.DEVICES).issubset(selected)
            ):
                compute_pairs.setdefault(host, []).append((index, result))
            else:
                results[index] = replace(result, unrun=host.NOT_SELECTED)
            continue
        if result.feature.language == "webgl" and result.into:
            result = replace(result, runtime="", linked="", unrun="")
            if webgl_pairs.selected(result.into, selected):
                browser_pairs.append((index, result))
            else:
                results[index] = replace(result, unrun=webgl_pairs.NOT_SELECTED)
            continue
        if (
            not result.into
            and result.feature.language in _DIRECT
            and not _gles_vulkan_row(result)
        ):
            if result.feature.language in direct:
                direct[result.feature.language].append((index, result))
            continue
        if gles_vulkan_pairs.accepts(result):
            # Keep any independent ES link verdict when a draw is unavailable.
            result = replace(result, runtime="", unrun="", runtime_failures={})
            if "available" in selected or set(gles_vulkan_pairs.DEVICES).issubset(
                selected
            ):
                mixed_draws.append((index, result))
            else:
                results[index] = replace(result, unrun=gles_vulkan_pairs.NOT_SELECTED)
            continue
        if vulkan_draws.accepts(result):
            # Both skipped draws and fresh verdicts use this row. Keep independent
            # compiler and link evidence, but require a new device comparison.
            result = replace(result, runtime="", unrun="", runtime_failures={})
            results[index] = result
            draws.append((index, result))
            continue
        if opengl_sampler_pairs.direct(result):
            result = replace(result, runtime="", linked="", unrun="")
            results[index] = result
            if "available" in selected or opengl_sampler_pairs.RUNTIME in selected:
                samplers.append((index, result))
            else:
                results[index] = replace(
                    result, unrun=opengl_sampler_pairs.NOT_SELECTED
                )
            continue
        if opengl_pairs.applies(result):
            result = replace(result, runtime="", linked="", unrun="")
            if gl_devices:
                gl_pairs.append((index, result))
            else:
                results[index] = replace(result, unrun=opengl_pairs.NOT_SELECTED)
            continue
        # Keep direct WebGPU comparisons out of the SPIR-V harness's execution cache.
        if wgsl_samples.accepts(result):
            result = replace(result, runtime="", runtime_failures={}, unrun="")
            if not webgpu:
                results[index] = replace(result, unrun=wgsl_samples.NOT_SELECTED)
                continue
        if webgpu and _webgpu(result):
            results[index] = _run_webgpu(result)
            used.add(results[index].runtime)
            continue
        if runtimes == "none":
            continue
        if webgpu and _wgsl_array_output(result):
            mixed.add(index)
        elif webgpu and _mixed_wgsl(result):
            if result.feature.name != "subgroupElect":
                mixed.add(index)
            elif _missing_election(result.sources[0]):
                # The Vulkan control only measures the layout. Keep the original
                # shader in results for Dawn and the target's source unchanged.
                result = replace(
                    result, sources=(tint.ELECTION_LAYOUT, result.sources[1])
                )
                mixed.add(index)
        again = (
            kept.lookup(result, _compiler_languages(result))
            if kept and index not in mixed and _can_keep(result)
            else None
        )
        if again:
            results[index] = again
            used.add(again.runtime)
            continue
        own = result.feature.language
        by_language.setdefault((own, result.into or own), []).append((index, result))
    with tempfile.TemporaryDirectory(prefix="crosstl-coverage-execution-") as scratch:
        for host, items in compute_pairs.items():
            for index, checked in host.run(items, Path(scratch, host.RUNTIME)):
                results[index] = checked
                if checked.runtime:
                    used.update(host.DEVICES)
        if browser_pairs:
            for index, checked in webgl_pairs.run(
                browser_pairs, Path(scratch, "browser-pairs")
            ):
                results[index] = checked
                if checked.runtime:
                    used.update((webgl.RUNTIME, webgl_pairs.DEVICES[checked.into]))
        if draws:
            records, device, skipped = vulkan_draws.run(
                draws, runtimes, Path(scratch, "draws")
            )
            used.add(device)
            for index, reason in skipped.items():
                results[index] = replace(results[index], unrun=reason)
            for index, pair in records.items():
                checked = _judge(
                    results[index], *pair, False, "", True, None, None, index
                )
                if not checked.runtime and checked.unrun:
                    checked = replace(checked, unrun=f"on {device}, {checked.unrun}")
                results[index] = checked
        if samplers:
            from . import linking

            for index, checked in linking.readbacks(
                samplers, Path(scratch, "gl-samplers"), workers, api="opengl"
            ):
                results[index] = checked
                used.add(checked.runtime)
        if mixed_draws:
            for index, checked in gles_vulkan_pairs.run(
                mixed_draws, Path(scratch, "es-vulkan")
            ):
                results[index] = checked
                if checked.runtime:
                    used.update(gles_vulkan_pairs.DEVICES)
        if gl_pairs:
            for index, checked in opengl_pairs.run(gl_pairs, Path(scratch, "gl-pairs")):
                results[index] = checked
                if checked.runtime:
                    used.update(opengl_pairs.DEVICES.values())
        for language, items in direct.items():
            if not items:
                continue
            host = _DIRECT[language]
            for index, checked in host.run(items, Path(scratch, language), workers):
                results[index] = checked
                used.add(checked.runtime)
        for (language, into), items in by_language.items():
            found, runtime, skipped = {}, "", {}
            folder = language if into == language else f"{language}-to-{into}"
            # A row's language the harness runs as itself runs so where a selected runtime can, and otherwise as
            # SPIR-V; a translation matrix cell runs only as SPIR-V.
            if into == language and language in SUFFIXES:
                found, runtime, skipped = _pass(
                    language, items, runtimes, Path(scratch, folder), workers, False
                )
            if not runtime and (
                language in VIA_SPIRV or into != language or language == "gles"
            ):
                found, runtime, skipped = _pass(
                    language,
                    items,
                    runtimes,
                    Path(scratch, f"{folder}-spirv"),
                    workers,
                    True,
                )
            used.add(runtime)
            where = dict.fromkeys([*found, *skipped], runtime)
            if (language, into) == ("glsl", "glsl"):
                # A replay names the Vulkan runtime that checked these shaders. It can
                # select that path directly without first failing an OpenGL compilation.
                replay = not runtime and any(r.startswith("vulkan-") for r in selected)
                again = [
                    (i, r)
                    for i, r in items
                    if replay or (i in found and _unjudged(*found[i]))
                ]
                rerun, runtime, unran = _pass(
                    language,
                    again,
                    runtimes,
                    Path(scratch, "glsl-spirv"),
                    workers,
                    True,
                )
                found.update(rerun)
                skipped.update(unran)
                where.update(dict.fromkeys([*rerun, *unran], runtime))
                if rerun:
                    used.add(runtime)
            for index in where:
                judged = results[index]
                if index in found:
                    *records, floating = found[index]
                    if index in mixed:
                        judged, readback = _judge_wgsl_pair(
                            judged, records, index, floating
                        )
                        if readback:
                            # A translation failure also needs the mixed runtime on replay.
                            where[index] = judged.runtime or _MIXED + where[index]
                            used.add(_WEBGPU)
                    else:
                        judged = _judge(judged, *records, index, floating=floating)
                # A run that gave no verdict ends with a reason; a later pass's reason for not running it wins.
                reason = "" if judged.runtime else skipped.get(index, judged.unrun)
                if reason:
                    judged = replace(judged, unrun=f"on {where[index]}, {reason}")
                if kept and index not in mixed and _can_keep(judged):
                    kept.store(results[index], _compiler_languages(judged), judged)
                results[index] = judged
    if kept:
        kept.forget_unused()
    return results, sorted(used - {""})


def _kept(runtimes: str) -> executed.Kept | None:
    """The verdicts earlier runs kept for this selection of runtimes (:mod:`.executed`), or ``None``."""
    if not os.environ.get(executed.EXECUTIONS):
        return None
    from tests.conformance import runner

    selection = runner.select_runtimes(runtimes, sorted(SUFFIXES))
    identities = "; ".join(
        f"{runtime.id}={provision.identity}"
        for target in sorted(selection)
        for runtime, provision in selection[target]
        if provision.available
    )
    return executed.open_kept(runtimes, identities)


def _gles_vulkan_row(result: Result) -> bool:
    """Route an eligible ES row by its profile. Compute and graphics check eligibility separately."""
    return (
        result.feature.language == "gles"
        and result.feature.target == "vulkan"
        and not result.into
    )


def _label(result: Result) -> str:
    if _gles_vulkan_row(result):
        return "gles (Vulkan)"
    if opengl_sampler_pairs.direct(result):
        return "glsl (OpenGL fragment samplers)"
    own = result.feature.language
    if gles_vulkan_pairs.accepts(result):
        return f"{own} to {result.into} ({gles_vulkan_pairs.label(result)})"
    if opengl_pairs.applies(result):
        return f"{own} to {result.into} ({opengl_pairs.label(result)})"
    return f"{own} to {result.into}" if result.into and result.into != own else own


def _attempted(result: Result) -> bool:
    """Whether :func:`run` tries to execute ``result``: a row's result in a language the harness runs, or a cell's
    that :func:`runs_pair` allows or another probe stands in for."""
    own = result.feature.language
    if webgl_pairs.supports(own, result.into) or (own, result.into) in DIRECT_PAIRS:
        return True
    return runs(own) if result.into in ("", own) else _cell(result)


def unlowered(results: list[Result]) -> list[str]:
    """The translation matrix cells, as ``"<source> to <target>"``, with :func:`executable` results that cannot run
    here because an end's compiler or ``spirv-dis`` is not installed, as rust-gpu is only on the Rust leg.
    """
    return sorted(
        {
            _label(r)
            for r in results
            if r.into
            and r.into != r.feature.language
            and not webgl_pairs.supports(r.feature.language, r.into)
            and (r.feature.language, r.into) not in DIRECT_PAIRS
            and executable(r)
            and _attempted(r)
            and not opengl_pairs.applies(r)
            and not _can_lower(set(languages(r)))
        }
    )


def idle(results: list[Result], *, runtimes: str = "available") -> list[str]:
    """The languages, or translation matrix cells as ``"<source> to <target>"``, with :func:`executable` results that
    :func:`run` tries to execute and of which none ran.

    A runtime that rejects every native probe of a language, as one does for SPIR-V newer than it is told to accept,
    runs none of them, just as a missing runtime does. A cell that cannot run here (:func:`unlowered`) is not idle;
    the caller reports it on its own. Neither is one whose probes another language's stand in for: each of its
    translations may bind its buffers elsewhere and stay unrun, and the target's row shows a missing runtime.
    """
    # Neither device can establish that probes targeting the other ran.
    # An explicit ES-only replay still exercises the same direct row.
    if runtimes != "available":
        selected = runtimes.split(",")
        es = gles_compute.RUNTIME in selected
        vulkan = any(item.startswith("vulkan-") for item in selected)
        if es != vulkan:
            results = [
                r
                for r in results
                if r.feature.language != "gles"
                or r.into
                or _gles_vulkan_row(r) == vulkan
            ]
    # A WebGPU readback alone cannot establish that ordinary WGSL execution works for this row or cell.
    needs_naga = {
        _label(r)
        for r in results
        if r.feature.language == "wgsl"
        and executable(r)
        and not (_webgpu(r) or _mixed_wgsl(r) or vulkan_draws.accepts(r))
    }

    # A vertex capture, a fragment draw and a compute dispatch use different
    # pipelines. A result from one cannot prove that the others ran.
    def path(r):
        if wgsl_samples.accepts(r):
            return _label(r), "WebGPU fragment"
        return _label(r), r.feature.stage if vulkan_draws.accepts(r) else ""

    def ran_here(r):
        if wgsl_samples.accepts(r):
            return r.runtime == _WEBGPU
        return r.runtime and not (
            _label(r) in needs_naga and r.runtime.startswith(_WEBGPU)
        )

    ran = {path(r) for r in results if ran_here(r)}
    skipped = set(unlowered(results))
    tried = {
        path(r)
        for r in results
        if not r.reference
        and r.unrun != gles_vulkan_pairs.NOT_SELECTED
        and r.unrun != opengl_pairs.NOT_SELECTED
        and r.unrun != opengl_sampler_pairs.NOT_SELECTED
        and executable(r)
        and r.unrun != webgl_pairs.NOT_SELECTED
        and r.unrun != wgsl_samples.NOT_SELECTED
        and all(r.unrun != host.NOT_SELECTED for host in DIRECT_PAIRS.values())
        and _attempted(r)
        and r.unrun != vulkan_draws.NOT_SELECTED
    }
    return sorted({label for label, _ in tried - ran if label not in skipped})
