"""Value types shared by the feature lists, probes and report."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

# Runtime comparisons and driver links can both launch native compiler processes.
DEFAULT_WORKERS = 4

SCALARS = (
    "bool",
    "int",
    "uint",
    "float",
    "double",
    "int64",
    "uint64",
    "half",
    "int16",
    "uint16",
    "int8",
    "uint8",
    "int8x4_packed",
    "uint8x4_packed",
    "usize",
)
# Scalars a probe reads from and stores as 32-bit buffer elements: the 64-bit integers, the 16-bit and 8-bit scalars,
# the 32-bit words that pack four 8-bit integers (HLSL shader model 6.6), and Rust's pointer-sized unsigned integer,
# which rust-gpu's SPIR-V targets make 32 bits wide.
WIDE_INTEGERS = frozenset({"int64", "uint64"})
NARROW_SCALARS = frozenset({"half", "int16", "uint16"})
BYTES = frozenset({"int8", "uint8"})
PACKED_BYTES = frozenset({"int8x4_packed", "uint8x4_packed"})
POINTER_SIZED = frozenset({"usize"})
# Overload selection prefers a signature without these when a function has one.
OTHER_WIDTHS = frozenset({"double"}) | WIDE_INTEGERS | NARROW_SCALARS | BYTES
OUTCOMES = ("supported", "refused", "wrong", "untested")
LANGUAGES = (
    "cuda",
    "gles",
    "glsl",
    "hip",
    "hlsl",
    "metal",
    "mojo",
    "opencl",
    "rust",
    "slang",
    "spirv",
    "webgl",
    "wgsl",
)
DIRECTIONS = ("output", "input")
# The direction of a translation matrix result, which translates a native probe into another language (:mod:`.pairs`).
PAIR = "pair"
# How many hours old the published translation matrix may get before a push to main starts a run that measures it
# again: GitHub starts the nightly run hours late (:func:`.pairs.due`).
MATRIX_AGE_HOURS = 6
# The ray-tracing stages a probe can run in, each with the name HLSL's ``[shader(...)]`` attribute and slangc's
# ``-stage`` give it. A ray-tracing intrinsic is probed in a closest-hit shader, which allows most of them, unless only
# one other stage has it (DirectX Raytracing functional specification, "Intrinsics", and HLSL shader execution
# reordering).
RAYTRACING_STAGES = {
    "ray-generation": "raygeneration",
    "intersection": "intersection",
    "any-hit": "anyhit",
    "closest-hit": "closesthit",
    "miss": "miss",
    "callable": "callable",
}
_RAYTRACING_ONLY = {
    "AcceptHitAndEndSearch": "any-hit",
    "IgnoreHit": "any-hit",
    "ReportHit": "intersection",
    "ReportHitOptix": "intersection",
    "MaybeReorderThread": "ray-generation",
    "ReorderThread": "ray-generation",
    "dx::MaybeReorderThread": "ray-generation",
}


def raytracing_stage(name: str) -> str:
    """The ray-tracing stage that probes the intrinsic ``name``."""
    return _RAYTRACING_ONLY.get(name, "closest-hit")


def kept_folder(language: str, direction: str, name: str) -> str:
    """The folder, relative to ``run --keep DIR``, that holds the probe of feature ``name`` and its translations.

    A name with characters a file name cannot hold, as Rust's ``Float::abs``, has them replaced and a digest of the
    name appended, so two features never share a folder.
    """
    folder = re.sub(r"[^\w.-]+", "_", name, flags=re.ASCII)
    if folder != name:
        folder += "-" + hashlib.sha256(name.encode()).hexdigest()[:8]
    return f"{language}-{direction}/{folder}"


@dataclass(frozen=True)
class Type:
    """A value type: a scalar, a vector ``(n,)`` or a matrix ``(columns, rows)``, or an array of ``count`` of them.

    Any other kind of type, such as a sampler or an image, is carried as ``opaque`` with its upstream spelling. A
    probe can pass only the samplers, images and objects that :mod:`.objects` declares.
    """

    scalar: str
    shape: tuple[int, ...] = ()
    opaque: str = ""
    count: int = 0

    def __post_init__(self):
        if not self.opaque and self.scalar not in SCALARS:
            raise ValueError(f"unknown scalar type {self.scalar!r}")
        if len(self.shape) > 2 or any(not 2 <= n <= 4 for n in self.shape):
            raise ValueError(f"unsupported shape {self.shape!r}")
        if self.count < 0 or (self.count and self.opaque):
            raise ValueError(f"unsupported array of {self.count} {self.opaque!r}")

    @property
    def element(self) -> Type:
        """The type of one element of an array, or the type itself."""
        return Type(self.scalar, self.shape, self.opaque)

    @classmethod
    def other(cls, spelling: str) -> Type:
        return cls("", (), spelling)

    @property
    def components(self) -> int:
        count = 1
        for n in self.shape:
            count *= n
        return count

    def with_scalar(self, scalar: str) -> Type:
        return Type(scalar, self.shape)


VOID = Type.other("void")
# The opaque spelling of a C pointer to any memory, which CUDA's address space conversions return. A probe holds the
# result in a local of the language's generic pointer type.
GENERIC_POINTER = "void *"
# The instruction kinds an AMD scheduling group of MAX's ``schedule_group_barrier`` takes, and the mask a probe passes:
# every ALU instruction (max/gpu/sync/sync.mojo).
SCHEDULE_MASK = "AMDScheduleBarrierMask"
SCHEDULE_MASK_VALUE = f"{SCHEDULE_MASK}.ALL_ALU"
# The type of the binary function MAX's generic warp reductions apply (max/gpu/primitives/warp.mojo), which a Mojo
# probe defines as the sum of its two arguments.
REDUCE_CLOSURE = "_ReduceClosure"
# The OpenCL C enumerated types of the synchronization, atomic, event-profiling and enqueue functions, whose arguments
# are named constants, and the constant a probe passes. They are kept as ``uint`` types with the enumeration as
# ``opaque``.
OPENCL_ENUMERATIONS = {
    "cl_mem_fence_flags": "CLK_LOCAL_MEM_FENCE",
    "memory_scope": "memory_scope_work_group",
    "memory_order": "memory_order_relaxed",
    "clk_profiling_info": "CLK_PROFILING_COMMAND_EXEC_TIME",
    "kernel_enqueue_flags_t": "CLK_ENQUEUE_FLAGS_NO_WAIT",
}
OPENCL_EVENT_FUNCTIONS = frozenset(
    {"async_work_group_copy", "async_work_group_strided_copy", "wait_group_events"}
)
# Calls which must survive together in each pipe probe. Never reserve a packet without
# transferring it and committing the reservation at the same scope.
OPENCL_PIPE_FUNCTIONS = {
    name: (name,)
    for name in (
        "get_pipe_num_packets",
        "get_pipe_max_packets",
        "read_pipe",
        "write_pipe",
    )
}
for _prefix in ("", "work_group_", "sub_group_"):
    for _move in ("read_pipe", "write_pipe"):
        _reserve = f"{_prefix}reserve_{_move}"
        _commit = f"{_prefix}commit_{_move}"
        OPENCL_PIPE_FUNCTIONS[_reserve] = OPENCL_PIPE_FUNCTIONS[_commit] = (
            _reserve,
            "is_valid_reserve_id",
            _move,
            _commit,
        )
OPENCL_PIPE_FUNCTIONS["is_valid_reserve_id"] = OPENCL_PIPE_FUNCTIONS[
    "reserve_read_pipe"
]
OPENCL_POINTER_FUNCTIONS = frozenset(
    {"get_fence", "to_global", "to_local", "to_private", "prefetch"}
)
# A relaxed work-item fence has no effect. Exercise acquire and release ordering instead.
OPENCL_FENCE_ARGUMENTS = (
    "CLK_LOCAL_MEM_FENCE",
    "memory_order_acq_rel",
    "memory_scope_work_group",
)
# The C11 atomic types of OpenCL C (OpenCL C 3.0, section 6.15.12.6), by the type of the value each holds. They are
# kept as that type with the atomic type as ``opaque``; a probe passes the address of an element of an output buffer
# of the atomic type.
OPENCL_ATOMICS = {
    "atomic_int": "int",
    "atomic_uint": "uint",
    "atomic_long": "int64",
    "atomic_ulong": "uint64",
    "atomic_float": "float",
    "atomic_double": "double",
    "atomic_half": "half",
    "atomic_flag": "int",
}
# A constant string argument, such as the tag a C library ``nan`` takes; probes pass the empty string.
STRING = Type.other("string")
_COOP_VECTOR = re.compile(r"CoopVec<(\w+), ([2-4])>")
# The length a probe gives a cooperative vector whose length is a generic size.
COOP_VECTOR_LENGTH = 4
# The column count ``k`` that Slang's packed cooperative-vector multiplies take as a constant. For the unpacked 32-bit
# floats every probe passes, it must equal the input vector's length (hlsl.meta.slang, coopVecMatMulPacked).
COOP_COLUMNS = Type("int", opaque="CoopVecColumns")
# Slang's bindless functions take a handle to, or return, any descriptor type (``T : IOpaqueDescriptor``); probes use
# a read-only float buffer.
DESCRIPTOR = "StructuredBuffer<float>"
DESCRIPTOR_HANDLE = f"DescriptorHandle<{DESCRIPTOR}>"
# The constant a probe passes for each enumeration parameter of Slang's cooperative-vector and bindless functions: a
# vector's and a matrix's elements are the 32-bit floats every probe fills them with, in row-major order, a coherent
# load is coherent across the device, the scope coopVecLoadCoherent defaults to, and a descriptor binds by the regular
# binding model rather than through VK_EXT_mutable_descriptor_type (hlsl.meta.slang, BindlessDescriptorOptions).
SLANG_ENUMERATORS = {
    "CoopVecComponentType": "CoopVecComponentType.Float32",
    "CoopVecMatrixLayout": "CoopVecMatrixLayout.RowMajor",
    "MemoryScope": "MemoryScope.Device",
    "BindlessDescriptorOptions": "BindlessDescriptorOptions.None",
}


def coop_vector(scalar: str, length: int) -> Type:
    """Slang's cooperative vector of ``length`` ``scalar`` elements: an opaque type that keeps its element type and
    length as ``scalar`` and ``shape``, so a probe can fill one from the input buffers.
    """
    return Type(scalar, (length,), f"CoopVec<{scalar}, {length}>")


def slang_literal(kind: Type) -> str:
    """The constant a probe passes for a Slang enumeration or cooperative-vector column count ``kind``, or an empty
    string."""
    if kind == COOP_COLUMNS:
        return str(COOP_VECTOR_LENGTH)
    return SLANG_ENUMERATORS.get(kind.opaque, "")


def coop_element(opaque: str) -> Type | None:
    """The element type of the cooperative vector the opaque spelling ``opaque`` names, or ``None``."""
    match = _COOP_VECTOR.fullmatch(opaque)
    return Type(match.group(1)) if match else None


def descriptor_reading(opaque: str) -> tuple[Type, str] | None:
    """How a probe reads the probe descriptor, or a handle to it, that a call returns: through its first element."""
    return (
        (Type("float"), "{}[0]") if opaque in (DESCRIPTOR, DESCRIPTOR_HANDLE) else None
    )


# DXC's BuiltInTrianglePositions, the three object-space vertex positions of a hit triangle that
# TriangleObjectPositions returns (HLSL shader model 6.10), as the intrinsic table spells it.
TRIANGLE_POSITIONS = "triangle_positions"


def struct_reading(opaque: str) -> tuple[Type, str] | None:
    """How a probe reads a built-in struct that a call returns: through its first member."""
    return (Type("float", (3,)), "{}.p0") if opaque == TRIANGLE_POSITIONS else None


_TUPLE = re.compile(r"Tuple<(\w+)((?:, \1)*)>")


def tuple_of(scalar: str, length: int) -> Type:
    """Slang's tuple of ``length`` ``scalar`` elements: an opaque type that keeps its element type as ``scalar``, so a
    probe can fill one from the input buffers."""
    return Type(scalar, (), "Tuple<" + ", ".join([scalar] * length) + ">")


def tuple_element(opaque: str) -> tuple[Type, int] | None:
    """The element type and length of the tuple the opaque spelling ``opaque`` names, or ``None``."""
    match = _TUPLE.fullmatch(opaque)
    if match is None or match.group(1) not in SCALARS:
        return None
    return Type(match.group(1)), match.group(2).count(",") + 1


@dataclass(frozen=True)
class Param:
    """A parameter; ``direction`` is ``in``, ``out``, ``inout`` (an atomic or read-modify-write operand),
    ``atomic``, an atomic value whose method the probe calls, made of the output buffer's element, ``const``, an
    argument the language requires to be a constant expression, ``address``, a pointer to a local value that the
    function reads and may write, ``elements``, a pointer to the first element of a local array of the type's
    ``count`` elements, which the function reads or writes, ``pointer``, a pointer to device memory, which the probe
    declares as a uniform, ``word reference``, a CrossGL buffer reference to a four-byte aligned integer,
    ``workgroup``, a variable the compute workgroup shares, ``workgroup address`` and
    ``constant address``, a pointer to such a variable or to one in constant memory, ``buffer``, a runtime-sized
    array, for which the probe passes its input buffer of the parameter's type, ``slice output``, the leading
    elements of the output buffer, written once by invocation zero, ``condition``, a constant the
    compiler checks, for which the probe passes true, or ``mutable``, a receiver the method changes in place, which
    the probe stores after the call. A subgroup operation takes a fixed ``cluster`` size and a uniform rotation
    ``delta``. A ``first lane`` operand selects the lane at index zero.
    """

    type: Type
    direction: str = "in"


# The parameter directions of an atomic operation's operand, which a probe makes of the output buffer's element.
ATOMIC_OPERANDS = ("inout", "atomic")


@dataclass(frozen=True)
class Signature:
    result: Type
    params: tuple[Param, ...]

    @property
    def atomic(self) -> bool:
        """Whether a probe of it works on the output buffer's element in place."""
        return any(p.direction in ATOMIC_OPERANDS for p in self.params)

    @property
    def unsupported(self) -> str:
        """The first type no probe can express yet, or an empty string."""
        for kind in (self.result, *(p.type for p in self.params)):
            if kind.opaque and kind != VOID:
                return kind.opaque
        return ""


@dataclass(frozen=True)
class Feature:
    """One entry of a target language's feature list.

    ``name`` is the upstream spelling and ``group`` the upstream section it comes from. ``signature`` is the overload
    the probe uses and ``crossgl`` the CrossGL spelling of the same operation, empty when CrossGL has none; ``note``
    then says why. ``stage`` is the shader stage the probe must run in. ``spelling`` is how the native probe calls
    the feature when that differs from ``name``, as for WGSL's ``bitcast<u32>``. ``counterpart`` is the overload the
    CrossGL probe calls when CrossGL's operation takes other arguments than the feature, as a WGSL texture function
    does: it takes a texture and a sampler where CrossGL takes one GLSL sampler. ``target`` is the compiler target
    probes are checked for when it is not the language's usual one, as ``hlsl`` for a Slang function that SPIR-V
    lacks or ``vulkan`` for a GLSL function that only GLSL for Vulkan has. ``extension`` is the language extension a
    probe in the feature's own language enables to call it, as ``GL_KHR_shader_subgroup_ballot`` for GLSL's
    ``subgroupBallot``, or the module or function a Mojo probe imports, as ``max.gpu.primitives.warp``.
    """

    language: str
    category: str
    name: str
    signature: Signature | None
    group: str = ""
    crossgl: str = ""
    stage: str = "compute"
    note: str = ""
    spelling: str = ""
    counterpart: Signature | None = None
    target: str = ""
    extension: str = ""

    @property
    def key(self) -> str:
        return f"{self.language}/{self.category}/{self.name}"


@dataclass(frozen=True)
class DirectCompute:
    """Native template and optional second launch prepared with a translation."""

    feature: Feature
    source: str
    companion: tuple[str, str] = ()
    error: str = ""
    # Canonical target access schedules for the original and companion.
    # These templates are never substituted for the translated programs.
    target_templates: tuple[str, str] = ()
    # Original GLSL, never substituted for the exact SPIR-V that ran.
    glsl_source: str = field(default="", kw_only=True, repr=False)


@dataclass
class Result:
    feature: Feature
    direction: str
    outcome: str
    detail: str = ""
    validator: str = ""
    # The semantic feature id (:mod:`.semantic`), filled in for the output direction; empty when there is none.
    semantic: str = ""
    # ``"spirv"`` when an output result is not supported but CrossTL translates the CrossGL probe to valid SPIR-V with
    # the same semantic id, so the CrossGL IR row (:mod:`.ir`) counts the feature as expressible; empty otherwise.
    expressed: str = ""
    # WebGL offsets and derivatives need varying arguments. ES memory fences also need an exchange.
    # Like sources this is transient execution input, never part of the report.
    companion_sources: tuple[str, str] = field(
        default=(), kw_only=True, compare=False, repr=False
    )
    # The original ES fragments write constants. Keep their separately
    # translated color projections alongside the original pair for execution only.
    projected_colors: tuple[str, str] = field(
        default=(), kw_only=True, compare=False, repr=False
    )
    # The native probe and the translation the validator accepted, which :mod:`.execution` runs; empty otherwise.
    sources: tuple[str, str] = field(default=(), compare=False, repr=False)
    # Keep references to the precise Metal vertex pair accepted by both compiler
    # checks. A replay with different sources or a different entry cannot reuse it.
    metal_draw: tuple[Feature, str, tuple[str, str]] | None = field(
        default=None, kw_only=True, compare=False, repr=False
    )
    # For invisible mesh probes, keep the separately translated visible
    # triangle alongside the original pair, under the same feature key.
    visible_mesh: tuple[str, str] = field(
        default=(), kw_only=True, compare=False, repr=False
    )
    # The runtime :mod:`.execution` ran both on, when it did.
    runtime: str = ""
    # A verified native run where the compiler listing proved the translation
    # unsafe before dispatch. It cannot contribute a paired execution.
    withheld: str = field(default="", kw_only=True)
    # The language a cell of the translation matrix (:mod:`.pairs`) translates the feature's native probe into; empty
    # for a row's result, whose translation is in the feature's own language.
    into: str = ""
    # The language of the first of ``sources`` when it is not the feature's own: a matrix cell whose source language no
    # runtime here runs is compared with the target's probe of the same construct (:func:`.execution.stands_in`).
    reference: str = ""
    # Why :mod:`.execution` did not run a supported compute probe on the runtime it selected, starting with
    # ``on <runtime>``; empty when the probe ran, or when no runtime was there to run it. For a probe :mod:`.linking`
    # links, why it did not link.
    unrun: str = ""
    # The OpenGL or OpenGL ES context :mod:`.linking` linked the native probe and the translation in, when it did.
    linked: str = ""
    # Runtime and status when the native probe ran but executing the translation failed.
    runtime_failures: dict[str, str] = field(default_factory=dict)
    # In matrix comparisons with a target-language reference, kernel-scope buffer parameters
    # follow the source's program-scope constant bindings. The reference keeps its own slots.
    storage_offset: int = 0
    # The independently translated UV-gradient draw complements the original storage probe.
    sampler_colors: tuple[str, str] = field(
        default=(), kw_only=True, compare=False, repr=False
    )
    # A failed matrix validation can outlive the exact shader the compiler rejected.
    rejected: dict[str, str] | None = field(default=None, repr=False)
    # A matrix translation must run with the compiler target of its output partner.
    partner_target: str = ""
    # The translated image view fixed by a host format or a typed surface
    # store. A stand-in may write the same bytes through a different view.
    storage_format: str = ""
    # A timeout keeps the gap in the score, but proves neither rejection nor recovery.
    validation_timeout: str = ""
    # WGSL normally passes Naga and Tint. Some extensions are exclusive to Naga.
    tint_checked: bool = field(default=False, kw_only=True)
    # Like sources, only available to the current measurement, never in a report.
    direct: DirectCompute | None = field(default=None, compare=False, repr=False)

    @property
    def rust_profile(self) -> str:
        if self.into == "rust":
            return self.partner_target
        return self.feature.target if self.feature.language == "rust" else ""

    def __post_init__(self):
        if self.outcome not in OUTCOMES:
            raise ValueError(f"unknown outcome {self.outcome!r}")


@dataclass
class Score:
    counts: dict[str, int] = field(default_factory=lambda: dict.fromkeys(OUTCOMES, 0))

    def add(self, outcome: str) -> None:
        self.counts[outcome] += 1

    @property
    def measured(self) -> int:
        return self.counts["supported"] + self.counts["refused"] + self.counts["wrong"]

    @property
    def percent(self) -> float | None:
        """``supported / (supported + refused + wrong)``; ``None`` when nothing was measured."""
        if not self.measured:
            return None
        return 100.0 * self.counts["supported"] / self.measured
