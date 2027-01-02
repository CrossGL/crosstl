"""Subgroup operations, whose probes run with more than one invocation.

A subgroup operation combines the values of the subgroup's active invocations (GL_KHR_shader_subgroup; SPIR-V 1.6,
section 3.42.24, "Non-Uniform Instructions"). Every other probe runs each invocation in a workgroup of its own, where
it is its subgroup's only active invocation, and a translation that returns the invocation's own value, a single-lane
stand-in, would compute what the native probe computes there. So the probe of a subgroup operation runs as one
workgroup of :data:`.execution.THREADS` invocations, and only the invocations whose index is not a multiple of
:data:`SKIPPED` make the call. Invocation 0 and every third one after it are then inactive, so an operation that
reads every lane, or lane 0, instead of the active ones computes something else too.

An operation that reads the value of a lane it names (a shuffle, a broadcast from a given lane, a quad swap or a
rotation) returns an undefined value when that lane is inactive (GL_KHR_shader_subgroup, ``subgroupShuffle()``), so
its probe keeps every invocation active, and so does the probe of an operation that every invocation of the subgroup
must call: OpenCL C's ``cl_khr_subgroups`` functions and its subgroup pipe reservations ("must be encountered by all
work items in a sub-group", OpenCL C 3.0, section 6.15.16). The GLSL, GLSL ES, WGSL, HLSL, Slang and SPIR-V barrier probes
publish one invocation's word to the whole group. Rust's synchronizing barriers also exchange values between invocations. Its
storage image write probe uses one to publish each texel to the group. Other barriers return no value to compare and
stay single-invocation probes.

A workgroup collective (CrossGL's ``workgroupAdd``, OpenCL C's ``work_group_reduce_add``, ...) combines the values of
every invocation of the workgroup, so its probe runs as the same one workgroup too, and every invocation makes the
call, as each of them must (OpenCL C 3.0, section 6.15.15).
"""

from __future__ import annotations

import re

from . import hlsl_waves, rust_images, spellings, workgroup_barrier
from .dialect import Dialect
from .model import VOID, Feature, Param, Signature, Type

# Every invocation whose index is a multiple of this one skips the call.
SKIPPED = 3
# The names of subgroup operations in each language, in lower case and without underscores: HLSL's and Slang's wave
# and quad intrinsics, CrossGL's, GLSL's and WGSL's subgroup and quad functions, GLSL's invocation votes, Metal's simd
# and quad functions (not its simdgroup matrices), Rust's and OpenCL C's subgroup functions, and SPIR-V's non-uniform
# instructions.
_OPERATION = re.compile(
    r"wave|quad|subgroup|simd(?!group)|allinvocations|anyinvocation|opgroupnonuniform"
)
# CUDA's and HIP's warp shuffles, votes, reductions and matches, and HIP's lane permutes, in lower case.
_WARP = re.compile(
    r"__(?:shfl|ballot|activemask|uni_sync|(?:all|any)(?:_sync)?$|reduce_\w+_sync|match_\w+_sync|hip_ds_\w*permute)"
)
# Workgroup reductions, scans, votes and broadcasts, in lower case and without underscores: CrossGL's and OpenCL C's.
_WORKGROUP = re.compile(
    r"workgroup(?:inclusive|exclusive)?(?:add|mul|min|max|and|or|xor)$|workgroup(?:all|any|broadcast)$"
    r"|workgroup(?:reduce|scaninclusive|scanexclusive)"
)
# Groups of operations that every invocation of the subgroup must call, by language.
_UNIFORM = {
    "opencl": frozenset({"cl_khr_subgroups", "pipe"}),
    # MAX's warp shuffles, votes and lane matches use a full participation mask.
    "mojo": frozenset({"warp"}),
}
# Those that read the value of a lane they name, in lower case and without underscores.
_NAMED_LANE = re.compile(
    r"shuffle|shfl|broadcast(?!first)|readlaneat|readacross|quadswap|quadbroadcast(?!first)|quadread|rotate|permute"
)


def _names(feature: Feature) -> list[str]:
    """The lower-case names of what ``feature``'s native and CrossGL probes call."""
    spelled = feature.crossgl or feature.spelling or feature.name
    names = spellings.named(spelled) if spellings.is_expression(spelled) else [spelled]
    return [name.lower() for name in (*names, feature.name)]


def _operation(name: str) -> bool:
    return bool(_WARP.match(name) or _OPERATION.match(name.replace("_", ""))) or (
        _workgroup(name)
    )


def _workgroup(name: str) -> bool:
    return bool(_WORKGROUP.match(name.replace("_", "")))


def _subgroup_query(feature: Feature) -> bool:
    return (feature.language == "hlsl" and feature in hlsl_waves.QUERIES) or (
        feature.language == "opencl"
        and feature.name.startswith("get_")
        and "sub_group" in feature.name
    )


_RUST_GROUP_BARRIERS = frozenset(
    {
        "all_memory_barrier_with_group_sync",
        "device_memory_barrier_with_group_sync",
        "workgroup_memory_barrier_with_group_sync",
    }
)
_HLSL_BARRIER = Feature(
    "hlsl",
    "function",
    workgroup_barrier.FLAGGED,
    Signature(VOID, (Param(Type("uint"), "const"),) * 2),
    group="intrinsics",
    crossgl=workgroup_barrier.FLAGGED,
)


def rust_group_barrier(feature: Feature) -> bool:
    """Whether both probes exchange values through a Rust workgroup barrier."""
    return (
        feature.language == "rust"
        and feature.name in _RUST_GROUP_BARRIERS
        and feature.stage == "compute"
        and feature.signature == Signature(VOID, ())
        and feature.counterpart is None
    )


def glsl_collective(feature: Feature) -> bool:
    """The two argument-free GLSL and GLSL ES calls whose probes consume a live input word."""
    return (
        feature.language in {"glsl", "gles"}
        and feature.category == "function"
        and feature.stage == "compute"
        and not feature.spelling
        and not feature.target
        and feature.crossgl in ("", feature.name)
        and feature.counterpart is None
        and (
            (feature.name == "barrier" and feature.signature == Signature(VOID, ()))
            or (
                feature.name == "subgroupElect"
                and feature.signature == Signature(Type("bool"), ())
            )
        )
    )


def checked_group_barrier(feature: Feature) -> bool:
    """The workgroup barriers with a checked native word exchange."""
    if feature.name == workgroup_barrier.FLAGGED:
        return feature == _HLSL_BARRIER
    if feature.language in ("hlsl", "slang"):
        supported = (
            feature.name in workgroup_barrier.HLSL_BARRIERS
            and feature.crossgl == workgroup_barrier.HLSL_BARRIERS[feature.name]
            and not feature.spelling
            and (feature.language != "hlsl" or feature.group == "intrinsics")
        )
    else:
        supported = (
            feature.language,
            feature.name,
            feature.crossgl,
            feature.spelling,
        ) in {
            ("wgsl", "workgroupBarrier", "barrier", ""),
            ("wgsl", "storageBarrier", "memoryBarrierBuffer", ""),
            ("spirv", "OpControlBarrier", "barrier", "barrier"),
        }
    return (
        supported
        and (feature.language != "spirv" or feature.group == "core-barrier")
        and feature.category == "function"
        and feature.signature == Signature(VOID, ())
        and feature.stage == "compute"
        and not feature.target
        and not feature.extension
        and feature.counterpart is None
    )


def collective_kernel(
    feature: Feature, dialect: Dialect, count: int, baseline: bool
) -> tuple[str, tuple[str, ...]]:
    """Keep both bindings observable even when the collective has no arguments."""
    declarations = []
    name = feature.crossgl if dialect.language == "crossgl" else feature.name
    # SM 6.8: UAV_MEMORY | GROUP_SHARED_MEMORY, GROUP_SCOPE | GROUP_SYNC.
    # GROUP_SYNC alone leaves the memory scope local to the invocation.
    flags = ["3u", "3u"] if feature.name == workgroup_barrier.FLAGGED else []
    call = dialect.call(name or feature.name, flags)
    if feature.name == "barrier" or checked_group_barrier(feature):
        word, key = Type("uint"), "uin"
        # Publish in the memory class ordered by this operation. Keep the
        # storage word separate from every invocation's result slot.
        storage = feature.name in workgroup_barrier.STORAGE
        both = feature.name in workgroup_barrier.BOTH
        cell = f"outp[{count}u]" if storage else "tile"
        if both or not storage:
            declarations.append(dialect.workgroup(word, "tile"))
        # Input words lie in 0..15. Tag each one with its lane and let a single
        # nonzero invocation publish its word to the entire workgroup.
        body = [
            dialect.declare(word, "value", f"{dialect.read(key, 0)} + i * 16u"),
            f"if (i == {count // 2}u) {{",
            f"    {cell} = value ^ {2 if both else 1}u;",
        ]
        if both:
            body.append("    tile = value ^ 1u;")
        body.append("}")
        if baseline:
            # Keep the packing arithmetic in the baseline, without reading
            # any word from another invocation.
            packed = " ^ (uin[0u] << 16u)" if both else ""
            body.append(f"outp[i] = value{packed} ^ 1u;")
        else:
            read = f"tile ^ ({cell} << 16u)" if both else cell
            body.extend([dialect.statement(call), f"outp[i] = {read} ^ value;"])
    else:
        word, key = Type("int"), "iin"
        body = [f"int value = {dialect.read(key, 0)};"]
        if baseline:
            body.append("outp[i] = value + 1;")
        else:
            body.extend(
                [f"bool elected = {call};", "outp[i] = value + (elected ? 1 : 0);"]
            )
        body = dialect.active(body, SKIPPED)
    source = dialect.kernel(
        [(dialect.type(word), name) for name in (key, "outp")],
        body,
        lanes=count,
        declarations=declarations,
        prelude=dialect.enable(feature.extension) if feature.extension else [],
    )
    return source, (word.scalar, f"-> {word!r}")


def cooperative(feature: Feature) -> bool:
    """Whether ``feature`` runs as one workgroup to exchange values between invocations."""
    if (
        glsl_collective(feature)
        or checked_group_barrier(feature)
        or rust_group_barrier(feature)
        or rust_images.storage_write(feature)
    ):
        return True
    signature = feature.signature
    if feature.stage != "compute" or signature is None or signature.result == VOID:
        return False
    return _subgroup_query(feature) or any(_operation(name) for name in _names(feature))


def divergent(feature: Feature) -> bool:
    """Whether the probe of the subgroup operation ``feature`` leaves the invocations :data:`SKIPPED` names inactive."""
    if (
        (feature.name == "barrier" and glsl_collective(feature))
        or checked_group_barrier(feature)
        or rust_group_barrier(feature)
        or rust_images.storage_write(feature)
        or _subgroup_query(feature)
        or feature.group in _UNIFORM.get(feature.language, ())
    ):
        return False
    if any(_workgroup(name) for name in _names(feature)):
        return False
    return cooperative(feature) and not any(
        _NAMED_LANE.search(name.replace("_", "")) for name in _names(feature)
    )
