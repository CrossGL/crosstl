"""Require both the original single-invocation probe and a freshly ported workgroup."""

from __future__ import annotations

from dataclasses import replace

from . import gles_opencl_shared as exchanges

_GROUPS = {
    "local-invocation-id": "LocalInvocationId",
    "local-invocation-index": "LocalInvocationIndex",
    "workgroup-id": "WorkgroupId",
    "workgroup-size": "WorkgroupSize",
    "num-workgroups": "NumWorkgroups",
}
BUILTINS = {
    name + suffix: prefix + "BuiltIn." + group
    for name, group in _GROUPS.items()
    for suffix, prefix in (("", ""), ("-in-helper", "OpFunctionCall "))
}
NAMES = BUILTINS | {"swizzle": "OpVectorShuffle"}

# Eight groups cover 32 by 2 disjoint words. The translated shaders
# must compute the native addresses too.
GRID = ((32, 2, 1), (4, 2, 1))
ES_GROUPS = 8
ES_INDEX = "uint i = gl_GlobalInvocationID.x + 32u * gl_GlobalInvocationID.y;"
ES_TRANSLATED_INDEX = (
    "uint i = (uint(gl_GlobalInvocationID.x) + (32u * uint(gl_GlobalInvocationID.y)));"
)
CL_TRANSLATED_INDEX = (
    "    uint i = (((uint)(get_global_id(0))) + (32u * ((uint)(get_global_id(1)))));\n"
)
CL_PROFILE = (
    "reqd_work_group_size(1, 1, 1)",
    "reqd_work_group_size(4, 2, 1)",
)


def es_size(source, wide):
    from .gles_compute import _SIZE

    x, y = (4, 2) if wide else (1, 1)
    size = f"layout(local_size_x = {x}, local_size_y = {y}, local_size_z = 1) in;"
    # Some generated helpers require a duplicate declaration before main.
    # Reject conflicting declarations and other size expressions.
    return size in source and not _SIZE.search(source.replace(size, ""))


def samples(name, wide):
    import numpy as np

    lane = np.arange(64, dtype=np.int32)
    if name == "swizzle":
        # The original selects constants 3 and 1. In the second program
        # every component holds the lane plus 64 times its component index.
        # Weighting y by four distinguishes all 16 ordered component pairs.
        values = lane.astype(np.float32)
        expected = 5 * values + 448 if wide else np.full_like(values, 4)
        return values, expected.view(np.uint32)
    x, y = lane % 32, lane // 32
    delta = {
        "local-invocation-id": x % 4 if wide else 0,
        "local-invocation-index": 4 * y + x % 4 if wide else 0,
        "workgroup-id": x // 4 if wide else lane,
        "workgroup-size": 4 if wide else 1,
        "num-workgroups": 8 if wide else 64,
    }[name.removesuffix("-in-helper")]
    # Every address gets a distinct, exactly representable dyadic input.
    values = ((lane * 29) % 127 - 63).astype(np.float32) * 0.125
    return values, (values + np.asarray(delta, np.float32)).view(np.uint32)


def grid(name, wide):
    if not wide:
        return None
    return ((64,), (2,)) if name in exchanges.GROUPS else GRID


def larger_group(probe, language, *, swizzle=False):
    if language == "gles":
        size = (
            "local_size_x = 1, local_size_y = 1",
            "local_size_x = 4, local_size_y = 2",
        )
        index = ("uint i = gl_GlobalInvocationID.x;", ES_INDEX)
    else:
        size = CL_PROFILE
        index = (
            "uint i = get_global_id(0);",
            "uint i = (uint)get_global_id(0) + 32u * (uint)get_global_id(1);",
        )
    if probe.source.count(size[0]) != 1 or probe.source.count(index[0]) != 1:
        return ""
    native = probe.source.replace(*size).replace(*index)
    if not swizzle:
        return native
    suffix = "f" if language == "opencl" else ""
    # Keep both nested selections. With component spacing 64, even a
    # different lane cannot accidentally yield the right component pair.
    constants = ", ".join(f"{x}.0{suffix}" for x in (1, 2, 3))
    inputs = ", ".join(f"fin[i] + {x}.0{suffix}" for x in (64, 128, 192))
    select = "v.wzyx.x + v.xy.y"
    if native.count(constants) != 1 or native.count(select) != 1:
        return ""
    return native.replace(constants, inputs).replace(
        select, f"v.wzyx.x + 4.0{suffix} * v.xy.y"
    )


def _companion(row):
    prepared = row.direct
    if not prepared or not prepared.companion:
        return None, (
            prepared.error if prepared and prepared.error else "missing companion"
        )
    return replace(row, sources=prepared.companion), ""


def run(items, root, launch):
    """Direct pairs are always re-executed. Preserve the original probes on replay."""
    wide = []
    original = {}
    labels = {}
    for index, row in launch(items, root):
        if (
            (row.feature.name not in NAMES and row.feature.name not in exchanges.GROUPS)
            or not row.runtime
            or row.outcome != "supported"
        ):
            yield index, row
            continue
        label = (
            "two-lane exchange"
            if row.feature.name in exchanges.GROUPS
            else "4 by 2 workgroup"
        )
        companion, error = _companion(replace(row, runtime=""))
        if companion is None:
            reason = f"on {row.runtime}, cannot verify {label}: {error[:350]}"
            yield index, replace(row, runtime="", unrun=reason)
        else:
            original[index] = row.sources
            labels[index] = label
            wide.append((index, companion))
    if wide:
        for index, row in launch(wide, root / "wide", wide=True):
            if row.unrun:
                row = replace(row, unrun=row.unrun + f"\n{labels[index]}.")
            elif row.outcome == "wrong":
                row = replace(row, detail=row.detail + f"\n{labels[index]}.")
            yield index, replace(row, sources=original[index])
