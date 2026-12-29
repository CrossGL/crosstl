"""Require an unchanged single-lane probe and a freshly ported 4 by 2 group."""

from __future__ import annotations

from dataclasses import replace

from .model import Feature

_GROUPS = {
    "local-invocation-id": "LocalInvocationId",
    "local-invocation-index": "LocalInvocationIndex",
    "workgroup-id": "WorkgroupId",
    "workgroup-size": "WorkgroupSize",
    "num-workgroups": "NumWorkgroups",
}
NAMES = {
    name + suffix: prefix + "BuiltIn." + group
    for name, group in _GROUPS.items()
    for suffix, prefix in (("", ""), ("-in-helper", "OpFunctionCall "))
}
# Eight groups cover 32 by 2 disjoint words. Only the native launch and
# address change. The translated shaders must compute these addresses too.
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


def _known(feature):
    return feature.name in NAMES and feature == Feature(
        feature.language, "compute", feature.name, None, group=NAMES[feature.name]
    )


def matches(feature, partner):
    return _known(feature) and partner == replace(feature, language=partner.language)


def accepts(row):
    from . import probes
    from .execution import THREADS

    if THREADS != 64 or not _known(row.feature):
        return False
    try:
        template = probes.build(row.feature, row.feature.language)
    except probes.ProbeError:
        return False
    return row.sources[0] == template.source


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


def _companion(row):
    from . import probes, runner, validators

    feature, target = row.feature, row.into
    language = feature.language
    probe = probes.build(feature, language)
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
        return None, "missing native workgroup or address"
    native = probe.source.replace(*size).replace(*index)
    if not validators.available(language) or not validators.available(target):
        return None, "missing workgroup compiler"
    reference = runner._validated(language, native, "compute", probe.entry)
    if not reference.accepted:
        return None, f"native compiler: {reference.log}"
    try:
        shader = runner.translate(
            native,
            probe.suffix,
            runner.OUTPUT_BACKENDS[target],
            runner.INPUT_BACKENDS[language],
            **runner.probe_options(feature),
        )
    except (runner.Refused, runner.Broken) as error:
        return None, str(error)
    translated = runner._validated(target, shader, "compute")
    if not translated.accepted:
        return None, f"target compiler: {translated.log}"
    return replace(row, sources=(native, shader)), ""


def run(items, root, launch):
    """Direct pairs are always re-executed. Preserve the original probes on replay."""
    wide = []
    original = {}
    for index, row in launch(items, root):
        if (
            row.feature.name not in NAMES
            or not row.runtime
            or row.outcome != "supported"
        ):
            yield index, row
            continue
        companion, error = _companion(replace(row, runtime=""))
        if companion is None:
            reason = f"on {row.runtime}, cannot verify 4 by 2 group: {error[:350]}"
            yield index, replace(row, runtime="", unrun=reason)
        else:
            original[index] = row.sources
            wide.append((index, companion))
    if wide:
        for index, row in launch(wide, root / "wide", wide=True):
            if row.unrun:
                row = replace(row, unrun=row.unrun + "\n4 by 2 workgroup.")
            elif row.outcome == "wrong":
                row = replace(row, detail=row.detail + "\n4 by 2 workgroup.")
            yield index, replace(row, sources=original[index])
