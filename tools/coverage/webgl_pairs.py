"""Exact graphics comparisons between Chromium WebGL 2 and desktop or ES llvmpipe."""

from __future__ import annotations

from dataclasses import replace

from . import (
    webgl,
    webgl_math,
    webgl_textures,
    webgl_uniforms,
    webgl_vectors,
)
from .model import PAIR

DEVICES = {"gles": "opengles-llvmpipe", "glsl": "opengl-llvmpipe"}
NOT_SELECTED = "WebGL 2 and the translated GL context were not both selected"


def supports(source, target):
    return source == "webgl" and target in DEVICES


# The GL catalog selects different signatures for these five functions.
_DIFFERENT_OVERLOAD = {"clamp", "mix", "min", "max", "matrixCompMult"}


# These fragments already store an observable result, without a color projection.
FRAGMENTS = {
    "fragment": "stage",
    "fragment-coordinate": "graphics",
    "front-facing": "graphics",
    "flat-interpolation": "graphics",
    "centroid-interpolation": "graphics",
    "view-index": "graphics",
    "point-coordinate": "graphics",
    "fragment-depth": "graphics",
    "multiple-render-targets": "graphics",
    "discard": "control-flow",
}


VERTICES = {
    "vertex": "stage",
    "vertex-index": "graphics",
    "instance-index": "graphics",
    "point-size": "graphics",
    "invariant-position": "graphics",
}
ORIGINALS = {**FRAGMENTS, **VERTICES}


def measured_name(category, name):
    if name in ORIGINALS:
        return ORIGINALS[name] == category
    if webgl_textures.named(category, name):
        return True
    if category == "resource":
        return name in webgl_uniforms.NAMES
    if category == "function":
        return name in webgl_vectors.cases() and name not in _DIFFERENT_OVERLOAD
    return category in webgl._SCALARS and name in webgl.scalar_results(category)


def _construct(feature):
    stage = "compute"
    if feature.name in ORIGINALS:
        stage = "vertex" if feature.name in VERTICES else "fragment"
    return (
        feature.stage == stage
        and feature.category != "function"
        and not any(
            (
                feature.signature,
                feature.counterpart,
                feature.extension,
                feature.spelling,
                feature.crossgl,
                feature.target,
            )
        )
        and measured_name(feature.category, feature.name)
    )


def _function(feature, stage):
    return (
        feature.stage == stage
        and feature.category == "function"
        and feature.crossgl == feature.name
        and not (feature.target or feature.extension or feature.spelling)
        and measured_name(feature.category, feature.name)
        and (
            bool(webgl_vectors.projection(feature))
            or webgl_textures.exact_function(feature)
        )
    )


def companion_kind(feature):
    if feature.name in webgl_vectors.DERIVATIVES:
        return "gradient"
    if feature.name in webgl_textures.NAMES and feature.name.endswith("Offset"):
        return "offset"
    return ""


def valid_companion(feature, original, companion):
    """Only the argument under test may change in the second native source."""
    kind = companion_kind(feature)
    if kind == "gradient":
        before = f"{feature.name}(a0)"
        after = f"{feature.name}({webgl_vectors.gradient('a0')})"
    elif kind == "offset":
        before, after = "ivec2(0, 0)", "ivec2(1, -1)"
    else:
        return False
    return original.count(before) == 1 and companion == original.replace(before, after)


def matches(feature, partner):
    target_stage = (
        "fragment"
        if feature.name in webgl_vectors.DERIVATIVES
        or feature.name in {
            "texture",
            "textureProj",
            "textureOffset",
            "textureProjOffset",
        }
        else "compute"
    )
    # The language-independent compute constructs become fragments only
    # when the source is WebGL 2. No alternate compiler targets here.
    return (
        supports(feature.language, partner.language)
        and feature.name == partner.name
        and feature.category == partner.category
        and (
            (_construct(feature) and _construct(partner))
            or (
                _function(feature, "fragment")
                and _function(partner, target_stage)
                and feature.signature == partner.signature
            )
        )
    )


def accepts(row):
    if (
        row.direction != PAIR
        or not supports(row.feature.language, row.into)
        or row.reference
        or row.partner_target
        or len(row.sources) != 2
    ):
        return False
    if companion_kind(row.feature):
        if (
            len(row.companion_sources) != 2
            or not row.companion_sources[1]
            or not valid_companion(
                row.feature, row.sources[0], row.companion_sources[0]
            )
        ):
            return False
    elif row.companion_sources:
        return False
    if row.feature.name in {
        "invariant-position",
        "centroid-interpolation",
        "view-index",
    }:
        from .webgl_pair_draw import profiles

        return _construct(row.feature) and profiles(row)
    if row.feature.name in ORIGINALS:
        return _construct(row.feature) and all(row.sources)
    names = webgl._uniform_inputs(row)
    if webgl_textures.named(row.feature.category, row.feature.name):
        return (
            _construct(row.feature) or _function(row.feature, "fragment")
        ) and names == [webgl_textures.input_name(row.feature.name)]
    if _function(row.feature, "fragment"):
        return names == [webgl._function_input(row.feature)]
    if row.feature.category == "resource":
        return (
            _construct(row.feature)
            and names == webgl_uniforms.inputs(row.feature.name)
            and "layout(std140) uniform Params {" in row.sources[0]
        )
    return _construct(row.feature) and names in (["iin"], ["fin"], ["fin", "iin"])


def device(target):
    return webgl.RUNTIME + "-to-" + DEVICES[target]


def selected(target, runtimes):
    return (
        "available" in runtimes
        or device(target) in runtimes
        or {webgl.RUNTIME, DEVICES[target]}.issubset(runtimes)
    )


def _translations(items, root):
    from . import linking

    for target, name in DEVICES.items():
        jobs = [
            {
                "id": index,
                "webgl_pair": row.sources[1],
                "feature": row.feature.name,
                "original": (
                    row.sources[0] if row.feature.name in webgl_math.NAMES else None
                ),
                "names": webgl._uniform_inputs(row),
                "samples": webgl._samples(row.feature),
            }
            for index, row in items
            if row.into == target
        ]
        if jobs:
            records, identity = linking._link_chunk(
                linking.CONTEXTS[target][0], jobs, root / target
            )
            if identity == name:
                yield from records.items()


def _draws(items, root):
    """Batch identical native requests together. Every translation draws separately."""
    ordered = sorted(items, key=lambda item: item[1].feature.name)
    for start in range(0, len(ordered), 48):
        batch = ordered[start : start + 48]
        native = [(i, replace(r, sources=(r.sources[0],))) for i, r in batch]
        browser, replies, error = webgl.read_batch(native)
        if not browser:
            for index, row in batch:
                yield index, replace(row, unrun=f"on {webgl.RUNTIME}, {error}")
            continue
        translated = dict(_translations(batch, root / str(start)))
        for (index, row), reply in zip(batch, replies):
            other = translated.get(index, {"unrun": "no translated GL readback"})
            if not isinstance(reply, list) or len(reply) != 1:
                yield index, replace(
                    row, unrun=f"on {webgl.RUNTIME}, incomplete native readback"
                )
                continue
            if not other.get("version"):
                reason = other.get("unrun") or "no translated GL version"
                yield index, replace(row, unrun=f"on {DEVICES[row.into]}, {reason}")
                continue
            projection = (
                f"Unmodified {row.feature.stage} readback."
                if row.feature.name in ORIGINALS
                else "Projected color readback."
            )
            kind = companion_kind(row.feature)
            if kind == "gradient":
                plane = "uniform" if row.companion_sources else "varying"
                projection = f"Projected {plane} derivative readback."
            elif kind == "offset":
                offset = "(0, 0)" if row.companion_sources else "(1, -1)"
                projection = f"Projected color readback at offset {offset}."
            identity = (
                f"{projection} {browser} " f"{DEVICES[row.into]} {other['version']}."
            )
            yield index, webgl._judge(
                row, identity, [reply[0], other], device=device(row.into)
            )


def run(items, root):
    """Where a companion is required, both comparisons must pass."""
    originals = {}
    for index, result in _draws(items, root / "original"):
        if (
            not result.companion_sources
            or not result.runtime
            or result.outcome != "supported"
        ):
            yield index, result
        else:
            originals[index] = result
    companions = [
        (
            index,
            replace(
                row,
                sources=row.companion_sources,
                companion_sources=(),
                runtime="",
                detail="",
            ),
        )
        for index, row in originals.items()
    ]
    for index, result in _draws(companions, root / "companion"):
        first = originals[index]
        detail = result.detail
        if result.runtime and result.outcome == "supported":
            detail = f"{first.detail}\n{detail}"
        yield index, replace(
            result,
            sources=first.sources,
            companion_sources=first.companion_sources,
            detail=detail,
        )
