"""Exact fragment comparisons between Chromium WebGL 2 and desktop or ES llvmpipe."""

from __future__ import annotations

from dataclasses import replace

from . import webgl, webgl_math, webgl_textures, webgl_uniforms, webgl_vectors
from .model import PAIR

DEVICES = {"gles": "opengles-llvmpipe", "glsl": "opengl-llvmpipe"}
NOT_SELECTED = "WebGL 2 and the translated GL context were not both selected"


def supports(source, target):
    return source == "webgl" and target in DEVICES


# The GL catalog selects different signatures for these five functions.
# Derivatives need spatial variation, not the constant-input scalar draw.
_DIFFERENT_OVERLOAD = {"clamp", "mix", "min", "max", "matrixCompMult"}
_DERIVATIVES = {"dFdx", "dFdy", "fwidth"}


def measured_name(category, name):
    if webgl_textures.named(category, name):
        # Offset probes have different literal arguments in their direct rows.
        return not name.endswith("Offset")
    if category == "resource":
        return name in webgl_uniforms.NAMES
    if category == "function":
        return (
            name in webgl_vectors.cases()
            and name not in webgl_math.NAMES
            and name not in _DIFFERENT_OVERLOAD
            and name not in _DERIVATIVES
        )
    return category in webgl._SCALARS and name in webgl.scalar_results(category)


def _scalar(feature):
    return (
        feature.stage == "compute"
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


def matches(feature, partner):
    target_stage = (
        "fragment" if feature.name in {"texture", "textureProj"} else "compute"
    )
    # The language-independent compute constructs become fragments only
    # when the source is WebGL 2. No alternate compiler targets here.
    return (
        supports(feature.language, partner.language)
        and feature.name == partner.name
        and feature.category == partner.category
        and (
            (_scalar(feature) and _scalar(partner))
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
    names = webgl._uniform_inputs(row)
    if webgl_textures.named(row.feature.category, row.feature.name):
        return (
            _scalar(row.feature) or _function(row.feature, "fragment")
        ) and names == [webgl_textures.input_name(row.feature.name)]
    if _function(row.feature, "fragment"):
        return names == [webgl._function_input(row.feature)]
    if row.feature.category == "resource":
        return (
            _scalar(row.feature)
            and names == webgl_uniforms.inputs(row.feature.name)
            and "layout(std140) uniform Params {" in row.sources[0]
        )
    return _scalar(row.feature) and names in (["iin"], ["fin"], ["fin", "iin"])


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


def run(items, root):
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
            identity = (
                f"Projected color readback. {browser} "
                f"{DEVICES[row.into]} {other['version']}."
            )
            yield index, webgl._judge(
                row, identity, [reply[0], other], device=device(row.into)
            )
