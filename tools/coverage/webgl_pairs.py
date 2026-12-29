"""Exact scalar comparisons between Chromium WebGL 2 and desktop or ES llvmpipe."""

from __future__ import annotations

from dataclasses import replace

from . import webgl
from .model import PAIR

DEVICES = {"gles": "opengles-llvmpipe", "glsl": "opengl-llvmpipe"}
NOT_SELECTED = "WebGL 2 and the translated GL context were not both selected"


def supports(source, target):
    return source == "webgl" and target in DEVICES


def scalar_name(category, name):
    return category in webgl._SCALARS and name in webgl.scalar_results(category)


def _scalar(feature):
    return (
        feature.stage == "compute"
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
        and scalar_name(feature.category, feature.name)
    )


def matches(feature, partner):
    # The language-independent compute constructs become fragments only
    # when the source is WebGL 2. No alternate compiler targets here.
    return (
        supports(feature.language, partner.language)
        and feature.name == partner.name
        and feature.category == partner.category
        and _scalar(feature)
        and _scalar(partner)
    )


def accepts(row):
    return (
        row.direction == PAIR
        and supports(row.feature.language, row.into)
        and _scalar(row.feature)
        and not (row.reference or row.partner_target)
        and len(row.sources) == 2
        and webgl._uniform_inputs(row) in (["iin"], ["fin"], ["fin", "iin"])
    )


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
