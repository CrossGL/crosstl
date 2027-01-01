"""Run ESSL 320 graphics probes on Mesa and the unchanged ESSL 300 translations on ANGLE."""

from __future__ import annotations

from dataclasses import replace

from . import webgl, webgl_es_functions, webgl_pairs
from .model import PAIR

DEVICES = (webgl_pairs.DEVICES["gles"], webgl.RUNTIME)
RUNTIME = "-to-".join(DEVICES)
NOT_SELECTED = "OpenGL ES and the translated WebGL 2 context were not both selected"

FRAGMENTS = frozenset(
    {
        "centroid-interpolation",
        "discard",
        "flat-interpolation",
        "fragment",
        "fragment-coordinate",
        "fragment-depth",
        "front-facing",
        "multiple-render-targets",
        "point-coordinate",
        "view-index",
    }
)
VERTICES = frozenset(
    {"vertex", "vertex-index", "instance-index", "point-size", "invariant-position"}
)
NAMES = VERTICES | FRAGMENTS


def matches(feature, partner):
    if webgl_es_functions.supported(feature):
        return webgl_pairs.matches(partner, feature)
    return (
        feature.language == "gles"
        and partner.language == "webgl"
        and feature.name in NAMES
        and feature.name == partner.name
        and feature.category == partner.category
        and webgl_pairs._construct(feature)
        and webgl_pairs._construct(partner)
    )


def accepts(row):
    return (
        row.direction == PAIR
        and row.feature.language == "gles"
        and row.into == "webgl"
        and (
            webgl_es_functions.verified(row)
            or (
                row.feature.name in NAMES
                and webgl_pairs._construct(row.feature)
                and not row.companion_sources
                and not row.projected_colors
            )
        )
        and not row.reference
        and not row.partner_target
        and len(row.sources) == 2
        and all(isinstance(s, str) for s in row.sources)
        and row.sources[0].startswith("#version 320 es\n")
        and row.sources[1].startswith("#version 300 es\n")
    )


def _draws(items, root):
    from . import linking

    for start in range(0, len(items), 48):
        batch = items[start : start + 48]
        jobs = [
            {
                "id": index,
                "webgl_pair": row.sources[0],
                "native_es": True,
                "feature": row.feature.name,
                "names": ["fin"] if role else [],
                "samples": webgl._samples(row.feature) if role else [],
                "constant": role == "original",
            }
            for index, row, role in batch
        ]
        originals, device = linking._link_chunk("opengles", jobs, root / str(start))
        if device != DEVICES[0]:
            for index, row, _ in batch:
                yield index, replace(
                    row, unrun=f"on {RUNTIME}, no native OpenGL ES context"
                )
            continue

        translated = [(i, replace(r, sources=(r.sources[1],))) for i, r, _ in batch]
        browser, replies, error = webgl.read_batch(translated)
        if not browser or len(replies) != len(batch):
            for index, row, _ in batch:
                reason = error or "incomplete WebGL 2 batch"
                yield index, replace(row, unrun=f"on {RUNTIME}, {reason}")
            continue
        for (index, row, role), reply in zip(batch, replies):
            native = originals.get(index, {})
            version = native.get("version")
            if not isinstance(version, str) or not version.startswith("OpenGL ES 3.2 "):
                reason = native.get("unrun") or "no native OpenGL ES 3.2 readback"
                yield index, replace(row, unrun=f"on {RUNTIME}, {reason}")
                continue
            if not isinstance(reply, list) or len(reply) != 1:
                yield index, replace(
                    row, unrun=f"on {RUNTIME}, incomplete WebGL 2 readback"
                )
                continue
            subject = (
                f"{row.feature.name} {role} draw"
                if role
                else f"Unmodified {row.feature.stage} readback"
            )
            identity = f"{subject}. {device} {version}. {browser}"
            yield index, webgl._judge(
                row, identity, [native, reply[0]], device=RUNTIME, projection=role
            )


def _passes(row):
    if not row.projected_colors:
        yield row, ""
        return
    yield row, "original"
    yield replace(row, sources=row.projected_colors), "projected"
    if row.companion_sources:
        other = replace(row, sources=row.companion_sources, companion_sources=())
        yield other, webgl_pairs.companion_kind(row.feature)


def run(items, root):
    """Batch the distinct validated programs, counting only complete comparisons."""
    draws = []
    groups = []
    for index, row in items:
        if row.feature.category == "function" and not webgl_es_functions.verified(row):
            yield index, replace(
                row, runtime="", unrun=f"on {RUNTIME}, unverified ES function draws"
            )
            continue
        start = len(draws)
        for program, role in _passes(row):
            draws.append((len(draws), program, role))
        groups.append((index, row, range(start, len(draws))))
    results = dict(_draws(draws, root))
    for index, row, ids in groups:
        checked = [results[i] for i in ids]
        for result in checked:
            if not result.runtime or result.outcome != "supported":
                break
        else:
            result = replace(checked[0], detail="\n".join(r.detail for r in checked))
        yield index, replace(
            result, sources=row.sources, companion_sources=row.companion_sources
        )
