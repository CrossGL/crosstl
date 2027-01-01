"""Run ESSL 320 graphics probes on Mesa and the unchanged ESSL 300 translations on ANGLE."""

from __future__ import annotations

from dataclasses import replace

from . import webgl, webgl_pairs
from .model import PAIR

DEVICES = (webgl_pairs.DEVICES["gles"], webgl.RUNTIME)
RUNTIME = "-to-".join(DEVICES)
NOT_SELECTED = "OpenGL ES and the translated WebGL 2 context were not both selected"

# Only single-sample, single-layer fragments with the same draw state on both hosts.
FRAGMENTS = frozenset(
    {
        "discard",
        "flat-interpolation",
        "fragment",
        "fragment-coordinate",
        "fragment-depth",
        "front-facing",
        "multiple-render-targets",
        "point-coordinate",
    }
)
VERTICES = frozenset(
    {"vertex", "vertex-index", "instance-index", "point-size", "invariant-position"}
)
NAMES = VERTICES | FRAGMENTS


def matches(feature, partner):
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
        and row.feature.name in NAMES
        and webgl_pairs._construct(row.feature)
        and not row.reference
        and not row.partner_target
        and not row.companion_sources
        and len(row.sources) == 2
        and all(isinstance(s, str) for s in row.sources)
        and row.sources[0].startswith("#version 320 es\n")
        and row.sources[1].startswith("#version 300 es\n")
    )


def run(items, root):
    from . import linking

    for start in range(0, len(items), 48):
        batch = items[start : start + 48]
        jobs = [
            {
                "id": index,
                "webgl_pair": row.sources[0],
                "native_es": True,
                "feature": row.feature.name,
                "names": [],
                "samples": [],
            }
            for index, row in batch
        ]
        originals, device = linking._link_chunk("opengles", jobs, root / str(start))
        if device != DEVICES[0]:
            for index, row in batch:
                yield index, replace(
                    row, unrun=f"on {RUNTIME}, no native OpenGL ES context"
                )
            continue

        translated = [(i, replace(r, sources=(r.sources[1],))) for i, r in batch]
        browser, replies, error = webgl.read_batch(translated)
        if not browser or len(replies) != len(batch):
            for index, row in batch:
                reason = error or "incomplete WebGL 2 batch"
                yield index, replace(row, unrun=f"on {RUNTIME}, {reason}")
            continue
        for (index, row), reply in zip(batch, replies):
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
            identity = f"Unmodified {row.feature.stage} readback. {device} {version}. {browser}"
            yield index, webgl._judge(row, identity, [native, reply[0]], device=RUNTIME)
