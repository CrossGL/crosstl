"""Write the point sprite record of :mod:`..semantics.point_sprites` into generated HLSL.

``// crosstl-point-sprites:`` names the geometry shaders that the host adds to a pipeline that draws points, the pixel
shader each belongs to, and the constant buffer in which they read the viewport's width and height in pixels::

    // crosstl-point-sprites: {"schemaVersion":1,"stages":[{"fragment":"PSMain","geometry":"GSMain"}],
    //     "viewport":{"buffer":"PointSpriteViewport","register":"b1","space":0,"unit":"pixels"}}

The record is one line in the output.
"""

from __future__ import annotations

import json
import re

from ..artifact_contracts import POINT_SPRITE_PREFIX, with_artifact_contract_header
from ..semantics.point_sprites import POINT_SPRITES, VIEWPORT
from ..semantics.stage_varyings import stage_name, stages

__all__ = ["with_hlsl_point_sprites"]

_REGISTER = re.compile(
    rf"\bcbuffer\s+{VIEWPORT}\s*:\s*register\(\s*(b\d+)\s*(?:,\s*space(\d+)\s*)?\)"
)


def with_hlsl_point_sprites(code, ast, entry_names):
    """``code`` with the record; ``entry_names(ast)`` gives the name of each entry point by the ``id`` of its node."""
    if not (getattr(ast, "annotations", None) or {}).get(POINT_SPRITES):
        return code
    register = _REGISTER.search(code)
    if register is None:  # An output of one other stage.
        return code
    names = entry_names(ast)
    fragments = [
        stage.entry_point for stage in stages(ast) if stage_name(stage) == "fragment"
    ]
    records = []
    for stage in stages(ast):
        entry = getattr(stage, "entry_point", None)
        index = (getattr(entry, "annotations", None) or {}).get(POINT_SPRITES)
        if index is None or id(entry) not in names:
            continue
        record = {"geometry": names[id(entry)]}
        if id(fragments[index]) in names:
            record["fragment"] = names[id(fragments[index])]
        records.append(record)
    payload = {
        "schemaVersion": 1,
        "stages": records,
        "viewport": {
            "buffer": VIEWPORT,
            "register": register.group(1),
            "space": int(register.group(2) or 0),
            "unit": "pixels",
        },
    }
    line = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return with_artifact_contract_header(code, POINT_SPRITE_PREFIX + line)
