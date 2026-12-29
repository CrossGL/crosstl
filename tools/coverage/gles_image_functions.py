"""Host data for exact OpenGL ES image loads, size queries and stores."""

from __future__ import annotations

from .model import Param, Signature, Type

_IMAGE = Param(Type("", opaque="image2D"))
_COORD = Type("int", (2,))
_COLOR = Type("float", (4,))
SIGNATURES = {
    "imageLoad": Signature(_COLOR, (_IMAGE, Param(_COORD))),
    "imageStore": Signature(
        Type("", opaque="void"), (_IMAGE, Param(_COORD), Param(_COLOR))
    ),
    "imageSize": Signature(_COORD, (_IMAGE,)),
}
BUFFERS = {
    "imageLoad": [("int", "iin"), ("vec4", "outp")],
    "imageStore": [("float", "fin"), ("int", "iin"), ("uint", "outp")],
    "imageSize": [("float", "fin"), ("ivec2", "outp")],
}
MISMATCH = {
    "imageLoad": "The returned RGBA words differ from the supplied image.",
    "imageSize": "The returned dimensions differ from the supplied image extent.",
    "imageStore": "Expected a zero output word.",
}


def accepts(feature):
    return (
        feature.name in SIGNATURES
        and feature.signature == SIGNATURES[feature.name]
        and feature.language == "gles"
        and feature.category == "function"
        and feature.stage == "compute"
        and not (feature.target or feature.spelling or feature.counterpart)
    )


def access(name):
    return "writeonly" if name == "imageStore" else "readonly"


def data(name, alternate):
    """Vary both dimensions and every texel. Each invocation owns a distinct in-bounds coordinate."""
    import numpy as np

    from . import execution

    n = execution.THREADS
    width, height = (n + 11, n + 7) if alternate else (n + 3, n + 5)
    # All image and buffer values fit exactly in binary32. Keep channels distinct.
    image = np.arange(width * height * 4, dtype=np.float32).reshape(height, width, 4)
    image += 0.25 if alternate else 0.75
    expected = image.copy()
    if name == "imageSize":
        inputs = [execution.inputs("fin").tobytes()]
        words = np.tile(np.array([width, height], dtype=np.int32), (n, 1))
    else:
        coords = np.arange(n + execution.SPAN, dtype=np.int32)
        if alternate:
            coords = n + execution.SPAN - coords
        coords = 1 + coords % (n + 1)
        pixels = coords[1 : n + 1], coords[:n]
        inputs = [coords.tobytes()]
        if name == "imageLoad":
            words = image[pixels]
        else:
            values = np.arange(n + execution.SPAN, dtype=np.float32) - 35.5
            if alternate:
                values *= -1
            inputs.insert(0, values.tobytes())
            expected[pixels] = np.column_stack([values[j : j + n] for j in range(4)])
            words = np.zeros(n, dtype=np.uint32)
    return "2D", "rgba32f", [image], [expected], inputs, words
