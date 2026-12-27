"""Probe templates for the language-level features of :mod:`.constructs`, in each target language.

A kernel template gives the statements of a compute kernel (``body``), what precedes them (``declarations``; for
GLSL extensions and WGSL ``enable`` directives, ``prelude``) and extra entry-point parameters (``params``). The kernel
around them is the language's :class:`~tools.coverage.dialect.Dialect` kernel: invocation index ``i``, input buffers
``fin`` (float) and ``iin`` (int) and output buffer ``outp`` (float), bound in that order. The kernel declares only the
input buffers the template reads; ``output`` gives the element type of ``outp`` when it is not float. A stage template
is a whole ``program``. Templates may write ``$vec4``, ``$mat2`` and similar for the language's spelling of a type.

:data:`ABSENT` marks a feature the language does not have; a feature missing from a language's table has no template
yet.
"""

from __future__ import annotations

from .base import ABSENT, Template
from .builtin_helpers import builtin_probes
from .cuda import CUDA
from .family import C_FAMILY
from .gles import GLES
from .glsl import GLSL
from .hip import HIP
from .hlsl import HLSL
from .metal import METAL
from .mojo import MOJO
from .opencl import OPENCL
from .rust import RUST
from .slang import SLANG
from .webgl import WEBGL
from .wgsl import WGSL

__all__ = ["ABSENT", "C_FAMILY", "TEMPLATES", "Template"]

TEMPLATES = {
    language: {**table, **builtin_probes(table, language)}
    for language, table in {
        "cuda": CUDA,
        "hip": HIP,
        "mojo": MOJO,
        "opencl": OPENCL,
        "rust": RUST,
        "gles": GLES,
        "glsl": GLSL,
        "hlsl": HLSL,
        "metal": METAL,
        "slang": SLANG,
        "webgl": WEBGL,
        "wgsl": WGSL,
        "spirv": {},
    }.items()
}
