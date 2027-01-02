"""Vulkan graphics comparisons with checked stage and resource interfaces."""

from __future__ import annotations

import hashlib
import re
import struct
import subprocess
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

from . import (
    lowering,
    rustgpu,
    validators,
    vulkan_callables,
    vulkan_clip,
    vulkan_control,
    vulkan_derivatives,
    vulkan_emissions,
    vulkan_geometry,
    vulkan_helper_lane,
    vulkan_hits,
    vulkan_interpolants,
    vulkan_mesh,
    vulkan_misses,
    vulkan_payloads,
    vulkan_projections,
    vulkan_sampling,
    vulkan_strip_feedback,
    vulkan_task,
    vulkan_tessellation,
    vulkan_vertices,
)
from .model import DIRECTIONS, PAIR, Feature, Result

LANGUAGES = frozenset({"glsl", "hlsl", "slang", "spirv", "wgsl", "rust"})
_INTERPOLATION = {
    "flat-interpolation": "Flat",
    "noperspective-interpolation": "NoPerspective",
    "sample-interpolation": "Sample",
    "centroid-interpolation": "Centroid",
}
_SAMPLE_BUILTINS = {
    "sample-index": ("Input", "BuiltIn", "SampleId", 1),
    "sample-mask-input": ("Input", "BuiltIn", "SampleMask", 1),
    "sample-mask": ("Output", "BuiltIn", "SampleMask", 1),
}
_CENTROIDS = {"centroid-interpolation", *vulkan_interpolants.CENTROIDS}
_STANDARD_SAMPLES = {
    "sample-interpolation",
    "centroid-interpolation",
    *vulkan_interpolants.NAMES,
}
_SAMPLES = {*_SAMPLE_BUILTINS, *_STANDARD_SAMPLES}
_SAMPLE_CLEAR = (-51, -52, -53, -54)
# Vulkan standard sample locations for VK_SAMPLE_COUNT_4_BIT, in sample index order.
_SAMPLE_LOCATIONS = ((0.375, 0.125), (0.875, 0.375), (0.125, 0.625), (0.625, 0.875))
_INT32 = (("OpTypeInt", ["32", "0"]), ("OpTypeInt", ["32", "1"]))
_ROUTES = {
    "layer": "Layer",
    "viewport-index": "ViewportIndex",
    "view-index": "ViewIndex",
}
_INTEGER_INPUTS = {"PrimitiveId", "SampleId", *_ROUTES.values()}
_DEPTH = ("fragment-depth", "conservative-depth")
EARLY = "early-fragment-tests"
HELPER = "helper-invocation"
_EARLY_DISCARD = "early-discard"
_HELPER_LANES = "helper-lanes"
FRAGMENT_CONTROLS = {EARLY: _EARLY_DISCARD, HELPER: _HELPER_LANES}
# Match the ES source to its SPIR-V grammar anchors. A fragment stage
# has several distinct built-ins with identical color output types.
_ES_PAIRS = {
    EARLY: "ExecutionMode.EarlyFragmentTests",
    HELPER: "BuiltIn.HelperInvocation",
    "fragment": "ExecutionModel.Fragment",
    "fragment-coordinate": "BuiltIn.FragCoord",
    "front-facing": "BuiltIn.FrontFacing",
    "discard": "OpKill OpDemoteToHelperInvocation",
    "flat-interpolation": "Decoration.Flat",
    "fragment-depth": "BuiltIn.FragDepth",
    "multiple-render-targets": "Decoration.Location",
    "primitive-id": "BuiltIn.PrimitiveId",
    "point-coordinate": "BuiltIn.PointCoord",
    "conservative-depth": "BuiltIn.FragDepth ExecutionMode.DepthGreater",
    "noperspective-interpolation": "Decoration.NoPerspective",
    "centroid-interpolation": "Decoration.Centroid",
    # The pinned glslang cannot compile GL_OES_viewport_array for Vulkan.
    "layer": "BuiltIn.Layer",
    "view-index": "BuiltIn.ViewIndex Capability.MultiView",
    "sample-index": "BuiltIn.SampleId Capability.SampleRateShading",
    "sample-mask": "BuiltIn.SampleMask",
    "sample-mask-input": "BuiltIn.SampleMask",
    "sample-interpolation": "Decoration.Sample Capability.SampleRateShading",
}
# The depth-writing fragments use uv.x * 0.5 + 0.25. Discarding the
# left half preserves the clear there and writes raster depth elsewhere.
DEPTH_DRAWS = {
    **dict.fromkeys(_DEPTH, (0.3125, 0.4375, 0.5625, 0.6875)),
    "discard": (1.0, 1.0, 0.375, 0.375),
}
_DEPTH_ATTACHMENT = (*DEPTH_DRAWS, EARLY, _EARLY_DISCARD)
PROBES = {
    **dict.fromkeys(_INTERPOLATION, "graphics"),
    "fragment": "stage",
    "discard": "control-flow",
    EARLY: "graphics",
    HELPER: "graphics",
    "front-facing": "graphics",
    "primitive-id": "graphics",
    "stencil-export": "graphics",
    "point-coordinate": "graphics",
    **dict.fromkeys(_DEPTH, "graphics"),
    **dict.fromkeys(_ROUTES, "graphics"),
    **dict.fromkeys(_SAMPLE_BUILTINS, "graphics"),
    "fragment-coordinate": "graphics",
    "multiple-render-targets": "graphics",
}
NOT_SELECTED = "no Vulkan runtime was selected for a graphics draw"


def slang_patch(language: str, name: str) -> bool:
    # These probes bind the control point and patch constant through DXC.
    return language == "slang" and name == vulkan_control.EXTRA


def _supported(language: str, target: str, name: str, *, paired: bool = False) -> bool:
    # Direct ES probes have an independent host on the actual ES context.
    if language == "gles":
        return paired and not target and name in _ES_PAIRS
    if name in FRAGMENT_CONTROLS and language not in (
        "glsl",
        "hlsl",
        "slang",
        "spirv",
        "rust",
    ):
        return False
    if name in vulkan_hits.TRIANGLE_ROUTES:
        triangle = vulkan_hits.TRIANGLE_FEATURES.get((language, name))
        return triangle is not None and target == triangle.target
    if name in vulkan_hits.QUERIES:
        return (language, name) in vulkan_hits.QUERY_FEATURES and not target
    if name == vulkan_geometry.STREAMS:
        # DXC emits two ordinary vertices on the same stream in Vulkan.
        return language in ("glsl", "spirv") and not target
    if slang_patch(language, name):
        return target == "hlsl"
    if name == "invariant-position" and language in ("hlsl", "slang"):
        # Neither language has a native invariant-position probe.
        return False
    # The regular DirectX and WGSL templates have no rasterized point input.
    # A Vulkan-only DXC output profile does not supply the native HLSL half.
    if name in vulkan_vertices.PARAMETERS and (
        language == "wgsl" or (name == "draw-index" and language == "hlsl")
    ):
        return False
    if name in vulkan_control.MODES and language == "glsl":
        return False
    if name in vulkan_control.PROBES and language not in ("glsl", "spirv", "rust"):
        return vulkan_control.direct_hull(language, name) and not target
    # Only these evaluation templates specify fractional spacing themselves.
    if name in vulkan_tessellation.SPACING and language not in (
        "glsl",
        "rust",
        "spirv",
    ):
        return False
    if name == vulkan_tessellation.PATCH_INPUT:
        return (language in ("glsl", "spirv", "hlsl") and not target) or (
            language == "slang" and target == "hlsl"
        )
    if name in vulkan_tessellation.PROBES and (
        language == "wgsl"
        or (
            name in ("tessellation-winding-cw", vulkan_tessellation.POINTS)
            and language in ("hlsl", "slang")
        )
    ):
        return False
    if language == "wgsl" and (
        name in vulkan_geometry.TOPOLOGIES
        or name in vulkan_mesh.PROBES
        or name in vulkan_task.PROBES
    ):
        return False
    # DXC reloads and stores the whole record in both lanes.
    if name == vulkan_task.LANES and language == "hlsl":
        return False
    # DirectX mesh shaders emit lines and triangles only.
    if language == "hlsl" and name == "mesh-output-points":
        return False
    if name == "cull-distance" and language == "wgsl":
        return False
    if name in ("point-coordinate", "point-size") and language in ("hlsl", "wgsl"):
        return False
    if language == "wgsl" and (
        name in ("conservative-depth", "stencil-export") or name in _ROUTES
    ):
        return False
    if name == vulkan_misses.NAME or (
        name in rustgpu.RAY_PROFILES and language != "rust"
    ):
        return language in vulkan_callables.LANGUAGES and not target
    if language == "rust":
        return name in rustgpu.DRAW_PROFILES and target == rustgpu.DRAW_PROFILES[name]
    return language in LANGUAGES and target == ""


def supports(
    feature: Feature, *, paired: bool = False, translated: bool = False
) -> bool:
    if feature.name in vulkan_hits.TRIANGLE_ROUTES:
        return feature == vulkan_hits.TRIANGLE_FEATURES.get(
            (feature.language, feature.name)
        )
    if feature.name in vulkan_emissions.FEATURES:
        return not paired and feature == vulkan_emissions.FEATURES[feature.name]
    if feature.name in vulkan_hits.QUERIES:
        return feature == vulkan_hits.QUERY_FEATURES.get(
            (feature.language, feature.name)
        )
    if vulkan_sampling.supports(feature, draw=True):
        return not paired
    # The original Rust input has a dynamically checked index. Its launch
    # remains conditional. Only prove explicit stores on the translated side.
    if (
        feature.name == vulkan_task.LANES
        and feature.language == "rust"
        and not translated
    ):
        return False
    if feature.language == "gles" and _ES_PAIRS.get(feature.name) != feature.group:
        return False
    mode = vulkan_tessellation.SPACING.get(feature.name)
    if feature.name in vulkan_control.MODES:
        mode = vulkan_control.MODES[feature.name][0]
    if mode and feature.group != f"ExecutionMode.{mode}":
        return False
    return (
        _supported(feature.language, feature.target, feature.name, paired=paired)
        and (
            (
                feature.stage == "fragment"
                and PROBES.get(feature.name) == feature.category
            )
            or (
                feature.stage == "vertex"
                and vulkan_vertices.PROBES.get(feature.name) == feature.category
            )
            or (
                feature.stage == "tessellation-control"
                and vulkan_control.PROBES.get(feature.name) == feature.category
            )
            or (
                feature.stage == "tessellation-evaluation"
                and vulkan_tessellation.EVALUATIONS.get(feature.name)
                == feature.category
                and (
                    feature.name != vulkan_tessellation.PATCH_INPUT
                    or feature.group == "Decoration.Patch"
                )
            )
            or (
                feature.name in vulkan_hits.ROUTES
                and feature.stage == vulkan_hits.STAGES[
                    vulkan_hits.ROUTES[feature.name]
                ]
                and feature.category == "graphics"
                and feature.group == vulkan_hits.GROUPS[feature.name]
            )
            or (
                feature.name == feature.stage == "callable"
                and feature.category == "stage"
                and feature.group == "ExecutionModel.CallableKHR"
            )
            or (
                feature.name == feature.stage == "miss"
                and feature.category == "stage"
                and feature.group == "ExecutionModel.MissKHR"
            )
            or (
                feature.stage == "miss"
                and feature.category == "graphics"
                and feature.name == vulkan_misses.NAME
                and feature.group == vulkan_misses.GROUP
            )
            or (
                feature.stage == "ray-generation"
                and feature.category == "graphics"
                and (feature.name, feature.group)
                in (
                    (vulkan_callables.NAME, vulkan_callables.GROUP),
                    (vulkan_payloads.NAME, vulkan_payloads.GROUP),
                )
            )
            or (
                feature.stage == "task"
                and vulkan_task.PROBES.get(feature.name) == feature.category
            )
            or (
                feature.stage == "mesh"
                and vulkan_mesh.PROBES.get(feature.name) == feature.category
            )
            or (
                feature.stage == "geometry"
                and feature.name in vulkan_geometry.TOPOLOGIES
                and (
                    feature.name != vulkan_geometry.STREAMS
                    or feature.group == "Decoration.Stream Capability.GeometryStreams"
                )
                and feature.category == (
                    "stage" if feature.name == "geometry" else "graphics"
                )
            )
        )
        and (
            feature.name != "invariant-position"
            or feature.group == "Decoration.Invariant"
        )
        and feature.signature is None
        and not feature.extension
        and not feature.counterpart
    )


def accepts(result: Result) -> bool:
    if (
        result.feature.name == vulkan_tessellation.PATCH_INPUT
        and result.feature.language in ("glsl", "spirv")
        and result.into in ("hlsl", "slang")
    ):
        # These translations declare OutputPatch<DomainInput, 1>.
        return False
    if vulkan_projections.accepts(result):
        return True
    if (
        not supports(result.feature, paired=result.direction == PAIR)
        or result.reference
    ):
        return False
    if result.direction == PAIR:
        # HLSL and Slang agree on the typed three-point POSITION input
        # and winding. The Slang patch constant also requires the HLSL target.
        sides = {result.feature.language, result.into}
        if result.feature.name in vulkan_control.GLSL_PROBES and sides & {
            "hlsl",
            "slang",
        }:
            if sides != {"hlsl", "slang"}:
                return False
        return (
            _supported(
                result.into, result.partner_target, result.feature.name, paired=True
            )
            and result.into != result.feature.language
        )
    return (
        result.direction in DIRECTIONS and not result.into and not result.partner_target
    )


def _wgsl_mask(language: str, name: str) -> bool:
    return language == "wgsl" and name in ("sample-mask-input", "sample-mask")


def slang_reference(language: str, name: str) -> bool:
    """The HLSL target supplies both control and domain entries via DXC."""
    return slang_patch(language, name) or (
        language == "slang" and name == vulkan_tessellation.PATCH_INPUT
    )


def compilers(language: str, name: str) -> tuple[str, ...]:
    """The compilers that produce one side of a Vulkan draw."""
    if _wgsl_mask(language, name):
        return ("naga", "dxc")
    if slang_reference(language, name):
        return validators.toolchain("slang", "hlsl")
    return (validators.TOOLS[language],)


def tools(results: list[Result]) -> set[str]:
    """All stages of a draw can involve compilers outside the target row."""
    required = set()
    for row in results:
        if accepts(row) and any(
            device.startswith("vulkan-")
            for device in (row.runtime, *row.runtime_failures)
        ):
            required.update(("glslangValidator", "spirv-as", "spirv-dis", "spirv-val"))
            required.update(compilers(row.feature.language, row.feature.name))
            if row.into:
                required.update(compilers(row.into, row.feature.name))
    return required


def _primitive(x: int, y: int) -> int:
    # Each half is a quad split along its descending diagonal. No pixel
    # center lies on the edge. The first two primitives cover the left half.
    return 2 * (x // 2) + int(2 * (x % 2) + y >= 3)


def _sample_pixels(name: str):
    # The reader emits one plane per sample. Full sample shading restricts
    # the incoming coverage mask to the current invocation's sample bit.
    for sample, (dx, dy) in enumerate(_SAMPLE_LOCATIONS):
        for y in range(4):
            for x in range(4):
                if name == "centroid-interpolation" and (x, sample) not in (
                    (0, 2),
                    (3, 1),
                ):
                    # Only one of the standard samples lies inside each edge strip.
                    yield _SAMPLE_CLEAR
                    continue
                if name in _STANDARD_SAMPLES:
                    yield ((x + dx) / 4, (y + dy) / 4, 0, 1)
                    continue
                if name == "sample-mask" and sample != 0:
                    # The probe writes mask 1. Untouched samples retain the
                    # multisample input clear, not any readback plane's clear.
                    yield _SAMPLE_CLEAR
                    continue
                uv = (0.625, 0.25) if x < 2 else (0.125, 0.875)
                value = (
                    sample
                    if name == "sample-index"
                    else int(name == "sample-mask-input" and sample == 0)
                )
                yield (*uv, value, 1)


def expected(
    name: str,
    language: str = "",
    *,
    first_patch=0,
    input_points=3,
    clockwise=False,
    single_first=False,
    visible=False,
    feedback=False,
):
    """RGBA32F words in attachment, row, column and channel order, then any depth or stencil plane."""
    import numpy as np

    if name == vulkan_helper_lane.LABEL:
        return np.fromiter(vulkan_helper_lane.pixels(), dtype="<f4").view("<u4")
    if name == vulkan_clip.LABEL:
        return np.fromiter(vulkan_clip.pixels(), dtype="<f4").view("<u4")
    if vulkan_interpolants.opcode(language, name):
        values = vulkan_interpolants.pixels(
            language, name, _SAMPLE_LOCATIONS, _SAMPLE_CLEAR
        )
        return np.fromiter(values, dtype="<f4").view("<u4")
    if vulkan_derivatives.opcode(language, name):
        return np.fromiter(vulkan_derivatives.pixels(language, name), dtype="<f4").view(
            "<u4"
        )
    if name in vulkan_task.PROBES:
        from tests.conformance import vulkan_task as task

        return np.asarray(task.expected(name), dtype="<f4").view("<u4")
    if name in vulkan_mesh.PROBES:
        from tests.conformance import vulkan_mesh as mesh

        return np.asarray(mesh.expected(name), dtype="<f4").view("<u4")
    if name in vulkan_control.PROBES:
        from tests.conformance import vulkan_patches

        if name == vulkan_control.EVEN:
            words = vulkan_patches.fractional_expected(
                even=True, clockwise=True, first_patch=first_patch
            )
        else:
            # Odd and equal spacing both give one triangle at level one.
            # The control entry must independently prove the exact mode.
            words = vulkan_patches.control_expected(
                patch_vertices=name == vulkan_control.VERTICES,
                input_points=input_points,
                clockwise=clockwise or name == vulkan_control.ODD,
                points=name == vulkan_control.POINTS,
            )
        return np.asarray(words, dtype="<f4").view("<u4")
    if name in vulkan_tessellation.EVALUATIONS:
        from tests.conformance import vulkan_patches

        if name in vulkan_tessellation.SPACING:
            words = vulkan_patches.fractional_expected(
                even=name == vulkan_tessellation.EVEN
            )
            return np.asarray(words, dtype="<f4").view("<u4")
        words = vulkan_patches.expected(
            domain=vulkan_tessellation.domain(name),
            levels=name == "tessellation-level-input",
            patch_input=name == vulkan_tessellation.PATCH_INPUT,
            clockwise=name == "tessellation-winding-cw",
            points=name == vulkan_tessellation.POINTS,
            single_first=single_first,
        )
        return np.asarray(words, dtype="<f4").view("<u4")
    if name in vulkan_emissions.FEATURES:
        from tests.conformance import vulkan_strips

        words = vulkan_strips.emissions(
            lines=name in vulkan_emissions.LINES, feedback=feedback
        )
        return np.asarray(words, dtype="<f4").view("<u4")
    if name in vulkan_geometry.STRIPS:
        from tests.conformance import vulkan_strips

        words = vulkan_strips.expected(
            triangle=vulkan_geometry.STRIPS[name][1] == 3,
            visible=visible,
            feedback=feedback,
        )
        return np.asarray(words, dtype="<f4").view("<u4")
    if name == vulkan_geometry.STREAMS:
        from tests.conformance import vulkan_geometry as geometry

        return np.asarray(geometry.streams(feedback=feedback), dtype="<f4").view("<u4")
    if name in vulkan_geometry.TOPOLOGIES:
        from tests.conformance import vulkan_geometry as geometry

        words = geometry.expected(vulkan_geometry.TOPOLOGIES[name])
        return np.asarray(words, dtype="<f4").view("<u4")
    if name in vulkan_vertices.PROBES:
        return vulkan_vertices.expected(name)
    if name in _SAMPLES:
        return (
            np.asarray(list(_sample_pixels(name)), dtype="<f4").reshape(-1).view("<u4")
        )
    values = []
    planes = {"multiple-render-targets": 2, "layer": 2, "view-index": 3}
    for attachment in range(planes.get(name, 1)):
        for y in range(4):
            for x in range(4):
                u, v = (x + 0.5) / 4, (y + 0.5) / 4
                if name == "flat-interpolation":
                    # The first vertex supplies the flat UV, even on the back face.
                    u, v = ((0, 0), (0, 1), (0.5, 0), (1, 0))[_primitive(x, y)]
                if name == _HELPER_LANES:
                    # At the middle of each strip both neighbors along it are
                    # covered. Across it, both are helpers. Either quad gives
                    # the same slope. Endpoints give the slope zero weight.
                    if x == 0 and y < 3:
                        values.extend((0.25, y - 1, 0, 2 if y == 1 else 1))
                    elif y == 3 and x > 0:
                        values.extend((0.75, x - 2, 0, 3 if x == 2 else 1))
                    else:
                        values.extend((-11, -12, -13, -14))
                elif name == "view-index":
                    # One draw is broadcast to three layers. The scissor
                    # leaves the last row of every view untouched.
                    values.extend(
                        (-11, -12, -13, -14) if y == 3 else (u, v, attachment, 1)
                    )
                elif name == "stencil-export" and y in (0, 3):
                    values.extend((-11, -12, -13, -14))
                elif name in ("discard", _EARLY_DISCARD) and x < 2:
                    values.extend((-11, -12, -13, -14))
                elif name in _ROUTES:
                    # Both quads write into one image for separate viewports.
                    # A layer draw writes each quad into its own image plane.
                    side = x // 2
                    if name == "layer" and side != attachment:
                        values.extend((-11, -12, -13, -14))
                    else:
                        values.extend((u, v, side, 1))
                elif name == "point-coordinate":
                    # Centered 4x4 point coordinates, plus the separate UV varying.
                    values.extend((u, v, 0.625, 1))
                elif name == "primitive-id":
                    values.extend((u, v, _primitive(x, y), 1))
                elif name == "fragment-coordinate":
                    values.extend((u + (x + 0.5) / 2, v + (y + 0.5) / 2, 0.375, 1))
                elif attachment or (name == "front-facing" and x >= 2):
                    values.extend((v, u, 1, 1))
                else:
                    values.extend((u, v, 0, 1))
    if name in DEPTH_DRAWS:
        values.extend(DEPTH_DRAWS[name] * 4)
    if name in (EARLY, _EARLY_DISCARD):
        # Early tests write the raster depth even where the color was discarded.
        values.extend([0.375] * 16)
    words = np.asarray(values, dtype="<f4").view("<u4")
    if name == "stencil-export":
        # Truncate (x + 0.5) / 4 * 255 for both covered rows. The other
        # two retain the S8 clear value, distinct from the pipeline fallback.
        stencil = [0xA5] * 4 + [31, 95, 159, 223] * 2 + [0xA5] * 4
        return np.concatenate((words, np.asarray(stencil, dtype="<u4")))
    return words


def _uv_location(source: str, language: str) -> int:
    # All HLSL and Slang probes declare a single TEXCOORD0. DXC
    # and slangc give that input location 0. CrossTL spells the same
    # semantic at 5 on location-based targets (stage_io_semantic_locations).
    # Choose the expected location from the contract, never the output.
    if source in ("hlsl", "slang") and language not in ("hlsl", "slang"):
        return 5
    return 0


def _sample_mask(opcode, args, definitions):
    # Exactly one 32-bit word covers four samples. Neither a scalar nor a
    # specialization-dependent length describes this interface.
    if opcode != "OpTypeArray" or definitions[args[0]] not in _INT32:
        return False
    operation, length = definitions[args[1]]
    return (
        operation == "OpConstant"
        and length[1:] == ["1"]
        and definitions[length[0]] in _INT32
    )


class _MissingStencilMode(ValueError):
    """A compiler emitted a stencil output but omitted its replacement mode."""


def entry(text: str, name: str, uv_location: int = 0) -> str:
    """Reject added descriptors and changed stage interfaces before creating a pipeline."""
    return _fragment(text, name, uv_location, False, "")[0]


def _helper_query(name, language):
    return name == HELPER and language in ("hlsl", "slang")


_ES_RELAXED_INPUTS = {"point-coordinate": "PointCoord", "sample-index": "SampleId"}


def _es_builtin_reads(location, definitions, name):
    # glslang marks these ESSL inputs with RelaxedPrecision. Both
    # fixtures give exactly representable values, eighths and 0 through 3.
    inputs = {
        key
        for key, (op, args) in definitions.items()
        if op == "OpVariable"
        and args[1:] == ["Input"]
        and location.get(key) == ("BuiltIn", _ES_RELAXED_INPUTS[name])
    }
    pointers = inputs.copy()
    if name == "point-coordinate":
        for key, (op, args) in definitions.items():
            if op == "OpAccessChain" and len(args) == 3 and args[1] in inputs:
                kind, index = definitions.get(args[2], ("", []))
                if (
                    kind == "OpConstant"
                    and index[1:] in (["0"], ["1"])
                    and definitions.get(index[0]) in _INT32
                ):
                    pointers.add(key)
    reads = {
        key: definitions.get(args[0])
        for key, (op, args) in definitions.items()
        if op == "OpLoad" and len(args) == 2 and args[1] in pointers
    }
    allowed = inputs.union(reads)
    if name == "sample-index":
        # glslang also marks float(gl_SampleID) or uint(gl_SampleID).
        # Limit this to the immediate conversion of a signed 32-bit load.
        casts = {
            "OpConvertSToF": ("OpTypeFloat", ["32"]),
            "OpBitcast": ("OpTypeInt", ["32", "0"]),
        }
        for key, (op, args) in definitions.items():
            if (
                op in casts
                and len(args) == 2
                and reads.get(args[1]) == ("OpTypeInt", ["32", "1"])
                and definitions.get(args[0]) == casts[op]
            ):
                allowed.add(key)
    return allowed


def _fragment(
    text,
    name,
    uv_location,
    scalar,
    operation,
    *,
    companion=False,
    query=False,
    language="",
):
    from tests.conformance.interface import InterfaceChanged

    entries = re.findall(r'^\s*OpEntryPoint (\w+) (%\S+) "([^"]+)"(.*)$', text, re.M)
    modes = re.findall(r"^\s*OpExecutionMode(?:Id)? %\S+ (\S+)", text, re.M)
    required_modes = ["OriginUpperLeft"]
    if name == EARLY:
        required_modes.append("EarlyFragmentTests")
    if name == "stencil-export" and "StencilRefReplacingEXT" in modes:
        required_modes.append("StencilRefReplacingEXT")
    if name in _DEPTH:
        required_modes.append("DepthReplacing")
    if name == "conservative-depth":
        required_modes.append("DepthGreater")
    if (
        len(entries) != 1
        or entries[0][0] != "Fragment"
        or sorted(modes) != sorted(required_modes)
    ):
        raise InterfaceChanged(f"Expected one fragment entry with {required_modes}")
    _, entry_id, symbol, slots = entries[0]

    # Naga preserves offsets on local structures and DXC can mark the
    # FrontFacing built-in flat. Neither changes the interpolated UV input.
    decorations = re.findall(r"^\s*OpDecorate (%\S+) (\S+)(.*)$", text, re.M)
    location = {}
    interpolation = {}
    relaxed = set()
    for key, kind, value in decorations:
        if kind in ("Location", "BuiltIn"):
            if key in location:
                raise InterfaceChanged("Duplicate fragment interface decoration")
            location[key] = kind, value.strip()
        elif kind in _INTERPOLATION.values() and key not in interpolation:
            interpolation[key] = kind
        elif (
            kind == "RelaxedPrecision"
            and language == "gles"
            and name in _ES_RELAXED_INPUTS
            and not value.strip()
            and key not in relaxed
        ):
            relaxed.add(key)
        else:
            raise InterfaceChanged(f"Unexpected fragment decoration {kind}")
    if re.search(
        r"^\s*Op(?:MemberDecorate %\S+ \d+ (?!Offset )|DecorateId|GroupDecorate|GroupMemberDecorate)",
        text,
        re.M,
    ):
        raise InterfaceChanged("Unexpected fragment layout or interpolation")
    definitions = {}
    for line in text.splitlines():
        match = lowering.DEFINITION.match(line)
        if match:
            definitions[match[1]] = (match[2], match[3].split())
    if relaxed and not relaxed <= _es_builtin_reads(location, definitions, name):
        raise InterfaceChanged(
            f"Unexpected RelaxedPrecision outside {_ES_RELAXED_INPUTS[name]} reads"
        )
    attributes = []
    for key, (op, words) in definitions.items():
        if op != "OpVariable" or words[1] in ("Private", "Function"):
            continue
        pointer, kind = words[:2]
        if (
            kind not in ("Input", "Output")
            or key not in slots.split()
            or key not in location
        ):
            raise InterfaceChanged("Expected only located fragment inputs and outputs")
        opcode, args = definitions[pointer]
        if opcode != "OpTypePointer" or args[0] != kind:
            raise InterfaceChanged("Expected a fragment interface pointer")
        opcode, args = definitions[args[1]]
        tag, value = location[key]
        integer_input = tag == "BuiltIn" and value in _INTEGER_INPUTS
        if location[key] == ("BuiltIn", "SampleMask"):
            if not _sample_mask(opcode, args, definitions):
                raise InterfaceChanged("Expected a one-word sample mask array")
            width = 1
        elif opcode == "OpTypeBool":
            width = 0
        elif (integer_input or location[key] == ("BuiltIn", "FragStencilRefEXT")) and (
            opcode,
            args,
        ) in _INT32:
            width = 1
        elif (
            (location[key] == ("BuiltIn", "FragDepth") or (scalar and kind == "Input"))
            and opcode == "OpTypeFloat"
            and args == ["32"]
        ):
            width = 1
        elif opcode == "OpTypeVector" and definitions[args[0]] == (
            "OpTypeFloat",
            ["32"],
        ):
            width = int(args[1])
        else:
            raise InterfaceChanged("Unexpected fragment interface type")
        if kind == "Input" and (
            integer_input or location[key] == ("BuiltIn", "SampleMask")
        ):
            if interpolation.pop(key, None) != "Flat":
                raise InterfaceChanged(f"Expected flat {location[key][1]}")
        elif kind == "Input" and location[key][0] == "Location":
            if interpolation.pop(key, None) != _INTERPOLATION.get(name):
                raise InterfaceChanged(f"Expected {name} fragment UV interpolation")
        elif (
            location[key]
            in (("BuiltIn", "FrontFacing"), ("BuiltIn", "HelperInvocation"))
            and interpolation.get(key) == "Flat"
        ):
            del interpolation[key]
        attributes.append((kind, *location[key], width))
    if interpolation:
        raise InterfaceChanged("Unexpected interpolation on another fragment variable")
    wanted = [
        ("Input", "Location", str(uv_location), 1 if scalar else 2),
        ("Output", "Location", "0", 4),
    ]
    if name in _ROUTES:
        wanted.append(("Input", "BuiltIn", _ROUTES[name], 1))
    if name in _SAMPLE_BUILTINS:
        wanted.append(_SAMPLE_BUILTINS[name])
    if name == HELPER and not query:
        wanted.append(("Input", "BuiltIn", "HelperInvocation", 0))
    if name == "front-facing":
        wanted.append(("Input", "BuiltIn", "FrontFacing", 0))
    if name in _DEPTH:
        wanted.append(("Output", "BuiltIn", "FragDepth", 1))
    if name == "stencil-export":
        wanted.append(("Output", "BuiltIn", "FragStencilRefEXT", 1))
    if name == "point-coordinate":
        wanted.append(("Input", "BuiltIn", "PointCoord", 2))
    if name == "primitive-id":
        wanted.append(("Input", "BuiltIn", "PrimitiveId", 1))
    if name == "fragment-coordinate":
        wanted.append(("Input", "BuiltIn", "FragCoord", 4))
    if name == "multiple-render-targets":
        wanted.append(("Output", "Location", "1", 4))
    if sorted(attributes) != sorted(wanted):
        raise InterfaceChanged(f"Expected {wanted}, found {attributes}")
    if name == "stencil-export":
        key = next(
            key
            for key, tag in location.items()
            if tag == ("BuiltIn", "FragStencilRefEXT")
        )
        vulkan_vertices.require_write(
            text, definitions, entry_id, key, None, "FragStencilRefEXT"
        )
        # Vulkan requires the execution mode for writes to FragStencilRefEXT.
        # Check it explicitly even if spirv-val accepts the module.
        if "StencilRefReplacingEXT" not in modes:
            raise _MissingStencilMode(
                "FragStencilRefEXT requires the StencilRefReplacingEXT execution mode"
            )
    if name == HELPER:
        if query:
            queries = [
                args
                for op, args in definitions.values()
                if op == "OpIsHelperInvocationEXT"
            ]
            if len(queries) != 1 or definitions[queries[0][0]] != ("OpTypeBool", []):
                raise InterfaceChanged("Expected one Boolean OpIsHelperInvocationEXT")
            key = None
        else:
            key = next(
                k
                for k, tag in location.items()
                if tag == ("BuiltIn", "HelperInvocation")
            )
        return symbol, vulkan_derivatives.helper_reads(
            text, entry_id, key, companion=companion
        )
    retained = not operation or vulkan_interpolants.check_positions(
        definitions, operation
    )
    return symbol, retained


def _vertex(root: Path, location: int, variant: str):
    """Build the common vertex stage once, then validate the exact binary passed to Vulkan."""
    from tests.conformance import vulkan_draw

    stem = f"tiles-{location}-{variant}"
    if variant == _HELPER_LANES:
        return _fixture(root / f"{stem}.vert", vulkan_draw.helper_vertex(location))
    scalar = variant.startswith("scalar-")
    variant = variant.removeprefix("scalar-")
    return _fixture(
        root / f"{stem}.vert",
        (
            vulkan_draw.point_vertex(location)
            if variant == "point-coordinate"
            else vulkan_draw.vertex(
                location,
                variable_w=variant == "noperspective-interpolation",
                conservative_depth=variant == "conservative-depth",
                multisample=variant == "multisample",
                centroid=variant == "centroid-interpolation",
                scalar=scalar,
                route=variant if variant in _ROUTES else "",
            )
        ),
    )


def _ray_fixture_builder():
    """Share validated companion modules within one batch of ray draws."""
    modules = {}

    def build(source, shader, *, environment):
        key = source.suffix, environment, shader
        if key in modules:
            return modules[key], ""

        # _fixture derives the binary path from the source name. Give every
        # successful build a distinct path even when a caller reuses a name.
        path = source.with_name(f"{len(modules)}-{source.name}")
        module, reason = _fixture(path, shader, environment=environment)
        if module:
            modules[key] = module
        return module, reason

    return build


def _fixture(source: Path, shader: str, *, environment=validators.SPIRV_ENVIRONMENT):
    """Build and validate the exact fixture module used by the driver."""
    root = source.parent
    binary = source.with_suffix(".spv")
    source.write_text(shader)
    label = {
        ".rcall": "callable",
        ".rgen": "ray generation",
        ".rmiss": "miss",
        ".rint": "intersection",
        ".rchit": "closest hit",
        ".rahit": "any hit",
        ".mesh": "mesh",
        ".vert": "vertex",
        ".geom": "geometry",
        ".tesc": "tessellation control",
        ".tese": "tessellation evaluation",
        ".spvasm": "tessellation evaluation",
        ".task": "task",
        ".frag": "fragment",
    }[source.suffix]
    build = (
        ("spirv-as", [source, "-o", binary])
        if source.suffix == ".spvasm"
        else ("glslangValidator", ["-V", source, "-o", binary])
    )
    for tool, args in (build, ("spirv-val", [binary])):
        command = validators.command(tool)
        if not command:
            return None, f"the {label} fixture requires {tool}"
        verdict = validators.run(
            [*command, "--target-env", environment, *args], str(root)
        )
        if not verdict.accepted:
            return None, f"the {label} fixture failed {tool}\n{verdict.log[:400]}"
    return binary, ""


def _lower_wgsl_mask(source: str, location: int):
    """Naga 30 emits scalar SPIR-V SampleMask, forbidden by VUID-SampleMask-SampleMask-04359.

    Its HLSL writer emits SV_Coverage. Feed that output unchanged to DXC, which
    produces the required one-word array on both input and output.
    """
    from tests.conformance.interface import InterfaceChanged

    naga = validators.command("naga")
    if not naga or not lowering.can_lower("hlsl"):
        return "", "WGSL sample masks require naga, dxc and spirv-dis"
    with TemporaryDirectory(prefix="crosstl-mask-") as folder:
        Path(folder, "probe.wgsl").write_text(source, encoding="utf-8")
        compiled = validators.run(
            [*naga, "--shader-model", "60", "probe.wgsl", "probe.hlsl"], folder
        )
        output = Path(folder, "probe.hlsl")
        if not compiled.accepted or not output.is_file():
            return (
                "",
                f"naga could not lower the WGSL sample mask to HLSL: {compiled.log}",
            )
        code = output.read_text(encoding="utf-8")

    # DXC assigns location zero to a lone varying regardless of its semantic
    # index. Check the actual entry input that naga wrote before that renumbering.
    entries = re.findall(r"^\w+\s+(\w+)\(\s*(FragmentInput_\w+)\s+\w+\s*\)", code, re.M)
    if len(entries) != 1:
        return "", "expected one naga fragment entry with a stage input"
    symbol, inputs = entries[0]
    fields = re.search(rf"^struct {inputs}\s*\{{([^{{}}]*)\}};", code, re.M)
    if not fields:
        return "", "could not identify naga fragment input fields"
    if re.findall(r"\bfloat2\s+\w+\s*:\s*(\w+)", fields[1]) != [f"LOC{location}"]:
        raise InterfaceChanged(
            f"Expected one WGSL vec2<f32> input at location {location}"
        )
    return lowering.lower(
        "hlsl", code, symbol, stage="fragment", debug=False, keep_bindings=True
    )


def _lower(
    language: str, source: str, profile: str, stage="fragment", *, shift_scene=False
):
    if language == "spirv":
        return source, ""
    if language == "gles":
        # Use glslang with the original #version and precision declarations.
        if stage != "fragment" or profile or source != lowering.vulkan_glsl(source):
            return "", "Expected an unchanged ES fragment shader"
        language = "glsl"
    if not lowering.can_lower(language):
        return "", f"the {language} compiler or spirv-dis is unavailable"
    symbol = "main"
    if language == "hlsl":
        symbol = validators.hlsl_entry(source, stage)
    elif language == "slang":
        symbol = validators.slang_entry(source, stage)
    return lowering.lower(
        language,
        source,
        symbol,
        stage=stage,
        capture_position=stage == "vertex",
        shift_scene=shift_scene,
        debug=False,
        keep_bindings=True,
        rust_profile=profile,
    )


def _supported_module(
    assembly: str,
    profile: str,
    name: str = "fragment",
    *,
    parameters=False,
    language="",
) -> bool:
    """Require only the exact capabilities and extensions the worker enables."""
    capabilities = set(re.findall(r"^\s*OpCapability (\w+)", assembly, re.M))
    extensions = set(re.findall(r'^\s*OpExtension "([^"]+)"', assembly, re.M))
    required = {"Shader"}
    if language == "gles" and (
        (
            name not in _ES_PAIRS
            and not vulkan_derivatives.opcode(language, name)
            and not vulkan_interpolants.opcode(language, name)
        )
        or profile
        or parameters
        or re.findall(r"^\s*OpSource (.*)$", assembly, re.M)
        not in (["ESSL 310"], ["ESSL 320"])
    ):
        return False
    if _helper_query(name, language):
        return (
            not profile
            and not parameters
            and capabilities == {"Shader", "DemoteToHelperInvocation"}
            and extensions == {"SPV_EXT_demote_to_helper_invocation"}
        )
    if parameters:
        required.add("DrawParameters")
    if name == vulkan_geometry.STREAMS or name in vulkan_emissions.STREAMS:
        required.add("GeometryStreams")
    if name in ("clip-distance", "cull-distance"):
        required.add(vulkan_vertices.EXTRA[name])
    if (
        name in vulkan_geometry.TOPOLOGIES
        or name in vulkan_tessellation.EVALUATIONS
        or name in vulkan_control.PROBES
    ):
        # Geometry and Tessellation each imply Shader. glslang and DXC can omit it.
        required.add(
            "Geometry" if name in vulkan_geometry.TOPOLOGIES else "Tessellation"
        )
        if not profile and "Shader" not in capabilities:
            required.remove("Shader")
    if name in vulkan_mesh.PROBES or name in vulkan_task.PROBES:
        required.add("MeshShadingEXT")
        if "SPV_EXT_mesh_shader" not in extensions:
            return False
        extensions.remove("SPV_EXT_mesh_shader")
        # Slang declares the Vulkan 1.2 output capabilities. DXC uses
        # Geometry or MultiViewport for the same per-primitive writes.
        if language == "hlsl":
            if name in ("mesh-primitive-id", "mesh-layer"):
                required.add("Geometry")
            elif name == "mesh-viewport-index":
                required.add("MultiViewport")
        elif language == "slang":
            if name == "mesh-layer":
                required.add("ShaderLayer")
            elif name == "mesh-viewport-index":
                required.add("ShaderViewportIndex")
        if profile:
            # SPIR-V 1.5 has the Vulkan memory model in core.
            required.add("VulkanMemoryModel")
            return (
                profile == rustgpu.DRAW_PROFILES.get(name)
                and capabilities == required
                and not extensions
            )
        if "Shader" not in capabilities:
            required.remove("Shader")
    if name == "primitive-id":
        required.add("Geometry")
    # Slang's SPIR-V 1.5 uses the dedicated capabilities. The vertex
    # fixture requires the corresponding Vulkan 1.2 feature in both cases.
    if name == "layer":
        required.add("ShaderLayer" if "ShaderLayer" in capabilities else "Geometry")
    if name == "view-index":
        required.add("MultiView")
    if name == "stencil-export":
        required.add("StencilExportEXT")
        if "SPV_EXT_shader_stencil_export" not in extensions:
            return False
        extensions.remove("SPV_EXT_shader_stencil_export")
    if name == "viewport-index":
        required.add(
            "ShaderViewportIndex"
            if "ShaderViewportIndex" in capabilities
            else "MultiViewport"
        )
    if name in ("sample-index", "sample-interpolation"):
        required.add("SampleRateShading")
    if name in vulkan_interpolants.NAMES and "InterpolationFunction" in capabilities:
        required.add("InterpolationFunction")
    derivative = vulkan_derivatives.opcode(language, name)
    # An omitted derivative can also lose its capability. A validated
    # shader with fewer requirements can still expose wrong pixel values.
    if derivative and "DerivativeControl" in capabilities:
        required.add("DerivativeControl")
    if profile:
        expected_profile = (
            vulkan_projections.profile(language, name)
            if derivative
            else rustgpu.DRAW_PROFILES.get(name)
        )
        if profile != expected_profile:
            return False
        required.add("VulkanMemoryModel")
        return capabilities == required and extensions == {
            "SPV_KHR_vulkan_memory_model"
        }
    if language == "spirv" and (parameters or name == "view-index"):
        # glslang uses core SPIR-V 1.3. Older translations also declare
        # the extension. Both require the exact capability and device feature.
        if not extensions:
            return capabilities == required and bool(
                re.search(r"^; Version: 1\.[3-6]$", assembly, re.M)
            )
        extension = (
            "SPV_KHR_multiview"
            if name == "view-index"
            else "SPV_KHR_shader_draw_parameters"
        )
        return capabilities == required and extensions == {extension}
    return capabilities == required and not extensions


@dataclass(frozen=True)
class _Module:
    binary: Path
    symbol: str
    geometry: bool
    block_members: int
    parameters: bool
    mode_kept: bool = True
    position: tuple[str, ...] = ()


@dataclass(frozen=True)
class _MeshReference:
    """The input and fixed reader of a Rust point or line draw, independent of the translation."""

    source: str
    profile: str
    module: _Module
    reader: Path
    route: str

    def receipt(self, name: str, record: dict, expected: bytes, actual: bytes) -> str:
        if (
            self.profile != rustgpu.MESH_POINTS_LINES
            or self.profile != rustgpu.MESH_PROFILES.get(name)
            or self.route != "mesh-points-lines"
            or record.get("runtime") != "vulkan-lavapipe"
            or not isinstance(record.get("device"), str)
            or not record["device"].strip()
            or not self.source.strip()
            or not self.module.symbol
            or len(expected) != 256
            or len(actual) != len(expected)
            or expected == actual
        ):
            return ""
        try:
            compilers = tuple(
                validators.version(tool)
                for tool in (
                    "rust-gpu",
                    "glslangValidator",
                    "spirv-as",
                    "spirv-dis",
                    "spirv-val",
                )
            )
            binaries = self.module.binary.read_bytes(), self.reader.read_bytes()
        except (OSError, subprocess.SubprocessError, UnicodeError):
            # A missing receipt must never hide or merge the failure itself.
            return ""
        if (
            not all(isinstance(value, str) and value.strip() for value in compilers)
            or not all(binaries)
            or not re.fullmatch(r"rust-gpu [^?()\s]+ \(rustc .+\)", compilers[0])
        ):
            return ""
        fields = (
            name,
            self.source,
            self.profile,
            *rustgpu.DRAW_FLAGS[self.profile],
            *compilers,
            self.module.symbol,
            self.route,
            str(self.module.geometry),
            str(self.module.parameters),
            record["runtime"],
            record["device"],
        )
        return _draw_digest(fields, *binaries, expected, actual)


def _draw_digest(fields, *buffers):
    digest = hashlib.sha256()
    for data in (*map(str.encode, fields), *buffers):
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


def depth_profile(language, name):
    profile = rustgpu.DRAW_PROFILES.get(name, "") if language == "rust" else ""
    return name in DEPTH_DRAWS and _supported(language, profile, name, paired=True)


def fragment_reference(source, target, category, name, detail):
    """Recognize the exact native depth diagnostic without loading a graphics driver."""
    if name not in DEPTH_DRAWS or category != PROBES[name] or source == target:
        return False
    if not all(depth_profile(language, name) for language in (source, target)):
        return False
    match = re.fullmatch(
        r"depth pixel \(([0-3]), [0-3]\): expected (0x[0-9a-f]{8}), observed (0x[0-9a-f]{8}) "
        rf"\(Vulkan fragment reference {source} {name} [0-9a-f]{{64}}\)",
        detail,
    )
    if not match or match[2] == match[3]:
        return False
    return int(match[2], 16) == depth_word(name, int(match[1]))


def depth_word(name, column):
    return int.from_bytes(struct.pack("<f", DEPTH_DRAWS[name][column]), "little")


@dataclass(frozen=True)
class _FragmentReference:
    """Identify the native draw independently of its translation."""

    language: str
    source: str
    profile: str
    module: _Module
    vertex: Path

    def _digest(self, name, record, *buffers):
        if (
            name not in DEPTH_DRAWS
            or not _supported(self.language, self.profile, name, paired=True)
            or not self.source.strip()
            or not self.module.symbol
            or record.get("runtime") != "vulkan-lavapipe"
            or not isinstance(record.get("device"), str)
            or not record["device"].strip()
        ):
            return ""
        tools = tuple(
            dict.fromkeys(
                (
                    *compilers(self.language, name),
                    "glslangValidator",
                    "spirv-dis",
                    "spirv-as",
                    "spirv-val",
                )
            )
        )
        try:
            versions = tuple(validators.version(tool) for tool in tools)
            fragment = self.module.binary.read_bytes()
            vertex = self.vertex.read_bytes()
        except (OSError, subprocess.SubprocessError, UnicodeError):
            return ""
        if not (
            vertex
            and fragment
            and all(isinstance(value, str) and value.strip() for value in versions)
            and (
                self.language != "rust"
                or re.fullmatch(r"rust-gpu [^?()\s]+ \(rustc .+\)", versions[0])
            )
        ):
            return ""
        fields = (
            name,
            self.language,
            self.source,
            self.profile,
            *rustgpu.DRAW_FLAGS.get(self.profile, ()),
            *tools,
            *versions,
            self.module.symbol,
            str(self.module.geometry),
            str(self.module.parameters),
            record["runtime"],
            record["device"],
        )
        return _draw_digest(fields, fragment, vertex, *buffers)

    def receipt(self, name, record, expected, actual):
        if not _depth_difference(expected, actual):
            return ""
        return self._digest(name, record, expected, actual)

    def translated(self, row, index, records, outputs):
        """Bind a failed translation to a successful original, keeping the two digests separate."""
        before, after = f"{index:05d}-native", f"{index:05d}-translated"
        native, target = records[before], records[after]
        original = native.get("execution") or {}
        translated = target.get("execution") or {}
        if (
            row.feature.language != self.language
            or not row.sources
            or row.sources[0] != self.source
            or native["outcome"] != "preserved"
            or target["outcome"] != "preserved"
            or native.get("runtime") != "vulkan-lavapipe"
            or target.get("runtime") != native["runtime"]
            or original.get("status") != "executed"
            or translated.get("status") != "executed"
            or original.get("runtime") != translated.get("runtime")
            or original.get("device") != translated.get("device")
            or before not in outputs
            or after not in outputs
        ):
            return
        a, b = outputs[before].tobytes(), outputs[after].tobytes()
        name = row.feature.name
        if not _depth_difference(a, b) or a != expected(name).tobytes():
            return
        if identity := self._digest(name, original, a):
            target["depth_receipt"] = (
                f"Vulkan depth comparison {self.language} to {row.into or self.language} {name} "
                f"(reference {identity}, result {hashlib.sha256(b).hexdigest()})."
            )


def _depth_difference(expected, actual):
    return (
        len(expected) == len(actual) == 320
        and actual[:256] == expected[:256]
        and actual != expected
    )


def _module(
    folder: Path,
    language: str,
    source: str,
    name: str,
    uv_location: int,
    profile: str,
    origin: str = "",
    scalar: bool = False,
    visible: bool = False,
    input_points: int = 3,
):
    """Only validated, reflected SPIR-V without host resource requirements can be drawn."""
    from tests.conformance import validators as checks
    from tests.conformance.interface import InterfaceChanged

    vertex = name in vulkan_vertices.PROBES
    geometry_probe = name in vulkan_geometry.TOPOLOGIES
    evaluation = name in vulkan_tessellation.EVALUATIONS
    mesh = name in vulkan_mesh.PROBES
    stage = "geometry" if geometry_probe else "vertex" if vertex else "fragment"
    task = name in vulkan_task.PROBES
    if task:
        stage = "task"
        if language == "rust" and (
            not profile or profile != rustgpu.TASK_PROFILES.get(name)
        ):
            return None, {
                "outcome": "unavailable",
                "message": "Expected a Vulkan 1.2 rust-gpu task profile",
            }
    if mesh:
        stage = "mesh"
        if language == "rust" and profile != rustgpu.MESH_PROFILES[name]:
            return None, {
                "outcome": "unavailable",
                "message": "Expected the Vulkan 1.2 rust-gpu mesh profile",
            }
    if name in vulkan_control.PROBES:
        stage = "tessellation-control"
        if language == "rust" and (
            not profile or profile != rustgpu.CONTROL_PROFILES.get(name)
        ):
            return None, {
                "outcome": "unavailable",
                "message": "Expected the optimized rust-gpu control profile",
            }
    if evaluation:
        stage = "tessellation-evaluation"
        if language == "rust" and profile != rustgpu.EVALUATION_CORE:
            return None, {
                "outcome": "unavailable",
                "message": "Expected the optimized rust-gpu evaluation profile",
            }
    dxc_patch = name == vulkan_tessellation.PATCH_INPUT and language in (
        "hlsl",
        "slang",
    )
    if dxc_patch and not vulkan_tessellation.patch_domain(
        source, domain_only=origin == "crossgl"
    ):
        return None, {
            "outcome": "interface-changed",
            "message": "Expected three control points and a matching triangle hull",
        }
    signature = vulkan_control.EXTRA if dxc_patch else name
    if slang_reference(language, name):
        if profile != "hlsl":
            return None, {
                "outcome": "unavailable",
                "message": "Expected the Slang HLSL target",
            }
        # Check both declarations. A renamed semantic can compile to the
        # same location, and the Vulkan draw only sees DXC's numbering.
        if not vulkan_control.semantics(
            source, signature, domain=dxc_patch and origin == "crossgl"
        ):
            return None, {
                "outcome": "interface-changed",
                "message": "Unexpected Slang control point or patch semantic",
            }
        source, reason = validators.checked_slang_hlsl(source, stage=stage)
        if not source:
            role = "domain" if dxc_patch else "hull"
            return None, {
                "outcome": "unavailable",
                "message": f"Slang {role} via HLSL and DXC: {reason}",
            }
        if dxc_patch and not vulkan_tessellation.patch_domain(
            source, intermediate=True
        ):
            return None, {
                "outcome": "interface-changed",
                "message": (
                    "Expected three control points in the Slang domain intermediate"
                ),
            }
        language, profile = "hlsl", ""
    if language in ("hlsl", "slang"):
        code = re.sub(r"//[^\n]*|/\*.*?\*/", " ", source, flags=re.S)
    if dxc_patch or vulkan_control.direct_hull(language, name):
        if not vulkan_control.semantics(
            code,
            signature,
            domain=dxc_patch and origin == "crossgl",
            indexed_export=origin in ("rust", "spirv-import")
            and name in vulkan_control.MODES,
        ):
            return None, {
                "outcome": "interface-changed",
                "message": "Unexpected control point or patch semantic",
            }
    elif (geometry_probe or evaluation) and language in ("hlsl", "slang"):
        if evaluation and not vulkan_tessellation.control_modes(code, name):
            return None, {
                "outcome": "interface-changed",
                "message": "Expected equal spacing and a matching hull topology",
            }
        # DXC can renumber a single input. Preserve the source array's
        # semantic, including when it is a member of a structure array.
        semantic = (
            "POSITION" if (origin or language) in ("hlsl", "slang") else "TEXCOORD"
        )
        semantics = re.findall(
            r"\bFLOAT4\s+\w+\s*(?:\[\d+\]\s*)?:\s*(\w+)", code.upper()
        )
        if [item for item in semantics if not item.startswith("SV_")] not in (
            [semantic],
            [semantic + "0"],
        ):
            return None, {
                "outcome": "interface-changed",
                "message": f"Expected one {semantic}0 geometry input",
            }
    elif mesh and language in ("hlsl", "slang"):
        if not vulkan_mesh.semantics(code, name, origin):
            return None, {
                "outcome": "interface-changed",
                "message": "Unexpected mesh primitive semantic",
            }
    elif vertex and language in ("hlsl", "slang"):
        semantics = re.findall(r"\bFLOAT4\s+\w+\s*:\s*(\w+)", code.upper())
        # Explicit source location zero maps to TEXCOORD0. A named
        # DirectX position or the template's default attribute uses POSITION.
        semantic = (
            "TEXCOORD"
            if origin in ("glsl", "gles", "spirv", "rust", "wgsl")
            else "POSITION"
        )
        if [item for item in semantics if not item.startswith("SV_")] not in (
            [semantic],
            [semantic + "0"],
        ):
            return None, {
                "outcome": "interface-changed",
                "message": f"Expected one {semantic}0 input",
            }
    elif not task and language in ("hlsl", "slang"):
        # With a single varying DXC can also number TEXCOORD1 as 0.
        # Check the template semantic before relying on its Vulkan location.
        kind = "FLOAT" if scalar else "FLOAT2"
        uv = re.findall(rf"\b{kind}\s+\w+\s*:\s*(\w+)", code.upper())
        if name == "point-coordinate" and language == "slang":
            if uv.count("SV_POINTCOORD") != 1:
                return None, {
                    "outcome": "interface-changed",
                    "message": "Expected one SV_PointCoord input",
                }
            uv.remove("SV_POINTCOORD")
        if uv not in (["TEXCOORD"], ["TEXCOORD0"]):
            return None, {
                "outcome": "interface-changed",
                "message": "Expected one TEXCOORD0 input",
            }
    if _wgsl_mask(language, name):
        try:
            text, reason = _lower_wgsl_mask(source, uv_location)
        except InterfaceChanged as error:
            return None, {"outcome": "interface-changed", "message": str(error)}
        uv_location = 0
    else:
        text, reason = _lower(language, source, profile, stage)
    if not text:
        return None, {"outcome": "unavailable", "message": reason}
    folder.mkdir()
    path = folder / f"{stage}.spvasm"
    binary = folder / f"{stage}.spv"
    path.write_text(text)
    environment = validators.spirv_environment([text])
    results, _ = checks.validate(path, "spirv", binary, "main", environment=environment)
    if results[-1].status != "accepted":
        status = results[-1].status
        return None, {
            "outcome": "invalid" if status == "rejected" else status,
            "validation": [result.to_json() for result in results],
        }
    # Inspect the same binary as the driver. In particular an assembly probe
    # may use symbolic IDs, comments or arbitrary instruction whitespace.
    module = folder / "checked.spvasm"
    dis = validators.command("spirv-dis")
    if not dis:
        return None, {"outcome": "unavailable", "message": "needs spirv-dis"}
    verdict = validators.run([*dis, "--raw-id", binary, "-o", module], str(folder))
    if not verdict.accepted or not module.is_file():
        return None, {"outcome": "harness-error", "message": verdict.log}
    assembly = module.read_text()
    # A missing primitive input can remove the Geometry capability too.
    # Diagnose the actual layout change before checking device requirements.
    block_members = 0
    parameters = False
    retained = True
    position = ()
    try:
        if mesh:
            symbol = vulkan_mesh.entry(
                assembly, name, uv_location, language=language, visible=visible
            )
        elif name in vulkan_control.PROBES:
            symbol = vulkan_control.entry(
                assembly,
                name,
                language,
                supplied=input_points,
                hull=origin == "crossgl",
                origin=origin,
            )
        elif evaluation:
            symbol, block_members = vulkan_tessellation.entry(assembly, name, language)
        elif geometry_probe:
            symbol, ids = vulkan_geometry.interface(assembly, name, language)
            if name in vulkan_geometry.FEEDBACK:
                position = (*ids, environment)
        elif task:
            symbol = vulkan_task.entry(assembly, name, language=language)
        elif vertex:
            symbol, block_members, parameters = vulkan_vertices.entry(
                assembly, name, language, origin
            )
        else:
            symbol, retained = _fragment(
                assembly,
                name,
                uv_location,
                scalar,
                vulkan_interpolants.opcode(language, name),
                companion=visible,
                query=_helper_query(name, language),
                language=language,
            )
    except (
        vulkan_interpolants.UnsafePosition,
        vulkan_derivatives.UnverifiedQuad,
    ) as error:
        return None, {"outcome": "unavailable", "message": str(error)}
    except InterfaceChanged as error:
        return None, {"outcome": "interface-changed", "message": str(error)}
    except _MissingStencilMode as error:
        # DXC and slangc can omit this on legal SV_StencilRef outputs.
        # Preserve the compiler failure and never submit such a binary.
        if language in ("hlsl", "slang"):
            return None, {
                "outcome": "invalid",
                "message": f"{validators.TOOLS[language]}: {error}",
            }
        return None, {"outcome": "interface-changed", "message": str(error)}
    except vulkan_vertices.IndirectOutput as error:
        return None, {"outcome": "unavailable", "message": str(error)}
    if not _supported_module(
        assembly, profile, name, parameters=parameters, language=language
    ):
        return None, {
            "outcome": "unavailable",
            "message": (
                "graphics draw needs additional Vulkan capabilities or extensions"
            ),
        }
    # The fixed PrimitiveId fragment reader itself declares Geometry.
    geometry = name == "mesh-primitive-id" or bool(
        re.search(r"^\s*OpCapability Geometry$", assembly, re.M)
    )
    mode_kept = retained and vulkan_derivatives.keeps_mode(
        assembly, vulkan_derivatives.opcode(language, name)
    )
    return (
        _Module(
            binary, symbol, geometry, block_members, parameters, mode_kept, position
        ),
        {},
    )


def _alternate_centroid(words, inputs, scalar=False):
    # Vulkan permits another interpolation position inside both the pixel and
    # its triangle. Such draws are inconclusive, never a numerical match. The
    # untouched samples and non-UV channels still have to match bit for bit.
    for i, (pixel, wanted) in enumerate(
        zip(words.reshape(-1, 4), inputs.reshape(-1, 4))
    ):
        if (pixel == wanted).all():
            continue
        # Only a covered sample has a zero third component.
        if wanted[2] != 0 or (pixel[2:] != wanted[2:]).any():
            return False
        y, x = divmod(i % 16, 4)
        u, v = map(float, pixel[:2].view("<f4"))
        if scalar:
            # The exact position cannot be reconstructed from u + 4v. Keep
            # any point in the strip's projected range inconclusive.
            start = 0.9375 if x == 3 else 0.0
            if pixel[1] != wanted[1] or not y + start <= u <= y + start + 1.0625:
                return False
            continue
        # The quad occupies 1/16 of the image and its diagonal separates
        # the top two covered samples from the bottom two.
        local = (u - (0.9375 if x == 3 else 0.0)) * 16
        if not (0 <= local <= 1 and y <= 4 * v <= y + 1):
            return False
        if (y < 2 and local + v > 1) or (y >= 2 and local + v < 1):
            return False
    return True


def _first_control_patch(name, key):
    return 2 if name == vulkan_control.EVEN and key.startswith("visible-") else 0


def _has_depth(name):
    return name in _DEPTH_ATTACHMENT or name == vulkan_clip.LABEL


def _readback(
    job,
    record,
    key,
    outputs,
    name,
    runtime,
    language="",
    mode_kept=True,
    reference=None,
    input_points=3,
    clockwise=False,
    *,
    single_first=False,
):
    import numpy as np

    if record["status"] != "executed":
        return dict(outcome=record["status"], execution=record)
    if record.get("runtime") != runtime.id or runtime.expect not in record.get(
        "device", ""
    ):
        return dict(outcome="harness-error", message="wrong Vulkan device")
    path = job.parent / "pixels.bin"
    data = path.read_bytes() if path.is_file() else b""
    inputs = expected(
        name,
        language,
        first_patch=_first_control_patch(name, key),
        input_points=input_points,
        clockwise=clockwise,
        single_first=single_first,
        visible=name in vulkan_geometry.STRIPS and key.startswith("visible-"),
        feedback=key.startswith("feedback-"),
    )
    stencil = name == "stencil-export"
    if len(data) != (256 + 16 if stencil else inputs.nbytes):
        return dict(outcome="harness-error", message="incomplete fragment readback")
    if stencil:
        # Widen each S8 byte to a comparison word, preserving pixel order.
        color = np.frombuffer(data, "<u4", count=64)
        words = np.concatenate((color, np.frombuffer(data, "u1", offset=256)))
    else:
        words = np.frombuffer(data, "<u4")
    differs = not np.array_equal(words, inputs)
    if (
        differs
        and (name in vulkan_tessellation.EVALUATIONS or name in vulkan_control.PROBES)
        and vulkan_tessellation.alternate(name, words, inputs)
    ):
        return dict(
            outcome="unavailable",
            message="tessellator emitted a different legal corner order",
            execution=record,
        )
    if (
        name in _CENTROIDS
        and differs
        and _alternate_centroid(
            words,
            inputs,
            name in vulkan_interpolants.CENTROIDS
            and vulkan_interpolants.scalar(language, name),
        )
    ):
        return dict(
            outcome="unavailable",
            message="centroid position differs within the covered triangle",
            execution=record,
        )
    if not mode_kept and (not differs or key.endswith("-native")):
        # Matching slopes do not prove that the right derivative mode ran.
        operation = (
            "interpolation" if name in vulkan_interpolants.NAMES else "derivative"
        )
        if name in (HELPER, _HELPER_LANES, vulkan_helper_lane.LABEL):
            operation = HELPER
        return dict(
            outcome="unavailable",
            message=f"could not confirm the requested SPIR-V {operation} instruction",
            execution=record,
        )
    outputs[key] = words
    if key.endswith("-native") and differs:
        i = int(np.flatnonzero(words != inputs)[0])
        if key.startswith("feedback-") and name == vulkan_geometry.STREAMS:
            label = f"stream {i//32} position {i%32//4} component {i%4}"
        elif key.startswith("feedback-"):
            label = f"geometry feedback position {i//4} component {i%4}"
        elif (_has_depth(name) or stencil) and i >= 64:
            pixel = i - 64
            aspect = "stencil" if stencil else "depth"
            label = f"{aspect} pixel ({pixel%4}, {pixel//4})"
        else:
            target, pixel = divmod(i // 4, 16)
            plane = "sample" if name in _SAMPLES else "color"
            if name == "layer":
                plane = "layer"
            if name == "view-index":
                plane = "view"
            label = f"{plane} {target} pixel ({pixel%4}, {pixel//4}) component {i%4}"
        reason = f"{label}: expected {inputs[i]:#010x}, observed {words[i]:#010x}"
        if reference and (
            receipt := reference.receipt(name, record, inputs.tobytes(), data)
        ):
            if isinstance(reference, _FragmentReference):
                if reference.language == language:
                    reason += (
                        f" (Vulkan fragment reference {language} {name} {receipt})"
                    )
            elif language == "rust":
                reason += f" (mesh reference {receipt})"
        return dict(
            outcome="diverged",
            numericalMatch=False,
            comparison={"reason": reason},
            execution=record,
        )
    return dict(outcome="preserved", execution=record)


def _variant(name):
    if name in vulkan_vertices.EXTRA:
        return "capture-extra"
    if (
        name in vulkan_vertices.PROBES
        or name in vulkan_tessellation.EVALUATIONS
        or name in vulkan_control.PROBES
    ):
        return "capture"
    if name in _SAMPLE_BUILTINS:
        return "multisample"
    if name in vulkan_interpolants.CENTROIDS:
        return "centroid-interpolation"
    if name in (
        "noperspective-interpolation",
        "centroid-interpolation",
        "conservative-depth",
        "point-coordinate",
        "layer",
        "viewport-index",
    ):
        return name
    return "fixed"


def draw_sources(row):
    """Emission function probes only write a position in the separate draw."""
    if row.feature.name in vulkan_emissions.FEATURES:
        return row.companion_sources
    return row.sources


def _draw_pairs(items):
    for index, row in items:
        key = f"{index:05d}"
        sources = draw_sources(row)
        yield key, row, sources, False
        if (
            row.feature.name == vulkan_geometry.STREAMS
            or row.feature.name in vulkan_emissions.FEATURES
        ):
            # Also compare the clip positions and primitive boundaries.
            # For two streams the framebuffer sees stream zero only.
            yield "feedback-" + key, row, sources, False
        if row.feature.name == vulkan_tessellation.ISOLINES:
            # Drawing both lines on every patch hides a shader that exchanges
            # their coordinates. Vary the first patch on a second draw with
            # the very same evaluation module and a fresh attachment.
            yield "visible-" + key, row, row.sources, True
        if row.feature.name == vulkan_control.EVEN:
            # Six triangles per patch fit two patches per draw. Reuse
            # the exact same shader with a reader for the last pair.
            yield "visible-" + key, row, row.sources, False
        if row.feature.name in vulkan_mesh.WITH_CONTROL and row.visible_mesh:
            yield "visible-" + key, row, row.visible_mesh, True
        if (
            (
                row.feature.name in FRAGMENT_CONTROLS
                or row.feature.name in vulkan_geometry.STRIPS
            )
            and len(row.companion_sources) == 2
            and all(row.companion_sources)
        ):
            yield "visible-" + key, row, row.companion_sources, True
            if row.feature.name in vulkan_geometry.STRIPS:
                # Homogeneous scaling is invisible after projection. Observe
                # the original geometry operations before perspective division.
                yield "feedback-" + key, row, row.sources, False


def _join_control(index, records, outputs, description, *, prefix="visible-"):
    """Require two verified references and compare every word from both draws."""
    import numpy as np

    for side in ("native", "translated"):
        key = f"{index:05d}-{side}"
        if records[key]["outcome"] != "preserved":
            continue
        visible = prefix + key
        control = records.get(visible)
        if not control:
            records[key] = dict(
                outcome="unavailable", message=f"Missing {description} control"
            )
        elif control["outcome"] != "preserved":
            records[key] = control
        else:
            outputs[key] = np.concatenate((outputs[key], outputs[visible]))


def run(items, selection, root: Path):
    """Return separate draw records. Only immutable compiled modules may be reused."""
    from tests.conformance import runner, runtimes, vulkan_draw
    from tests.conformance import vulkan_geometry as point_reader
    from tests.conformance import vulkan_mesh as mesh_reader
    from tests.conformance import vulkan_patches
    from tests.conformance import vulkan_task as task_reader

    def unavailable(reason):
        return {}, "", {i: reason for i, _ in items}

    if selection != "available" and not any(
        s.startswith("vulkan-") for s in selection.split(",")
    ):
        return unavailable(NOT_SELECTED)
    available = [
        (runtime, device)
        for runtime, device in runner.select_runtimes(selection, ["spirv"])["spirv"]
        if device.available
    ]
    if not available:
        return unavailable("no Vulkan device for graphics comparisons")
    runtime, device = available[0]
    root.mkdir()
    samples, other = [], []
    ray_stages = {
        vulkan_callables.NAME: "callable",
        vulkan_misses.NAME: "miss",
        "miss": "plain-miss",
        "callable": "callee",
        vulkan_payloads.NAME: "payload",
        **vulkan_hits.QUERIES,
        **vulkan_hits.ROUTES,
        **vulkan_hits.TRIANGLE_ROUTES,
    }
    rays = {stage: [] for stage in ray_stages.values()}
    for i, row in items:
        if row.feature.name in ray_stages:
            rays[ray_stages[row.feature.name]].append((i, row))
        elif vulkan_sampling.supports(row.feature, draw=True):
            samples.append((i, row))
        else:
            other.append((i, row))
    items = other
    modules, jobs, records, outputs = {}, {}, {}, {}
    references = {}
    feedback_copy = cache(vulkan_strip_feedback.capture)

    @cache
    def fixture(location, variant):
        if variant in vulkan_mesh.PROBES:
            return _fixture(
                root / f"{variant}-{location}.frag",
                mesh_reader.reader(variant, location=location),
                environment=validators.SPIRV_1_4_ENVIRONMENT,
            )
        if variant == "task-fragment":
            return _fixture(root / "task-color.frag", task_reader.FRAGMENT)
        if variant in ("task-mesh", "task-array"):
            return _fixture(
                root / f"{variant}.mesh",
                task_reader.ARRAY_MESH if variant == "task-array" else task_reader.MESH,
                environment=validators.SPIRV_1_4_ENVIRONMENT,
            )
        if variant == "payload-producer":
            return _fixture(
                root / "payload.task",
                mesh_reader.TASK,
                environment=validators.SPIRV_1_4_ENVIRONMENT,
            )
        if variant == "strip-reader" or variant in vulkan_geometry.QUADRANTS:
            from tests.conformance import vulkan_strips

            if variant == "strip-reader":
                return _fixture(root / "strip-reader.frag", vulkan_strips.FRAGMENT)
            return _fixture(
                root / f"{variant}.vert",
                vulkan_strips.vertex(
                    triangle=variant == "geometry-output-triangle-strip"
                ),
            )
        if variant == "geometry-reader":
            return _fixture(root / "point-reader.frag", point_reader.FRAGMENT)
        if variant in vulkan_geometry.TOPOLOGIES:
            return _fixture(
                root / f"{variant}.vert",
                point_reader.vertex(vulkan_geometry.TOPOLOGIES[variant]),
            )
        if variant == "capture":
            return _fixture(root / "capture.frag", vulkan_draw.CAPTURE_FRAGMENT)
        if variant == "capture-extra":
            return _fixture(
                root / "capture-extra.frag", vulkan_draw.CAPTURE_EXTRA_FRAGMENT
            )
        if variant == "reader":
            return _fixture(root / "samples.frag", vulkan_draw.SAMPLE_READER)
        return _vertex(root, location, variant)

    @cache
    def patch_fixture(filename, shader):
        return _fixture(root / filename, shader)

    def control_observer(name):
        if name == vulkan_control.POINTS:
            return patch_fixture("observe-points.spvasm", vulkan_patches.POINT_OBSERVER)
        if name == vulkan_control.CCW:
            return patch_fixture(
                "observe-order.spvasm", vulkan_patches.WINDING_OBSERVER
            )
        return patch_fixture("observe-spacing.spvasm", vulkan_patches.SPACING_OBSERVER)

    @cache
    def geometry(count, extra):
        return _fixture(
            root / f"capture-{count}-{extra}.geom",
            vulkan_draw.capture_geometry(block_members=count, extra=extra),
        )

    for key_prefix, row, sources, visible in _draw_pairs(items):
        name = row.feature.name
        # The direct function draw uses the graphics probe's helper strips,
        # query and uniform derivative checks, with its own color readback.
        helper_call = name == vulkan_helper_lane.LABEL
        if helper_call:
            name, visible = HELPER, True
        feedback = key_prefix.startswith("feedback-")
        capture = name in vulkan_vertices.PROBES
        topology = vulkan_geometry.TOPOLOGIES.get(name)
        evaluation = name in vulkan_tessellation.EVALUATIONS
        control_probe = name in vulkan_control.PROBES
        input_points = vulkan_control.input_points(row) if control_probe else 3
        clockwise = (
            control_probe
            and (row.direction == "output" or row.feature.language in ("hlsl", "slang"))
            and name != vulkan_control.VERTICES
            and name not in vulkan_control.MODES
        )
        mesh = name in vulkan_mesh.PROBES
        task = name in vulkan_task.PROBES
        source = row.feature.language
        scalar = name in vulkan_interpolants.NAMES and vulkan_interpolants.scalar(
            source, name
        )
        variant = ("scalar-" if scalar else "") + _variant(name)
        if visible and name == HELPER:
            variant = _HELPER_LANES
        for side, language, text in zip(
            ("native", "translated"), (source, row.into or source), sources
        ):
            label = f"{key_prefix}-{side}"
            origin = source
            # The CrossGL domain template retains the POSITION input.
            if side == "translated" and row.direction == "output" and not evaluation:
                origin = "crossgl"
            elif (
                side == "translated"
                and source == "spirv"
                and name in vulkan_control.MODES
            ):
                # Keep imported copies distinct from the DXC reference,
                # even when the two stages share a compilation cache.
                origin = "spirv-import"
            if mesh:
                location = vulkan_mesh.location(name, origin, language)
            elif task:
                location, variant = 0, "task-fragment"
            else:
                location = (
                    0
                    if capture or topology or evaluation or control_probe
                    else _uv_location(source, language)
                )
            profile = row.rust_profile if language == "rust" else ""
            if slang_reference(language, name):
                profile = (
                    row.feature.target if language == source else row.partner_target
                )
            # Naga preserves the original WGSL location in the HLSL semantic.
            # DXC binds that single input at zero after the check in _lower_wgsl_mask.
            fixture_location = 0 if _wgsl_mask(language, name) else location
            helper, reason = fixture(
                fixture_location, name if topology or mesh else variant
            )
            if helper and topology:
                reader, reason = fixture(
                    0,
                    (
                        "strip-reader"
                        if name in vulkan_geometry.QUADRANTS
                        else "geometry-reader"
                    ),
                )
            options = {}
            if helper and task:
                reader_variant = (
                    "task-array"
                    if name in (vulkan_task.ARRAY, vulkan_task.LANES)
                    else "task-mesh"
                )
                options["mesh"], reason = fixture(0, reader_variant)
            if helper and name == "mesh-task-payload":
                options["task"], reason = fixture(0, "payload-producer")
            if helper and name in _SAMPLES:
                options["sample_reader"], reason = fixture(0, "reader")
            module = None
            if not reason:
                # Validate the target spelling and compiler profile, even when
                # the source language uses a different name for the operation.
                operation = vulkan_projections.counterpart(source, name, language)
                # Only the DirectX semantic distinguishes two patch or geometry
                # inputs with identical source. Reuse compiled modules,
                # never a completed draw or its pixel buffer.
                if name == vulkan_tessellation.PATCH_INPUT:
                    # Only CrossGL output has a standalone domain template.
                    origin = (
                        "crossgl"
                        if row.direction == "output" and side == "translated"
                        else ""
                    )
                elif topology or evaluation:
                    origin = "hlsl" if origin in ("hlsl", "slang") else "crossgl"
                    if language not in ("hlsl", "slang"):
                        origin = ""
                elif mesh:
                    # Keep COLOR0 separate from numeric TEXCOORD0 after DXC renumbering.
                    named = vulkan_mesh.named_color(name, origin)
                    origin = (
                        "crossgl" if named and language in ("hlsl", "slang") else ""
                    )
                key = (
                    language,
                    text,
                    operation or name,
                    location,
                    profile,
                    (
                        origin
                        if capture
                        or topology
                        or evaluation
                        or mesh
                        or clockwise
                        or name in vulkan_control.MODES
                        else ""
                    ),
                    scalar,
                    visible and name in (vulkan_mesh.LOCAL, HELPER),
                    input_points,
                )
                if key not in modules:
                    modules[key] = _module(root / f"module-{len(modules)}", *key)
                module, problem = modules[key]
            if module and feedback:
                module, reason = feedback_copy(module)
            if module and capture:
                extra = name if name in vulkan_vertices.EXTRA else ""
                options["capture"], reason = geometry(module.block_members, extra)
            if module and control_probe:
                extra = name == vulkan_control.EXTRA
                patch_first = extra and language in ("hlsl", "slang")
                even = name == vulkan_control.EVEN
                points = name == vulkan_control.POINTS
                if even:
                    vertex, reason = patch_fixture(
                        "patch-even.vert", vulkan_patches.EVEN_CONTROL_VERTEX
                    )
                else:
                    vertex, reason = patch_fixture("patch.vert", vulkan_patches.VERTEX)
                if not reason and name in vulkan_control.MODES:
                    observer, reason = control_observer(name)
                elif not reason:
                    observer, reason = patch_fixture(
                        (
                            f"patch-dxc-{clockwise}.tese"
                            if patch_first
                            else f"patch-{extra}-{clockwise}.tese"
                        ),
                        vulkan_patches.evaluation(
                            patch_output=extra,
                            clockwise=clockwise,
                            patch_first=patch_first,
                        ),
                    )
                if not reason:
                    members = 0 if name in vulkan_control.MODES else 4
                    first = _first_control_patch(name, key_prefix)
                    filename = f"triangles-reader-{members}.geom"
                    if even:
                        filename = f"control-even-{first}.geom"
                    elif points:
                        filename = "control-points.geom"
                    reader, reason = patch_fixture(
                        filename,
                        vulkan_patches.reader(
                            members,
                            points=points,
                            fractional=even,
                            control=True,
                            first_patch=first,
                        ),
                    )
                    options["evaluation"] = (module.binary, observer, reader)
            if module and evaluation:
                domain = vulkan_tessellation.domain(name)
                fractional = name in vulkan_tessellation.SPACING
                hull = language in ("hlsl", "slang") or domain == "isolines"
                vertex, reason = patch_fixture("patch.vert", vulkan_patches.VERTEX)
                if not reason:
                    control_kind = "hull" if hull else "control"
                    patch_input = name == vulkan_tessellation.PATCH_INPUT
                    if patch_input:
                        control_kind = "patch-input-hull" if hull else "patch-input"
                    elif fractional:
                        control_kind = "fractional"
                    elif visible:
                        control_kind = "single-line"
                    control, reason = patch_fixture(
                        f"{domain}-{control_kind}.tesc",
                        vulkan_patches.control(
                            hull_modes=hull,
                            domain=domain,
                            single_first=visible,
                            patch_input=patch_input,
                            fractional=fractional,
                        ),
                    )
                if not reason:
                    count = module.block_members
                    points = name == vulkan_tessellation.POINTS
                    primitive = "points" if points else domain
                    if fractional:
                        primitive = "fractional"
                    reader, reason = patch_fixture(
                        f"{primitive}-reader-{count}.geom",
                        vulkan_patches.reader(
                            count, domain=domain, points=points, fractional=fractional
                        ),
                    )
                    options["evaluation"] = (control, module.binary, reader)
            if reason:
                module, problem = None, {"outcome": "unavailable", "message": reason}
            records[label] = {
                "runtime": runtime.id,
                "outcome": "harness-error",
                **problem,
            }
            if module is None:
                if side == "native":
                    records[f"{key_prefix}-translated"] = {"outcome": "unavailable"}
                    break
                continue
            if task:
                vertex, fragment, route = None, helper, name
                options["task"] = module.binary
            elif evaluation:
                fragment, route = helper, domain
            elif topology:
                vertex, fragment = helper, reader
                options["geometry"] = module.binary
                if name in vulkan_emissions.STREAMS:
                    route = "stream-zero-feedback" if feedback else "stream-zero"
                elif name == vulkan_geometry.STREAMS:
                    route = "streams-feedback" if feedback else "streams"
                else:
                    route = "feedback" if feedback else topology
            elif mesh:
                vertex, fragment, route = None, helper, mesh_reader.route(name)
                options["mesh"] = module.binary
                if side == "native" and profile == rustgpu.MESH_POINTS_LINES:
                    references[label] = _MeshReference(
                        text, profile, module, fragment, route
                    )
            elif control_probe:
                fragment, route = helper, (
                    "control-32" if input_points == 32 else "control"
                )
            elif capture:
                vertex, fragment = module.binary, helper
                route = vulkan_vertices.route(name)
            else:
                vertex, fragment = helper, module.binary
                route = (
                    name
                    if name in _ROUTES
                    or name == "stencil-export"
                    or _helper_query(name, language)
                    else ""
                )
            if side == "native" and name in DEPTH_DRAWS and not route:
                references[label] = _FragmentReference(
                    language, text, profile, module, vertex
                )
            job = vulkan_draw.stage(
                root / label,
                runtime,
                vertex,
                fragment,
                module.symbol,
                2 if name == "multiple-render-targets" else 1,
                vulkan_memory_model=profile in rustgpu.DRAW_FLAGS,
                geometry_shader=module.geometry and not topology,
                draw_parameters=module.parameters,
                depth=_has_depth(name),
                point=name == "point-coordinate",
                standard_samples=name in _STANDARD_SAMPLES,
                route=route,
                **options,
            )
            # Both halves must retain the source overload's component count.
            image = name
            if helper_call:
                image = row.feature.name
            elif visible and not evaluation and name not in vulkan_geometry.STRIPS:
                image = "mesh" if mesh else FRAGMENT_CONTROLS[name]
            jobs[job] = (
                label,
                image,
                source,
                module.mode_kept,
                input_points,
                clockwise,
            )
    if jobs:
        for path, result in zip(jobs, runtimes.execute(device, list(jobs), root)):
            label, name, language, mode_kept, input_points, clockwise = jobs[path]
            records[label].update(
                _readback(
                    path,
                    result,
                    label,
                    outputs,
                    name,
                    runtime,
                    language,
                    mode_kept,
                    reference=references.get(label),
                    single_first=name == vulkan_tessellation.ISOLINES
                    and label.startswith("visible-"),
                    input_points=input_points,
                    clockwise=clockwise,
                )
            )
    for i, row in items:
        reference = references.get(f"{i:05d}-native")
        if isinstance(reference, _FragmentReference):
            reference.translated(row, i, records, outputs)
        if row.feature.name == vulkan_tessellation.ISOLINES:
            _join_control(i, records, outputs, "single-line patch")
        elif row.feature.name == vulkan_control.EVEN:
            _join_control(i, records, outputs, "remaining control patches")
        elif row.feature.name in vulkan_mesh.WITH_CONTROL:
            _join_control(i, records, outputs, "visible mesh")
        elif row.feature.name in vulkan_geometry.STRIPS:
            _join_control(i, records, outputs, "visible strip")
            _join_control(i, records, outputs, "strip feedback", prefix="feedback-")
        elif row.feature.name in vulkan_emissions.FEATURES:
            _join_control(i, records, outputs, "emission feedback", prefix="feedback-")
        elif row.feature.name == vulkan_geometry.STREAMS:
            _join_control(i, records, outputs, "stream feedback", prefix="feedback-")
        elif row.feature.name in FRAGMENT_CONTROLS:
            description = FRAGMENT_CONTROLS[row.feature.name].replace("-", " ")
            _join_control(i, records, outputs, description)
    found = {
        i: (records[f"{i:05d}-native"], records[f"{i:05d}-translated"], outputs)
        for i, _ in items
    }
    ray_fixture = _ray_fixture_builder()
    for stage, launches in rays.items():
        if launches:
            found.update(
                vulkan_callables.run(
                    launches,
                    runtime,
                    device,
                    root / stage,
                    _lower,
                    ray_fixture,
                    stage=stage,
                )
            )
    if samples:
        found.update(
            vulkan_sampling.run(samples, runtime, device, root / "sampling", _fixture)
        )
    return found, runtime.id, {}
