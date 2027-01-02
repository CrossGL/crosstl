"""Run unmodified graphics probes in headless Chromium on WebGL 2 and SwiftShader.

Set CROSSTL_COVERAGE_PLAYWRIGHT to the playwright-core package installed by
tools/coverage/webgpu/package-lock.json. Use the system Chrome or Chromium,
or the matching headless shell installed by that package. Only a browser
readback with an independently checked reference earns execution credit.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from array import array
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

from . import (
    webgl_control,
    webgl_encoding,
    webgl_invariant,
    webgl_math,
    webgl_operators,
    webgl_textures,
    webgl_types,
    webgl_uniforms,
    webgl_vectors,
)
from .model import Result

RUNTIME = "webgl2-swiftshader"
VULKAN_SOURCES = frozenset({"glsl", "hlsl", "slang", "wgsl"})
VULKAN_QUADS = frozenset(
    {"discard", "front-facing", "flat-interpolation", "fragment-coordinate"}
)
PACKAGE = "CROSSTL_COVERAGE_PLAYWRIGHT"
SCRIPT = Path(__file__).with_name("webgpu") / "webgl.mjs"
VERTEX = {
    "vertex",
    "vertex-index",
    "instance-index",
    "point-size",
    "invariant-position",
}
FRAGMENT = {
    "fragment",
    "discard",
    "fragment-coordinate",
    "front-facing",
    "flat-interpolation",
    "centroid-interpolation",
    "view-index",
    "multiple-render-targets",
    "point-coordinate",
    "fragment-depth",
}
_POSITIONS = (
    (-0.25, 0.5, -0.75, 1),
    (0.25, -0.125, 0.375, 0.5),
    (0.625, -0.625, 0.125, 2),
)


_SCALARS = {
    "operator": (webgl_operators.values, webgl_operators.WITNESSES),
    "control-flow": (webgl_control.values, webgl_control.WITNESSES),
    "type": (webgl_types.values, webgl_types.WITNESSES),
}


@lru_cache(maxsize=len(_SCALARS))
def scalar_results(category):
    """Use all sixteen input pairs and project each result to one RGBA32F pixel."""
    evaluate, witnesses = _SCALARS[category]
    rows = [evaluate(k, ((5 * k) % 16) * 0.5 - 3.75) for k in range(16)]
    values = {}
    for name in rows[0]:
        words = array("f")
        for row in rows:
            item = row[name]
            words.extend(item if name in witnesses else (item, 1, 2, 3))
        values[name] = words.tolist()
    return values


def projection(feature, *, pair=False):
    """The observable color for the exact row template, before translation."""
    if feature.language != "webgl" or feature.target:
        return ""
    if feature.name in webgl_textures.NAMES:
        return webgl_textures.projection(feature)
    if feature.stage == "fragment" and feature.category == "function":
        return webgl_vectors.projection(feature, pair=pair)
    if (
        feature.stage == "compute"
        and feature.category == "resource"
        and feature.signature is None
        and feature.name in webgl_uniforms.NAMES
    ):
        return "vec4(outp[0], 1.0, 2.0, 3.0)"
    if feature.stage != "compute" or feature.category not in _SCALARS:
        return ""
    if feature.name == "early-return" and (feature.signature or feature.counterpart):
        return ""
    if feature.name not in scalar_results(feature.category):
        return ""
    witnesses = _SCALARS[feature.category][1]
    channels = witnesses.get(feature.name, "1.0, 2.0, 3.0")
    return f"vec4(outp[0], {channels})"


def _uniform_inputs(result):
    if (
        result.feature.language == "gles"
        and result.into == "webgl"
        and result.projected_colors
    ):
        return ["fin"]
    color = projection(result.feature, pair=bool(result.into))
    if color and f"color = {color};" in result.sources[0]:
        return re.findall(
            r"uniform (?:float|int|uint) (fin|iin|uin)\[32\];", result.sources[0]
        )
    return []


def accepts(result: Result) -> bool:
    """The other WebGL templates lack observable results or need different draw state."""
    feature = result.feature
    if (
        feature.language != "webgl"
        or feature.target
        or result.into
        or result.direction not in ("input", "output")
    ):
        return False
    names = _uniform_inputs(result)
    if feature.name in webgl_textures.NAMES:
        return names == [webgl_textures.input_name(feature.name)]
    if feature.category == "function":
        return bool(names) and names == [_function_input(feature)]
    if feature.category == "resource" and feature.name in webgl_uniforms.NAMES:
        return (
            names == webgl_uniforms.inputs(feature.name)
            and "layout(std140) uniform Params {" in result.sources[0]
        )
    if names in (["iin"], ["fin"], ["fin", "iin"]):
        return True
    if feature.name in {
        "centroid-interpolation",
        "view-index",
        "invariant-position",
    } and (feature.category != "graphics" or feature.signature or feature.counterpart):
        return False
    return (feature.stage == "vertex" and feature.name in VERTEX) or (
        feature.stage == "fragment" and feature.name in FRAGMENT
    )


def _positions(name):
    for instance in range(2):
        for vertex, (x, y, z, w) in enumerate(_POSITIONS):
            offset = {"vertex-index": vertex, "instance-index": instance}.get(name, 0)
            yield from (2 * x + offset, 2 * y, 2 * z, 2 * w)
            if name == "point-size":
                yield 2
    yield from (-99,) * 4  # untouched words after the transform feedback data


def _pixels(name):
    # All pixel centers, interpolants and depth values are exactly representable.
    # Additional images capture discarded pixels against both backgrounds,
    # both face orientations, both views or the other color attachment.
    count = {
        "discard": 2,
        "front-facing": 2,
        "multiple-render-targets": 2,
        "fragment-depth": 4,
        "view-index": 2,
    }.get(name, 1)
    for image in range(count):
        for y in range(4):
            for x in range(4):
                u, v = (x + 0.5) / 4, (y + 0.5) / 4
                if name == "discard" and u < 0.5:
                    yield from ((-5, -6, -7, -8) if image else (-1, -2, -3, -4))
                elif name == "fragment-depth" and x != image:
                    yield from (-1, -2, -3, -4)  # failed the depth test
                elif name == "view-index":
                    yield from (u, v, image, 1)
                elif name == "centroid-interpolation" and x + y >= 3:
                    # At x+y=3 the center lies outside the triangle. Only the
                    # (3/8,1/8) sample is covered. The resolve averages its
                    # interpolant with three zero samples. Further out none hit.
                    if x + y == 3:
                        yield from ((x + 0.375) / 16, (y + 0.125) / 16, 0, 0.25)
                    else:
                        yield from (0, 0, 0, 0)
                elif name == "fragment-coordinate":
                    yield from (3 * u, 3 * v, 0.5, 1)
                elif name == "flat-interpolation":
                    yield from (0, 2, 0, 1)
                elif name == "point-coordinate":
                    yield from (u, 1 - v, 0.75, 1)
                elif image and name in ("front-facing", "multiple-render-targets"):
                    yield from (v, u, 1, 1)
                else:
                    yield from (u, v, 0, 1)


def _function_input(feature):
    scalar = feature.signature.params[0].type.scalar
    return {"int": "iin", "uint": "uin"}.get(scalar, "fin")


def _samples(feature):
    name = feature.name
    if feature.category == "operator" and name == "unsigned-comparison":
        from .scalar_operators import TIE_INPUT, TIE_LANE

        # Only change the sample whose value is replaced. Keep every other
        # pixel and its unused array elements on the ordinary input ramp.
        rows = [None] * 16
        tail = [(TIE_LANE + 1 + j % 15) % 16 for j in range(1, 32)]
        rows[TIE_LANE] = [TIE_INPUT, *tail]
        return {"iin": rows}
    if name in webgl_textures.NAMES:
        return webgl_textures.cases(name)[0]
    if feature.category == "function" and webgl_vectors.projection(feature):
        return {_function_input(feature): webgl_vectors.cases()[name][0]}
    if name != "short-circuit-logic":
        return None
    from . import execution

    return {
        key: [[v] for v in execution.direct_inputs(name, key)[:16].tolist()]
        for key in ("fin", "iin")
    }


def _run_browser(command, body, env, *, timeout):
    process = subprocess.run(
        command, input=body, text=True, capture_output=True, env=env, timeout=timeout
    )
    if process.returncode:
        raise RuntimeError(process.stderr[:600] or "the WebGL 2 worker stopped")
    return json.loads(process.stdout)


def _readbacks(items):
    configured = os.environ.get(PACKAGE)
    node = shutil.which("node")
    if not node or not configured or not (Path(configured) / "index.mjs").is_file():
        raise RuntimeError(
            f"WebGL 2 needs Node and {PACKAGE} pointing to playwright-core"
        )
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or ""
    requests = [
        {
            "name": r.feature.name,
            **(
                {"fromGles": True}
                if r.feature.language == "gles" and r.into == "webgl"
                else {}
            ),
            **(
                {
                    "vulkanSource": r.feature.language,
                    "vulkanQuad": r.feature.name in VULKAN_QUADS,
                }
                if r.into == "webgl" and r.feature.language in VULKAN_SOURCES
                else {}
            ),
            **(
                {"constantColor": True}
                if r.projected_colors and "color = vec4(0.0);" in r.sources[0]
                else {}
            ),
            "samples": _samples(r.feature),
            "texture": (
                webgl_textures.descriptor(r.feature.name)
                if r.feature.name in webgl_textures.NAMES
                else None
            ),
            "params": (
                webgl_uniforms.parameters(r.feature.name, r.direction)
                if r.feature.name in webgl_uniforms.NAMES
                else None
            ),
            "wordInputs": r.feature.name in webgl_encoding.WORD_INPUTS,
            "wordOutputs": r.feature.name in webgl_encoding.WORD_OUTPUTS,
            "vertex": r.feature.stage == "vertex",
            "inputs": _uniform_inputs(r),
            "roundTrip": r.direction == "input",
            "sources": r.sources,
        }
        for _, r in items
    ]
    # The Vulkan conformance worker may pin lavapipe. Do not redirect ANGLE's
    # own Vulkan loader, and check what the browser actually selected below.
    env = os.environ.copy()
    for key in ("VK_DRIVER_FILES", "VK_ICD_FILENAMES", "VK_ADD_DRIVER_FILES"):
        env.pop(key, None)
    body = json.dumps({"requests": requests, "positions": _POSITIONS})
    data = _run_browser([node, str(SCRIPT), configured, chrome], body, env, timeout=60)
    if not isinstance(data, dict):
        raise RuntimeError("incomplete WebGL 2 results")
    version, renderer, browser = data["version"], data["renderer"], data["browser"]
    if (
        not isinstance(version, str)
        or not version.startswith("WebGL 2.0")
        or not isinstance(renderer, str)
        or "SwiftShader" not in renderer
        or not isinstance(browser, str)
        or not browser
    ):
        raise RuntimeError("expected WebGL 2 on SwiftShader")
    if not isinstance(data["results"], list) or len(data["results"]) != len(items):
        raise RuntimeError("incomplete WebGL 2 results")
    return f"Chromium {browser}. {version}. {renderer}.", data["results"]


def _judge(result, identity, pair, *, device=RUNTIME, projection=""):
    from . import execution

    if (
        not isinstance(pair, list)
        or len(pair) != 2
        or not all(isinstance(r, dict) for r in pair)
    ):
        return replace(result, unrun=f"on {RUNTIME}, incomplete WebGL 2 comparison")
    name = result.feature.name
    if name == "centroid-interpolation" and result.into:
        from . import webgl_centroid

        if reason := webgl_centroid.missing(result, pair):
            return replace(result, unrun=f"on {device}, {reason}")
        identity += " Both centroid inputs and a four-sample partial-pixel control were verified."
    if projection:
        from . import webgl_es_functions

        expected = webgl_es_functions.expected(name, projection)
        if expected is None:
            return replace(result, unrun=f"on {device}, unexpected ES function draw")
    elif name in webgl_textures.NAMES:
        # A pair carrying a companion is the original zero-offset draw.
        # Direct rows and the companion itself use the nonzero literal.
        expected = webgl_textures.cases(name, shifted=not result.companion_sources)[1]
    elif result.into and name in webgl_vectors.DERIVATIVES:
        expected = webgl_vectors.derivative_pixels(
            name, uniform=bool(result.companion_sources)
        )
    elif result.feature.category == "function" and name in webgl_vectors.cases():
        expected = webgl_vectors.cases()[name][1]
    elif result.feature.category == "resource" and name in webgl_uniforms.NAMES:
        expected = webgl_uniforms.expected(name)
    elif _uniform_inputs(result):
        expected = scalar_results(result.feature.category)[name]
    else:
        expected = list(_positions(name) if name in VERTEX else _pixels(name))
    for index, record in enumerate(pair):
        role = "the translation" if index else "its native probe"
        rejected = record.get("rejected")
        if rejected and not index:
            # A browser can reject a reference that both glslang and EGL accepted.
            return replace(
                result,
                unrun=f"on {device}, {role} did not run (invalid)\n{rejected[:400]}",
            )
        if record.get("rebound") and index:
            message = f"{execution.REBOUND}\n{record['rebound']}"
        elif rejected:
            message = f"{execution.REJECTED}\n{rejected[:400]}"
        elif (
            record.get("rebound")
            or record.get("unrun")
            or not isinstance(record.get("values"), list)
            or len(record["values"]) != len(expected)
            or (
                projection
                and any(type(v) not in (float, int) for v in record["values"])
            )
        ):
            reason = (
                record.get("rebound") or record.get("unrun") or "incomplete readback"
            )
            return replace(
                result, unrun=f"on {device}, {role} did not run: {reason[:400]}"
            )
        else:
            values = record["values"]
            if (
                index
                and result.into == "webgl"
                and name in ("view-index", "centroid-interpolation")
                and record.get("control") != expected
            ):
                return replace(
                    result, unrun=f"on {device}, inconclusive WebGL {name} control"
                )
            if name == "view-index" and result.into:
                if (index or result.into == "webgl") and record.get(
                    "multiview"
                ) is not True:
                    return replace(
                        result, unrun=f"on {device}, missing two-view control"
                    )
                if index:
                    identity += (
                        " Two views verified on Mesa layers 1 and 2 and WebGL layers 0 and 1."
                        if result.into == "webgl"
                        else " Two views verified on layers 1 and 2."
                    )
            if not index and name in webgl_math.NAMES:
                slot = webgl_math.native_difference(name, values, expected)
                if slot is None:
                    # The translation must reproduce the native draw on
                    # its own device exactly, including across GL profiles.
                    if result.into:
                        expected, proof = webgl_math.checked_original(
                            name, expected, values, pair[1].get("original")
                        )
                        if expected is None:
                            return replace(result, unrun=f"on {device}, {proof}")
                        identity += " " + proof
                    else:
                        expected = values
                    continue
            elif values == expected:
                if name != "invariant-position":
                    continue
                # Equal position values alone cannot establish invariance.
                if index and result.into:
                    identity += " Checked gl_Position in the ANGLE module and glslang vertex tree."
                if not index and result.into == "webgl":
                    invariant = webgl_invariant.native_position(result)
                elif index and result.into in ("gles", "glsl"):
                    invariant = webgl_invariant.translated_position(result)
                    missing = "The glslang vertex tree for the translation lacks invariant gl_Position."
                else:
                    invariant = webgl_invariant.position(record.get("module"))
                    missing = "The compiled gl_Position output lacks Invariant."
                if invariant:
                    continue
                if invariant is None or not index:
                    return replace(
                        result,
                        unrun=f"on {device}, {role} has no verified invariant position",
                    )
                return replace(
                    result,
                    outcome="wrong",
                    runtime=device,
                    detail=f"on {device}, the translation {execution.LOST_INVARIANCE}\n{missing}\n{identity}",
                )
            else:
                slot = next(
                    i for i, (x, y) in enumerate(zip(values, expected)) if x != y
                )
            detail = f"Component {slot} is {values[slot]}, expected {expected[slot]}."
            if projection:
                detail += f" {name} {projection} draw."
            if not index:
                return replace(
                    result,
                    unrun=f"on {device}, {role} diverged from the expected output\n{detail}",
                )
            message = f"{execution.DIVERGED}\n{detail}"
        return replace(
            result,
            outcome="wrong",
            runtime=device,
            detail=f"on {device}, the translation {message}\n{identity}",
        )
    return replace(
        result,
        runtime=device,
        detail="\n".join(filter(None, (result.detail, identity))),
    )


def run(items, root, workers):
    """Bound shader compilation and draw counts within each browser timeout."""
    for start in range(0, len(items), 128):
        yield from _batch(items[start : start + 128])


def read_batch(items):
    try:
        identity, records = _readbacks(items)
        return identity, records, ""
    except (
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        subprocess.TimeoutExpired,
    ) as error:
        return "", [], str(error)


def _batch(items):
    identity, pairs, error = read_batch(items)
    if not identity:
        for index, result in items:
            yield index, replace(result, unrun=f"on {RUNTIME}, {error}")
        return
    for (index, result), pair in zip(items, pairs):
        yield index, _judge(result, identity, pair)
