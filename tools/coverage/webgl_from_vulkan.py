"""Compare native Vulkan fragments with the unmodified WebGL 2 translations."""

from __future__ import annotations

import re
import struct
from dataclasses import replace

from . import lowering, validators, vulkan_draws, webgl, webgl_pairs
from .model import PAIR

LANGUAGES = webgl.VULKAN_SOURCES
NAMES = frozenset({"fragment", "multiple-render-targets"})
DEVICES = ("vulkan-lavapipe", webgl.RUNTIME)
RUNTIME = "-to-".join(DEVICES)
NOT_SELECTED = "Lavapipe and the translated WebGL 2 context were not both selected"


def matches(feature, partner):
    return (
        feature.language in LANGUAGES
        and partner.language == "webgl"
        and feature.name in NAMES
        and feature.name == partner.name
        and feature.category == partner.category
        and webgl_pairs._construct(feature)
        and webgl_pairs._construct(partner)
    )


def _original(language, text):
    # These fragment inputs need no rewriting for Vulkan. In particular
    # keep the original GLSL version and the WGSL extension declarations.
    if language == "glsl":
        return text.startswith("#version 460\n") and lowering.vulkan_glsl(text) == text
    if language == "wgsl":
        return "@fragment\n" in text and validators.naga_source(text) == text
    return "float2 uv : TEXCOORD0" in text and (
        ('[shader("fragment")]' in text) == (language == "slang")
    )


def accepts(row):
    source = row.feature.language
    return (
        row.direction == PAIR
        and row.into == "webgl"
        and row.validator == validators.TOOLS["webgl"]
        and not (row.rejected or row.validation_timeout or row.withheld)
        and source in LANGUAGES
        and row.feature.name in NAMES
        and webgl_pairs._construct(row.feature)
        and not (
            row.reference
            or row.partner_target
            or row.companion_sources
            or row.projected_colors
            or row.sampler_colors
        )
        and len(row.sources) == 2
        and all(isinstance(s, str) for s in row.sources)
        and _original(source, row.sources[0])
        and row.sources[1].startswith("#version 300 es\n")
    )


def _originals(items, root):
    """Validate and draw the source once per comparison, including all MRT attachments."""
    from tests.conformance import runtimes, vulkan_draw

    runtime = runtimes.RUNTIMES[DEVICES[0]]
    device = runtimes.provision(runtime)
    if not device.available:
        return {}, device.reason
    root.mkdir()
    vertex, reason = vulkan_draws._vertex(root, 0, "fixed")
    if reason:
        return {}, reason
    modules, jobs, records = {}, {}, {}
    for index, row in items:
        name, language = row.feature.name, row.feature.language
        key = language, row.sources[0], name
        if key not in modules:
            modules[key] = vulkan_draws._module(
                root / f"module-{len(modules)}", *key, 0, ""
            )
        module, problem = modules[key]
        if not module:
            records[index] = problem
            continue
        label = f"{index:05d}-native"
        job = vulkan_draw.stage(
            root / label,
            runtime,
            vertex,
            module.binary,
            module.symbol,
            2 if name == "multiple-render-targets" else 1,
        )
        jobs[job] = index, label, name, language, module.mode_kept
    if jobs:
        replies = runtimes.execute(device, list(jobs), root)
        if len(replies) != len(jobs):
            return {}, "incomplete Vulkan batch"
        for job, reply in zip(jobs, replies):
            index, label, name, language, kept = jobs[job]
            records[index] = vulkan_draws._readback(
                job, reply, label, {}, name, runtime, language, kept
            )
    return records, ""


def _expected(name):
    # Require bit-exact RGBA32F, including signed zero. The Vulkan reader
    # checks its own reference independently before the WebGL comparison.
    return [struct.unpack("<I", struct.pack("<f", x))[0] for x in webgl._pixels(name)]


def native_mismatch(language, category, name, detail):
    """Recognize only the exact rejected component of the indicated native draw."""
    if (
        language not in LANGUAGES
        or name not in NAMES
        or category != webgl_pairs.FRAGMENTS[name]
    ):
        return False
    match = re.fullmatch(
        r"color ([01]) pixel \(([0-3]), ([0-3])\) component ([0-3]): "
        r"expected 0x([0-9a-f]{8}), observed 0x([0-9a-f]{8})"
        rf" {language} {name} Vulkan draw\.",
        detail,
    )
    if not match:
        return False
    plane, x, y, channel = map(int, match.groups()[:4])
    expected = _expected(name)
    slot = plane * 64 + y * 16 + x * 4 + channel
    return (
        slot < len(expected)
        and int(match[5], 16) == expected[slot]
        and match[5] != match[6]
    )


def _judge(row, original, browser, reply):
    from . import execution

    prefix = f"on {RUNTIME}, "
    language, name = row.feature.language, row.feature.name
    observed = original.get("execution") or {}
    device = observed.get("device", "")
    if original["outcome"] in {"preserved", "diverged"} and not (
        observed.get("status") == "executed"
        and observed.get("runtime") == DEVICES[0]
        and isinstance(device, str)
        and device.startswith("llvmpipe")
    ):
        return replace(row, unrun=prefix + "unverified Vulkan device")
    if original["outcome"] != "preserved":
        reason = execution._unran("its native probe", original)
        if original["outcome"] == "diverged":
            reason += f" {language} {name} Vulkan draw."
        return replace(row, unrun=prefix + reason)
    identity = f"Original {language} fragment on {DEVICES[0]} ({device}). WebGL translation on {browser}"
    expected = _expected(name)
    words = reply.get("words")
    if (
        set(reply) == {"rejected"}
        and isinstance(reply["rejected"], str)
        and reply["rejected"]
    ):
        message = f"{execution.REJECTED}\n{reply['rejected'][:400]}"
    elif (
        set(reply) != {"words"}
        or not isinstance(words, list)
        or len(words) != len(expected)
        or any(type(x) is not int or not 0 <= x <= 0xFFFFFFFF for x in words)
    ):
        reason = reply.get("unrun")
        if not isinstance(reason, str) or not reason:
            reason = "incomplete WebGL 2 RGBA32F readback"
        return replace(row, unrun=prefix + reason)
    elif words != expected:
        slot = next(i for i, (a, b) in enumerate(zip(words, expected)) if a != b)
        message = f"{execution.DIVERGED}\nComponent {slot} is {words[slot]:#010x}, expected {expected[slot]:#010x}."
    else:
        return replace(row, runtime=RUNTIME, detail=identity)
    return replace(
        row,
        runtime=RUNTIME,
        outcome="wrong",
        detail=f"{prefix}the translation {message}\n{identity}",
    )


def run(items, root):
    originals, reason = _originals(items, root)
    translated = [(i, replace(row, sources=(row.sources[1],))) for i, row in items]
    browser, replies, error = webgl.read_batch(translated)
    complete = (
        not error
        and browser.startswith("Chromium ")
        and "WebGL 2.0" in browser
        and "SwiftShader" in browser
        and len(replies) == len(items)
    )
    for k, (index, row) in enumerate(items):
        native = originals.get(index)
        reply = replies[k] if complete else None
        if not native or not native.get("outcome"):
            missing = reason or "no native Vulkan fragment readback"
        elif (
            not isinstance(reply, list)
            or len(reply) != 1
            or not isinstance(reply[0], dict)
        ):
            missing = error or "incomplete WebGL 2 comparison"
        else:
            yield index, _judge(row, native, browser, reply[0])
            continue
        yield index, replace(row, unrun=f"on {RUNTIME}, {missing}")
