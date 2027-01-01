"""Compare Rust image samples in their original programs and at a second mip level."""

import struct
from functools import cache

from . import lowering, rustgpu, validators
from .model import Param, Signature, Type

_IMAGE = "Image!(2D, type=f32, sampled)"
_UV = Param(Type("float", (2,)))
_RGBA = Type("float", (4,))
_COUNTERPART = Signature(_RGBA, (Param(Type.other("sampler2D")), _UV))
_SIGNATURES = {
    "Image::sample": Signature(
        _RGBA, (Param(Type.other(_IMAGE)), Param(Type.other("Sampler")), _UV)
    ),
    "SampledImage::sample": Signature(
        _RGBA, (Param(Type.other(f"SampledImage<{_IMAGE}>")), _UV)
    ),
}


def supports(feature, *, draw=False):
    return (
        feature.language == "rust"
        and feature.stage == "fragment"
        and feature.category == "function"
        and feature.group == "image"
        and feature.name in _SIGNATURES
        and feature.signature == _SIGNATURES[feature.name]
        and feature.spelling == ".sample"
        and feature.crossgl == "texture"
        and feature.counterpart == _COUNTERPART
        and not feature.extension
        and not feature.note
        and feature.target == (rustgpu.FRAGMENT_CORE if draw else "")
    )


def gradient(dialects, feature, *, crossgl=False):
    """Add a smooth varying to the same two storage reads in a separate program."""
    if not supports(feature):
        raise ValueError("Expected a Rust 2D sample")
    if crossgl:
        dialect = dialects["crossgl"]
        return dialect.fragment(
            [("float", "fin"), ("vec4", "outp")],
            [
                "vec2 coord = vec2(fin[i] + input.uv.x, fin[i + 1u] + input.uv.y);",
                "vec4 r = texture(u0, coord);",
                "outp[i] = r;",
            ],
            declarations=[dialect.uniform("sampler2D", "u0", 8, "")],
            inputs=[("vec2", "uv")],
        )
    dialect = dialects["rust"]
    images = feature.signature.params[:-1]
    sample = "u0.sample(*u1, coord)" if len(images) == 2 else "u0.sample(coord)"
    return dialect.fragment(
        [("f32", "fin"), ("Vec4", "outp")],
        [
            "let coord: Vec2 = Vec2::new(fin[i] + uv.x, fin[i + 1] + uv.y);",
            f"let r: Vec4 = {sample};",
            "outp[i] = r;",
        ],
        declarations=[
            dialect.uniform(param.type.opaque, f"u{i}", 8 + i, "")
            for i, param in enumerate(images)
        ],
        params=["uv: Vec2"],
    )


def vertex(varying):
    # The covered pixel center adds (+1, -1) base texels. A swapped
    # varying must change the lookup even when its slope is unchanged.
    # Across the helper quad, two base texels per pixel select mip one.
    output = "layout(location = 0) out vec2 uv;" if varying else ""
    uv = "uv = p * 2.0 - vec2(0.0, 0.5);" if varying else ""
    return f"""#version 450
{output}
void main() {{
    vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
    {uv}
}}
"""


# Native coordinates are uniform across the fragment quad. The derivative
# companion reaches level one at the same pixel center. The last coordinate
# repeats on both axes and is checked against two distinct texture uploads.
_FRAMES = ((3, 0, 0), (-3, 7, 0), (-3, 7, 1))
_GUARD = struct.pack("<32I", *(0x7F000000 + i for i in range(32)))
_CLEAR = struct.pack("<4f", -11, -12, -13, -14)
_PIXELS = bytes(16) + 15 * _CLEAR


def layout(name, side):
    # Combined and separate descriptors represent the same sampled image
    # ordinal in vulkan_resources. Still require the exact set and slots.
    if side == "output":
        return "main", 2, 3
    if name == "SampledImage::sample":
        return "probe", 8, None if side == "native" else 2
    return "probe", 8, 9


def _coordinates(frame):
    x, y, _ = frame
    return struct.pack("<4f", (x + 0.5) / 4, (y + 0.5) / 4, -81, 13) + _GUARD


def _texel(frame, varying):
    x, y, _ = frame
    if varying:
        return ((x + 1) % 4) // 2, ((y - 1) % 4) // 2
    return x % 4, y % 4


def _value(frame, varying):
    from tests.conformance import glsl_resources

    x, y = _texel(frame, varying)
    level = int(varying)
    image = {"dimension": "2D", "format": "rgba32f"}
    texels = glsl_resources.texels(image, frame[2], level)
    index = y * (4 >> level) + x
    return texels[16 * index : 16 * (index + 1)]


def _prepare(directory, resources, frame):
    from tests.conformance import vulkan_resources

    images = [dict(record) for record in resources]
    vulkan_resources.seed_sampled_images(images, frame[2])
    vulkan_resources.manifest(images, directory)
    (directory / "input.bin").write_bytes(_coordinates(frame))
    (directory / "output.bin").write_bytes(b"\xa5" * 16 + _GUARD)


def _failure(message):
    return {"outcome": "unavailable", "message": message}


def _compile(folder, source, bindings, varying):
    from tests.conformance.interface import InterfaceChanged

    from . import vulkan_sample_interface

    command = validators.command("spirv-dis")
    if not command or not lowering.can_lower("rust"):
        return None, _failure("Sampling draws require rust-gpu and spirv-dis")
    if source != validators.host_sized_rust(source):
        return None, _failure("Expected an unchanged Rust sampling probe")
    folder.mkdir()
    binary, assembly = folder / "probe.spv", folder / "probe.spvasm"
    (folder / "probe.rs").write_text(source)
    compiled = validators.compile_rust(
        "fragment", rustgpu.FRAGMENT_CORE, ["probe.rs", "--out-dir", "."], str(folder)
    )
    if not compiled.accepted or not binary.is_file():
        return None, _failure(
            f"Cannot compile or validate Rust sample\n{compiled.log[:400]}"
        )
    result = validators.run([*command, "--raw-id", binary, "-o", assembly], str(folder))
    if not result.accepted or not assembly.is_file():
        return None, _failure(f"Cannot inspect Rust sample\n{result.log[:400]}")
    try:
        records = vulkan_sample_interface.entry(
            assembly.read_text(), *bindings, varying=varying
        )
    except InterfaceChanged as error:
        return None, _failure(str(error))
    return (binary, bindings[0], records), {}


def _difference(varying, frame, name, expected, actual):
    # Prioritize a guard violation even when the texel itself also diverged.
    guard = name == "output.bin" and actual[16:] != _GUARD
    start = 16 if guard else 0
    offset = next(i for i in range(start, len(actual)) if actual[i] != expected[i]) // 4
    word = slice(4 * offset, 4 * offset + 4)
    reason = (
        f"Mip {int(varying)}, texel {_texel(frame, varying)}, seed {frame[2]}, "
        f"{name} word {offset} expected {int.from_bytes(expected[word], 'little'):#010x}, "
        f"observed {int.from_bytes(actual[word], 'little'):#010x}"
    )
    if guard or name == "input.bin":
        field = "outputGuardIntact" if guard else "inputUnchanged"
        return {"outcome": "memory-corruption", "message": reason, field: False}
    return dict(
        outcome="diverged",
        numericalMatch=False,
        comparison={"reason": reason},
        message=reason,
    )


def _readback(runtime, launches, results):
    """Require all storage and color readbacks on one device before judging a mismatch."""
    import numpy as np

    frames = [(varying, frame) for varying in (False, True) for frame in _FRAMES]
    if [(varying, frame) for varying, frame, _ in launches] != frames or len(
        {path.parent for _, _, path in launches}
    ) != len(frames):
        return None, _failure("Expected independent original and gradient draws")
    observed = bytearray()
    device = mismatch = None
    for varying, frame, job in launches:
        result = results.get(job)
        status = result.get("status") if isinstance(result, dict) else None
        if status in (
            "driver-rejected",
            "runtime-error",
            "worker-error",
            "timeout",
            "unavailable",
        ):
            return None, {"outcome": status, "execution": result}
        if status != "executed":
            return None, _failure("Missing or unknown sampling draw status")
        if (
            result.get("runtime") != runtime.id
            or not isinstance(result.get("device"), str)
            or not result["device"]
            or runtime.expect not in result["device"]
            or not isinstance(result.get("api"), str)
            or not result["api"]
        ):
            return None, _failure("Unexpected sampling device")
        identity = result["device"], result["api"]
        if device is not None and device != identity:
            return None, _failure("The sampling draws used different Vulkan devices")
        device = identity
        for name, expected in (
            ("input.bin", _coordinates(frame)),
            ("output.bin", _value(frame, varying) + _GUARD),
            ("pixels.bin", _PIXELS),
        ):
            path = job.parent / name
            if not path.is_file() or path.stat().st_size != len(expected):
                return None, _failure(f"Missing or incomplete sampling readback {name}")
            data = path.read_bytes()
            observed.extend(data)
            if data != expected:
                issue = _difference(varying, frame, name, expected, data)
                if mismatch is None or issue["outcome"] == "memory-corruption":
                    mismatch = dict(issue, execution=result)
    if mismatch is not None:
        return None, mismatch
    return np.frombuffer(observed, dtype="<u4"), dict(
        outcome="preserved", execution=result
    )


def run(items, runtime, device, root, fixture):
    """Reuse immutable binaries only. Each frame gets fresh texture and storage data."""
    from tests.conformance import runtimes, vulkan_draw

    root.mkdir()
    records, launches, outputs = {}, {}, {}

    modules = {}

    @cache
    def triangle(varying):
        return fixture(
            root / ("gradient.vert" if varying else "base.vert"), vertex(varying)
        )

    def stage(row, side, label):
        pairs = (row.sources, row.companion_sources)
        if not supports(row.feature, draw=True) or any(
            not pair or len(pair) != 2 or not all(pair) for pair in pairs
        ):
            return _failure("Missing a validated original or gradient program")
        bindings = layout(row.feature.name, row.direction if side else "native")
        draws = []
        for varying, pair in zip((False, True), pairs):
            key = (pair[side], bindings, varying)
            if key not in modules:
                modules[key] = _compile(root / f"module-{len(modules)}", *key)
            assembled, problem = modules[key]
            if not assembled:
                return problem
            fixed, reason = triangle(varying)
            if not fixed:
                return _failure(reason)
            binary, symbol, resources = assembled
            for frame in _FRAMES:
                directory = root / f"{label}-{len(draws)}"
                job = vulkan_draw.stage(
                    directory,
                    runtime,
                    fixed,
                    binary,
                    symbol,
                    1,
                    route="texture",
                    vulkan_memory_model=True,
                )
                _prepare(directory, resources, frame)
                draws.append((varying, frame, job))
        launches[label] = draws
        return {}

    for index, row in items:
        for side, role in enumerate(("native", "translated")):
            label = f"{index:05d}-{role}"
            records[label] = stage(row, side, label)
    if launches:
        jobs = [path for draws in launches.values() for _, _, path in draws]
        replies = runtimes.execute(device, jobs, root)
        results = dict(zip(jobs, replies)) if len(replies) == len(jobs) else {}
        for label, draws in launches.items():
            outputs[label], records[label] = _readback(runtime, draws, results)
    found = {}
    for index, _ in items:
        original, target = (
            records[f"{index:05d}-native"],
            records[f"{index:05d}-translated"],
        )
        if (
            original["outcome"] == "preserved"
            and target["outcome"] in ("preserved", "diverged")
            and any(
                original["execution"][k] != target["execution"][k]
                for k in ("device", "api")
            )
        ):
            target = _failure("Sampling programs ran on different Vulkan devices")
        found[index] = (
            {"runtime": runtime.id, **original},
            {"runtime": runtime.id, **target},
            outputs,
        )
    return found
