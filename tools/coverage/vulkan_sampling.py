"""Compare Rust image samples at both mip levels and check the effect of a bias."""

import struct
from functools import cache
from typing import NamedTuple, Optional

from . import lowering, rustgpu, validators
from .model import Param, Signature, Type

_IMAGE = "Image!(2D, type=f32, sampled)"
_UV = Param(Type("float", (2,)))
_RGBA = Type("float", (4,))
_INPUTS = (Param(Type.other(_IMAGE)), Param(Type.other("Sampler")), _UV)
_SAMPLER = Param(Type.other("sampler2D"))
_BIAS = Param(Type("float"))
_BIASED = {
    "Image::sample_bias": (".sample_bias", _BIAS),
    "Image::sample_with(bias)": (
        ".sample_with",
        Param(Type.other("SampleParams(bias)")),
    ),
}
_COUNTERPART = Signature(_RGBA, (_SAMPLER, _UV))
_WITH_BIAS = Signature(_RGBA, (_SAMPLER, _UV, _BIAS))
_SIGNATURES = {
    "Image::sample": Signature(_RGBA, _INPUTS),
    "SampledImage::sample": Signature(
        _RGBA, (Param(Type.other(f"SampledImage<{_IMAGE}>")), _UV)
    ),
    **{
        name: Signature(_RGBA, (*_INPUTS, extra))
        for name, (_, extra) in _BIASED.items()
    },
}


def supports(feature, *, draw=False):
    form = _BIASED.get(feature.name)
    return (
        feature.language == "rust"
        and feature.stage == "fragment"
        and feature.category == "function"
        and feature.group == "image"
        and feature.name in _SIGNATURES
        and feature.signature == _SIGNATURES[feature.name]
        and feature.spelling == (form[0] if form else ".sample")
        and feature.crossgl == "texture"
        and feature.counterpart == (_WITH_BIAS if form else _COUNTERPART)
        and not feature.extension
        and not feature.note
        and feature.target == (rustgpu.FRAGMENT_CORE if draw else "")
    )


def gradient(dialects, feature, *, crossgl=False):
    """Add a smooth varying while preserving all original coordinate and bias reads."""
    if not supports(feature):
        raise ValueError("Expected a Rust 2D sample")
    biased = feature.name in _BIASED
    if crossgl:
        dialect = dialects["crossgl"]
        extra = ", fin[i + 2u]" if biased else ""
        return dialect.fragment(
            [("float", "fin"), ("vec4", "outp")],
            [
                "vec2 coord = vec2(fin[i] + input.uv.x, fin[i + 1u] + input.uv.y);",
                f"vec4 r = texture(u0, coord{extra});",
                "outp[i] = r;",
            ],
            declarations=[dialect.uniform("sampler2D", "u0", 8, "")],
            inputs=[("vec2", "uv")],
        )
    dialect = dialects["rust"]
    images = feature.signature.params[:-2] if biased else feature.signature.params[:-1]
    if feature.name == "Image::sample_with(bias)":
        sample = "u0.sample_with(*u1, coord, spirv_std::image::sample_with::bias(fin[i + 2]))"
    elif biased:
        sample = "u0.sample_bias(*u1, coord, fin[i + 2])"
    else:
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


class _Draw(NamedTuple):
    texels_per_pixel: int
    bias: Optional[int] = None

    @property
    def level(self):
        # Constant UVs select the base level. Slopes of one and two texels
        # per pixel give exact levels zero and one before adding the bias.
        if not self.texels_per_pixel:
            return 0
        return self.texels_per_pixel - 1 + (self.bias or 0)


_DRAWS = (_Draw(0), _Draw(2))
# For each slope, change only the loaded bias to cross the mip boundary.
_BIASED_DRAWS = (_Draw(0, 1), _Draw(1, 0), _Draw(1, 1), _Draw(2, 0), _Draw(2, -1))


def vertex(texels_per_pixel):
    # Both gradients add (+1, -1) base texels at the covered pixel.
    output = "layout(location = 0) out vec2 uv;" if texels_per_pixel else ""
    uv = {
        0: "",
        1: "uv = p + vec2(0.125, -0.375);",
        2: "uv = p * 2.0 - vec2(0.0, 0.5);",
    }[texels_per_pixel]
    return f"""#version 450
{output}
void main() {{
    vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
    {uv}
}}
"""


# The last position repeats on both axes and uses two texture uploads.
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


def _coordinates(frame, draw):
    x, y, _ = frame
    bias = -81 if draw.bias is None else draw.bias
    return struct.pack("<4f", (x + 0.5) / 4, (y + 0.5) / 4, bias, 13) + _GUARD


def _texel(frame, draw):
    x, y, _ = frame
    if draw.texels_per_pixel:
        x, y = x + 1, y - 1
    return (x % 4) >> draw.level, (y % 4) >> draw.level


def _value(frame, draw):
    from tests.conformance import glsl_resources

    x, y = _texel(frame, draw)
    level = draw.level
    image = {"dimension": "2D", "format": "rgba32f"}
    texels = glsl_resources.texels(image, frame[2], level)
    index = y * (4 >> level) + x
    return texels[16 * index : 16 * (index + 1)]


def _prepare(directory, resources, frame, draw):
    from tests.conformance import vulkan_resources

    images = [dict(record) for record in resources]
    vulkan_resources.seed_sampled_images(images, frame[2])
    vulkan_resources.manifest(images, directory)
    (directory / "input.bin").write_bytes(_coordinates(frame, draw))
    (directory / "output.bin").write_bytes(b"\xa5" * 16 + _GUARD)


def _failure(message):
    return {"outcome": "unavailable", "message": message}


def _compile(folder, source, bindings, varying, biased):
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
            assembly.read_text(), *bindings, varying=varying, biased=biased
        )
    except InterfaceChanged as error:
        return None, _failure(str(error))
    return (binary, bindings[0], records), {}


def _difference(draw, frame, name, expected, actual):
    # Prioritize a guard violation even when the texel itself also diverged.
    guard = name == "output.bin" and actual[16:] != _GUARD
    start = 16 if guard else 0
    offset = next(i for i in range(start, len(actual)) if actual[i] != expected[i]) // 4
    word = slice(4 * offset, 4 * offset + 4)
    reason = (
        f"Mip {draw.level}, texel {_texel(frame, draw)}, seed {frame[2]}, "
        f"slope {draw.texels_per_pixel}, bias {draw.bias}, "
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


def _readback(runtime, launches, results, *, schedule=_DRAWS):
    """Require all storage and color readbacks on one device before judging a mismatch."""
    import numpy as np

    frames = [(draw, frame) for draw in schedule for frame in _FRAMES]
    if [(draw, frame) for draw, frame, _ in launches] != frames or len(
        {path.parent for _, _, path in launches}
    ) != len(frames):
        return None, _failure("Expected independent original and gradient draws")
    observed = bytearray()
    device = mismatch = None
    for draw, frame, job in launches:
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
            ("input.bin", _coordinates(frame, draw)),
            ("output.bin", _value(frame, draw) + _GUARD),
            ("pixels.bin", _PIXELS),
        ):
            path = job.parent / name
            if not path.is_file() or path.stat().st_size != len(expected):
                return None, _failure(f"Missing or incomplete sampling readback {name}")
            data = path.read_bytes()
            observed.extend(data)
            if data != expected:
                issue = _difference(draw, frame, name, expected, data)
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
    def triangle(rate):
        return fixture(
            root / ("base.vert", "unit.vert", "gradient.vert")[rate], vertex(rate)
        )

    def stage(row, side, label):
        pairs = (row.sources, row.companion_sources)
        if not supports(row.feature, draw=True) or any(
            not pair or len(pair) != 2 or not all(pair) for pair in pairs
        ):
            return _failure("Missing a validated original or gradient program")
        bindings = layout(row.feature.name, row.direction if side else "native")
        draws = []
        biased = row.feature.name in _BIASED
        schedule = _BIASED_DRAWS if biased else _DRAWS
        for draw in schedule:
            varying = bool(draw.texels_per_pixel)
            source = row.companion_sources if varying else row.sources
            key = (source[side], bindings, varying, biased)
            if key not in modules:
                modules[key] = _compile(root / f"module-{len(modules)}", *key)
            assembled, problem = modules[key]
            if not assembled:
                return problem
            fixed, reason = triangle(draw.texels_per_pixel)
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
                _prepare(directory, resources, frame, draw)
                draws.append((draw, frame, job))
        launches[label] = schedule, draws
        return {}

    for index, row in items:
        for side, role in enumerate(("native", "translated")):
            label = f"{index:05d}-{role}"
            records[label] = stage(row, side, label)
    if launches:
        jobs = [path for _, draws in launches.values() for _, _, path in draws]
        replies = runtimes.execute(device, jobs, root)
        results = dict(zip(jobs, replies)) if len(replies) == len(jobs) else {}
        for label, (schedule, draws) in launches.items():
            outputs[label], records[label] = _readback(
                runtime, draws, results, schedule=schedule
            )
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
