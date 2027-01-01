"""Compare Rust image samples at both mip levels and check the effect of a bias."""

import struct
from functools import cache
from typing import NamedTuple, Optional

from . import lowering, rustgpu, validators
from .model import Param, Signature, Type

_IMAGE = "Image!(2D, type=f32, sampled)"
_UV = Param(Type("float", (2,)))
_UVQ = Param(Type("float", (3,)))
_RGBA = Type("float", (4,))
_SEPARATE = (Param(Type.other(_IMAGE)), Param(Type.other("Sampler")))
_COMBINED = (Param(Type.other(f"SampledImage<{_IMAGE}>")),)
_SAMPLER = Param(Type.other("sampler2D"))
_BIAS = Param(Type("float"))
_PARAMS = Param(Type.other("SampleParams(bias)"))


class _Method(NamedTuple):
    spelling: str
    bias: Optional[Param] = None
    projected: bool = False
    combined: bool = False

    @property
    def resources(self):
        return _COMBINED if self.combined else _SEPARATE

    @property
    def texture(self):
        return "textureProj" if self.projected else "texture"

    def matches(self, feature):
        position = _UVQ if self.projected else _UV
        inputs = (*self.resources, position)
        counterpart = (_SAMPLER, position)
        if self.bias:
            inputs += (self.bias,)
            counterpart += (_BIAS,)
        return (
            feature.spelling == self.spelling
            and feature.signature == Signature(_RGBA, inputs)
            and feature.crossgl == self.texture
            and feature.counterpart == Signature(_RGBA, counterpart)
        )


_METHODS = {
    "Image::sample": _Method(".sample"),
    "SampledImage::sample": _Method(".sample", combined=True),
    "Image::sample_bias": _Method(".sample_bias", _BIAS),
    "Image::sample_with(bias)": _Method(".sample_with", _PARAMS),
    "Image::sample_with_project_coordinate": _Method(
        ".sample_with_project_coordinate", projected=True
    ),
    "Image::sample_with_project_coordinate_with(bias)": _Method(
        ".sample_with_project_coordinate_with", _PARAMS, projected=True
    ),
}


def supports(feature, *, draw=False):
    return (
        feature.language == "rust"
        and feature.stage == "fragment"
        and feature.category == "function"
        and feature.group == "image"
        and feature.name in _METHODS
        and _METHODS[feature.name].matches(feature)
        and not feature.extension
        and not feature.note
        and feature.target == (rustgpu.FRAGMENT_CORE if draw else "")
    )


def gradient(dialects, feature, *, crossgl=False):
    """Vary only the two numerators. The divisor and bias stay uniform."""
    if not supports(feature):
        raise ValueError("Expected a Rust 2D sample")
    method = _METHODS[feature.name]
    width = 3 if method.projected else 2
    if crossgl:
        dialect = dialects["crossgl"]
        divisor = ", fin[i + 2u]" if method.projected else ""
        bias = f", fin[i + {width}u]" if method.bias else ""
        return dialect.fragment(
            [("float", "fin"), ("vec4", "outp")],
            [
                f"vec{width} coord = vec{width}(fin[i] + input.uv.x, fin[i + 1u] + input.uv.y{divisor});",
                f"vec4 r = {method.texture}(u0, coord{bias});",
                "outp[i] = r;",
            ],
            declarations=[dialect.uniform("sampler2D", "u0", 8, "")],
            inputs=[("vec2", "uv")],
        )
    dialect = dialects["rust"]
    divisor = ", fin[i + 2]" if method.projected else ""
    arguments = ["coord"] if method.combined else ["*u1", "coord"]
    if method.bias:
        value = f"fin[i + {width}]"
        if method.bias == _PARAMS:
            value = f"spirv_std::image::sample_with::bias({value})"
        arguments.append(value)
    return dialect.fragment(
        [("f32", "fin"), ("Vec4", "outp")],
        [
            f"let coord: Vec{width} = Vec{width}::new(fin[i] + uv.x, fin[i + 1] + uv.y{divisor});",
            f"let r: Vec4 = u0{method.spelling}({', '.join(arguments)});",
            "outp[i] = r;",
        ],
        declarations=[
            dialect.uniform(param.type.opaque, f"u{i}", 8 + i, "")
            for i, param in enumerate(method.resources)
        ],
        params=["uv: Vec2"],
    )


class _Draw(NamedTuple):
    texels_per_pixel: int
    bias: Optional[int] = None
    divisor: Optional[int] = None

    @property
    def level(self):
        # For a uniform positive divisor, projection scales both derivatives
        # by 1/q. Each companion advances one or two texels after division.
        if not self.texels_per_pixel:
            return 0
        rate = self.texels_per_pixel // (self.divisor or 1)
        return {1: 0, 2: 1}[rate] + (self.bias or 0)

    @property
    def frames(self):
        return _FRAMES if self.divisor is None else _PROJECTED_FRAMES


_DRAWS = (_Draw(0), _Draw(2))
# For each slope, change only the loaded bias to cross the mip boundary.
_BIASED_DRAWS = (_Draw(0, 1), _Draw(1, 0), _Draw(1, 1), _Draw(2, 0), _Draw(2, -1))
# Hold both numerator coordinates and the vertex shader fixed while doubling q.
_PROJECTED_DRAWS = (
    _Draw(0, None, 1),
    _Draw(0, None, 2),
    _Draw(2, None, 1),
    _Draw(2, None, 2),
)
_PROJECTED_BIAS = (
    _Draw(0, 1, 1),
    _Draw(0, 1, 2),
    _Draw(2, 0, 1),
    _Draw(2, 0, 2),
    _Draw(2, -1, 1),
    _Draw(2, 1, 2),
)


def _schedule(method):
    if method.projected:
        return _PROJECTED_BIAS if method.bias else _PROJECTED_DRAWS
    return _BIASED_DRAWS if method.bias else _DRAWS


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
# Each projected coordinate distinguishes swapped axes before and after division.
_PROJECTED_FRAMES = ((3, 1, 0), (-6, 4, 0), (-6, 4, 1))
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
    if draw.divisor is None:
        extra = (-81 if draw.bias is None else draw.bias, 13)
    else:
        extra = (draw.divisor, 13 if draw.bias is None else draw.bias)
    return struct.pack("<4f", (x + 0.5) / 4, (y + 0.5) / 4, *extra) + _GUARD


def _texel(frame, draw):
    x, y, _ = frame
    if draw.texels_per_pixel:
        x, y = x + 1, y - 1
    if draw.divisor is not None:
        # For positive integral q, floor((x + 0.5) / q) equals x // q.
        # Apply repeat addressing only after the projective division.
        x, y = x // draw.divisor, y // draw.divisor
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


def _compile(folder, source, bindings, varying, biased, projected):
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
            assembly.read_text(),
            *bindings,
            varying=varying,
            biased=biased,
            projected=projected,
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
        f"slope {draw.texels_per_pixel}, bias {draw.bias}, divisor {draw.divisor}, "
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

    frames = [(draw, frame) for draw in schedule for frame in draw.frames]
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
        method = _METHODS[row.feature.name]
        schedule = _schedule(method)
        for draw in schedule:
            varying = bool(draw.texels_per_pixel)
            source = row.companion_sources if varying else row.sources
            key = (source[side], bindings, varying, bool(method.bias), method.projected)
            if key not in modules:
                modules[key] = _compile(root / f"module-{len(modules)}", *key)
            assembled, problem = modules[key]
            if not assembled:
                return problem
            fixed, reason = triangle(draw.texels_per_pixel)
            if not fixed:
                return _failure(reason)
            binary, symbol, resources = assembled
            for frame in draw.frames:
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
