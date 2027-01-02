"""Compare Rust color samples, shadow comparisons and LOD queries on Vulkan."""

import math
import struct
from functools import cache
from typing import NamedTuple, Optional

from . import lowering, rustgpu, validators
from .model import Param, Signature, Type

_IMAGE = "Image!(2D, type=f32, sampled)"
_UV = Param(Type("float", (2,)))
_XYZ = Param(Type("float", (3,)))
_PROJECTIVE_DEPTH = Param(Type.other("ProjectiveDepth"))
_RGBA = Type("float", (4,))
_SEPARATE = (Param(Type.other(_IMAGE)), Param(Type.other("Sampler")))
_DEPTH = (
    Param(Type.other("Image!(2D, type=f32, sampled, depth)")),
    Param(Type.other("Sampler")),
)
_COMBINED = (Param(Type.other(f"SampledImage<{_IMAGE}>")),)
_SAMPLER = Param(Type.other("sampler2D"))
_SHADOW = Param(Type.other("sampler2DShadow"))
_FLOAT = Param(Type("float"))
_PARAMS = Param(Type.other("SampleParams(bias)"))


class _Method(NamedTuple):
    spelling: str
    bias: Optional[Param] = None
    projected: bool = False
    combined: bool = False
    shadow: bool = False
    query: bool = False

    @property
    def profile(self):
        return rustgpu.FRAGMENT_QUERY if self.query else rustgpu.FRAGMENT_CORE

    @property
    def resources(self):
        if self.shadow:
            return _DEPTH
        return _COMBINED if self.combined else _SEPARATE

    @property
    def texture(self):
        if self.query:
            return "textureQueryLod"
        return "textureProj" if self.projected else "texture"

    @property
    def route(self):
        if self.shadow:
            return "projected-shadow" if self.projected else "shadow"
        return "texture"

    def matches(self, feature):
        if self.shadow:
            result = _FLOAT.type
            if self.projected:
                # Rust receives (x, y, q) and a separate depth reference.
                inputs = (*self.resources, _PROJECTIVE_DEPTH)
                counterpart = (_SHADOW, Param(_RGBA))
            else:
                inputs = (*self.resources, _UV, _FLOAT)
                counterpart = (_SHADOW, _XYZ)
        else:
            result = _UV.type if self.query else _RGBA
            position = _XYZ if self.projected else _UV
            inputs = (*self.resources, position)
            counterpart = (_SAMPLER, position)
        if self.bias:
            inputs += (self.bias,)
            counterpart += (_FLOAT,)
        return (
            feature.spelling == self.spelling
            and feature.signature == Signature(result, inputs)
            and feature.crossgl == self.texture
            and feature.counterpart == Signature(result, counterpart)
        )


_METHODS = {
    "Image::query_lod": _Method(".query_lod", query=True),
    "Image::sample": _Method(".sample"),
    "SampledImage::sample": _Method(".sample", combined=True),
    "Image::sample_bias": _Method(".sample_bias", _FLOAT),
    "Image::sample_depth_reference": _Method(".sample_depth_reference", shadow=True),
    "Image::sample_depth_reference_with(bias)": _Method(
        ".sample_depth_reference_with", _PARAMS, shadow=True
    ),
    "Image::sample_depth_reference_with_project_coordinate": _Method(
        ".sample_depth_reference_with_project_coordinate", projected=True, shadow=True
    ),
    "Image::sample_depth_reference_with_project_coordinate_with(bias)": _Method(
        ".sample_depth_reference_with_project_coordinate_with",
        _PARAMS,
        projected=True,
        shadow=True,
    ),
    "Image::sample_with(bias)": _Method(".sample_with", _PARAMS),
    "Image::sample_with_project_coordinate": _Method(
        ".sample_with_project_coordinate", projected=True
    ),
    "Image::sample_with_project_coordinate_with(bias)": _Method(
        ".sample_with_project_coordinate_with", _PARAMS, projected=True
    ),
}


def profile(name):
    """The only device profile valid for both sides of this method."""
    return _METHODS[name].profile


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
        and feature.target == (profile(feature.name) if draw else "")
    )


def gradient(dialects, feature, *, crossgl=False):
    """Vary only the two numerators. The divisor, depth reference and bias stay uniform."""
    if not supports(feature):
        raise ValueError("Expected a Rust 2D sample")
    method = _METHODS[feature.name]
    # CrossGL packs the reference into the third component. Rust takes it separately.
    width = 2 + method.projected + method.shadow
    if crossgl:
        dialect = dialects["crossgl"]
        extra = "".join(f", fin[i + {i}u]" for i in range(2, width))
        bias = f", fin[i + {width}u]" if method.bias else ""
        result = "float" if method.shadow else "vec2" if method.query else "vec4"
        sampler = "sampler2DShadow" if method.shadow else "sampler2D"
        return dialect.fragment(
            [("float", "fin"), (result, "outp")],
            [
                f"vec{width} coord = vec{width}(fin[i] + input.uv.x, fin[i + 1u] + input.uv.y{extra});",
                f"{result} r = {method.texture}(u0, coord{bias});",
                "outp[i] = r;",
            ],
            declarations=[dialect.uniform(sampler, "u0", 8, "")],
            inputs=[("vec2", "uv")],
        )
    dialect = dialects["rust"]
    coord = "Vec3" if method.projected else "Vec2"
    result = "f32" if method.shadow else "Vec2" if method.query else "Vec4"
    divisor = f", fin[i + {width - 1}]" if method.projected else ""
    arguments = ["coord"] if method.combined else ["*u1", "coord"]
    if method.shadow:
        arguments.append("fin[i + 2]")
    if method.bias:
        value = f"fin[i + {width}]"
        if method.bias == _PARAMS:
            value = f"spirv_std::image::sample_with::bias({value})"
        arguments.append(value)
    return dialect.fragment(
        [("f32", "fin"), (result, "outp")],
        [
            f"let coord: {coord} = {coord}::new(fin[i] + uv.x, fin[i + 1] + uv.y{divisor});",
            f"let r: {result} = u0{method.spelling}({', '.join(arguments)});",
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
    shadow: bool = False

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
        if self.shadow:
            if self.divisor is not None:
                return (
                    _PROJECTED_VARYING_DEPTH
                    if self.texels_per_pixel
                    else _PROJECTED_FIXED_DEPTH
                )
            return _VARYING_DEPTH if self.texels_per_pixel else _FIXED_DEPTH
        return _FRAMES if self.divisor is None else _PROJECTED_FRAMES


class _Lod(NamedTuple):
    texels_per_pixel: float
    relative: int
    raw: Optional[int] = None
    bias = divisor = None
    shadow = False

    @property
    def frames(self):
        return _FRAMES


# A two-level view clamps only the first component. The raw LOD is
# log2(texels per pixel), except for the implementation's lower bound
# on uniform coordinates. Measure that with a separate GLSL fragment.
_LODS = (_Lod(0, 0), _Lod(0.5, 0, -1), _Lod(1, 0, 0), _Lod(2, 1, 1), _Lod(4, 1, 2))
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
    if method.query:
        return _LODS
    if method.projected:
        schedule = _PROJECTED_BIAS if method.bias else _PROJECTED_DRAWS
    else:
        schedule = _BIASED_DRAWS if method.bias else _DRAWS
    if method.shadow:
        return tuple(draw._replace(shadow=True) for draw in schedule)
    return schedule


def vertex(texels_per_pixel):
    # Every nonzero gradient adds (+1, -1) base texels at the covered pixel.
    output = "layout(location = 0) out vec2 uv;" if texels_per_pixel else ""
    uv = {
        0: "",
        0.5: "uv = p * 0.5 + vec2(0.1875, -0.3125);",
        1: "uv = p + vec2(0.125, -0.375);",
        2: "uv = p * 2.0 - vec2(0.0, 0.5);",
        4: "uv = p * 4.0 - vec2(0.25, 0.75);",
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


def _depth_frames(reference, wrapped):
    # In [1/4, 1/2) adjacent binary32 values are exactly 2**-25 apart. Check
    # the comparison on both sides of equality, then change only the image.
    step = 2**-25
    return (
        (1, 3, 0, reference - step),
        (1, 3, 0, reference),
        (1, 3, 0, reference + step),
        (-3, 6, 0, wrapped),
        (-3, 6, 1, wrapped),
    )


# The original reads level zero at (1, 3). The varying adds (+1, -1) and
# at level one reads (1, 1). Keep the latter reference fixed as the bias changes.
# At the wrapped position, 16/64 also distinguishes transposing the entire
# varying coordinate, including the case where the gradient stays unchanged.
_FIXED_DEPTH = _depth_frames(30 / 64, 30 / 64)
_VARYING_DEPTH = _depth_frames(26 / 64, 16 / 64)


def _projected_depth_frames(varying):
    # At the first position the two q values select 14/64 and 7/64.
    # With a varying, q=2 and bias +1 reach 19/64 at level one.
    reference, step = (38 / 64, 2**-24) if varying else (14 / 64, 2**-26)
    return (
        (2, 0, 0, reference - step),
        (2, 0, 0, reference),
        (2, 0, 0, reference + step),
        (-3, 11, 0, 38 / 64),
        (-3, 11, 1, 38 / 64),
    )


_PROJECTED_FIXED_DEPTH = _projected_depth_frames(False)
_PROJECTED_VARYING_DEPTH = _projected_depth_frames(True)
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
    x, y = frame[:2]
    if draw.shadow:
        extra = (frame[3],)
        if draw.divisor is not None:
            extra += (draw.divisor,)
        extra += (13 if draw.bias is None else draw.bias,)
    elif draw.divisor is None:
        extra = (-81 if draw.bias is None else draw.bias, 13)
    else:
        extra = (draw.divisor, 13 if draw.bias is None else draw.bias)
    coords = ((x + 0.5) / 4, (y + 0.5) / 4, *extra)
    return struct.pack(f"<{len(coords)}f", *coords) + _GUARD


def _texel(frame, draw):
    x, y = frame[:2]
    if draw.texels_per_pixel:
        x, y = x + 1, y - 1
    if draw.divisor is not None:
        # For positive integral q, floor((x + 0.5) / q) equals x // q.
        # Apply repeat addressing only after the projective division.
        x, y = x // draw.divisor, y // draw.divisor
    return (x % 4) >> draw.level, (y % 4) >> draw.level


def _value(frame, draw, reference=None):
    from tests.conformance import glsl_resources

    if isinstance(draw, _Lod):
        raw = reference[1] if draw.raw is None else draw.raw
        return struct.pack("<2f", draw.relative, raw) + b"\xa5" * 8
    x, y = _texel(frame, draw)
    level = draw.level
    index = y * (4 >> level) + x
    if draw.shadow:
        # Compute the depth independently of the uploaded bytes. The sampler
        # passes when the reference is less than or equal to that texel.
        depth = (7 * index + 29 * frame[2] + 5 * level) % 61 / 64
        reference = frame[3] / (draw.divisor or 1)
        return struct.pack("<f", float(reference <= depth)) + b"\xa5" * 12
    image = {"dimension": "2D", "format": "rgba32f"}
    texels = glsl_resources.texels(image, frame[2], level)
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


def _compile(folder, source, bindings, varying, method):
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
        "fragment", method.profile, ["probe.rs", "--out-dir", "."], str(folder)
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
            biased=bool(method.bias),
            projected=method.projected,
            shadow=method.shadow,
            query=method.query,
        )
    except InterfaceChanged as error:
        return None, _failure(str(error))
    return (binary, bindings[0], records), {}


def _difference(draw, frame, name, expected, actual):
    # Prioritize a guard violation even when the texel itself also diverged.
    size = 8 if isinstance(draw, _Lod) else 4 if draw.shadow else 16
    guard = name == "output.bin" and actual[size:] != expected[size:]
    start = size if guard else 0
    offset = next(i for i in range(start, len(actual)) if actual[i] != expected[i]) // 4
    word = slice(4 * offset, 4 * offset + 4)
    if isinstance(draw, _Lod):
        context = f"LOD query, slope {draw.texels_per_pixel}, seed {frame[2]}, "
    else:
        context = (
            f"Mip {draw.level}, texel {_texel(frame, draw)}, seed {frame[2]}, "
            f"slope {draw.texels_per_pixel}, bias {draw.bias}, divisor {draw.divisor}, "
        )
        if draw.shadow:
            context += f"reference {frame[3]}, "
    reason = (
        f"{context}"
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


def _readback(runtime, launches, results, *, schedule=_DRAWS, reference=None):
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
        if isinstance(draw, _Lod) and (not reference or identity != reference[0]):
            return None, _failure(
                "Missing a verified GLSL LOD query on the same device"
            )
        if device is not None and device != identity:
            return None, _failure("The sampling draws used different Vulkan devices")
        device = identity
        for name, expected in (
            ("input.bin", _coordinates(frame, draw)),
            ("output.bin", _value(frame, draw, reference) + _GUARD),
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


def _query_fixture(root, fixture, varying):
    """Compile a separate implementation of the LOD query for this device."""
    from tests.conformance import vulkan_resources as resources
    from tests.conformance.interface import InterfaceChanged

    path = root / ("lod-varying.frag" if varying else "lod-fixed.frag")
    source = f"""#version 450
layout(set = 0, binding = 0, std430) readonly buffer Input {{ float fin[]; }};
layout(set = 0, binding = 1, std430) buffer Output {{ vec2 outp[]; }};
layout(set = 0, binding = 8) uniform texture2D t;
layout(set = 0, binding = 9) uniform sampler s;
layout(location = 0) out vec4 color;
{"layout(location = 0) in vec2 uv;" if varying else ""}
void main() {{
    vec2 p = vec2(fin[0], fin[1]){" + uv" if varying else ""};
    outp[0] = textureQueryLod(sampler2D(t, s), p);
    color = vec4(0.0);
}}
"""
    binary, reason = fixture(path, source)
    if not binary:
        return None, _failure(reason)
    command = validators.command("spirv-dis")
    if not command:
        return None, _failure("The LOD reference requires spirv-dis")
    assembly = path.with_suffix(".spvasm")
    result = validators.run([*command, "--raw-id", binary, "-o", assembly], str(root))
    if not result.accepted or not assembly.is_file():
        return None, _failure(f"Cannot inspect GLSL LOD reference\n{result.log[:400]}")
    text = assembly.read_text()
    try:
        records = resources.declarations(text)
    except InterfaceChanged as error:
        return None, _failure(str(error))
    images = [word for word in text.split() if word.startswith("OpImage")]
    layout = [(r["set"], r["binding"], r["type"], r["count"]) for r in records]
    if (
        images != ["OpImageQueryLod"]
        or layout != [(0, 8, resources.SAMPLED, 1), (0, 9, resources.SAMPLER, 1)]
        or records[0]["dimension"] != "2D"
        or records[0]["format"] != "rgba32f"
        or any(r.get("compares") for r in records)
    ):
        return None, _failure("Expected one GLSL LOD query on a sampled 2D image")
    return (binary, "main", records), {}


def _query_reference(runtime, draws, results):
    """Accept a finite lower bound only after every GLSL draw passes."""
    if not draws:
        return None
    job = draws[0][2]
    result = results.get(job)
    path = job.parent / "output.bin"
    if (
        not isinstance(result, dict)
        or not path.is_file()
        or path.stat().st_size != 16 + len(_GUARD)
    ):
        return None
    relative, raw = struct.unpack_from("<If", path.read_bytes())
    if relative != 0 or not math.isfinite(raw) or raw >= -1:
        return None
    reference = ((result.get("device"), result.get("api")), raw)
    words, _ = _readback(runtime, draws, results, schedule=_LODS, reference=reference)
    return reference if words is not None else None


def run(items, runtime, device, root, fixture):
    """Reuse immutable binaries only. Each frame gets fresh texture and storage data."""
    from tests.conformance import runtimes, vulkan_draw

    root.mkdir()
    records, launches, outputs = {}, {}, {}

    modules = {}

    @cache
    def triangle(rate):
        name = {0: "base", 0.5: "half", 1: "unit", 2: "gradient", 4: "four"}[rate]
        return fixture(root / f"{name}.vert", vertex(rate))

    def enqueue(label, method, program):
        draws = []
        schedule = _schedule(method)
        for draw in schedule:
            assembled, problem = program(bool(draw.texels_per_pixel))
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
                    route=method.route,
                    vulkan_memory_model=True,
                )
                _prepare(directory, resources, frame, draw)
                draws.append((draw, frame, job))
        launches[label] = schedule, draws
        return {}

    @cache
    def stage_reference():
        @cache
        def program(varying):
            return _query_fixture(root, fixture, varying)

        return enqueue("lod-reference", _METHODS["Image::query_lod"], program)

    def stage(row, side, label):
        pairs = (row.sources, row.companion_sources)
        if not supports(row.feature, draw=True) or any(
            not pair or len(pair) != 2 or not all(pair) for pair in pairs
        ):
            return _failure("Missing a validated original or gradient program")
        bindings = layout(row.feature.name, row.direction if side else "native")
        method = _METHODS[row.feature.name]
        if method.query:
            problem = stage_reference()
            if problem:
                return problem

        def program(varying):
            source = row.companion_sources if varying else row.sources
            key = source[side], bindings, varying, method
            if key not in modules:
                modules[key] = _compile(root / f"module-{len(modules)}", *key)
            return modules[key]

        return enqueue(label, method, program)

    for index, row in items:
        for side, role in enumerate(("native", "translated")):
            label = f"{index:05d}-{role}"
            records[label] = stage(row, side, label)
    if launches:
        jobs = [path for _, draws in launches.values() for _, _, path in draws]
        replies = runtimes.execute(device, jobs, root)
        results = dict(zip(jobs, replies)) if len(replies) == len(jobs) else {}
        reference = None
        if "lod-reference" in launches:
            _, controls = launches.pop("lod-reference")
            reference = _query_reference(runtime, controls, results)
        for label, (schedule, draws) in launches.items():
            outputs[label], records[label] = _readback(
                runtime, draws, results, schedule=schedule, reference=reference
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
