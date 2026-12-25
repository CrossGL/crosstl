"""The Mojo source of the textures, images and samplers a generated Mojo module uses.

Mojo has no texture or sampler types, so the module defines them. ``CrossGLTexture`` holds a pointer to texels and
their extent, and the functions here filter, compare, gather, load, store and update those texels the way Vulkan
("Image Operations") and GLSL 4.60 section 8.9 define. The host fills the texels as ``SIMD[dtype, 4]`` values in
memory, whatever the source language's format is:

- mip level after mip level, each half the size of the one before it (rounded down, at least 1);
- within a level array layer after array layer (the six faces of a cube are layers: +X, -X, +Y, -Y, +Z, -Z),
  slice after slice, row after row; and
- the samples of a multisample texel next to each other.

``depth_or_layers`` is the depth of a 3D texture, the number of layers of an array or the number of cubes of a cube
array. A texture sampled without a separate sampler (GLSL ``sampler2D``) uses its own ``sampler`` field.

A Mojo kernel has no screen-space derivatives, so a sample that would take its level from them reads the level of a
zero level of detail, plus the bias, as compute shaders do.
"""

import re

__all__ = [
    "MOJO_TEXTURE_RUNTIME",
    "image_format_code",
    "mojo_runtime_source",
]

_SAMPLER = """struct Sampler(TrivialRegisterPassable):
    # Linear filtering when the texture is minified, magnified and between mip levels.
    var min_linear: Bool
    var mag_linear: Bool
    var mip_linear: Bool
    # Address modes: 0 repeats, 1 mirrors, 2 clamps to the edge, 3 clamps to the border, 4 mirrors once.
    var address_u: Int32
    var address_v: Int32
    var address_w: Int32
    # A depth comparison passes when the reference is less than (1), equal to (2) or greater than (4) the texel.
    var compare: Int32
    var lod_bias: Float32
    var min_lod: Float32
    var max_lod: Float32
    var border: SIMD[DType.float32, 4]
    # Whether coordinates span 0 to 1 across the texture, rather than counting texels.
    var normalized: Bool

    def __init__(
        out self,
        min_linear: Bool = False,
        mag_linear: Bool = False,
        mip_linear: Bool = False,
        address_u: Int32 = 2,
        address_v: Int32 = 2,
        address_w: Int32 = 2,
        compare: Int32 = 3,
        lod_bias: Float32 = 0.0,
        min_lod: Float32 = 0.0,
        max_lod: Float32 = 1000.0,
        border: SIMD[DType.float32, 4] = SIMD[DType.float32, 4](0.0),
        normalized: Bool = True,
    ):
        self.min_linear = min_linear
        self.mag_linear = mag_linear
        self.mip_linear = mip_linear
        self.address_u = address_u
        self.address_v = address_v
        self.address_w = address_w
        self.compare = compare
        self.lod_bias = lod_bias
        self.min_lod = min_lod
        self.max_lod = max_lod
        self.border = border
        self.normalized = normalized
"""

_TEXTURE = """struct CrossGLTexture[name: StaticString, dtype: DType, dims: Int, layered: Bool, cube: Bool](
    TrivialRegisterPassable
):
    # Texels in memory: level by level, layer by layer, slice by slice, row by row, samples next to each other.
    var texels: UnsafePointer[SIMD[Self.dtype, 4], MutUntrackedOrigin]
    var width: Int32
    var height: Int32
    var depth_or_layers: Int32
    var levels: Int32
    var samples: Int32
    var format: Int32
    var sampler: Sampler

    def __init__(out self):
        # A texture without texels: every read gives zero.
        self.texels = UnsafePointer[SIMD[Self.dtype, 4], MutUntrackedOrigin].unsafe_dangling()
        self.width = 0
        self.height = 0
        self.depth_or_layers = 0
        self.levels = 0
        self.samples = 0
        self.format = 0
        self.sampler = Sampler()

    def __init__(
        out self,
        texels: UnsafePointer[SIMD[Self.dtype, 4], MutUntrackedOrigin],
        width: Int32,
        height: Int32 = 1,
        depth_or_layers: Int32 = 1,
        levels: Int32 = 1,
        samples: Int32 = 1,
        sampler: Sampler = Sampler(),
    ):
        self.texels = texels
        self.width = width
        self.height = height
        self.depth_or_layers = depth_or_layers
        self.levels = levels
        self.samples = samples
        self.format = 0
        self.sampler = sampler

    def extent(self, axis: Int, level: Int) -> Int:
        if axis >= Self.dims:
            return 1
        var size = self.width if axis == 0 else (self.height if axis == 1 else self.depth_or_layers)
        return max(1, Int(size) >> level)

    def layers(self) -> Int:
        return (Int(self.depth_or_layers) if Self.layered else 1) * (6 if Self.cube else 1)

    def index(self, place: SIMD[DType.int32, 4], level: Int, sample: Int) -> Int:
        # The texel at x, y, z and layer, or -1 outside the texture.
        var x = Int(place[0])
        var y = Int(place[1])
        var z = Int(place[2])
        var layer = Int(place[3])
        if level < 0 or level >= Int(self.levels) or sample < 0 or sample >= Int(self.samples):
            return -1
        var width = self.extent(0, level)
        var height = self.extent(1, level)
        var depth = self.extent(2, level)
        if x < 0 or x >= width or y < 0 or y >= height or z < 0 or z >= depth:
            return -1
        if layer < 0 or layer >= self.layers():
            return -1
        var first = 0
        for larger in range(level):
            first += self.extent(0, larger) * self.extent(1, larger) * self.extent(2, larger) * self.layers()
        return (first + ((layer * depth + z) * height + y) * width + x) * Int(self.samples) + sample

    def fetch(self, place: SIMD[DType.int32, 4], level: Int, sample: Int) -> SIMD[Self.dtype, 4]:
        var index = self.index(place, level, sample)
        if index < 0:
            return SIMD[Self.dtype, 4](0)
        return self.texels[index]
"""

_FORMAT = """def _crossgl_image_texel[
    dtype: DType
](value: SIMD[dtype, 4], format: Int32) -> SIMD[dtype, 4]:
    # The value an image format keeps: its channel count, encoding and bits per channel.
    if format == 0:
        return value
    var count = Int(format & 15)
    var encoding = (format >> 4) & 15
    var result = value
    for channel in range(4):
        if channel >= count:
            result[channel] = Scalar[dtype](1 if channel == 3 else 0)
            continue
        var bits = Int((format >> 8) & 255)
        if bits == 10 and channel == 3:
            bits = 2
        comptime if dtype.is_floating_point():
            var number = value[channel].cast[DType.float32]()
            if encoding == 1 or encoding == 2:
                var scale = Float32((1 << (bits - (1 if encoding == 2 else 0))) - 1)
                var least = Float32(-1.0 if encoding == 2 else 0.0)
                number = number if number == number else Float32(0.0)
                number = round(max(least, min(number, Float32(1.0))) * scale) / scale
            if encoding == 3:
                number = number.cast[DType.float16]().cast[DType.float32]()
            if encoding == 4:
                # Unsigned floats of 11, 11 and 10 bits: 6 or 5 bits of mantissa and no sign.
                var steps = Float32(64.0 if channel < 2 else 32.0)
                if number < 0.0:
                    number = 0.0
                elif number == number and number < Float32(131072.0):
                    var least = Float32(1.0)
                    while least > Float32(0.00006103515625) and least > number:
                        least *= 0.5
                    while least * 2.0 <= number:
                        least *= 2.0
                    number = floor(number / least * steps) / steps * least
                    number = min(number, Float32(65024.0 if channel < 2 else 64512.0))
            result[channel] = number.cast[dtype]()
        else:
            if bits < 32:
                var places = Scalar[dtype](32 - bits)
                result[channel] = (value[channel] << places) >> places
    return result
"""

_LOAD = """def _crossgl_load_texel(
    image: CrossGLTexture, place: SIMD[DType.int32, 4], sample: Int
) -> SIMD[image.dtype, 4]:
    return _crossgl_image_texel(image.fetch(place, 0, sample), image.format)
"""

_STORE = """def _crossgl_store_texel(
    image: CrossGLTexture, place: SIMD[DType.int32, 4], sample: Int, value: SIMD[image.dtype, 4]
):
    var index = image.index(place, 0, sample)
    if index >= 0:
        image.texels[index] = _crossgl_image_texel(value, image.format)
"""

_ATOMIC = """def _crossgl_atomic_texel[
    operation: Int
](
    image: CrossGLTexture,
    place: SIMD[DType.int32, 4],
    sample: Int,
    value: Scalar[image.dtype],
    expected: Scalar[image.dtype] = 0,
) -> Scalar[image.dtype]:
    var index = image.index(place, 0, sample)
    if index < 0:
        return 0
    var cell = (image.texels + index).bitcast[Scalar[image.dtype]]()
    comptime if operation == 0:
        return Atomic[Scalar[image.dtype]].fetch_add(cell, value)
    var found = Atomic[Scalar[image.dtype]].load(cell)
    comptime if operation == 7:
        found = expected
        _ = Atomic[Scalar[image.dtype]].compare_exchange(cell, found, value)
        return found
    while True:
        var stored = value
        comptime if operation == 1:
            stored = min(found, value)
        comptime if operation == 2:
            stored = max(found, value)
        comptime if operation == 3:
            stored = found & value
        comptime if operation == 4:
            stored = found | value
        comptime if operation == 5:
            stored = found ^ value
        if Atomic[Scalar[image.dtype]].compare_exchange(cell, found, stored):
            return found
"""

_CUBE = """def _crossgl_cube_face(direction: SIMD[DType.float32, 4]) -> SIMD[DType.float32, 4]:
    # The s and t numerators, the major axis length and the face a direction points at.
    var x = direction[0]
    var y = direction[1]
    var z = direction[2]
    if abs(z) >= abs(y) and abs(z) >= abs(x):
        if z >= 0.0:
            return SIMD[DType.float32, 4](x, -y, abs(z), 4.0)
        return SIMD[DType.float32, 4](-x, -y, abs(z), 5.0)
    if abs(y) >= abs(x):
        if y >= 0.0:
            return SIMD[DType.float32, 4](x, z, abs(y), 2.0)
        return SIMD[DType.float32, 4](x, -z, abs(y), 3.0)
    if x >= 0.0:
        return SIMD[DType.float32, 4](-z, -y, abs(x), 0.0)
    return SIMD[DType.float32, 4](z, -y, abs(x), 1.0)


def _crossgl_cube_direction(face: Int, s: Float32, t: Float32) -> SIMD[DType.float32, 4]:
    if face == 0:
        return SIMD[DType.float32, 4](1.0, -t, -s, 0.0)
    if face == 1:
        return SIMD[DType.float32, 4](-1.0, -t, s, 0.0)
    if face == 2:
        return SIMD[DType.float32, 4](s, 1.0, t, 0.0)
    if face == 3:
        return SIMD[DType.float32, 4](s, -1.0, -t, 0.0)
    if face == 4:
        return SIMD[DType.float32, 4](s, -t, 1.0, 0.0)
    return SIMD[DType.float32, 4](-s, -t, -1.0, 0.0)
"""

_PLACE = """def _crossgl_wrap_texel(index: Int, size: Int, mode: Int32) -> Int:
    # The texel an address mode reads for one outside the texture, or -1 for the border.
    if mode == 0:
        return index % size
    if mode == 1:
        var turn = index % (2 * size)
        return turn if turn < size else 2 * size - 1 - turn
    if mode == 3:
        return index if index >= 0 and index < size else -1
    if mode == 4:
        return min(index if index >= 0 else -1 - index, size - 1)
    return max(0, min(index, size - 1))


def _crossgl_texel_place(
    tex: CrossGLTexture, sampler: Sampler, coordinate: SIMD[DType.float32, 4], level: Int
) -> SIMD[DType.float32, 4]:
    # Texel coordinates and the layer of coordinates whose last component is the array layer.
    var at = coordinate
    var layer = Float32(0.0)
    if tex.layered:
        layer = max(Float32(0.0), min(round(coordinate[3]), Float32(tex.depth_or_layers - 1)))
    if tex.cube:
        var face = _crossgl_cube_face(coordinate)
        at[0] = 0.5 * (face[0] / face[2] + 1.0)
        at[1] = 0.5 * (face[1] / face[2] + 1.0)
        at[2] = 0.0
        layer = layer * 6.0 + face[3]
    for axis in range(3):
        var texel = at[axis]
        if sampler.normalized or tex.cube:
            texel *= Float32(tex.extent(axis, level))
        if axis >= tex.dims or texel != texel:
            texel = 0.0
        at[axis] = max(Float32(-1.0e9), min(texel, Float32(1.0e9)))
    at[3] = layer
    return at


def _crossgl_filtered_texel[
    compare: Bool
](
    tex: CrossGLTexture, sampler: Sampler, place: SIMD[DType.int32, 4], level: Int, component: Int, reference: Float32
) -> SIMD[tex.dtype, 4]:
    # The texel a filter reads at a place that may lie outside the texture.
    var x = Int(place[0])
    var y = Int(place[1])
    var z = Int(place[2])
    var layer = Int(place[3])
    var width = tex.extent(0, level)
    var height = tex.extent(1, level)
    if tex.cube:
        if x < 0 or x >= width or y < 0 or y >= height:
            # Filtering is seamless: the texel lies on the next face.
            var s = (2.0 * Float32(x) + 1.0) / Float32(width) - 1.0
            var t = (2.0 * Float32(y) + 1.0) / Float32(height) - 1.0
            var next = _crossgl_cube_face(_crossgl_cube_direction(layer % 6, s, t))
            x = min(Int(0.5 * (next[0] / next[2] + 1.0) * Float32(width)), width - 1)
            y = min(Int(0.5 * (next[1] / next[2] + 1.0) * Float32(height)), height - 1)
            layer = layer - layer % 6 + Int(next[3])
    else:
        x = _crossgl_wrap_texel(x, width, sampler.address_u)
        y = _crossgl_wrap_texel(y, height, sampler.address_v)
        z = _crossgl_wrap_texel(z, tex.extent(2, level), sampler.address_w)
    var texel = sampler.border.cast[tex.dtype]()
    if x >= 0 and y >= 0 and z >= 0:
        texel = tex.fetch(SIMD[DType.int32, 4](Int32(x), Int32(y), Int32(z), Int32(layer)), level, 0)
    comptime if compare:
        var depth = texel[component].cast[DType.float32]()
        var passes = (
            sampler.compare == 7
            or (sampler.compare & 1 != 0 and reference < depth)
            or (sampler.compare & 2 != 0 and reference == depth)
            or (sampler.compare & 4 != 0 and reference > depth)
        )
        return SIMD[tex.dtype, 4](1 if passes else 0)
    return texel
"""

_SAMPLE = """def _crossgl_sample_level[
    compare: Bool
](
    tex: CrossGLTexture,
    sampler: Sampler,
    coordinate: SIMD[DType.float32, 4],
    offset: SIMD[DType.int32, 4],
    level: Int,
    linear: Bool,
    reference: Float32,
) -> SIMD[tex.dtype, 4]:
    var at = _crossgl_texel_place(tex, sampler, coordinate, level)
    var layer = Int32(at[3])
    if tex.dtype.is_integral() or not linear:
        var place = floor(at).cast[DType.int32]() + offset
        place[3] = layer
        return _crossgl_filtered_texel[compare](tex, sampler, place, level, 0, reference)
    var low = floor(at - 0.5)
    var part = at - 0.5 - low
    var sum = SIMD[DType.float32, 4](0.0)
    for corner in range(1 << tex.dims):
        var weight = Float32(1.0)
        var place = SIMD[DType.int32, 4](0, 0, 0, layer)
        for axis in range(tex.dims):
            place[axis] = Int32(low[axis]) + offset[axis]
            if (corner >> axis) & 1 == 1:
                place[axis] += 1
                weight *= part[axis]
            else:
                weight *= 1.0 - part[axis]
        if weight > 0.0:
            var texel = _crossgl_filtered_texel[compare](tex, sampler, place, level, 0, reference)
            sum += weight * texel.cast[DType.float32]()
    return sum.cast[tex.dtype]()


def _crossgl_sample[
    compare: Bool = False
](
    tex: CrossGLTexture,
    sampler: Sampler,
    coordinate: SIMD[DType.float32, 4],
    offset: SIMD[DType.int32, 4],
    lod: Float32,
    reference: Float32 = 0.0,
) -> SIMD[tex.dtype, 4]:
    var level = max(sampler.min_lod, min(lod + sampler.lod_bias, sampler.max_lod))
    var linear = sampler.mag_linear if level <= 0.0 else sampler.min_linear
    var last = Float32(tex.levels - 1)
    if tex.dtype.is_integral() or not sampler.mip_linear:
        var nearest = Int(max(Float32(0.0), min(ceil(level + 0.5) - 1.0, last)))
        return _crossgl_sample_level[compare](tex, sampler, coordinate, offset, nearest, linear, reference)
    level = max(Float32(0.0), min(level, last))
    var low = Int(level)
    var part = level - Float32(low)
    var near = _crossgl_sample_level[compare](tex, sampler, coordinate, offset, low, linear, reference)
    if part == 0.0:
        return near
    var far = _crossgl_sample_level[compare](tex, sampler, coordinate, offset, low + 1, linear, reference)
    var blend = near.cast[DType.float32]() * (1.0 - part) + far.cast[DType.float32]() * part
    return blend.cast[tex.dtype]()
"""

_GRADIENT = """def _crossgl_cube_gradient(
    face: Int, place: SIMD[DType.float32, 4], change: SIMD[DType.float32, 4]
) -> SIMD[DType.float32, 4]:
    # The change of a cube face's s and t for a change of the direction.
    var s = change[0]
    var t = -change[1]
    var major = change[2]
    if face == 5:
        s = -change[0]
        major = -change[2]
    if face == 2 or face == 3:
        t = change[2] if face == 2 else -change[2]
        major = change[1] if face == 2 else -change[1]
    if face == 0 or face == 1:
        s = -change[2] if face == 0 else change[2]
        major = change[0] if face == 0 else -change[0]
    var scale = 0.5 / (place[2] * place[2])
    return SIMD[DType.float32, 4](
        scale * (s * place[2] - place[0] * major), scale * (t * place[2] - place[1] * major), 0.0, 0.0
    )


def _crossgl_gradient_lod(
    tex: CrossGLTexture,
    coordinate: SIMD[DType.float32, 4],
    ddx: SIMD[DType.float32, 4],
    ddy: SIMD[DType.float32, 4],
) -> Float32:
    var x = ddx
    var y = ddy
    if tex.cube:
        var face = _crossgl_cube_face(coordinate)
        x = _crossgl_cube_gradient(Int(face[3]), face, ddx)
        y = _crossgl_cube_gradient(Int(face[3]), face, ddy)
    var length_x = Float32(0.0)
    var length_y = Float32(0.0)
    for axis in range(tex.dims):
        var size = Float32(tex.extent(axis, 0))
        length_x += (x[axis] * size) * (x[axis] * size)
        length_y += (y[axis] * size) * (y[axis] * size)
    var longest = max(length_x, length_y)
    if longest > 0.0:
        return 0.5 * log2(longest)
    return -1000.0
"""

_GATHER = """def _crossgl_gather[
    compare: Bool = False
](
    tex: CrossGLTexture,
    sampler: Sampler,
    coordinate: SIMD[DType.float32, 4],
    offsets: SIMD[DType.int32, 8],
    component: Int32 = 0,
    reference: Float32 = 0.0,
) -> SIMD[tex.dtype, 4]:
    # One component of four texels, each at its own x and y offset from the lower left texel of the footprint.
    var at = _crossgl_texel_place(tex, sampler, coordinate, 0)
    var low = floor(at - 0.5).cast[DType.int32]()
    var result = SIMD[tex.dtype, 4](0)
    for corner in range(4):
        var place = SIMD[DType.int32, 4](
            low[0] + offsets[2 * corner], low[1] + offsets[2 * corner + 1], 0, Int32(at[3])
        )
        var texel = _crossgl_filtered_texel[compare](tex, sampler, place, 0, Int(component), reference)
        result[corner] = texel[0 if compare else Int(component)]
    return result
"""

_LOD = """def _crossgl_query_lod(tex: CrossGLTexture, sampler: Sampler) -> SIMD[DType.float32, 2]:
    # The mip level a sample without an explicit level reads, and its unclamped level of detail.
    var lod = max(sampler.min_lod, min(sampler.lod_bias, sampler.max_lod))
    var level = max(Float32(0.0), min(lod, Float32(tex.levels - 1)))
    if not sampler.mip_linear:
        level = max(Float32(0.0), ceil(level + 0.5) - 1.0)
    return SIMD[DType.float32, 2](level, lod)
"""

# Each part of the runtime and the parts it uses. The order is the order of the module.
MOJO_TEXTURE_RUNTIME = {
    "sampler": (_SAMPLER, ()),
    "texture": (_TEXTURE, ("sampler",)),
    "format": (_FORMAT, ()),
    "load": (_LOAD, ("texture", "format")),
    "store": (_STORE, ("texture", "format")),
    "atomic": (_ATOMIC, ("texture",)),
    "cube": (_CUBE, ()),
    "place": (_PLACE, ("texture", "cube")),
    "sample": (_SAMPLE, ("place",)),
    "gradient": (_GRADIENT, ("texture", "cube")),
    "gather": (_GATHER, ("place",)),
    "lod": (_LOD, ("texture",)),
}


def mojo_runtime_source(parts):
    """The runtime text of ``parts`` and every part they use."""
    needed = set()
    pending = list(parts)
    while pending:
        part = pending.pop()
        if part not in needed:
            needed.add(part)
            pending.extend(MOJO_TEXTURE_RUNTIME[part][1])
    return "".join(
        f"{text}\n\n"
        for name, (text, _uses) in MOJO_TEXTURE_RUNTIME.items()
        if name in needed
    )


_FORMAT_SHAPE = re.compile(r"(rgba|rg|r)(8|16|32)(f|i|ui|_snorm)?")
_PACKED_FORMATS = {
    "rgb10_a2": (4, 1, 10),
    "rgb10_a2ui": (4, 0, 10),
    "r11f_g11f_b10f": (3, 4, 11),
}
_TEXEL_CHANNELS = re.compile(r"(?:[a-z0-9]*vec([2-4]))|(?:float|int|uint|half)")


def image_format_code(image_format, texel_type=None):
    """The ``format`` field of an image: channels, then the encoding, then the bits of a channel.

    Encodings are 0 for values, 1 for unsigned and 2 for signed normalized numbers, 3 for 16-bit floats and 4 for
    packed unsigned floats. Zero keeps every value as it is. ``texel_type`` is the CrossGL type of a texel whose
    format the host chooses.
    """
    if image_format in _PACKED_FORMATS:
        count, encoding, bits = _PACKED_FORMATS[image_format]
        return count | encoding << 4 | bits << 8
    match = _FORMAT_SHAPE.fullmatch(image_format or "")
    if match is None:
        match = _TEXEL_CHANNELS.fullmatch(texel_type or "")
        if match is None:
            return 0
        count = int(match.group(1) or 1)
        return 0 if count == 4 else count | 32 << 8
    count = {"r": 1, "rg": 2, "rgba": 4}[match.group(1)]
    bits = int(match.group(2))
    suffix = match.group(3)
    encoding = 0
    if suffix is None:
        encoding = 1
    elif suffix == "_snorm":
        encoding = 2
    elif suffix == "f" and bits == 16:
        encoding = 3
    if encoding == 0 and bits == 32 and count == 4:
        return 0
    return count | encoding << 4 | bits << 8
