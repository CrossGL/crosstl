"""Render the unmodified Metal vertex probes with a separate fragment function.

Exercise nonzero draw offsets, a permuted index buffer and two instances. A
native image must first match a CPU raster mask. A pair of blank images or
the same incorrect binding on both draws is never a successful comparison.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, replace

from .compute_words import DIVERGED, REJECTED
from .model import DIRECTIONS, Feature, Result

RUNTIME = "metal-apple"
NOT_SELECTED = "the Metal vertex draw was not selected"
_GROUPS = {
    "vertex": "ExecutionModel.Vertex",
    "vertex-index": "BuiltIn.VertexIndex",
    "instance-index": "BuiltIn.InstanceIndex",
    "base-vertex": "BuiltIn.BaseVertex Capability.DrawParameters",
    "base-instance": "BuiltIn.BaseInstance Capability.DrawParameters",
    "point-size": "BuiltIn.PointSize",
    "clip-distance": "BuiltIn.ClipDistance Capability.ClipDistance",
    "invariant-position": "Decoration.Invariant",
}


def supports(feature: Feature) -> bool:
    name = feature.name
    return name in _GROUPS and feature == Feature(
        "metal",
        "stage" if name == "vertex" else "graphics",
        name,
        None,
        group=_GROUPS[name],
        stage="vertex",
    )


def accepts(result: Result) -> bool:
    return (
        result.direction in DIRECTIONS
        and not (result.reference or result.into or result.partner_target)
        and supports(result.feature)
    )


_SIZE = 8
_PITCH = 256
_GUARD = b"\xd7" * _PITCH
_CORNERS = ((1, 1), (7, 1), (1, 6))
# Metal's fragment position contains 1/w. Check the factor of two even when
# scaling a homogeneous position leaves every screen coordinate unchanged.
_FRAGMENT = """#include <metal_stdlib>
using namespace metal;
fragment float4 observe(float4 p [[position]]) {
    return float4(1.0, float(p.w > 0.375), float(p.w < 0.75), 1.0);
}
"""


@dataclass(frozen=True)
class _Draw:
    base_vertex: int
    base_instance: int
    indices: tuple[int, int, int]
    w: int

    def vertices(self, name: str) -> bytes:
        # Start the first instance at the three screen-space corners. The
        # probe adds the selected identifier to clip x after doubling xyzw.
        data = bytearray(
            struct.pack("<4f", -8, -8, 0, 1)
            * (self.base_vertex + max(self.indices) + 1)
        )
        for (x, y), index in zip(_CORNERS, self.indices):
            vertex = self.base_vertex + index
            offset = {
                "vertex-index": vertex,
                "instance-index": self.base_instance,
                "base-vertex": self.base_vertex,
                "base-instance": self.base_instance,
            }.get(name, 0)
            struct.pack_into(
                "<4f",
                data,
                vertex * 16,
                (x / 4 - 1) * self.w - offset / 2,
                (1 - y / 4) * self.w,
                self.w / 2,
                self.w,
            )
        return bytes(data)

    def expected(self, name: str) -> bytes:
        def covered(x, y):
            if name == "point-size":
                return any(abs(x - u) < 1 and abs(y - v) < 1 for u, v in _CORNERS)
            if name == "clip-distance" and x < 4:
                return False
            # The slope cannot put a pixel center on this triangle's edge.
            # An instance ID (but not a base instance) moves the second
            # triangle one clip unit to the right, or 2/w pixels.
            if y < 1:
                return False
            shifts = (0, 2 / self.w) if name == "instance-index" else (0,)
            return any(
                x >= 1 + dx and 5 * (x - 1 - dx) + 6 * (y - 1) < 30 for dx in shifts
            )

        color = bytes((255, 255 if self.w == 1 else 0, 255, 255))
        return b"".join(
            color if covered(x + 0.5, y + 0.5) else bytes(4)
            for y in range(_SIZE)
            for x in range(_SIZE)
        )


_DRAWS = (_Draw(2, 5, (4, 0, 2), 1), _Draw(5, 2, (1, 3, 0), 2))


def _function(metal, device, source, entry):
    from tests.conformance.native import DriverRejected, metal_language_version

    options = metal.MTLCompileOptions.new()
    options.setLanguageVersion_(metal_language_version(metal))
    library, error = device.newLibraryWithSource_options_error_(source, options, None)
    if library is None:
        raise DriverRejected(f"Metal compiler: {error}")
    function = library.newFunctionWithName_(entry)
    if function is None:
        raise DriverRejected(f"missing Metal entry {entry}")
    return function


def _pipeline(metal, device, fragment, source, entry):
    from tests.conformance.native import DriverRejected

    descriptor = metal.MTLRenderPipelineDescriptor.new()
    descriptor.setVertexFunction_(_function(metal, device, source, entry))
    descriptor.setFragmentFunction_(fragment)
    descriptor.colorAttachments().objectAtIndexedSubscript_(0).setPixelFormat_(
        metal.MTLPixelFormatRGBA8Unorm
    )
    layout = metal.MTLVertexDescriptor.vertexDescriptor()
    attribute = layout.attributes().objectAtIndexedSubscript_(0)
    attribute.setFormat_(metal.MTLVertexFormatFloat4)
    attribute.setBufferIndex_(30)
    binding = layout.layouts().objectAtIndexedSubscript_(30)
    binding.setStride_(16)
    binding.setStepFunction_(metal.MTLVertexStepFunctionPerVertex)
    descriptor.setVertexDescriptor_(layout)
    state, error = device.newRenderPipelineStateWithDescriptor_error_(descriptor, None)
    if state is None:
        raise DriverRejected(f"Metal pipeline: {error}")
    return state


def _pixels(contents: bytes) -> bytes:
    if (
        len(contents) != (_SIZE + 2) * _PITCH
        or not contents.startswith(_GUARD)
        or not contents.endswith(_GUARD)
    ):
        raise RuntimeError("Metal image readback damaged a guard row")
    return b"".join(
        contents[i * _PITCH : i * _PITCH + _SIZE * 4] for i in range(1, _SIZE + 1)
    )


def _draw(metal, device, queue, state, draw, name):
    def buffer(data):
        result = device.newBufferWithBytes_length_options_(
            data, len(data), metal.MTLResourceStorageModeShared
        )
        if result is None:
            raise RuntimeError("Metal buffer allocation failed")
        return result

    vertices = draw.vertices(name)
    indices = struct.pack("<3H", *draw.indices)
    source, index = buffer(vertices), buffer(indices)
    initial = _GUARD * (_SIZE + 2)
    readback = buffer(initial)
    descriptor = metal.MTLTextureDescriptor.texture2DDescriptorWithPixelFormat_width_height_mipmapped_(
        metal.MTLPixelFormatRGBA8Unorm, _SIZE, _SIZE, False
    )
    descriptor.setUsage_(metal.MTLTextureUsageRenderTarget)
    descriptor.setStorageMode_(metal.MTLStorageModePrivate)
    target = device.newTextureWithDescriptor_(descriptor)
    if target is None:
        raise RuntimeError("Metal render target allocation failed")
    render_pass = metal.MTLRenderPassDescriptor.renderPassDescriptor()
    color = render_pass.colorAttachments().objectAtIndexedSubscript_(0)
    color.setTexture_(target)
    color.setLoadAction_(metal.MTLLoadActionClear)
    color.setClearColor_(metal.MTLClearColorMake(0, 0, 0, 0))
    color.setStoreAction_(metal.MTLStoreActionStore)
    commands = queue.commandBuffer()
    if commands is None:
        raise RuntimeError("Metal command buffer allocation failed")
    encoder = commands.renderCommandEncoderWithDescriptor_(render_pass)
    encoder.setRenderPipelineState_(state)
    encoder.setVertexBuffer_offset_atIndex_(source, 0, 30)
    primitive = (
        metal.MTLPrimitiveTypePoint
        if name == "point-size"
        else metal.MTLPrimitiveTypeTriangle
    )
    encoder.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount_baseVertex_baseInstance_(  # noqa: E501
        primitive,
        3,
        metal.MTLIndexTypeUInt16,
        index,
        0,
        2,
        draw.base_vertex,
        draw.base_instance,
    )
    encoder.endEncoding()
    blit = commands.blitCommandEncoder()
    blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_(  # noqa: E501
        target,
        0,
        0,
        metal.MTLOriginMake(0, 0, 0),
        metal.MTLSizeMake(_SIZE, _SIZE, 1),
        readback,
        _PITCH,
        _PITCH,
        0,
    )
    blit.endEncoding()
    commands.commit()
    commands.waitUntilCompleted()
    if commands.status() != metal.MTLCommandBufferStatusCompleted:
        raise RuntimeError(f"Metal execution: {commands.error()}")
    for supplied, original in ((source, vertices), (index, indices)):
        if bytes(supplied.contents().as_buffer(len(original))) != original:
            raise RuntimeError("Metal draw changed an input buffer")
    return _pixels(bytes(readback.contents().as_buffer(len(initial))))


def _difference(wanted, seen) -> str:
    if len(wanted) != len(seen):
        return f"expected {len(wanted)} bytes, read {len(seen)}"
    for i in range(0, len(wanted), 4):
        if wanted[i : i + 4] != seen[i : i + 4]:
            pos = i // 4
            return (
                f"pixel ({pos % _SIZE}, {pos // _SIZE}) expected {wanted[i:i+4].hex()}, "
                f"read {seen[i:i+4].hex()}"
            )
    return ""


def _compare(row, render):
    from tests.conformance.native import DriverRejected

    name = row.feature.name
    native, translation = row.sources
    for original, source in ((True, native), (False, translation)):
        entry = "probe" if original or row.direction == "input" else "vertex_main"
        try:
            images = render(source, entry, name)
        except DriverRejected as exc:
            if original:
                return replace(
                    row,
                    unrun=f"on {RUNTIME}, its native probe did not run (driver-rejected)\n{str(exc)[:600]}",
                )
            return replace(
                row,
                outcome="wrong",
                runtime=RUNTIME,
                detail=f"on {RUNTIME}, the translation {REJECTED}\n{str(exc)[:600]}",
            )
        for draw, image in zip(_DRAWS, images, strict=True):
            if diff := _difference(draw.expected(name), image):
                message = f"base vertex {draw.base_vertex}, base instance {draw.base_instance}: {diff}"
                if original:
                    return replace(
                        row,
                        unrun=f"on {RUNTIME}, its native probe diverged from the expected output\n{message}",
                    )
                return replace(
                    row,
                    outcome="wrong",
                    runtime=RUNTIME,
                    detail=f"on {RUNTIME}, the translation {DIVERGED}\n{message}",
                )
    return replace(row, runtime=RUNTIME)


def run(items):
    """Render only pairs retained after both compiler checks, on one Apple GPU."""
    try:
        import Metal

        device = Metal.MTLCreateSystemDefaultDevice()
        if device is None:
            raise RuntimeError("no Metal device")
        queue = device.newCommandQueue()
        if queue is None:
            raise RuntimeError("Metal command queue allocation failed")
        fragment = _function(Metal, device, _FRAGMENT, "observe")
    except (ImportError, RuntimeError) as exc:
        for index, row in items:
            yield index, replace(
                row, unrun=f"on {RUNTIME}, cannot prepare a Metal draw: {exc}"
            )
        return

    def render(source, entry, name):
        state = _pipeline(Metal, device, fragment, source, entry)
        return [_draw(Metal, device, queue, state, draw, name) for draw in _DRAWS]

    for index, row in items:
        try:
            checked = _compare(row, render)
        except RuntimeError as exc:
            checked = replace(
                row, unrun=f"on {RUNTIME}, Metal draw failed: {str(exc)[:600]}"
            )
        yield index, checked
