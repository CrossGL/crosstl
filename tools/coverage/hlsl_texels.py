"""Vulkan comparisons of HLSL typed buffer reads and their translations."""

from __future__ import annotations

from dataclasses import replace

from . import lowering, scalar_operators, workgroup_barrier
from .model import DIRECTIONS, PAIR, Feature, Param, Result, Signature, Type

LOAD = Feature(
    "hlsl",
    "method",
    "Buffer.Load",
    Signature(Type("float", (4,)), (Param(Type("int")),)),
    group="Buffer",
    crossgl="Load",
    spelling="Load",
)

RW_LOAD = replace(LOAD, name="RWBuffer.Load", group="RWBuffer")
TARGETS = {LOAD.name: {"rust"}, RW_LOAD.name: {"gles", "glsl", "rust"}}
CHECK = "indexed RGBA32F texels and untouched padding"
PARTIAL = "the translation did not run with all 64 texel indices"


def typed_views(result: Result, runtime: str) -> bool:
    """These routes bind a single 64-texel view in both compiled modules."""
    if (
        runtime != "vulkan-lavapipe"
        or result.reference
        or result.storage_offset
        or result.storage_format
        or result.partner_target
        or result.feature not in (LOAD, RW_LOAD)
    ):
        return False
    if result.direction == PAIR:
        return result.into in TARGETS[result.feature.name]
    return result.direction in DIRECTIONS and not result.into


def accepts(result: Result) -> bool:
    return (
        result.direction == PAIR
        and result.feature == LOAD
        and result.into == "wgsl"
        and not result.reference
        and not result.storage_offset
        and not result.partner_target
    )


def _texels(storage=False):
    """Use precisely the bytes supplied to the texel descriptor by Vulkan."""
    import numpy as np

    from tests.conformance import vulkan_resources

    kind = vulkan_resources.STORAGE_TEXEL if storage else vulkan_resources.UNIFORM_TEXEL
    image = {"type": kind, "format": "rgba32f"}
    return np.frombuffer(vulkan_resources.element_bytes(image, 0), "<f4")


class BufferLoad:
    """Every workgroup reads another lane's texel and stores all four binary32 words."""

    threads = 64
    out_count = threads * 4
    writable_inputs = ()
    description = "the four components of each Buffer.Load texel in index order"

    def inputs(self):
        import numpy as np

        return ((17 * np.arange(self.threads, dtype=np.int32) + 11) % self.threads,)

    def slots(self, translated: bool) -> tuple[int, ...]:
        # The result is at u1. DXC's t4 is an image, only WGSL needs a third buffer.
        return (0, 4, 1) if translated else (0, 1)

    def translated(self, data):
        return self, (*data, _texels().copy())

    def comparable_words(self, native):
        return native

    def check_native(self, words):
        import numpy as np

        (indices,) = self.inputs()
        expected = _texels().reshape(self.threads, 4)[indices].ravel().view(np.uint32)
        if words.shape != expected.shape or words.dtype != expected.dtype:
            return False, {"reason": "incomplete native Buffer.Load readback"}
        wrong = np.flatnonzero(words != expected)
        if len(wrong):
            offset = int(wrong[0])
            lane, component = divmod(offset, 4)
            return False, {
                "reason": (
                    f"native Buffer.Load lane {lane}, texel {indices[lane]}, component {component}: "
                    f"expected 0x{expected[offset]:08x}, observed 0x{words[offset]:08x}"
                )
            }
        return True, {}

    def layout_error(self, path, text, defined, translated: bool) -> str:
        """Check the compiled bindings independently of the storage order and debug names."""
        return layout_error(
            path, text, defined, language="wgsl" if translated else "hlsl"
        )


def layout_error(path, text, defined, *, language, storage=False, output=False) -> str:
    """Require the actual bound view and a dense signed-index and float4 result array."""
    from tests.conformance import vulkan_resources
    from tests.conformance.interface import InterfaceChanged, interface

    slots = BufferLoad().slots(language == "wgsl")
    try:
        layout = interface(path, "spirv", 1, input_count=len(slots) - 1, slots=slots)
    except InterfaceChanged as error:
        return str(error)
    if layout["group"] != (1, 1, 1):
        return "expected one Buffer.Load per workgroup"
    resources = layout.get("resources", [])
    if language == "wgsl":
        if resources:
            return "unexpected WGSL image or sampler"
    else:
        slot = 2 if output else (8 if storage else 4)
        binding = slot + (lowering.IMAGE_SHIFT if language == "hlsl" else 0)
        expected = dict(
            type=(
                vulkan_resources.STORAGE_TEXEL
                if storage
                else vulkan_resources.UNIFORM_TEXEL
            ),
            dimension="Buffer",
            element="float",
            format="rgba32f",
            count=1,
            set=0,
            binding=binding,
            ordinal=0,
        )
        if len(resources) != 1 or resources[0] != dict(
            expected, name=resources[0]["name"]
        ):
            return (
                "expected a single RGBA32F uniform texel buffer at t4"
                if language == "hlsl" and not storage and not output
                else f"expected a single RGBA32F texel buffer at binding {binding}"
            )
        # DXC must explicitly declare the RGBA32F view. Rust and desktop GLSL
        # use formatless reads with the same concrete RGBA32F host descriptor.
        images = [args for op, args in defined.values() if op == "OpTypeImage"]
        depth = "0" if language in ("gles", "glsl") else "2"
        fmt = "Unknown" if language in ("glsl", "rust") else "Rgba32f"
        if len(images) != 1 or images[0][1:] != [
            "Buffer",
            depth,
            "0",
            "0",
            "2" if storage else "1",
            fmt,
        ]:
            return "expected an explicit RGBA32F Buffer.Load input"
        if _texels(storage).size != BufferLoad.out_count:
            return "expected exactly 64 RGBA32F texels"

    decorations = {
        tuple(line.split())
        for line in text.splitlines()
        if line.lstrip().startswith(("OpDecorate ", "OpMemberDecorate "))
    }
    bindings = {d[3]: d[1] for d in decorations if len(d) == 4 and d[2] == "Binding"}
    for slot in slots:
        name = bindings.get(str(slot))
        if not name or not _matches(
            defined, decorations, name, slot, language != "hlsl"
        ):
            return f"unexpected Buffer.Load storage layout at binding {slot}"
    return ""


def readbacks(result, names, data, threads, words, unwritten, assembly):
    """Preserve the original array and visit every index once with the same modules."""
    import numpy as np

    if (
        threads != BufferLoad.threads
        or words < 4
        or names != ("iin",)
        or len(data) != 1
    ):
        return None
    (indices,) = data
    if (
        indices.ndim != 1
        or indices.dtype != np.int32
        or indices.size < threads
        or np.any(indices[:threads] < 0)
        or np.any(indices[:threads] >= threads)
    ):
        return None
    texels = _texels(result.feature == RW_LOAD)
    if texels.size != BufferLoad.out_count:
        return None
    alternate = indices.copy()
    alternate[:threads] = BufferLoad().inputs()[0]

    def reference(values):
        expected = np.full(threads * words, unwritten, np.uint32)
        expected[: BufferLoad.out_count] = (
            texels.reshape(threads, 4)[values[:threads]].ravel().view(np.uint32)
        )
        rule = scalar_operators.identify(
            CHECK, (result.sources[0], assembly), values, texels, expected
        )
        return expected, result.feature.name, expected.size, rule

    return reference(indices), ((alternate,), reference(alternate))


def _matches(defined, decorations, name, slot, block_storage):
    """A single dense array per binding. DXC uses BufferBlock, the other compilers use Block."""
    storage, layout = (
        ("StorageBuffer", "Block") if block_storage else ("Uniform", "BufferBlock")
    )
    opcode, args = defined.get(name, ("", []))
    if opcode != "OpVariable" or args[1:] != [storage]:
        return False
    opcode, pointer = defined.get(args[0], ("", []))
    if opcode != "OpTypePointer" or len(pointer) != 2 or pointer[0] != storage:
        return False
    block = pointer[1]
    opcode, members = defined.get(block, ("", []))
    if opcode != "OpTypeStruct" or len(members) != 1:
        return False
    array = members[0]
    opcode, elements = defined.get(array, ("", []))
    if opcode != "OpTypeRuntimeArray" or len(elements) != 1:
        return False
    if not {
        ("OpDecorate", name, "DescriptorSet", "0"),
        ("OpDecorate", block, layout),
        ("OpMemberDecorate", block, "0", "Offset", "0"),
        ("OpDecorate", array, "ArrayStride", "4" if slot == 0 else "16"),
    }.issubset(decorations):
        return False
    if slot == 4 and ("OpDecorate", name, "NonWritable") not in decorations:
        return False
    if slot == 0:
        return defined.get(elements[0]) == ("OpTypeInt", ["32", "1"])
    opcode, vector = defined.get(elements[0], ("", []))
    return (
        opcode == "OpTypeVector"
        and vector[1:] == ["4"]
        and defined.get(vector[0]) == ("OpTypeFloat", ["32"])
    )


def verified(record, case, outputs):
    """A single successful compiler invocation does not establish a device result."""
    return complete(record, case, outputs, BufferLoad.out_count) and (
        not case.endswith("-native") or BufferLoad().check_native(outputs[case])[0]
    )


def complete(record, case, outputs, length, runtime="vulkan-lavapipe"):
    """Require every dispatched word, including untouched padding."""
    import numpy as np

    words = outputs.get(case)
    return (
        workgroup_barrier.verified(record, case, runtime)
        and bool(record["execution"].get("device"))
        and isinstance(words, np.ndarray)
        and words.dtype == np.uint32
        and words.shape == (length,)
    )
