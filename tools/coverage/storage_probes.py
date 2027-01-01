"""Storage and observable effects of buffer probes on Vulkan and Direct3D.

An append writes zero to the ordinary result buffer even when it succeeds. Compare the
queue and counter too. One invocation makes the returned index deterministic.
Byte address writes use distinct aligned addresses and a guard word on either side.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from . import (
    gles_vulkan,
    hlsl_texels,
    rust_runtime_arrays,
    scalar_operators,
    slang_heaps,
)
from .model import DIRECTIONS, PAIR, VOID, Feature, Param, Result, Signature, Type
from .slang_aligned import aligned_word

_APPEND = "AppendStructuredBuffer.Append"
_CONSUME = "ConsumeStructuredBuffer.Consume"
_INCREMENT = "RWStructuredBuffer.IncrementCounter"
_DECREMENT = "RWStructuredBuffer.DecrementCounter"
_DIMENSIONS = {
    "StructuredBuffer.GetDimensions": 4,
    "RWStructuredBuffer.GetDimensions": 8,
    "AppendStructuredBuffer.GetDimensions": 8,
    "ConsumeStructuredBuffer.GetDimensions": 8,
}
_STRUCTURED_LOADS = {"StructuredBuffer.Load": 4, "RWStructuredBuffer.Load": 8}
# Every lane reads a different element than its own. Include two adjacent
# binary32 values to detect precision loss as well as indexing mistakes.
_STRUCTURED_INDICES = (3, 0, 7, 4, 1, 6, 2, 5)
_STRUCTURED_WORDS = (
    0x41140000,
    0x3F800001,
    0xC0200000,
    0x40100000,
    0x3F800000,
    0x3FC00000,
    0x3E800000,
    0xBFB00000,
)
_BYTE_SLOTS = {"ByteAddressBuffer": 4, "RWByteAddressBuffer": 8}
WGSL_DIMENSIONS = frozenset(_DIMENSIONS)
DIMENSION_CHECK = "buffer dimensions"
DIMENSION_QUERIES = tuple(
    Feature(
        "hlsl",
        "method",
        f"{owner}.GetDimensions",
        Signature(
            VOID, (Param(Type("uint"), "out"),) * (1 if owner in _BYTE_SLOTS else 2)
        ),
        group=owner,
        crossgl="GetDimensions",
        spelling="GetDimensions",
    )
    for owner in (*_BYTE_SLOTS, *(method.split(".")[0] for method in _DIMENSIONS))
)
_LOAD_WIDTHS = {"Load": 1, "Load2": 2, "Load3": 3, "Load4": 4}
# Keep even a mistaken Load4 at word index four in bounds.
_BYTE_WORDS = (43, 0x11223344, 0x81FF0001, 0x3F800001, 0x01234567, 47, 91, 121, 151)
BYTE_LOADS = tuple(
    Feature(
        "hlsl",
        "method",
        f"{owner}.{method}",
        Signature(Type("uint", (width,) if width > 1 else ()), (Param(Type("uint")),)),
        group=owner,
        crossgl=method,
        spelling=method,
    )
    for owner in _BYTE_SLOTS
    for method, width in _LOAD_WIDTHS.items()
)
# Offset 24 changes both the low nibble and the higher bits of offset 4.
# Keep even a mistaken Load4 at word index 24 within the buffer, with a guard.
_SECOND_BYTES = (
    3,
    0xFFFFF101,
    0xFF001003,
    0x86120009,
    0x10000008,
    0x80000100,
    0xFE000001,
    0xFE000000,
    0x80000001,
    0xFFFFFFFF,
    *range(9991, 10010),
)
# DXC, Rust, WGSL and direct SPIR-V use the first free binding. Slang, GLSL
# and GLSL ES put the counter immediately after the queue.
_COUNTER = {"gles": 9, "glsl": 9, "rust": 2, "slang": 9, "spirv": 2, "wgsl": 2}


class _BufferLayout:
    """By default the two shaders use the same buffers and return the same words."""

    def translated(self, data):
        return self, data

    def comparable_words(self, native):
        return native


@dataclass(frozen=True)
class SlangWordProbe(_BufferLayout):
    """One invocation. The addressed memory, ordinary input and padding hold distinct words."""

    operation: str
    threads = out_count = 1
    description = "the result, the pointed-to word and its guard"
    writable_inputs = (0,)
    initial = 0x8123EA7B
    value = 0xDA4567AB
    guard = tuple(range(100, 108))

    def slots(self, translated: bool) -> None:
        # The address argument uses a separate set. word_interface binds both sets.
        return None

    def inputs(self):
        import numpy as np

        return tuple(
            np.array((word, *self.guard), np.uint32)
            for word in (self.initial, self.value)
        )

    def check_native(self, words):
        load = self.operation == "load"
        expected = (
            self.initial if load else 0,
            self.initial if load else self.value,
            *self.guard,
        )
        if tuple(words) != expected:
            return False, {
                "reason": (
                    f"unexpected native aligned {self.operation} readback for {self.description}"
                )
            }
        return True, {}


@dataclass(frozen=True)
class CounterProbe(_BufferLayout):
    operation: str
    queue: int
    # D3D12 attaches this allocation to the UAV instead of a separate binding.
    counter: int | None

    threads = out_count = 1
    writable_inputs: tuple[int, ...] = (1, 2)
    description = "the result, three queue elements, the counter and its guard"

    def slots(self, translated: bool) -> tuple[int, ...] | None:
        """Ordinary input, queue, counter and output in host order."""
        if self.counter is None:
            return None
        return (0, self.queue, self.counter, 1) if translated else (0, 8, 2, 1)

    def uav(self, translated: bool) -> tuple[str, int]:
        return self.operation.partition(".")[0], self.queue if translated else 8

    def inputs(self):
        import numpy as np

        # Append uses the old index and consume uses the decremented index.
        # Guard both sides of index one and the next counter word.
        count = 2 if self.operation in (_CONSUME, _DECREMENT) else 1
        return (
            np.array([6.5, 1.5], np.float32),
            np.array([4.25, -0.5, 3.0], np.float32),
            np.array([count, 43], np.uint32),
        )

    def check_native(self, words):
        """A faulty reference cannot establish a result for the translation."""
        import numpy as np

        append = self.operation == _APPEND
        queue = np.array([4.25, 6.5 if append else -0.5, 3.0], np.float32).view(
            np.uint32
        )
        count = 1 if self.operation in (_CONSUME, _DECREMENT) else 2
        result = 0 if append else 1
        if self.operation == _CONSUME:
            result = queue[1]
        expected = np.array([result, *queue, count, 43], np.uint32)
        if words.dtype != expected.dtype or words.shape != expected.shape:
            return False, {"reason": "incomplete native queue, counter or output"}
        if not np.array_equal(words, expected):
            labels = (
                "output",
                "queue[0]",
                "queue[1]",
                "queue[2]",
                "counter",
                "counter guard",
            )
            index = int(np.flatnonzero(words != expected)[0])
            return False, {
                "reason": (
                    f"native {labels[index]} is {int(words[index]):#010x}, expected {int(expected[index]):#010x}"
                )
            }
        return True, {}


class IsolatedCounterProbe(CounterProbe):
    """IncrementCounter in Rust binds only the counter and result.

    The queue and the placeholder input have no reads or writes. DXC keeps both
    bindings, so check the native queue even though Rust cannot access it.
    """

    description = "the result, the counter and its guard"

    def slots(self, translated: bool) -> tuple[int, ...]:
        return (self.counter, 1) if translated else super().slots(False)

    def translated(self, data):
        return replace(self, writable_inputs=(0,)), (data[2],)

    def comparable_words(self, native):
        # The reference checked all three queue words before this comparison.
        return native[[0, 4, 5]]


@dataclass(frozen=True)
class ByteWriteProbe(_BufferLayout):
    """Input operands and the expected old and new words of a raw buffer write."""

    arguments: tuple[int, ...]
    before: tuple[int, ...]
    after: tuple[int, ...]
    results: tuple[int, ...] = (0,)
    signed: tuple[int, ...] = ()
    output: bool = False
    floats: tuple[float, ...] = ()
    result_width: int = 1
    description = (
        "the results followed by the byte address buffer including both guards"
    )

    @property
    def threads(self) -> int:
        return len(self.results) // self.result_width

    @property
    def out_count(self) -> int:
        return len(self.results)

    @property
    def writable_inputs(self) -> tuple[int, ...]:
        return (2,) if self.signed or self.floats else (1,)

    def slots(self, translated: bool) -> tuple[int, ...]:
        # Signed and float operands precede uin. The generated receiver
        # follows the result buffer. The source and its round trip keep u8.
        (result,) = self.writable_inputs
        receiver = result + 1 if translated and self.output else 8
        return (*range(result), receiver, result)

    def inputs(self):
        import numpy as np

        ints = (np.array(self.signed, np.int32),) if self.signed else ()
        floats = (np.array(self.floats, np.float32),) if self.floats else ()
        return (
            *ints,
            *floats,
            np.array(self.arguments, np.uint32),
            np.array([43, *self.before, 47], np.int32).view(np.uint32),
        )

    def check_native(self, words):
        import numpy as np

        expected = np.array([*self.results, 43, *self.after, 47], np.int32).view(
            np.uint32
        )
        if words.shape != expected.shape or words.dtype != expected.dtype:
            return False, {"reason": "incomplete native result or byte address buffer"}
        mismatches = np.flatnonzero(words != expected)
        if len(mismatches):
            index = int(mismatches[0])
            receiver = index - len(self.results)
            where = (
                f"result word {index}"
                if receiver < 0
                else f"byte address buffer word {receiver}"
            )
            return False, {
                "reason": (
                    f"native {where} is {int(words[index]):#010x}, expected {int(expected[index]):#010x}"
                )
            }
        return True, {}


# Each invocation reads successive arguments starting at its own index. The two
# conditional writes compare 8 at byte offset 4 (match) and 0x12345678 at 8 (miss).
_COMPARE = (4, 8, 0x12345678, 0xABCDEF01)
_WRITES = {
    "Store": ByteWriteProbe((4, 10), (12,), (10,)),
    "Store2": ByteWriteProbe((4, 10, 20), (12, 13), (10, 20)),
    "Store3": ByteWriteProbe((4, 10, 20, 30), (12, 13, 14), (10, 20, 30)),
    "Store4": ByteWriteProbe((4, 10, 20, 30, 40), (12, 13, 14, 15), (10, 20, 30, 40)),
    "InterlockedAdd": ByteWriteProbe((4, 10), (12,), (22,)),
    "InterlockedAnd": ByteWriteProbe((4, 10), (12,), (8,)),
    "InterlockedOr": ByteWriteProbe((4, 10), (12,), (14,)),
    "InterlockedXor": ByteWriteProbe((4, 10), (12,), (6,)),
    "InterlockedMin": ByteWriteProbe((4, 8), (13, -7), (-13, -7), (0, 0), (-13, 7)),
    "InterlockedMax": ByteWriteProbe((4, 8), (13, -7), (13, 7), (0, 0), (-13, 7)),
    "InterlockedExchange": ByteWriteProbe(
        (4, 8, 0x12345678), (13, 17), (8, 0x12345678), (13, 17)
    ),
    "InterlockedCompareExchange": ByteWriteProbe(
        _COMPARE, (8, 17), (0x12345678, 17), (8, 17)
    ),
    "InterlockedCompareStore": ByteWriteProbe(
        _COMPARE, (8, 17), (0x12345678, 17), (0, 0)
    ),
}

# The two lanes operate on disjoint addresses. One compare must match and
# one must miss, by a single bit of binary32 or by the upper 32 bits alone.
_FLOAT_ORIGINALS = (0x3FC00000, 0x40100001)  # 1.5 and one ULP above 2.25
_WIDE_ORIGINALS = (0x10203040, 0x11223344, 0x55667788, 0x22334455)
_COMPARE_ORIGINALS = (16, 0, 0x12345678, 7)
_UNSIGNED_ARGS = (8, 16, 0x0F0F0F0F)
_WIDE_BUFFER = (29, *_WIDE_ORIGINALS, 31)
_WARP_WRITES = {
    "InterlockedExchangeFloat": ByteWriteProbe(
        (4, 8),
        _FLOAT_ORIGINALS,
        (0x40100000, 0x40600000),
        _FLOAT_ORIGINALS,
        floats=(2.25, 3.5),
    ),
    "InterlockedCompareExchangeFloatBitwise": ByteWriteProbe(
        (4, 8),
        _FLOAT_ORIGINALS,
        (0x40100000, 0x40100001),
        _FLOAT_ORIGINALS,
        floats=(1.5, 2.25, 3.5),
    ),
    # Two extra guard words align each 64-bit destination to eight bytes.
    "InterlockedExchange64": ByteWriteProbe(
        (8, 16),
        _WIDE_BUFFER,
        (29, -13, -1, 17, 0, 31),
        _WIDE_ORIGINALS,
        signed=(-13, 17),
        result_width=2,
    ),
    "InterlockedCompareExchange64": ByteWriteProbe(
        (8, 16, 0x12345678, 0x31415926),
        (29, *_COMPARE_ORIGINALS, 31),
        (29, 0x12345678, 0, 0x12345678, 7, 31),
        _COMPARE_ORIGINALS,
        result_width=2,
    ),
    # Compare-store has no return value. Both shaders write zero to the result
    # buffer, so only the receiver can show a lost store or a spurious match.
    # The second comparison differs by the high word or just the sign of zero.
    "InterlockedCompareStore64": ByteWriteProbe(
        (8, 16, 0x12345678, 0x31415926),
        (29, *_COMPARE_ORIGINALS, 31),
        (29, 0x12345678, 0, 0x12345678, 7, 31),
        (0, 0),
    ),
    "InterlockedCompareStoreFloatBitwise": ByteWriteProbe(
        (4, 8),
        (0x3FC00000, 0),
        (-0x80000000, 0),
        (0, 0),
        floats=(1.5, -0.0, 3.5),
    ),
    # Lane zero adds 16 to a low word of 0xfffffff8 and must carry.
    "InterlockedAdd64": ByteWriteProbe(
        _UNSIGNED_ARGS,
        (29, -8, 17, 0x55667788, 0x22334455, 31),
        (29, 8, 18, 0x64758697, 0x22334455, 31),
        (0, 0),
    ),
    "InterlockedAnd64": ByteWriteProbe(
        _UNSIGNED_ARGS,
        _WIDE_BUFFER,
        (29, 0, 0, 0x05060708, 0, 31),
        (0, 0),
    ),
    "InterlockedOr64": ByteWriteProbe(
        _UNSIGNED_ARGS,
        _WIDE_BUFFER,
        (29, 0x10203050, 0x11223344, 0x5F6F7F8F, 0x22334455, 31),
        (0, 0),
    ),
    "InterlockedXor64": ByteWriteProbe(
        _UNSIGNED_ARGS,
        _WIDE_BUFFER,
        (29, 0x10203050, 0x11223344, 0x5A697887, 0x22334455, 31),
        (0, 0),
    ),
    # Each signed comparison would go the other way using the low words alone.
    "InterlockedMin64": ByteWriteProbe(
        (8, 16), (29, 7, -1, -7, 0, 31), (29, 7, -1, -3, -1, 31), (0, 0), (3, -3)
    ),
    "InterlockedMax64": ByteWriteProbe(
        (8, 16), (29, 7, -1, -7, 0, 31), (29, 3, 0, -7, 0, 31), (0, 0), (3, -3)
    ),
}


@dataclass(frozen=True)
class ReadProbe(_BufferLayout):
    receiver: int
    translated_receiver: int
    expected: tuple[int, ...] = (7, 4)
    description: str = "the element count and stride in bytes"
    byte_offset: int | None = None
    indices: tuple[int, ...] = ()
    unsigned: bool = False
    byte_words: tuple[int, ...] = _BYTE_WORDS
    dimensions: tuple[tuple[float, ...], tuple[float, ...]] = (
        (6.5, 1.5, 2.5),
        tuple(range(7)),
    )
    writable_inputs = ()

    @classmethod
    def indexed(cls, slot: int, direction: str, *, unsigned: bool = False):
        return cls(
            slot,
            2 if direction == "output" else slot,
            tuple(_STRUCTURED_WORDS[i] for i in _STRUCTURED_INDICES),
            "the loaded elements",
            indices=_STRUCTURED_INDICES,
            unsigned=unsigned,
        )

    @property
    def threads(self) -> int:
        return len(self.indices) or 1

    @property
    def out_count(self) -> int:
        return len(self.expected)

    def slots(self, translated: bool) -> tuple[int, ...]:
        return (0, self.translated_receiver if translated else self.receiver, 1)

    def inputs(self):
        import numpy as np

        if self.byte_offset is not None:
            return np.array([self.byte_offset], np.uint32), np.array(
                self.byte_words, np.uint32
            )
        if self.indices:
            words = np.array(_STRUCTURED_WORDS, np.uint32)
            if self.unsigned:
                return np.array(self.indices, np.uint32), words
            return np.array(self.indices, np.int32), words.view(np.float32)
        # Keep all lengths distinct so querying the dummy input or returning
        # the byte count instead of the element count cannot accidentally pass.
        return tuple(np.array(values, np.float32) for values in self.dimensions)

    def check_native(self, words):
        import numpy as np

        if not np.array_equal(words, self.expected):
            return False, {
                "reason": f"unexpected native buffer readback for {self.description}"
            }
        return True, {}


@dataclass(frozen=True)
class RepeatedProbe(_BufferLayout):
    """Two independently checked payloads for one shader and binding layout."""

    operation: str
    d3d12_cbv: tuple[int, int] | None = None

    threads = out_count = gles_vulkan.THREADS
    writable_inputs: tuple[int, ...] = ()
    rotated: bool = False

    def binding(self, translated: bool) -> tuple[int, int] | str | None:
        """The Vulkan attributes in the original HLSL do not assign a DXIL
        register. The generated DirectX fallback explicitly binds b2."""
        if not translated and self.d3d12_cbv == (2, 0):
            return self.operation
        return self.d3d12_cbv

    def upload(self, data: bytes | None, translated: bool) -> bytes | None:
        # For the original DXIL only, scale/bias start at byte zero even with
        # vk::offset(16). Rotate the payload so a read at the wrong offset
        # returns different values. Never derive positions from a translation.
        if (
            data is not None
            and not translated
            and self.d3d12_cbv == (2, 0)
            and self.operation == "push-constant-offset"
        ):
            return data[16:] + data[:16]
        return data

    @property
    def description(self):
        if self.operation in gles_vulkan.SPECIALIZATIONS:
            return "64 binary32 values with the module default and 64 with specialization ID 0 overridden"
        resource = (
            "textures" if self.operation == gles_vulkan.SHARED_SAMPLER else "constants"
        )
        return f"two sets of 64 binary32 values computed with different {resource}"

    def alternate(self, data: bytes | None):
        if self.operation not in gles_vulkan.OFFSETS:
            return replace(self, rotated=True), None
        # Cycle two words to replace both scale and bias. No upload depends
        # on the reflected offsets, which are separately checked.
        return replace(self, rotated=True), data[8:] + data[:8]

    def slots(self, translated: bool) -> tuple[int, ...]:
        return (0, 1)

    def inputs(self):
        import numpy as np

        if self.operation == gles_vulkan.SHARED_SAMPLER:
            # Cover every nearest column in and outside [0, 1] away from boundaries.
            return ((np.arange(self.threads, dtype=np.float32) - 31.5) / 16,)
        # Small multiples of 1/8 make both the product and the sum exact.
        return ((np.arange(self.threads, dtype=np.float32) - 32) * 0.125,)

    def _expected_words(self):
        import numpy as np

        if self.operation == gles_vulkan.SHARED_SAMPLER:
            seed = gles_vulkan.SECOND_SEED if self.rotated else 0
            return gles_vulkan.sample_words(self.inputs()[0], seed)
        if self.operation in gles_vulkan.SPECIALIZATIONS:
            return gles_vulkan.specialization_words(
                self.operation, self.inputs()[0], self.rotated
            )
        from .execution import CONSTANTS

        constants = np.frombuffer(CONSTANTS, "<f4")
        first, *rest = gles_vulkan.OFFSETS[self.operation]
        shift = 2 if self.rotated else 0
        scale = constants[first // 4 + shift]
        bias = constants[rest[0] // 4 + shift] if rest else 0
        return (self.inputs()[0] * scale + bias).view(np.uint32)

    def check_native(self, words):
        import numpy as np

        if not np.array_equal(words, self._expected_words()):
            return False, {"reason": f"unexpected native {self.operation} readback"}
        return True, {}


BufferProbe = (
    CounterProbe
    | ByteWriteProbe
    | ReadProbe
    | RepeatedProbe
    | SlangWordProbe
    | slang_heaps.SlangHeapProbe
    | hlsl_texels.BufferLoad
)


def buffer_probe(result: Result, *, via_spirv: bool = True) -> BufferProbe | None:
    """Use only probes with known operations and layouts on both ends."""
    if via_spirv and gles_vulkan.accepts(result):
        return RepeatedProbe(result.feature.name)
    if via_spirv and hlsl_texels.accepts(result):
        return hlsl_texels.BufferLoad()
    if via_spirv and rust_runtime_arrays.accepts(result):
        return ReadProbe.indexed(8, result.direction, unsigned=True)
    feature = result.feature
    if (
        not via_spirv
        and feature.language == "hlsl"
        and feature.category == "resource"
        and feature.stage == "compute"
        and not feature.target
        and not feature.extension
        and result.direction in DIRECTIONS
        and not result.into
        and not result.reference
        and not result.storage_offset
    ):
        # The layout in templates.bindings is a contract, not a value
        # to discover from the translated shader.
        if (
            feature.name == "descriptor-set"
            and feature.group == "Decoration.DescriptorSet"
        ):
            return RepeatedProbe(feature.name, d3d12_cbv=(3, 1))
        if (feature.name, feature.group) in {
            ("push-constant", "StorageClass.PushConstant"),
            ("push-constant-offset", "StorageClass.PushConstant Decoration.Offset"),
        }:
            return RepeatedProbe(feature.name, d3d12_cbv=(2, 0))
    if via_spirv and feature.language == "slang":
        if (
            result.direction in DIRECTIONS
            and not result.into
            and not result.reference
            and not result.storage_offset
        ):
            if aligned_word(feature):
                return SlangWordProbe(feature.name.removesuffix("Aligned"))
            if slang_heaps.accepts(feature):
                return slang_heaps.SlangHeapProbe(
                    feature.name, result.direction == "output"
                )
    if feature.language != "hlsl" or feature.category != "method" or result.reference:
        return None
    name = feature.name
    if result.direction in DIRECTIONS and not result.into:
        owner, _, method = name.partition(".")
        if owner == "RWByteAddressBuffer" and method in _WRITES:
            return replace(_WRITES[method], output=result.direction == "output")
        if not via_spirv and owner == "RWByteAddressBuffer" and method in _WARP_WRITES:
            return replace(_WARP_WRITES[method], output=result.direction == "output")
        if owner in _BYTE_SLOTS:
            slot = _BYTE_SLOTS[owner]
            target = 2 if result.direction == "output" else slot
            if method == "GetDimensions":
                return ReadProbe(slot, target, (28,), "the buffer size in bytes")
            if method in _LOAD_WIDTHS:
                # ByteAddressBuffer.Load takes a byte offset divisible by four.
                # Offset four distinguishes a word index from a byte address.
                loaded = _BYTE_WORDS[1 : 1 + _LOAD_WIDTHS[method]]
                return ReadProbe(
                    slot, target, loaded, "the loaded words", byte_offset=4
                )
        if name in (_APPEND, _CONSUME, _INCREMENT, _DECREMENT):
            # A round trip preserves u8. The output declares its queue after
            # two ordinary buffers, and DXC places the SPIR-V counter at 3.
            output = result.direction == "output"
            counter = (3 if output else 2) if via_spirv else None
            return CounterProbe(name, 2 if output else 8, counter)
    # Direct3D supplies the other structured views itself.
    if not via_spirv:
        return None
    if name in _DIMENSIONS:
        slot = _DIMENSIONS[name]
        if result.direction == PAIR and result.into == "wgsl":
            return ReadProbe(slot, slot)
        if result.direction in DIRECTIONS and not result.into:
            return ReadProbe(slot, 2 if result.direction == "output" else slot)
        return None
    if (
        result.direction == PAIR
        and result.into in _COUNTER
        and name in (_APPEND, _INCREMENT)
    ):
        if name == _INCREMENT and result.into == "rust":
            return IsolatedCounterProbe(name, 8, _COUNTER[result.into])
        return CounterProbe(name, 8, _COUNTER[result.into])
    if result.direction in DIRECTIONS and not result.into and name in _STRUCTURED_LOADS:
        return ReadProbe.indexed(_STRUCTURED_LOADS[name], result.direction)
    return None


def alternate_read(result: Result, runtime: str) -> ReadProbe | None:
    """Repeat the verified HLSL byte loads and buffer size queries on Vulkan."""
    if (
        runtime != "vulkan-lavapipe"
        or result.feature not in BYTE_LOADS + DIMENSION_QUERIES
        or result.storage_offset
        or result.storage_format
        or result.partner_target
    ):
        return None
    probe = buffer_probe(result)
    if not isinstance(probe, ReadProbe):
        return None
    if result.feature in DIMENSION_QUERIES:
        raw = result.feature.group in _BYTE_SLOTS
        return replace(
            probe,
            dimensions=((2.0, -4.5, 1.0, -0.5, 6.5), tuple(range(1, 14))),
            expected=(52,) if raw else (13, 4),
            description=(
                "the size of a 52-byte buffer"
                if raw
                else "13 elements and their byte stride"
            ),
        )
    if probe.byte_offset != 4:
        return None
    offset = 24
    start = offset // 4
    return replace(
        probe,
        byte_offset=offset,
        byte_words=_SECOND_BYTES,
        expected=_SECOND_BYTES[start : start + probe.out_count],
        description=f"the loaded words at byte {offset}",
    )


def dimension_reference(result: Result, data, assembly):
    """Read size and stride from the actual upload, independently of the literal fixture."""
    import numpy as np

    _, buffer = data
    words = (
        (buffer.nbytes,)
        if result.feature.group in _BYTE_SLOTS
        else (buffer.size, buffer.itemsize)
    )
    expected = np.array(words, np.uint32)
    rule = scalar_operators.identify(
        DIMENSION_CHECK, (result.sources[0], assembly), *data, expected
    )
    return expected, result.feature.name, expected.size, rule
