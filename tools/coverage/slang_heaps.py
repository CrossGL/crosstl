"""Two independent descriptor selections for Slang's structured-buffer reads."""

from __future__ import annotations

import struct
from dataclasses import dataclass, replace

from .model import Feature, Param, Signature, Type

_EXPLICIT = "getDescriptorFromExplicitHeapIndex"
_BUFFER = Type("", opaque="StructuredBuffer<float>")
_HANDLE = Type("", opaque="DescriptorHandle<StructuredBuffer<float>>")
_OPTIONS = Type("", opaque="BindlessDescriptorOptions")
_LOOKUP = Signature(_BUFFER, (Param(_HANDLE), Param(_OPTIONS, "const")))
_SIGNATURES = {
    "defaultGetDescriptorFromHandle": _LOOKUP,
    "getDescriptorFromDynamicResourceHeap": _LOOKUP,
    "nonuniform": Signature(_HANDLE, (Param(_HANDLE),)),
    _EXPLICIT: Signature(_BUFFER, (Param(Type("uint", (2,))),)),
}


def accepts(feature: Feature) -> bool:
    spelling = (
        f"{_EXPLICIT}<StructuredBuffer<float>>" if feature.name == _EXPLICIT else ""
    )
    return (
        feature.language == "slang"
        and feature.category == "function"
        and feature.group == "hlsl"
        and feature.stage == "compute"
        and not feature.target
        and not feature.extension
        and feature.spelling == spelling
        and feature.crossgl == (spelling or feature.name)
        and feature.counterpart is None
        and feature.name in _SIGNATURES
        and feature.signature == _SIGNATURES[feature.name]
    )


@dataclass(frozen=True)
class SlangHeapProbe:
    operation: str
    output: bool
    rotated: bool = False

    threads = out_count = 64
    writable_inputs: tuple[int, ...] = ()
    description = (
        "two sets of 64 binary32 words from separately selected storage buffers"
    )

    def slots(self, translated: bool) -> None:
        # heap_interface checks both sets, including each table element.
        return None

    def translated(self, data):
        return self, data

    def comparable_words(self, native):
        return native

    def constants(self):
        if self.operation != _EXPLICIT:
            return struct.pack("<2I", self.rotated, not self.rotated)
        return None

    def alternate(self, _data):
        second = replace(self, rotated=True)
        return second, second.constants()

    def inputs(self):
        import numpy as np

        # The explicit probe also loads i+1. Keep both words in range,
        # with the opposite index in the unused half of every uint2.
        first = (
            (np.arange(self.threads + 1, dtype=np.uint32) & 1) ^ int(self.rotated)
            if self.operation == _EXPLICIT
            else np.full(self.threads, -17.0, np.float32)
        )
        return (
            first,
            np.array([0x3F800001, 0x41200000], np.uint32),
            np.array([0xC0B80001, 0xC1200000], np.uint32),
        )

    def check_native(self, words):
        import numpy as np

        first, second = 0x3F800001, 0xC0B80001
        if self.rotated:
            first, second = second, first
        expected = np.full(self.threads, first, np.uint32)
        if self.operation == _EXPLICIT:
            expected[1::2] = second
        if words.shape != expected.shape or words.dtype != expected.dtype:
            return False, {"reason": f"incomplete native {self.operation} readback"}
        if len(mismatch := np.flatnonzero(words != expected)):
            i = mismatch[0]
            return False, {
                "reason": (
                    f"native {self.operation} word {i} was {int(words[i]):#010x}, expected {int(expected[i]):#010x}"
                )
            }
        return True, {}
