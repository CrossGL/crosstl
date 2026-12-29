"""Slang aligned access signatures shared by discovery and the execution harness."""

from .model import VOID, Feature, Param, Signature, Type

# core.meta.slang's aligned pointer accesses. A CrossGL buffer reference promises the alignment
# of its block, so reading or writing its member emits the corresponding Slang aligned operation.
_INT = Type("int")
_POINTER = Param(_INT, "pointer")
_WORD = Param(_INT, "word reference")
ALIGNED_ACCESS = {
    ("loadAligned<4>", Signature(_INT, (_POINTER,))): (
        "{0}.value",
        Signature(_INT, (_WORD,)),
    ),
    ("storeAligned<4>", Signature(VOID, (_POINTER, Param(_INT)))): (
        "{0}.value = {1}",
        Signature(VOID, (_WORD, Param(_INT))),
    ),
}


def aligned_word(feature: Feature) -> bool:
    """The core operations taking a four-byte aligned pointer to an int."""
    return (
        feature.language == "slang"
        and feature.category == "function"
        and feature.group == "core"
        and feature.stage == "compute"
        and not feature.target
        and not feature.extension
        and feature.spelling == f"{feature.name}<4>"
        and ALIGNED_ACCESS.get((feature.spelling, feature.signature))
        == (feature.crossgl, feature.counterpart)
    )
