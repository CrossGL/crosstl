"""Rust byte-address views over the execution harness's two storage buffers."""

from .dialect import Dialect, ProbeError
from .model import Feature

_READ = ("from_slice", "load", "load_unchecked")
_WRITE = ("from_mut_slice", "store", "store_unchecked", "as_ref")


def kernel(feature: Feature, dialect: Dialect, baseline: bool) -> str:
    """Keep views live and all accesses aligned and disjoint across invocations."""
    if feature.stage != "compute" or dialect.language not in ("rust", "crossgl"):
        raise ProbeError(
            "byte-address buffer probes need a Rust or CrossGL compute kernel"
        )
    method = feature.name.removeprefix("ByteAddressableBuffer::")
    if method not in _READ + _WRITE:
        raise ProbeError(f"unknown byte-address buffer method {feature.name}")

    word = "u32" if dialect.language == "rust" else "uint"
    buffers = [(word, "uin"), (word, "outp")]
    if baseline:
        return dialect.kernel(buffers, _baseline(method))
    if dialect.language == "rust":
        return dialect.kernel(buffers, _native(method))
    if method in _READ:
        declarations = [
            "uniform ByteAddressBuffer uin @binding(0);",
            "buffer uint* outp @binding(1);",
        ]
    else:
        declarations = [
            "readonly buffer uint* uin @binding(0);",
            "uniform RWByteAddressBuffer outp @binding(1);",
        ]
    return dialect.kernel(
        [], _crossgl(method, feature.crossgl), declarations=declarations
    )


def _baseline(method: str) -> list[str]:
    # Match word accesses without constructing the views. Loads swap adjacent lanes, stores write only
    # odd slots. Constructors use contiguous words. as_ref re-reads the just-written even slot.
    if method == "as_ref":
        return ["outp[i * 2] = uin[i];", "outp[i * 2 + 1] = outp[i * 2] + 17;"]
    if method.startswith("load"):
        return ["outp[i] = uin[i ^ 1];"]
    if method.startswith("store"):
        return ["outp[i * 2 + 1] = uin[i];"]
    return ["outp[i] = uin[i];"]


def _native(method: str) -> list[str]:
    if method in _READ:
        load = "load" if method == "from_slice" else method
        offset = "id.x * 4" if method == "from_slice" else "(id.x ^ 1) * 4"
        return [
            "let src = spirv_std::ByteAddressableBuffer::from_slice(uin);",
            f"let word: u32 = unsafe {{ src.{load}({offset}) }};",
            "outp[i] = word;",
        ]
    view = "let mut dest = spirv_std::ByteAddressableBuffer::from_mut_slice(outp);"
    if method == "as_ref":
        return [
            view,
            "unsafe { dest.store(id.x * 8, uin[i]); }",
            "let back: u32 = unsafe { dest.as_ref().load(id.x * 8) };",
            "unsafe { dest.store(id.x * 8 + 4, back + 17); }",
        ]
    store = "store" if method == "from_mut_slice" else method
    offset = "id.x * 4" if method == "from_mut_slice" else "id.x * 8 + 4"
    return [view, f"unsafe {{ dest.{store}({offset}, uin[i]); }}"]


def _crossgl(method: str, function: str) -> list[str]:
    if method in _READ:
        offset = "i * 4u" if method == "from_slice" else "(i ^ 1u) * 4u"
        return [f"outp[i] = {function}(uin, {offset});"]
    if method == "as_ref":
        return [
            "buffer_store(outp, i * 8u, uin[i]);",
            f"uint back = {function}(outp, i * 8u);",
            "buffer_store(outp, i * 8u + 4u, back + 17u);",
        ]
    offset = "i * 4u" if method == "from_mut_slice" else "i * 8u + 4u"
    return [f"{function}(outp, {offset}, uin[i]);"]
