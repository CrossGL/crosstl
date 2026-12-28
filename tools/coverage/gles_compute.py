"""Compare buffer-only GLSL ES compute probes in the link worker's OpenGL ES 3.2 context."""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

from .model import Result

RUNTIME = "opengles-llvmpipe"

# The coverage templates bind scalar inputs, then a single output array. Do not attempt to
# dispatch shaders that need another resource, synchronization or a different workgroup size.
# In particular, a barrier followed by a constant write cannot test ordering with a single lane.
_EXTRA = re.compile(
    r"\b(uniform|shared|atomic\w*|subgroup\w*|sampler\w*|image\w*"
    r"|barrier|groupMemoryBarrier|memoryBarrier\w*)\b"
)
_SIZE = re.compile(r"\blocal_size_([xyz])\s*=\s*([\w]+)")
_BLOCK = re.compile(r"\blayout\s*\(([^)]*)\)\s*(?:\w+\s+)*buffer\b")
_OUTPUT = re.compile(r"\b(\w+)\s+outp\s*\[\s*\]")
_FLOAT = re.compile(r"float|vec[234]|mat[234](?:x[234])?")
# Stride in 32-bit words in std430 storage. A three-component vector has the stride of four.
_STRIDE = {"float": 1, "int": 1, "uint": 1, "mat2": 4}
for _prefix in ("", "i", "u"):
    for _width in (2, 3, 4):
        _STRIDE[f"{_prefix}vec{_width}"] = 2 if _width == 2 else 4


def accepts(result: Result) -> bool:
    """Only native one-invocation kernels with a known storage layout have a reference."""
    from . import execution

    source = result.sources[0]
    inputs = execution.input_buffers(source)
    return bool(
        result.feature.target != "vulkan"
        and inputs
        and _OUTPUT.search(source)
        and not _EXTRA.search(source)
        and _interface(source, len(inputs))
    )


def run(items: list[tuple[int, Result]], root: Path, workers: int):
    """Link and run the eligible GLSL ES probes on the same OpenGL ES context."""
    from . import linking

    yield from linking.readbacks(items, root, workers)


def _interface(source: str, count: int) -> bool:
    dimensions = _SIZE.findall(source)
    if ("x", "1") not in dimensions or any(size != "1" for _, size in dimensions):
        return False
    blocks = _BLOCK.findall(source)
    return len(blocks) == count + 1 and all(
        re.search(rf"\bbinding\s*=\s*{index}\b", block)
        for index, block in enumerate(blocks)
    )


def _dispatch(context, source, inputs, initial):
    """Run one invocation per group. Keep fresh storage for every dispatch, including the reference."""
    from . import execution

    shader = context.compute_shader(source)
    buffers = []
    try:
        for slot, data in enumerate((*inputs, initial)):
            buffer = context.buffer(data)
            buffers.append(buffer)
            buffer.bind_to_storage_buffer(slot)
        shader.run(group_x=execution.THREADS)
        context.memory_barrier()
        context.finish()
        output = buffers[-1].read()
        changed = any(buffer.read() != data for buffer, data in zip(buffers, inputs))
        error = context.error
        if error != "GL_NO_ERROR":
            raise RuntimeError(error)
        return output, changed
    finally:
        for buffer in buffers:
            buffer.release()
        shader.release()


def compare(sources: list[str], names: list[str], feature: str) -> dict:
    """Compare the linked sources. A missing or invalid reference never establishes a wrong translation."""
    from . import execution

    try:
        import moderngl
        import numpy as np
    except ImportError as error:
        return {"unrun": str(error)}
    native, translated = sources
    if not _interface(translated, len(names)) or _EXTRA.search(translated):
        return {"unrun": "the translation needs a different dispatch or resources"}
    # Attach to the GLES context the worker already made current. A standalone context would
    # silently run the shader as desktop OpenGL instead.
    role = "its native probe"
    try:
        context = moderngl.get_context()
        inputs = [execution.direct_inputs(feature, name).tobytes() for name in names]
        kind = _OUTPUT.search(native)[1]
        stride = _STRIDE.get(kind)
        count = execution.THREADS * (stride or execution.WORDS)
        initial = np.full(
            count + execution.WORDS, execution._UNWRITTEN, dtype=np.uint32
        )
        data = initial.tobytes()
        end = count * 4
        reference, touched = _dispatch(context, native, inputs, data)
        if touched or reference[end:] != data[end:]:
            return {"unrun": "its native probe did not produce a valid readback"}
        words = np.frombuffer(reference, dtype=np.uint32, count=count)
        if feature == "short-circuit-logic":
            if not execution.short_circuit_writes(kind, words):
                return {
                    "unrun": (
                        "native conditional writes differ from the expected pattern"
                    )
                }
        else:
            # A struct can have padding at arbitrary offsets. Require at least one word per invocation
            # in total for these probes, and a written word at every known scalar or vector stride.
            written = words != initial[:count]
            complete = (
                written.reshape(execution.THREADS, stride).any(axis=1).all()
                if stride
                else written.sum() >= execution.THREADS
            )
            if not complete:
                return {"unrun": "its native probe leaves output lanes unwritten"}
        role = "the translation"
        actual, touched = _dispatch(context, translated, inputs, data)
    except (RuntimeError, ValueError, moderngl.Error) as error:
        return {"unrun": f"{role} did not run (harness-error)\n{str(error)[:400]}"}
    if touched or actual[end:] != data[end:]:
        return {"wrong": execution._BROKEN["memory-corruption"]}
    if reference == actual:
        return {"matched": True}
    expected = np.frombuffer(reference, dtype=np.uint32)
    observed = np.frombuffer(actual, dtype=np.uint32)
    if _FLOAT.fullmatch(kind):
        # Only a floating-point output can contain equivalent NaNs with different payloads.
        detail = execution.difference(expected, observed)
        return {"wrong": detail} if detail else {"matched": True}
    first = int(np.argmax(expected != observed))
    return {
        "wrong": (
            f"{execution.DIVERGED}\nOutput word {first} is {int(observed[first])}, "
            f"expected {int(expected[first])}."
        )
    }


def judge(linked: Result, comparison: dict) -> Result:
    """Retain link evidence independently of whether either shader produced an output."""
    if comparison.get("matched") is True:
        return replace(linked, runtime=linked.linked)
    if detail := comparison.get("wrong"):
        return replace(
            linked,
            outcome="wrong",
            runtime=linked.linked,
            detail=f"on {linked.linked}, the translation {detail}",
        )
    reason = comparison.get("unrun") or "the harness recorded no readback"
    return replace(linked, unrun=f"on {linked.linked}, {reason}")
