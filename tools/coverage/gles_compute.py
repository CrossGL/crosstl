"""Compare GLSL ES compute probes in the link worker's OpenGL ES 3.2 context."""

from __future__ import annotations

import re
import struct
from dataclasses import replace
from pathlib import Path

from . import (
    atomic_results,
    bit_queries,
    float_predicates,
    float_results,
    gles_atomics,
    gles_counters,
    gles_fences,
    gles_images,
    gles_samplers,
    rounded_sums,
)
from .model import Result

RUNTIME = "opengles-llvmpipe"

# The coverage templates bind scalar inputs, then a single output array. Only known probes
# receive a std140 block, texture, counter or shared cell. Exclude synchronization and larger groups.
# In particular, a barrier followed by a constant write cannot test ordering with a single lane.
_EXTRA = re.compile(
    r"\b(uniform|shared|atomic\w*|subgroup\w*|sampler\w*|image\w*"
    r"|barrier|groupMemoryBarrier|memoryBarrier\w*)\b"
)
_SIZE = re.compile(r"\blocal_size_([xyz])\s*=\s*([\w]+)")
_BLOCK = re.compile(r"\blayout\s*\(([^)]*)\)\s*(?:\w+\s+)*buffer\b")
_OUTPUT = re.compile(r"\b(\w+)\s+outp\s*\[\s*\]")
_FLOAT = re.compile(r"float|vec[234]|mat[234](?:x[234])?")
_UNIFORM = re.compile(r"\blayout\(std140, binding = (\d+)\) uniform \w+ \{")
_VECTOR = re.compile(r"[iu]?vec([234])")
_MATRIX = re.compile(r"mat([234])(?:x([234]))?")


def _shape(source: str, kind: str) -> tuple[int, int]:
    """Number and width of the std430 vectors in one output element."""
    if kind in ("float", "int", "uint"):
        return 1, 1
    if vector := _VECTOR.fullmatch(kind):
        return 1, int(vector[1])
    if matrix := _MATRIX.fullmatch(kind):
        columns, rows = int(matrix[1]), int(matrix[2] or matrix[1])
        # The output is the final storage block. A member can override the block's layout.
        block = list(_BLOCK.finditer(source))[-1]
        layout = source[block.start() : _OUTPUT.search(source).start()]
        order = re.findall(r"\b(row_major|column_major)\b", layout)
        if order and order[-1] == "row_major":
            return rows, columns
        return columns, rows
    return 0, 0


def _extra_resources(source, feature, *, native=False):
    if feature in gles_atomics.OPERATIONS:
        source = gles_atomics.checked_header(source, feature, native=native)
        if source is None:
            return True
    if feature in gles_atomics.SHARED or feature in gles_counters.PROBES:
        shared = feature in gles_atomics.SHARED
        if not gles_atomics.single_lane(source, shared=shared):
            return True
        remaining = gles_atomics.shared_remaining if shared else gles_counters.remaining
        source = remaining(source, feature, native=native)
        if source is None:
            return True
    if feature in gles_images.PROBES:
        source = gles_images.remaining(source, feature, native=native)
        if source is None:
            return True
    if feature in gles_samplers.PROBES:
        source = gles_samplers.remaining(source, feature)
    if feature.startswith("uniform-"):
        # The uniform probes place one std140 block after the storage buffers.
        blocks = _UNIFORM.findall(source)
        if (native and blocks != ["3"]) or len(blocks) > 1:
            return True
        source = _UNIFORM.sub("", source)
    return bool(_EXTRA.search(source))


def _constants(feature):
    from . import execution

    if not feature.startswith("uniform-"):
        return (None,)
    data = execution.CONSTANTS
    if feature == "uniform-bool":
        # The first and third std140 words are Booleans. Cover their truth table.
        return tuple(
            struct.pack("<IfIf", a, -1.75 + b, b, 0.5 + b)
            for a in (0, 1)
            for b in (0, 1)
        )
    if feature == "uniform-bool-vector":
        # Distinguish all seven lanes and exercise all four combinations of f.w and g.y.
        masks = (0, 0b1001101, 0b1100110, 0b1111000)
        return tuple(
            struct.pack("<7If", *((mask >> i) & 1 for i in range(7)), scale)
            for mask, scale in zip(masks, (0.75, 2.0, -1.0, 3.25))
        )
    # Rotate the four distinct rows so a constant-folded reference is detectable.
    return data, data[16:] + data[:16]


def accepts(result: Result) -> bool:
    """Only kernels with a known storage layout and workgroup size have a reference."""
    from . import execution, gles_image_functions, gles_shared, scalar_operators

    if result.feature.name == "barrier":
        return (
            result.feature == gles_shared.BARRIER
            and result.direction in {"input", "output"}
            and not result.into
            and not result.reference
            and execution.THREADS == 64
            and len(result.sources) == 2
            and gles_shared.barrier_schedule(result.sources[0]) is not None
        )

    if result.feature.name in gles_fences.PROBES:
        return gles_fences.accepts(result)
    if result.feature.name in gles_shared.PROBES:
        return gles_shared.accepts(result.feature) and gles_shared.safe(
            result.sources[0], result.feature.name
        )

    feature = result.feature
    if (
        feature.name in gles_image_functions.SIGNATURES
        and not gles_image_functions.accepts(feature)
    ):
        return False
    if feature.name in gles_images.LAYERED and (
        feature.category != "resource"
        or feature.signature
        or feature.counterpart
        or feature.target
        or feature.stage != "compute"
    ):
        return False
    source = result.sources[0]
    inputs = execution.input_buffers(source)
    if feature.name in rounded_sums.INPUTS and (
        feature.language != "gles"
        or result.into
        or result.reference
        or not rounded_sums.accepts(feature)
        or inputs != rounded_sums.INPUTS[feature.name]
        or not re.search(r"\bfloat\s+fin\s*\[\s*\]\s*;", source)
        or ("iin" in inputs and not re.search(r"\bint\s+iin\s*\[\s*\]\s*;", source))
        or not re.search(r"\bfloat\s+outp\s*\[\s*\]\s*;", source)
    ):
        return False
    if feature.name in scalar_operators.INPUTS and (
        feature.language != "gles"
        or result.into
        or result.reference
        or not scalar_operators.accepts(feature)
        or inputs != scalar_operators.INPUTS[feature.name]
        or ("fin" in inputs and not re.search(r"\bfloat\s+fin\s*\[\s*\]\s*;", source))
        or not re.search(r"\bint\s+iin\s*\[\s*\]\s*;", source)
        or not re.search(r"\bfloat\s+outp\s*\[\s*\]\s*;", source)
    ):
        return False
    if feature.name in gles_atomics.OPERATIONS and (
        feature.language != "gles"
        or result.into
        or result.reference
        or not atomic_results.accepts(feature)
        or inputs != ("uin",)
    ):
        return False
    if feature.name in float_predicates.GLES and (
        feature.language != "gles"
        or result.into
        or result.reference
        or not float_predicates.vector_mask(feature)
        or inputs != ("fin",)
        or not re.search(r"\bfloat\s+fin\s*\[\s*\]\s*;", source)
        or not re.search(r"\bint\s+outp\s*\[\s*\]\s*;", source)
    ):
        return False
    if feature.name in float_results.GLES and (
        feature.language != "gles"
        or result.into
        or result.reference
        or not float_results.accepts(feature)
        or inputs != ("fin",)
        or not re.search(r"\bfloat\s+fin\s*\[\s*\]\s*;", source)
        or not re.search(r"\bvec3\s+outp\s*\[\s*\]\s*;", source)
    ):
        return False
    if feature.name in bit_queries.GLES:
        if not bit_queries.es_row(result):
            return False
        kind = feature.signature.params[0].type.scalar
        buffer = "uin" if kind == "uint" else "iin"
        output = "uvec3" if kind == "uint" else "ivec3"
        if feature.signature.result.scalar == "float":
            output = "vec3"
        if (
            inputs != (buffer,)
            or not re.search(rf"\b{kind}\s+{buffer}\s*\[\s*\]\s*;", source)
            or not re.search(rf"\b{output}\s+outp\s*\[\s*\]\s*;", source)
        ):
            return False
    return bool(
        result.feature.target != "vulkan"
        and inputs
        and _OUTPUT.search(source)
        and not _extra_resources(source, result.feature.name, native=True)
        and _interface(source, len(inputs))
    )


def run(items: list[tuple[int, Result]], root: Path, workers: int):
    """Link and run the eligible GLSL ES probes on the same OpenGL ES context."""
    from . import linking

    # Draw on the fresh worker before any compute program can be marked for
    # deletion while still current. The original result indexes remain intact.
    ordered = sorted(items, key=lambda item: item[1].feature.stage == "compute")
    yield from linking.readbacks(ordered, root, workers)


def _interface(source: str, count: int) -> bool:
    dimensions = _SIZE.findall(source)
    if ("x", "1") not in dimensions or any(size != "1" for _, size in dimensions):
        return False
    blocks = _BLOCK.findall(source)
    return len(blocks) == count + 1 and all(
        re.search(rf"\bbinding\s*=\s*{index}\b", block)
        for index, block in enumerate(blocks)
    )


def _dispatch(
    context,
    shader,
    inputs,
    initial,
    constants,
    *,
    groups=None,
    first_binding=0,
    uniform_binding=3,
):
    """Keep fresh storage for every dispatch, including the reference."""
    from . import execution

    buffers = []
    uniform = None
    try:
        for slot, data in enumerate((*inputs, initial), start=first_binding):
            buffer = context.buffer(data)
            buffers.append(buffer)
            buffer.bind_to_storage_buffer(slot)
        if constants is not None:
            uniform = context.buffer(constants)
            uniform.bind_to_uniform_block(uniform_binding)
        shader.run(group_x=execution.THREADS if groups is None else groups)
        context.memory_barrier()
        context.finish()
        output = buffers[-1].read()
        changed = any(buffer.read() != data for buffer, data in zip(buffers, inputs))
        error = context.error
        if error != "GL_NO_ERROR":
            raise RuntimeError(error)
        if uniform is not None and uniform.read() != constants:
            changed = True
        return output, changed
    finally:
        for buffer in buffers:
            buffer.release()
        if uniform is not None:
            uniform.release()


class _UniformMismatch(ValueError):
    pass


def _readbacks(
    context,
    source,
    inputs,
    initial,
    constants,
    expected_size=None,
    *,
    sampled=None,
    driver=None,
    output=False,
    first_binding=0,
    groups=None,
    uniform_binding=3,
):
    import moderngl

    shader = context.compute_shader(source)
    try:
        size = None
        if sampled:
            slots = gles_samplers.units(driver, shader, sampled, output)
            if slots is None:
                raise _UniformMismatch(
                    "unexpected sampler type, array length or texture unit"
                )
            return (
                gles_samplers.readbacks(
                    context,
                    driver,
                    sampled,
                    slots,
                    lambda: _dispatch(
                        context,
                        shader,
                        inputs,
                        initial,
                        None,
                        first_binding=first_binding,
                    ),
                ),
                size,
            )
        if constants[0] is not None:
            blocks = [
                shader[key]
                for key in shader
                if isinstance(shader[key], moderngl.UniformBlock)
            ]
            if len(blocks) != 1 or blocks[0].binding != uniform_binding:
                raise _UniformMismatch(
                    f"expected one uniform block at binding {uniform_binding}"
                )
            size = blocks[0].size
            if not 0 < size <= len(constants[0]) or (
                expected_size is not None and size != expected_size
            ):
                raise _UniformMismatch(f"unexpected uniform block size of {size} bytes")
        return [
            _dispatch(
                context,
                shader,
                inputs,
                initial,
                values,
                first_binding=first_binding,
                groups=groups,
                uniform_binding=uniform_binding,
            )
            for values in constants
        ], size
    finally:
        shader.release()


def compare(
    sources: list[str], names: list[str], feature: str, *, output=False, driver=None
) -> dict:
    """Compare the linked sources. A missing or invalid reference never establishes a wrong translation."""
    from . import execution, gles_shared, scalar_operators

    try:
        import moderngl
        import numpy as np
    except ImportError as error:
        return {"unrun": str(error)}

    native, translated = sources
    if feature == "barrier" or feature in gles_shared.PROBES:
        return gles_shared.compare(sources, names, feature)
    if not _interface(translated, len(names)) or _extra_resources(translated, feature):
        return {"unrun": "the translation needs a different dispatch or resources"}
    if feature in gles_samplers.PROBES and driver is None:
        return {"unrun": "missing ES sampler context"}
    image = feature in gles_images.PROBES
    counter = feature in gles_counters.PROBES
    if counter and (driver is None or tuple(names) != ("fin",)):
        return {"unrun": "missing ES counter context or input buffers"}
    if image and (driver is None or tuple(names) != gles_images.input_names(feature)):
        return {"unrun": "missing ES image context or input buffers"}
    # Attach to the GLES context the worker already made current. A standalone context would
    # silently run the shader as desktop OpenGL instead.
    role = "its native probe"
    try:
        context = moderngl.get_context()
        if image or counter:
            check = gles_images.difference if image else gles_counters.difference
            if detail := check(context, driver, native, feature):
                kind = "image" if image else "counter"
                return {"unrun": f"native {kind} probe failed the host check: {detail}"}
            role = "the translation"
            detail = (
                gles_images.difference(
                    context, driver, translated, feature, output=output
                )
                if image
                else gles_counters.difference(context, driver, translated, feature)
            )
            return {"wrong": detail} if detail else {"matched": True}
        atomic = feature in gles_atomics.OPERATIONS
        sampled = feature if feature in gles_samplers.PROBES else None
        bit_reference = None
        masks = None
        paired = None
        if feature in bit_queries.GLES:
            values = execution.inputs(names[0])
            bit_reference = bit_queries.es_words(
                feature, values, execution.THREADS, execution._UNWRITTEN
            )
            if bit_reference is None:
                return {"unrun": "unexpected ES bit query input size"}
            inputs = [values.tobytes()]
        elif feature in float_predicates.GLES:
            if tuple(names) != ("fin",):
                return {"unrun": "expected one floating-point input for a mask"}
            values = execution.inputs("fin")
            masks = float_predicates.es_words(feature, values, execution.THREADS)
            if masks is None:
                return {"unrun": "unexpected ES mask input size"}
            inputs = [values.tobytes()]
        elif feature in float_results.GLES:
            if tuple(names) != ("fin",):
                return {"unrun": "expected one floating-point input for decomposition"}
            values = execution.inputs("fin")
            paired = float_results.parts(feature, values, execution.THREADS)
            if paired is None:
                return {"unrun": "unexpected ES decomposition input size"}
            inputs = [values.tobytes()]
        elif sampled:
            inputs = [gles_samplers.inputs(sampled, names).tobytes()]
        elif atomic:
            if tuple(names) != ("uin",):
                return {"unrun": "expected one unsigned input for an atomic update"}
            inputs = [execution.inputs("uin", atomic=True).tobytes()]
        else:
            inputs = [
                execution.direct_inputs(feature, name).tobytes() for name in names
            ]
        kind = _OUTPUT.search(native)[1]
        vectors, width = _shape(native, kind)
        # Each three-component vector, including a matrix column, occupies four words.
        stride = 4 if width == 3 else width
        # Extended integer arithmetic and floating-point decomposition store two
        # three-component vectors per invocation.
        if atomic:
            count = 2 * execution.THREADS
        elif feature in scalar_operators.FOUR_BLOCKS:
            count = 4 * execution.THREADS
        elif bit_reference is not None:
            count = bit_reference.size
        elif masks is not None:
            count = masks.size
        elif paired is not None:
            count = execution.THREADS * 8
        else:
            count = execution.THREADS * (vectors * stride or execution.WORDS)
        initial = np.full(
            count + execution.WORDS, execution._UNWRITTEN, dtype=np.uint32
        )
        if atomic:
            atomic_results.seed(initial[: execution.THREADS], execution._UNWRITTEN)
        data = initial.tobytes()
        end = count * 4
        constants = _constants(feature)
        references, size = _readbacks(
            context, native, inputs, data, constants, sampled=sampled, driver=driver
        )
        for reference, touched in references:
            if touched or reference[end:] != data[end:]:
                return {"unrun": "its native probe did not produce a valid readback"}
            words = np.frombuffer(reference, dtype=np.uint32, count=count)
            if paired is not None or bit_reference is not None or masks is not None:
                if masks is not None:
                    ok, detail = float_predicates.check_native(
                        masks, words, execution._UNWRITTEN, execution.THREADS, 3
                    )
                elif paired is not None:
                    ok, detail = float_results.check_native(
                        paired, words, count, execution._UNWRITTEN
                    )
                else:
                    ok, detail = bit_queries.check_native(bit_reference, words)
                if not ok:
                    return {
                        "unrun": (
                            "its native probe did not produce a valid readback\n"
                            + detail["reason"]
                        )
                    }
            elif feature in rounded_sums.INPUTS:
                reason = rounded_sums.mismatch(
                    feature,
                    tuple(
                        np.frombuffer(
                            buf, dtype=np.float32 if name == "fin" else np.int32
                        )
                        for name, buf in zip(names, inputs)
                    ),
                    words,
                    execution.THREADS,
                    count,
                    execution._UNWRITTEN,
                )
                if reason:
                    return {"unrun": reason}
            elif feature in scalar_operators.INPUTS:
                values = np.frombuffer(inputs[-1], dtype=np.int32)
                if feature in scalar_operators.BOOL_VECTORS:
                    values = (np.frombuffer(inputs[0], dtype=np.float32), values)
                reason = scalar_operators.mismatch(
                    feature, values, words, execution.THREADS
                )
                if reason:
                    return {"unrun": reason}
            elif feature == "short-circuit-logic":
                if not execution.short_circuit_writes(kind, words):
                    return {
                        "unrun": (
                            "native conditional writes differ from the expected pattern"
                        )
                    }
            elif feature in gles_atomics.SHARED:
                values = np.frombuffer(inputs[0], dtype=np.int32, count=count)
                expected = gles_atomics.shared_expected(feature, values)
                if not np.array_equal(words.view(np.float32), expected):
                    return {
                        "unrun": (
                            "native shared atomic results differ from the expected values"
                        )
                    }
            elif atomic:
                # A conditional update may legitimately leave a slot unchanged. Check
                # every word and require some updates to have taken effect.
                old = initial[: execution.THREADS]
                values = np.frombuffer(inputs[0], dtype=np.uint32)
                expected = gles_atomics.expected(feature, values, old)
                if np.array_equal(expected, old) or not np.array_equal(
                    words[: execution.THREADS], expected
                ):
                    return {
                        "unrun": "native atomic update differs from the expected words"
                    }
                if not np.array_equal(words[execution.THREADS :], ~old):
                    return {
                        "unrun": "native atomic return differs from the expected words"
                    }
            else:
                # Require every declared component, excluding padding. For structs with
                # unknown layout, retain the aggregate check.
                written = words != initial[:count]
                complete = (
                    written.reshape(-1, stride)[:, :width].all()
                    if stride
                    else written.sum() >= execution.THREADS
                )
                if not complete:
                    return {"unrun": "its native probe leaves output lanes unwritten"}
        if sampled and not gles_samplers.valid_reference(
            sampled, inputs[0], references, count
        ):
            return {
                "unrun": (
                    "native probe did not reflect the supplied texture data or dimensions"
                )
            }
        if len(constants) > 1 and len({value for value, _ in references}) == 1:
            return {"unrun": "native probe did not respond to the uniform inputs"}
        role = "the translation"
        actuals, _ = _readbacks(
            context,
            translated,
            inputs,
            data,
            constants,
            size,
            sampled=sampled,
            driver=driver,
            output=output,
        )
    except _UniformMismatch as error:
        if role == "its native probe":
            return {"unrun": f"{role} has an invalid layout: {error}"}
        return {"wrong": f"{execution.REBOUND}\n{error}"}
    except (RuntimeError, ValueError, moderngl.Error) as error:
        return {"unrun": f"{role} did not run (harness-error)\n{str(error)[:400]}"}
    for (reference, _), (actual, touched) in zip(references, actuals):
        if touched or actual[end:] != data[end:]:
            return {"wrong": execution._BROKEN["memory-corruption"]}
        if reference == actual:
            continue
        expected = np.frombuffer(reference, dtype=np.uint32)
        observed = np.frombuffer(actual, dtype=np.uint32)
        if _FLOAT.fullmatch(kind) and (
            feature not in scalar_operators.INPUTS
            or feature == scalar_operators.VECTOR_COMPARISON
        ):
            # Only a floating-point output can contain equivalent NaNs with different payloads.
            detail = execution.difference(expected, observed)
            if detail:
                return {"wrong": detail}
            continue
        first = int(np.argmax(expected != observed))
        return {
            "wrong": (
                f"{execution.DIVERGED}\nOutput word {first} is {int(observed[first])}, "
                f"expected {int(expected[first])}."
            )
        }
    return {"matched": True}


def judge(linked: Result, comparison: dict) -> Result:
    """Retain link evidence independently of whether either shader produced an output."""
    if linked.feature.name == "barrier":
        from . import execution, gles_shared

        if linked.linked != RUNTIME or not accepts(linked):
            return linked
        if set(comparison) != {"unrun"}:
            native, translated = map(gles_shared.barrier_schedule, linked.sources)
            if (
                native
                and translated is False
                and comparison.get("native_verified") is True
                and comparison == {
                    "native_verified": True,
                    "withheld": execution.LOST_BARRIER,
                }
            ):
                return replace(
                    linked,
                    outcome="wrong",
                    detail=f"on {RUNTIME}, the translation {execution.LOST_BARRIER}\n"
                    "The native exchange matched every lane. The translated shader lacks a "
                    "workgroup barrier between the write and read, so it was not dispatched.",
                )
            if not (
                native and translated and set(comparison) in ({"matched"}, {"wrong"})
            ):
                comparison = {}
    if linked.feature.language == "gles" and linked.feature.name in gles_fences.PROBES:
        if linked.linked != RUNTIME or not gles_fences.accepts(linked):
            return linked
        if comparison == {
            "original": True,
            "exchange": True,
        } and gles_fences.known_target(linked):
            detail = linked.detail
            if (
                linked.direction == "input"
                and linked.feature.name == "memoryBarrierAtomicCounter"
            ):
                detail = "The round trip widens memoryBarrierAtomicCounter() to memoryBarrier()."
            return replace(linked, runtime=linked.linked, detail=detail)
        if set(comparison) not in ({"wrong"}, {"unrun"}):
            comparison = {}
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
