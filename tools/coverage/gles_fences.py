"""Bounded GLSL ES workgroup exchanges and paired desktop counter fences."""

import ctypes
import re
from contextlib import ExitStack

from . import gles_counters, gles_images, gles_qualifiers, gles_units, glsl_fences

_SHARED = {"memoryBarrierShared"}
_BUFFER = {"memoryBarrierBuffer", "groupMemoryBarrier", "memoryBarrier"}
_IMAGE = "memoryBarrierImage"
COUNTER = "memoryBarrierAtomicCounter"
_UNIFORM = "layout(binding = 0) uniform atomic_uint u0;"
PROBES = glsl_fences.NAMES
_BINDING = """#ifdef VULKAN
#define CROSSGL_BINDING(s, vulkan, opengl) set = s, binding = vulkan
#else
#define CROSSGL_BINDING(s, vulkan, opengl) binding = opengl
#endif
"""
MISMATCH = "The returned words differ from the synchronized exchange."
RAW_MISMATCH = "The original fence kernel did not store zero in every lane."
NATIVE_CHECK = "native fence probe failed the host check: "


def accepts(row):
    return (
        row.feature.language == "gles"
        and glsl_fences.applies(row.feature)
        and row.direction in {"input", "output"}
        and not row.into
        and not row.reference
        and len(row.sources) == len(row.companion_sources) == 2
        and safe(row.sources[0], row.feature.name, native=True, raw=True)
        and safe(row.companion_sources[0], row.feature.name, native=True)
    )


def known_target(row):
    return all(
        safe(
            pair[1],
            row.feature.name,
            native=False,
            output=row.direction == "output",
            raw=raw,
        )
        for pair, raw in ((row.sources, True), (row.companion_sources, False))
    )


def _declarations(name, es):
    if name in _SHARED:
        return ["shared uint tile[2];"]
    if name in _BUFFER:
        return [
            (
                "layout(std430, binding = 1) coherent buffer B1 { uint outp[]; };"
                if es
                else "coherent buffer uint* outp;"
            )
        ]
    if name == _IMAGE:
        return [
            (
                "layout(r32ui, binding = 8) uniform coherent highp uimage2D u0;"
                if es
                else "layout(r32ui) uniform coherent uimage2D u0;"
            )
        ]
    if name == COUNTER:
        return [
            (
                "layout(binding = 0) uniform highp atomic_uint u0;"
                if es
                else "uniform atomic_uint u0;"
            )
        ]
    raise ValueError(name)


def _operation(name, imported):
    # The GLSL importer conservatively widens the counter fence to all
    # memory classes. Require the original operation in both direct probes.
    return "memoryBarrier" if imported and name == COUNTER else name


def _body(name, imported=False):
    # Each writer owns one location, except for atomic increments.
    # The rendezvous is required even after a memory fence.
    body = ["uint x = ((uin[i] * 3u) + 7u);"]
    if name in _SHARED:
        body.extend(
            (
                "uint lane = gl_LocalInvocationID.x;",
                "uint other = (lane ^ 1u);",
                "tile[lane] = x;",
            )
        )
        read = "outp[i] = tile[other];"
    elif name in _BUFFER:
        # Odd words never overlap a producer, even when a neighbour
        # has not yet read the value from its even word.
        body.extend(("uint other = (i ^ 1u);", "outp[(2u * i)] = x;"))
        read = "outp[((2u * i) + 1u)] = outp[(2u * other)];"
    elif name == _IMAGE:
        body.extend(
            (
                "uint other = (i ^ 1u);",
                "imageStore(u0, ivec2(int(i), 0), uvec4(x));",
            )
        )
        read = "outp[i] = imageLoad(u0, ivec2(int(other), 0)).x;"
    elif name == COUNTER:
        body.append("atomicCounterIncrement(u0);")
        read = "outp[i] = (x + atomicCounter(u0));"
    else:
        raise ValueError(name)
    body.append(f"{_operation(name, imported)}();")
    return [*body, "barrier();", read]


def source(name, dialect):
    buffers = [("uint", "uin")]
    if name not in _BUFFER:
        buffers.append(("uint", "outp"))
    return dialect.kernel(
        buffers,
        _body(name),
        lanes=2,
        declarations=(
            [_UNIFORM]
            if name == COUNTER and dialect.language == "glsl"
            else _declarations(name, dialect.language == "gles")
        ),
    )


def _compact(source):
    return "".join(source.split())


def safe(text, name, *, native, output=False, raw=False, pair=""):
    """Check the entire straight-line schedule before dispatch.

    Recognize each emitter's buffer names. Permit changed arithmetic and
    reading the current lane, but never a changed destination or barrier.
    """
    return _matches(text, name, native=native, output=output, raw=raw, pair=pair)


def _matches(text, name, *, native, output=False, raw=False, pair="", omitted=""):
    if name not in PROBES:
        return False
    if pair and (name != COUNTER or pair not in {"glsl", "gles"} or output):
        return False
    head, entry, body = text.partition("void main()")
    version = "#version 310 es\n" if output and not native else "#version 320 es\n"
    if pair == "glsl":
        version = "#version 450 core\n"
    elif pair and not native:
        version = "#version 310 es\n"
    if not entry or not head.startswith(version):
        return False
    head = head[len(version) :].replace("// Compute Shader\n", "", 1)
    imported = not native and not output
    declarations = [
        f"layout(local_size_x = {1 if raw else 2}, local_size_y = 1, local_size_z = 1) in;"
    ]
    if pair != "glsl" or imported:
        declarations.extend(("precision highp float;", "precision highp int;"))
    for slot, member in enumerate(("fin" if raw else "uin", "outp")):
        scalar = "float" if member == "fin" else "uint"
        block = member + "Buffer" if output and not native else f"B{slot}"
        instance = f"b{slot}" if imported else ""
        coherent = "coherent " if not raw and name in _BUFFER and slot == 1 else ""
        declarations.append(
            f"layout(std430, binding = {slot}) {coherent}buffer {block} {{ {scalar} {member}[]; }}{instance};"
        )
        if imported:
            body = body.replace(f"{instance}.{member}", member)
    if not raw and pair == "glsl":
        declarations.append(_UNIFORM)
    elif not raw and (name in _SHARED or (name in (_IMAGE, COUNTER) and native)):
        declarations.extend(_declarations(name, True))
    elif not raw and name == COUNTER and not native:
        declarations.extend(("precision highp atomic_uint;", _UNIFORM))
    if not raw and name == _IMAGE:
        declarations.append("precision highp uimage2D;")
        if imported:
            declarations.append(
                "layout(r32ui, binding = 8) coherent uniform highp uimage2D u0;"
            )
        elif not native:
            if not head.startswith(_BINDING):
                return False
            head = head[len(_BINDING) :]
            declarations.append(
                "layout(r32ui, CROSSGL_BINDING(0, 2, 0)) coherent uniform uimage2D u0;"
            )
    rest = _compact(head)
    for line in declarations:
        part = _compact(line)
        if part not in rest:
            return False
        rest = rest.replace(part, "", 1)
    if rest:
        return False

    if raw:
        # A changed literal is safe to execute and must fail the output check.
        operation = _operation(name, imported)
        return bool(
            re.fullmatch(
                r"\{uinti=gl_GlobalInvocationID\.x;"
                + operation
                + r"\(\);outp\[i\]=[0-9]+u;\}",
                _compact(body),
            )
        )
    body = _compact(body).replace("^0u", "^1u")
    # The coefficients only affect the returned word, never an address.
    body = re.sub(
        r"uintx=\(\(uin\[i\]\*\d+u\)\+\d+u\);",
        "uintx=((uin[i]*3u)+7u);",
        body,
        count=1,
    )
    expected = (
        "{uinti=gl_GlobalInvocationID.x;"
        + _compact("".join(_body(name, imported)))
        + "}"
    )
    if omitted:
        expected = expected.replace(omitted + "();", "")
    return body == expected


def _exchange_calls(tree):
    if "local_size = (2, 1, 1)" not in tree.splitlines():
        return []
    return re.findall(
        r"^\d+:\d+\s+(\w*Barrier\w*) \( global void\)$", tree, re.MULTILINE
    )


def counter_schedule(original, exchange, language, *, native):
    """Distinguish an ordered pair, a known deletion and an unknown schedule."""
    if not safe(original, COUNTER, native=native, pair=language, raw=True):
        return ""
    if safe(exchange, COUNTER, native=native, pair=language):
        return "ordered"
    if not native:
        for call in ("memoryBarrier", "barrier"):
            if _matches(exchange, COUNTER, native=False, pair=language, omitted=call):
                return call
    return ""


def confirms_omission(text, call):
    """Require the other synchronization operation in the compiled two-lane entry."""
    remaining = "Barrier" if call == "memoryBarrier" else "MemoryBarrier"
    return _exchange_calls(gles_qualifiers.intermediate_tree(text, "comp")) == [
        remaining
    ]


def _compiled(text, name, *, native, output, raw):
    # A workgroup barrier may hide a missing fence in the returned words.
    # The regular validator diagnostic truncates these trees before the calls.
    tree = gles_qualifiers.intermediate_tree(text, "comp")
    if raw:
        if not glsl_fences.ordered(name, tree, native=native):
            raise RuntimeError("could not verify the original fence before the store")
        return
    operation = _operation(name, not native and not output)
    if _exchange_calls(tree) != [
        operation[0].upper() + operation[1:],
        "Barrier",
    ]:
        raise RuntimeError("the GLSL tree lacks the expected synchronization sequence")


def _raw_difference(context, text):
    import numpy as np

    from . import execution, gles_compute

    n = execution.THREADS
    inputs = np.arange(n + execution.WORDS, dtype=np.float32)
    initial = np.full(n + execution.WORDS, execution._UNWRITTEN, np.uint32)
    shader = context.compute_shader(text)
    try:
        found, changed = gles_compute._dispatch(
            context, shader, [inputs.tobytes()], initial.tobytes(), None
        )
    finally:
        shader.release()
    end = n * 4
    if changed or found[end:] != initial[n:].tobytes():
        return execution._BROKEN["memory-corruption"]
    if found[:end] != bytes(end):
        return f"{execution.DIVERGED}\n{RAW_MISMATCH}"
    return ""


def _image(context, driver, stack, shader, output, written):
    import numpy as np

    from . import execution

    slot = 0 if output else 8
    layout = gles_images._FORMATS["r32ui"]
    if not gles_units.bound(driver, shader, slot, "u0", 1, layout.uniform):
        raise RuntimeError(f"expected a single unsigned image at unit {slot}")
    # Only the first row is used. Verify the remaining columns and second row.
    image = np.full((2, len(written) + execution.WORDS), 0xBAADBEEF, np.uint32)
    frame = gles_images._bind(driver, context, stack, slot, image, layout)

    def read():
        return gles_images._read(driver, context, frame, image, layout).tobytes()

    if read() != image.tobytes():
        raise RuntimeError("the initial R32UI upload did not round trip")
    image[0, : len(written)] = written
    return read, image.tobytes(), written.nbytes


def _counter(context, driver, stack, shader, old):
    import numpy as np

    from . import execution

    if not gles_counters._bound(driver, shader):
        raise RuntimeError("expected one atomic counter at binding and offset zero")
    data = np.full(1 + execution.WORDS, execution._UNWRITTEN, np.uint32)
    data[0] = old
    counter = context.buffer(data.tobytes())
    stack.callback(counter.release)
    if counter.read() != data.tobytes():
        raise RuntimeError("the initial atomic counter upload did not round trip")
    bind = driver._gl(
        "glBindBufferBase", None, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint
    )
    bind(gles_counters._GL_ATOMIC_COUNTER_BUFFER, 0, counter.glo)
    stack.callback(bind, gles_counters._GL_ATOMIC_COUNTER_BUFFER, 0, 0)
    data[0] = (old + 2) & 0xFFFFFFFF
    return counter.read, data.tobytes(), 4


def _difference(context, text, name, *, driver=None, output=False):
    import numpy as np

    from . import execution, gles_compute

    # One workgroup owns the entire counter. Both invocations must see
    # exactly the two increments, including at unsigned wraparound.
    n = 2 if name == COUNTER else execution.THREADS
    if not n or n % 2:
        raise RuntimeError("fence probes require complete invocation pairs")
    values = np.arange(n + execution.WORDS, dtype=np.uint32)
    shader = context.compute_shader(text)
    try:
        batches = (values, 7 - 3 * values, values + 0x7FFFFFF0)
        for data, old in zip(batches, gles_counters.INITIAL_VALUES, strict=True):
            written = data[:n] * 3 + 7
            expected = written[np.arange(n) ^ 1]
            if name in _BUFFER:
                expected = np.column_stack((written, expected)).reshape(-1)
            with ExitStack() as stack:
                resource = None
                if name == _IMAGE:
                    resource = _image(context, driver, stack, shader, output, written)
                if name == COUNTER:
                    resource = _counter(context, driver, stack, shader, old)
                    expected = written + np.uint32((old + 2) & 0xFFFFFFFF)
                initial = np.full(
                    len(expected) + execution.WORDS, execution._UNWRITTEN, np.uint32
                )
                actual, changed = gles_compute._dispatch(
                    context,
                    shader,
                    [data.tobytes()],
                    initial.tobytes(),
                    None,
                    groups=n // 2,
                )
                resource_changed = False
                if resource:
                    read, reference, end = resource
                    observed = read()
                    changed |= observed[end:] != reference[end:]
                    resource_changed = observed[:end] != reference[:end]
            if resource:
                error = context.error
                if error != "GL_NO_ERROR":
                    raise RuntimeError(error)
            if (
                changed
                or actual[expected.nbytes :] != initial[len(expected) :].tobytes()
            ):
                return execution._BROKEN["memory-corruption"]
            if resource_changed or actual[: expected.nbytes] != expected.tobytes():
                return f"{execution.DIVERGED}\n{MISMATCH}"
    finally:
        shader.release()
    return ""


def counter_difference(context, driver, original, exchange, *, native):
    """Check the actual trees passed to this API, including any lower desktop version."""
    for raw, shader in ((True, original), (False, exchange)):
        _compiled(shader, COUNTER, native=native, output=False, raw=raw)
    return _raw_difference(context, original) or _difference(
        context, exchange, COUNTER, driver=driver
    )


def compare(sources, names, feature, exchange, *, output=False, driver=None):
    """Require both original stores and both independently translated exchanges."""
    import moderngl

    if feature in (_IMAGE, COUNTER) and driver is None:
        return {"unrun": "missing OpenGL ES fence resource context"}
    if len(sources) != 2 or len(exchange) != 2 or tuple(names) != ("fin",):
        return {"unrun": "missing the original or two-lane ES fence probe"}
    role = "its native probe"
    try:
        context = moderngl.get_context()
        for index, (text, companion) in enumerate(zip(sources, exchange)):
            role = "the translation" if index else "its native probe"
            for raw, shader in ((True, text), (False, companion)):
                if not safe(shader, feature, native=not index, output=output, raw=raw):
                    return {
                        "unrun": f"{role} needs a different synchronization schedule"
                    }
                _compiled(shader, feature, native=not index, output=output, raw=raw)
            reason = _raw_difference(context, text) or _difference(
                context,
                companion,
                feature,
                driver=driver,
                output=output and bool(index),
            )
            if reason:
                if not index:
                    return {"unrun": NATIVE_CHECK + reason}
                return {"wrong": reason}
        return {"original": True, "exchange": True}
    except (RuntimeError, ValueError, moderngl.Error) as error:
        return {"unrun": f"{role} did not run (harness-error)\n{str(error)[:400]}"}
