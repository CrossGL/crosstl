"""Check GLSL ES atomic counter return values and side effects on a single invocation."""

import ctypes
import re
import struct
from contextlib import ExitStack

PROBES = {"atomicCounter": 0, "atomicCounterIncrement": 1, "atomicCounterDecrement": -1}
INITIAL_VALUES = (0, 0x12345678, 0xFFFFFFFF)
_COUNTER = re.compile(
    r"layout\(binding = \d+(?:, offset = \d+)?\) uniform (?:highp )?atomic_uint u0;"
)
_CALL = re.compile(r"\b(atomicCounter(?:Increment|Decrement)?)\(u0\)")
_GL_ATOMIC_COUNTER_BUFFER = 0x92C0
_GL_ACTIVE_RESOURCES = 0x92F5
_GL_BUFFER_BINDING, _GL_BUFFER_DATA_SIZE, _GL_NUM_ACTIVE_VARIABLES = (
    0x9302,
    0x9303,
    0x9304,
)
_U, _I = ctypes.c_uint, ctypes.c_int


def remaining(source, feature, *, native):
    """Leave other uniforms and operations visible to the resource check."""
    if native and (_CALL.findall(source) != [feature] or not _COUNTER.search(source)):
        return None
    source = source.replace("precision highp atomic_uint;", "")
    return _CALL.sub("", _COUNTER.sub("", source, count=1))


def _bound(driver, shader):
    """ModernGL omits atomic counters. Require one active word at binding and offset zero."""
    count = _I()
    interface = driver._gl(
        "glGetProgramInterfaceiv", None, _U, _U, _U, ctypes.POINTER(_I)
    )
    interface(
        shader.glo, _GL_ATOMIC_COUNTER_BUFFER, _GL_ACTIVE_RESOURCES, ctypes.byref(count)
    )
    if count.value != 1:
        return False
    query = driver._gl(
        "glGetProgramResourceiv",
        None,
        _U,
        _U,
        _U,
        _I,
        ctypes.POINTER(_U),
        _I,
        ctypes.POINTER(_I),
        ctypes.POINTER(_I),
    )
    props = (_U * 3)(_GL_BUFFER_BINDING, _GL_BUFFER_DATA_SIZE, _GL_NUM_ACTIVE_VARIABLES)
    layout = (_I * 3)()
    query(shader.glo, _GL_ATOMIC_COUNTER_BUFFER, 0, 3, props, 3, None, layout)
    return tuple(layout) == (0, 4, 1)


def expected(feature: str, old: int) -> tuple[int, int]:
    """Increment returns the old word. Decrement returns the new word."""
    final = (old + PROBES[feature]) & 0xFFFFFFFF
    return (final if feature == "atomicCounterDecrement" else old), final


def difference(context, driver, source, feature):
    """Dispatch each boundary value once. More invocations would race for the same counter."""
    from . import execution, gles_compute

    bind = driver._gl("glBindBufferBase", None, _U, _U, _U)
    inputs = [execution.inputs("fin").tobytes()]
    guard = struct.pack("<I", execution._UNWRITTEN) * execution.WORDS
    initial = struct.pack("<I", execution._UNWRITTEN) + guard
    with ExitStack() as stack:
        shader = context.compute_shader(source)
        stack.callback(shader.release)
        bound = _bound(driver, shader)
        error = context.error
        if error != "GL_NO_ERROR":
            raise RuntimeError(error)
        if not bound:
            raise gles_compute._UniformMismatch(
                "expected one atomic counter at binding and offset zero"
            )
        for old in INITIAL_VALUES:
            counter = context.buffer(struct.pack("<I", old) + guard)
            stack.callback(counter.release)
            bind(_GL_ATOMIC_COUNTER_BUFFER, 0, counter.glo)
            try:
                output, changed = gles_compute._dispatch(
                    context, shader, inputs, initial, None, groups=1
                )
                observed = counter.read()
            finally:
                bind(_GL_ATOMIC_COUNTER_BUFFER, 0, 0)
            error = context.error
            if error != "GL_NO_ERROR":
                raise RuntimeError(error)
            if changed or output[4:] != guard or observed[4:] != guard:
                return execution._BROKEN["memory-corruption"]
            wanted = expected(feature, old)
            actual = (
                struct.unpack_from("<I", output)[0],
                struct.unpack_from("<I", observed)[0],
            )
            if actual != wanted:
                return f"{execution.DIVERGED}\nFrom {old} the returned word and counter are {actual}, expected {wanted}."
    return ""
