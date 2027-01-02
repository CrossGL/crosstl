"""Value-result arguments that a helper can also access through a capture."""

import os
import subprocess
import sys

import pytest

from tools.coverage import gles_compute, linking, opencl_compute, runner, validators

_SOURCE = """#version 450
layout(local_size_x=64) in;
layout(std430, binding=0) buffer Inp { int a[]; };
layout(std430, binding=1) buffer Outp { int o[]; };
int state;
shared int tile[64];
struct Pair { int lo; int hi; };
Pair pairValue;
shared Pair pairs[64];
mat2 frame;
shared mat2 frames[64];
int slots[2];
void update(inout int p) { state = 5; p += 1; }
void reset() { state = 6; }
void forwarded(inout int p) { reset(); p += 2; }
void store(out int p) { p = 7; p = state + 3; }
void grow(inout int p, uint l) { tile[l] = 8; p += 4; }
void put(out int p, uint l) { p = 9; p = tile[l] + 5; }
void updatePair(inout Pair p) {
    pairValue = Pair(5, 6);
    p.lo += 7; p.hi += 9;
}
void storePair(out Pair p, uint l) {
    p = Pair(7, 8);
    p.lo = pairs[l].lo + 9; p.hi = pairs[l].hi + 11;
}
void updateFrame(inout mat2 p) {
    frame = mat2(5.0);
    p[0] += vec2(11, 13); p[1] += vec2(15, 17);
}
void storeFrame(out mat2 p, uint l) {
    p = mat2(7.0);
    p[0] = frames[l][0] + vec2(15, 17);
    p[1] = frames[l][1] + vec2(19, 21);
}
void updateSlots(inout int p[2]) {
    slots[0] = 5; slots[1] = 6;
    p[0] += 19; p[1] += 21;
}
void storeSlots(out int p[2]) {
    p[1] = 7;
    p[0] = slots[1] + 22; p[1] = slots[0] + 22;
}
ivec2 readSlots(int p[2]) {
    slots[0] = 8; slots[1] = 9;
    return ivec2(p[0] + 23, p[1] + 25);
}
int arrayUpdate(int p[2], inout int q[2]) {
    q[0] = 6;
    return p[0] + 24;
}
int arrayStore(out int q[2], int p[2]) {
    q[0] = 6; q[1] = 7;
    return p[0] + 26;
}
int elementUpdate(int p[2], inout int q) {
    q = 8;
    return p[0] + 29;
}
void overwrite(inout int q[2]) { q[0] = 11; q[1] = 12; }
void setElement(out int q) { q = 13; }
void forwardElement(inout int q[2]) { setElement(q[0]); }
int readUpdated(int p[2]) { overwrite(p); return p[0] + 20; }
int readStored(int p[2]) { setElement(p[1]); return p[1] + 21; }
int readForwarded(int p[2]) { forwardElement(p); return p[0] + 23; }
void resetBuffer(uint k) { o[k] = 5; }
void growBuffer(inout int p, uint k) { resetBuffer(k); p += 38; }
void storeBuffer(out int p, uint k) { p = 7; p = o[k] + 39; }
int swapBuffer(inout int p, uint k) { p = 40; return o[k]; }
void main() {
    uint i = gl_GlobalInvocationID.x;
    uint l = gl_LocalInvocationIndex;
    uint b = 40u * i;
    int x = a[i];
    state = x; update(state); o[b] = state;
    state = x; forwarded(state); o[b + 1u] = state;
    state = x; store(state); o[b + 2u] = state;
    tile[l] = x; grow(tile[l], l); o[b + 3u] = tile[l];
    tile[l] = x; put(tile[l], l); o[b + 4u] = tile[l];
    pairValue = Pair(x - 1, x - 2); updatePair(pairValue);
    o[b + 5u] = pairValue.lo; o[b + 6u] = pairValue.hi;
    pairs[l] = Pair(x - 1, x - 2); storePair(pairs[l], l);
    o[b + 7u] = pairs[l].lo; o[b + 8u] = pairs[l].hi;
    mat2 m = mat2(x - 1, x - 2, x - 3, x - 4);
    frame = m; updateFrame(frame);
    o[b + 9u] = int(frame[0][0]); o[b + 10u] = int(frame[0][1]);
    o[b + 11u] = int(frame[1][0]); o[b + 12u] = int(frame[1][1]);
    frames[l] = m; storeFrame(frames[l], l);
    o[b + 13u] = int(frames[l][0][0]); o[b + 14u] = int(frames[l][0][1]);
    o[b + 15u] = int(frames[l][1][0]); o[b + 16u] = int(frames[l][1][1]);
    slots[0] = x - 1; slots[1] = x - 2; updateSlots(slots);
    o[b + 17u] = slots[0]; o[b + 18u] = slots[1];
    slots[0] = x - 1; slots[1] = x - 2; storeSlots(slots);
    o[b + 19u] = slots[0]; o[b + 20u] = slots[1];
    slots[0] = x - 1; slots[1] = x - 2;
    ivec2 v = readSlots(slots);
    o[b + 21u] = v.x; o[b + 22u] = v.y;
    int localSlots[2];
    localSlots[0] = x; localSlots[1] = x - 1;
    o[b + 23u] = arrayUpdate(localSlots, localSlots);
    o[b + 24u] = x + 19 + localSlots[0];
    localSlots[0] = x; localSlots[1] = x - 1;
    o[b + 25u] = arrayStore(localSlots, localSlots);
    o[b + 26u] = x + 21 + localSlots[0];
    o[b + 27u] = x + 21 + localSlots[1];
    localSlots[0] = x; localSlots[1] = x - 1;
    o[b + 28u] = elementUpdate(localSlots, localSlots[0]);
    o[b + 29u] = x + 22 + localSlots[0];
    localSlots[0] = x; localSlots[1] = x - 1;
    o[b + 30u] = x + readUpdated(localSlots);
    o[b + 31u] = localSlots[0] + 32;
    o[b + 32u] = localSlots[1] + 34;
    localSlots[0] = x; localSlots[1] = x - 1;
    o[b + 33u] = x + readStored(localSlots);
    o[b + 34u] = localSlots[1] + 36;
    localSlots[0] = x; localSlots[1] = x - 1;
    o[b + 35u] = x + readForwarded(localSlots);
    o[b + 36u] = localSlots[0] + 37;
    o[b + 37u] = x; growBuffer(o[b + 37u], b + 37u);
    o[b + 38u] = x; storeBuffer(o[b + 38u], b + 38u);
    o[b + 39u] = x;
    int previous = swapBuffer(o[b + 39u], b + 39u);
    o[b + 39u] += previous;
}
"""


_BUFFER_ARRAY = """#version 450
layout(local_size_x=64) in;
struct Slot { int left; int saved; int p[2]; int updated; int right; };
layout(std430, binding=0) buffer Inp { int a[]; };
layout(std430, binding=1) buffer Outp { Slot o[]; };
int readSlot(int q[2], uint i) { o[i].p[0] = 5; return q[0]; }
void growSlot(inout int q[2], uint i) { o[i].p[0] = 7; q[0] += 5; }
void storeSlot(out int q[2], uint i, int x) {
    q[0] = x + 3;
    q[1] = o[i].p[0] + 4;
}
void main() {
    uint i = gl_GlobalInvocationID.x;
    int x = a[i];
    o[i].left = x + 1; o[i].right = x + 6;
    o[i].p[0] = x + 2; o[i].p[1] = x + 9;
    int old = readSlot(o[i].p, i);
    o[i].saved = old;
    int j = int(i);
    o[i].p[0] = x; growSlot(o[j++].p, i);
    o[i].updated = o[i].p[0] + (j - int(i) - 1);
    o[i].p[0] = x; storeSlot(o[i].p, i, x);
}
"""


# With one slot, PoCL 6 and 7 can drop the copy back through the signed index
# even though the helper writes the very same element through the unsigned one.
_SIGNED_INDEX = """#version 450
layout(local_size_x=64) in;
struct Slot { int left; int p[1]; int right; };
layout(std430, binding=0) buffer Inp { int a[]; };
layout(std430, binding=1) buffer Outp { Slot o[]; };
void grow(inout int q[1], uint i) { o[i].p[0] = 5; q[0] += 2; }
void main() {
    uint i = gl_GlobalInvocationID.x;
    int x = a[i];
    o[i].left = x + 1; o[i].p[0] = x; o[i].right = x + 2;
    int j = int(i);
    grow(o[j++].p, i);
    o[i].right += j - int(i);
}
"""

# Each of 64 invocations updates two independent records 64 slots apart.
# In GLSL the helper takes the absolute index. CrossGL instead moves the
# captured base and reuses the same local index in the second call.
_MOVED_REFERENCE = """#version 450
layout(local_size_x=64) in;
struct Slot { int left; int p[2]; int right; };
layout(std430, binding=0) buffer Inp { int a[]; };
layout(std430, binding=1) buffer Outp { Slot o[]; };
void grow(inout int q[2], uint i) {
    o[i].left = q[0] + 1;
    o[i].p[0] = 5;
    q[0] += 2;
    o[i].right = q[1] + 1;
}
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < 64u) {
        o[i].p[0] = a[i]; o[i].p[1] = a[i] + 3;
        grow(o[i].p, i);
        uint k = i + 64u;
        o[k].p[0] = a[k]; o[k].p[1] = a[k] + 3;
        grow(o[k].p, k);
    }
}
"""

_MOVED_CAPTURE = """shader Shift {
    struct Slot { int left; int p[2]; int right; };
    compute {
        layout(local_size_x=64, local_size_y=1, local_size_z=1) in;
        buffer int* a;
        buffer Slot* o;
        void grow(inout int q[2], uint i) {
            o[i].left = q[0] + 1;
            o[i].p[0] = 5;
            q[0] += 2;
            o[i].right = q[1] + 1;
        }
        void main() {
            uint i = gl_GlobalInvocationID.x;
            if (i < 64u) {
                o[i].p[0] = a[i]; o[i].p[1] = a[i] + 3;
                grow(o[i].p, i);
                o += 64;
                o[i].p[0] = a[i + 64u]; o[i].p[1] = a[i + 64u] + 3;
                grow(o[i].p, i);
            }
        }
    }
}
"""


# Only the nested helper advances the captured input. Each call returns a
# value through the old pointer. Its caller also reads through the new one.
_ADVANCE_REFERENCE = """#version 450
layout(local_size_x=64) in;
layout(std430, binding=0) buffer Inp { int a[]; };
layout(std430, binding=1) buffer Outp { int o[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    o[2u*i] = a[i] + 1;
    o[2u*i + 1u] = a[i] + 2;
}
"""

_ADVANCE_CAPTURE = """shader Advance {
    compute {
        layout(local_size_x=64, local_size_y=1, local_size_z=1) in;
        buffer int* a;
        buffer int* o;
        int take(uint i, int delta) {
            device int* old = a;
            a += delta;
            return old[i] + 1;
        }
        int relay(uint i, int delta) { return take(i, delta); }
        void main() {
            uint i = gl_GlobalInvocationID.x;
            if (i < 64u) {
                uint k = i + 64u;
                o[2u*i + 1u] = a[i] + 2;
                o[2u*i] = relay(i, 64);
                o[2u*k] = relay(i, 0);
                o[2u*k + 1u] = a[i] + 2;
            }
        }
    }
}
"""


def test_saved_crossgl_keeps_the_private_argument_separate():
    hub = runner.translate(_SOURCE, ".comp", "cgl", "opengl")
    code = runner.translate(hub, ".cgl", "opencl", "cgl")
    for name in ("update", "forwarded", "store", "updatePair", "updateFrame"):
        assert f"{name}(&cgl_argument" in code
    for name in ("updateSlots", "storeSlots", "readSlots"):
        assert f"{name}(cgl_argument" in code
    assert "arrayUpdate(cgl_argument" in code
    assert "arrayStore(localSlots, cgl_argument" in code
    assert "elementUpdate(cgl_argument" in code
    for name in ("readUpdated", "readStored", "readForwarded"):
        assert f"{name}(int p_value[2])" in code
    for name in ("growBuffer", "storeBuffer", "swapBuffer"):
        assert f"{name}(&cgl_argument" in code
    assert code.count("= &state,") == 3


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"),
    reason="requires PoCL and llvmpipe",
)
def test_value_result_is_independent_of_private_and_shared_captures():
    subprocess.run(
        [sys.executable, "-m", "tests.coverage.test_opencl_captured_arguments"],
        env={**os.environ, "LIBGL_ALWAYS_SOFTWARE": "1"},
        timeout=90,
        check=True,
    )


def _run():
    import numpy as np

    # Each invocation owns one shared slot. No input equals any of the
    # intermediate writes, so even a single leaked write changes the result.
    words = np.arange(-64, 64, dtype=np.int32) * 128 + 23
    api, major, minor = linking.CONTEXTS["glsl"]
    driver = linking._Context(api, major, minor)
    assert driver.identity(api) == f"{api}-llvmpipe"
    _compare(driver, _SOURCE, words, 40)
    _compare(driver, _BUFFER_ARRAY, words, 6)
    _compare(driver, _SIGNED_INDEX, words, 3)
    _compare(driver, _MOVED_REFERENCE, words, 4, cgl=_MOVED_CAPTURE)
    _compare(driver, _ADVANCE_REFERENCE, words, 2, cgl=_ADVANCE_CAPTURE)


def _compare(driver, original, words, width, *, cgl=None):
    import moderngl
    import numpy as np

    if cgl is None:
        source = runner.translate(original, ".comp", "opencl", "opengl")
    else:
        source = runner.translate(cgl, ".cgl", "opencl", "cgl")
    for language, shader in (("glsl", original), ("opencl", source)):
        check = validators.validate(language, shader, "compute")
        assert check.accepted, check.log

    expected = (words[:, None] + np.arange(1, width + 1, dtype=np.int32)).ravel()
    initial = np.full(expected.size + opencl_compute._GUARD_WORDS, 0x5873CAB1, np.int32)

    assert driver.link(linking.SHADER_TYPES["compute"], original)["status"] == "linked"
    reads, _ = gles_compute._readbacks(
        moderngl.get_context(),
        original,
        [words.tobytes()],
        initial.tobytes(),
        [None],
        groups=2,
    )
    ((native, changed),) = reads
    assert not changed
    np.testing.assert_array_equal(
        np.frombuffer(native, np.int32),
        np.concatenate([expected, initial[expected.size :]]),
        err_msg="GLSL reference",
    )
    output = opencl_compute._dispatch(
        opencl_compute._device(), source, [words], initial, grid=((128,), (64,))
    )
    assert output is not None
    np.testing.assert_array_equal(output, expected, err_msg="OpenCL C output")


if __name__ == "__main__":
    _run()
