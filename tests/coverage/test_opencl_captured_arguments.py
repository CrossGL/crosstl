"""GLSL value-result arguments that a helper can also access through a capture."""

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
void update(inout int p) { state = 5; p += 1; }
void reset() { state = 6; }
void forwarded(inout int p) { reset(); p += 2; }
void store(out int p) { p = 7; p = state + 3; }
void grow(inout int p, uint l) { tile[l] = 8; p += 4; }
void put(out int p, uint l) { p = 9; p = tile[l] + 5; }
void main() {
    uint i = gl_GlobalInvocationID.x;
    uint l = gl_LocalInvocationIndex;
    uint b = 5u * i;
    int x = a[i];
    state = x; update(state); o[b] = state;
    state = x; forwarded(state); o[b + 1u] = state;
    state = x; store(state); o[b + 2u] = state;
    tile[l] = x; grow(tile[l], l); o[b + 3u] = tile[l];
    tile[l] = x; put(tile[l], l); o[b + 4u] = tile[l];
}
"""


def test_saved_crossgl_keeps_the_private_argument_separate():
    hub = runner.translate(_SOURCE, ".comp", "cgl", "opengl")
    code = runner.translate(hub, ".cgl", "opencl", "cgl")
    for name in ("update", "forwarded", "store"):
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
    import moderngl
    import numpy as np

    source = runner.translate(_SOURCE, ".comp", "opencl", "opengl")
    for language, shader in (("glsl", _SOURCE), ("opencl", source)):
        check = validators.validate(language, shader, "compute")
        assert check.accepted, check.log

    # Each invocation owns one shared slot. No input equals any of the
    # intermediate writes, so even a single leaked write changes the result.
    words = np.arange(-64, 64, dtype=np.int32) * 128 + 23
    expected = (words[:, None] + np.arange(1, 6, dtype=np.int32)).ravel()
    initial = np.full(expected.size + opencl_compute._GUARD_WORDS, 0x5873CAB1, np.int32)

    api, major, minor = linking.CONTEXTS["glsl"]
    driver = linking._Context(api, major, minor)
    assert driver.identity(api) == f"{api}-llvmpipe"
    assert driver.link(linking.SHADER_TYPES["compute"], _SOURCE)["status"] == "linked"
    reads, _ = gles_compute._readbacks(
        moderngl.get_context(),
        _SOURCE,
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
    )
    output = opencl_compute._dispatch(
        opencl_compute._device(), source, [words], initial, grid=((128,), (64,))
    )
    assert output is not None
    np.testing.assert_array_equal(output, expected)


if __name__ == "__main__":
    _run()
