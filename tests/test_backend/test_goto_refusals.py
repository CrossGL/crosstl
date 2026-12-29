"""``goto`` in device code, which CrossGL cannot represent, is refused instead of left out."""

import pytest

import crosstl
from crosstl.backend.import_refusals import (
    CudaImportRefused,
    HipImportRefused,
    OpenCLImportRefused,
)

SOURCES = {
    "cu": ("__global__ void", "__device__ int", "int*", CudaImportRefused),
    "hip": ("__global__ void", "__device__ int", "int*", HipImportRefused),
    "cl": ("__kernel void", "int", "__global int*", OpenCLImportRefused),
}
BODIES = {
    "forward": "if (o[0] > 1) goto done; o[0] = 5; done: o[1] = 6;",
    "backward": "int i = 0; again: o[i] = 1; if (++i < 3) goto again;",
    "out of loops": (
        "for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) { if (o[j]) goto out; } "
        "out: o[1] = 6;"
    ),
}


def translate(tmp_path, extension, source, target="metal"):
    path = tmp_path / f"program.{extension}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("extension", SOURCES)
@pytest.mark.parametrize("body", BODIES)
def test_a_kernel_with_goto_is_refused(tmp_path, extension, body):
    kernel, _, pointer, refusal = SOURCES[extension]
    with pytest.raises(refusal, match=r"goto \w+: CrossGL has no goto"):
        translate(tmp_path, extension, f"{kernel} k({pointer} o) {{ {BODIES[body]} }}")


@pytest.mark.parametrize("extension", SOURCES)
def test_a_device_function_with_goto_is_refused(tmp_path, extension):
    kernel, function, pointer, refusal = SOURCES[extension]
    source = (
        f"{function} f(int x) {{ if (x) goto end; x = 4; end: return x; }}\n"
        f"{kernel} k({pointer} o) {{ o[0] = f(o[1]); }}"
    )
    with pytest.raises(refusal, match="goto end"):
        translate(tmp_path, extension, source)


@pytest.mark.parametrize("extension", ["cu", "hip"])
def test_a_host_function_may_use_goto(tmp_path, extension):
    source = (
        "__global__ void k(int* o) { o[0] = 1; }\n"
        "int start(int* p) { int rc = -1; if (!p) goto end; rc = 0; end: return rc; }"
    )
    assert "o[0] = 1" in translate(tmp_path, extension, source)


@pytest.mark.parametrize("extension", SOURCES)
def test_a_label_without_goto_changes_nothing(tmp_path, extension):
    kernel, _, pointer, _ = SOURCES[extension]
    source = f"{kernel} k({pointer} o) {{ here: o[0] = 1; }}"
    assert "o[0] = 1" in translate(tmp_path, extension, source)
