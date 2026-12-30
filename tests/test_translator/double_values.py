"""Programs with doubles, computed with native doubles and by the integer functions that targets without them get."""

import re

import crosstl
from tests.kernel_value_helpers import kernel_values, run_code
from tools.coverage import validators

ONE = {"source_options": {"threadgroup_size": [1, 1, 1]}}


def has_no_double(code):
    """Whether Metal output names no type of 64-bit floating-point numbers."""
    return not re.search(r"\bdouble[234]?\b", code)


def values(tmp_path, source, target, buffers, groups, suffix, group_size=1):
    """The buffers after ``groups`` groups; Metal output is read again and run as OpenGL.

    Metal leaves ``group_size``, the number of threads in a group, to the host.
    """
    options = ONE if suffix in (".cu", ".hip") else {}
    folder = tmp_path / target
    folder.mkdir(exist_ok=True)
    if target == "metal":
        path = folder / f"source{suffix}"
        path.write_text(source)
        code = crosstl.translate(str(path), "metal", format_output=False, **options)
        assert has_no_double(code), code
        # Names that start with ``cgl_`` are reserved in a source.
        text = code.replace("cgl_", "my_")
        size = {"source_options": {"threadgroup_size": [group_size, 1, 1]}}
        return kernel_values(folder, text, "opengl", buffers, groups, **size)
    if target == "gles":
        path = folder / f"source{suffix}"
        path.write_text(source)
        code = crosstl.translate(str(path), "gles", format_output=False, **options)
        return run_code(folder, "glsl", code, buffers, groups)
    return kernel_values(
        folder, source, target, buffers, groups, suffix=suffix, **options
    )


def assert_same_values(
    tmp_path, source, buffers, groups, suffix=".cu", targets=("metal", "wgsl", "gles")
):
    """Each target without doubles gives the buffers that OpenGL's own doubles give."""
    if suffix in (".cu", ".hip") and "blockIdx" not in source:
        source = source.replace("threadIdx", "blockIdx")
    if not validators.available("glsl"):
        return
    expected = values(tmp_path, source, "opengl", buffers, groups, suffix)
    for target in targets:
        if validators.available("wgsl" if target == "wgsl" else "glsl"):
            got = values(tmp_path, source, target, buffers, groups, suffix)
            assert repr(got) == repr(expected), target
