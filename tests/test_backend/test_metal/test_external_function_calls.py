"""A Metal call to a function that another source file defines keeps its declaration.

MSL links the functions of a library across source files, so a file may call a function it only declares. The other
targets have no such linker and refuse the call.
"""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.backend.Metal.external_functions import MetalExternalFunctionError
from crosstl.translator.semantics.external_functions import (
    ExternalFunctionUnsupportedError,
)

EXTERNAL = """
#include <metal_stdlib>
using namespace metal;

half3 tonemap(half3 inColor);

kernel void k(device half4 *out [[buffer(0)]], uint tid [[thread_position_in_grid]])
{
    out[tid] = half4(tonemap(out[tid].xyz), 1.0h);
}
"""

FORWARD = """
#include <metal_stdlib>
using namespace metal;

namespace tone { half3 tonemap(half3 inColor); }

kernel void k(device half4 *out [[buffer(0)]], uint tid [[thread_position_in_grid]])
{
    out[tid] = half4(tone::tonemap(out[tid].xyz), 1.0h);
}

namespace tone {
half3 tonemap(half3 inColor)
{
    return inColor / (inColor + half3(1.0h));
}
}
"""

UNUSED = EXTERNAL.replace(
    "half4(tonemap(out[tid].xyz), 1.0h)", "half4(out[tid].xyz, 1.0h)"
)


def _translate(tmp_path, source, backend):
    path = tmp_path / "unit.metal"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend)


def test_the_declaration_is_kept(tmp_path):
    assert "f16vec3 tonemap(f16vec3 inColor) @external;" in _translate(
        tmp_path, EXTERNAL, "cgl"
    )
    output = _translate(tmp_path, EXTERNAL, "metal")
    assert "half3 tonemap(half3 inColor);" in output
    assert "tonemap(out_[tid].xyz)" in output
    # A declaration is no definition.
    assert not re.search(r"tonemap\([^)]*\)\s*{", output)


@pytest.mark.parametrize(
    "backend", ["opengl", "directx", "vulkan", "wgsl", "slang", "rust"]
)
def test_targets_that_link_nothing_refuse_the_call(tmp_path, backend):
    with pytest.raises(
        ExternalFunctionUnsupportedError, match="'tonemap' is external"
    ) as raised:
        _translate(tmp_path, EXTERNAL, backend)
    assert (
        raised.value.project_diagnostic_code
        == "project.translate.external-function-unsupported"
    )


def test_overloads_and_repeated_declarations(tmp_path):
    source = EXTERNAL.replace(
        "half3 tonemap(half3 inColor);",
        "half3 tonemap(half3 inColor); half3 tonemap(half3 c); half3 tonemap(half4 c);\n"
        "[[visible]] float gain(float value, device float* p); float unused(float x);",
    ).replace("1.0h)", "half(gain(1.0, (device float*)out)))")
    source = source.replace("(device float*)out", "gains").replace(
        "uint tid", "device float* gains [[buffer(1)]], uint tid"
    )
    output = _translate(tmp_path, source, "metal")
    assert output.count("half3 tonemap(half3") == 1
    assert output.count("half3 tonemap(half4") == 1
    assert re.search(
        r"float gain\(float value, device float ?\* ?p\) \[\[visible\]\];", output
    )
    assert "unused" not in output


@pytest.mark.parametrize(
    "declaration",
    [
        "namespace tone { half3 tonemap(half3 c); }",
        "static half3 tonemap(half3 c);",
        "template <typename T> T tonemap(T c);",
    ],
)
def test_declarations_no_linker_resolves_are_refused(tmp_path, declaration):
    source = EXTERNAL.replace("half3 tonemap(half3 inColor);", declaration)
    if "namespace" in declaration:
        source = source.replace("(tonemap(", "(tone::tonemap(")
    with pytest.raises(
        MetalExternalFunctionError, match="'tonemap' is declared but not defined"
    ) as raised:
        _translate(tmp_path, source, "metal")
    assert (
        raised.value.project_diagnostic_code
        == "project.translate.metal-external-function"
    )


@pytest.mark.skipif(shutil.which("xcrun") is None, reason="needs Apple's compiler")
def test_the_two_files_link(tmp_path):
    provider = """
#include <metal_stdlib>
using namespace metal;
half3 tonemap(half3 inColor) { return inColor / (inColor + half3(1.0h)); }
"""
    objects = []
    for name, source in (("provider", provider), ("consumer", EXTERNAL)):
        written = tmp_path / f"{name}.metal"
        written.write_text(_translate(tmp_path, source, "metal"))
        objects.append(str(tmp_path / f"{name}.air"))
        subprocess.run(
            ["xcrun", "-sdk", "macosx", "metal", "-c", str(written), "-o", objects[-1]],
            check=True,
        )
    subprocess.run(
        ["xcrun", "-sdk", "macosx", "metallib", *objects]
        + ["-o", str(tmp_path / "linked.metallib")],
        check=True,
    )


@pytest.mark.parametrize("backend", ["metal", "opengl"])
def test_forward_declarations_of_defined_functions_translate(tmp_path, backend):
    assert "tonemap" in _translate(tmp_path, FORWARD, backend)


def test_unused_prototypes_do_not_block_translation(tmp_path):
    assert "tonemap" not in _translate(tmp_path, UNUSED, "opengl")
