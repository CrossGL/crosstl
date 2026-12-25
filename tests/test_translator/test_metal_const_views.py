"""Metal output of local ``const`` views that a program casts back to a writable pointer."""

import re

import pytest

import crosstl
from crosstl.translator.codegen.pointer_reinterpret import PointerReinterpretationError


def translate(tmp_path, parameters, body):
    shader = tmp_path / "views.metal"
    shader.write_text(
        "#include <metal_stdlib>\nusing namespace metal;\n"
        f"kernel void k({parameters}, constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {{ {body} }}\n"
    )
    return re.sub(
        r"\s+", " ", crosstl.translate(str(shader), "metal", format_output=False)
    )


WRITABLE = "device char* a [[buffer(0)]], device char* b [[buffer(1)]]"
READ_ONLY = "device const char* a [[buffer(0)]], device char* b [[buffer(1)]]"


@pytest.mark.parametrize(
    "views, declarations",
    [
        (
            "const device float* view = i > 1 ? (device float*)a : (device float*)b + n;",
            ["device float* view ="],
        ),
        (
            "const device float* first = (device float*)a; const device float* view = first + n;",
            ["device float* first =", "device float* view ="],
        ),
    ],
)
def test_a_const_view_of_writable_storage_can_be_cast_back(
    tmp_path, views, declarations
):
    code = translate(
        tmp_path,
        WRITABLE,
        f"{views} device float* out = (device float*)view + i; out[0] = view[1];",
    )
    for declaration in declarations:
        assert declaration in code
        assert f"const {declaration}" not in code


def test_a_const_view_that_nothing_casts_back_keeps_its_const(tmp_path):
    code = translate(
        tmp_path,
        WRITABLE,
        "const device float* view = (device float*)a; ((device float*)b)[i] = view[i];",
    )
    assert "const device float* view =" in code


@pytest.mark.parametrize(
    "body",
    [
        "const device float* view = i > 1 ? (const device float*)a : (const device float*)b;",
        "const device float* view = (device float*)b; view = (const device float*)a;",
        "const device float* view = (const device float*)a;",
    ],
)
def test_a_view_that_may_read_a_read_only_buffer_stays_refused(tmp_path, body):
    with pytest.raises(PointerReinterpretationError) as error:
        translate(
            tmp_path,
            READ_ONLY,
            f"{body} device float* out = (device float*)view + i; out[0] = 1.0f;",
        )
    assert error.value.reason == "const-removal"


def test_reads_through_nested_casts_keep_the_const_of_the_buffer(tmp_path):
    code = translate(
        tmp_path,
        READ_ONLY,
        "device const float* const in = (device float*)((device char*)a + i * n);"
        "device float* out = (device float*)((device char*)b + i * n); out[0] = in[0];",
    )
    assert (
        "reinterpret_cast<const device float*>(reinterpret_cast<const device char*>(a) + i * n)"
        in code
    ) or "reinterpret_cast<const device float*>(a + i * n)" in code
    assert "device float* out_ = reinterpret_cast<device float*>(" in code
