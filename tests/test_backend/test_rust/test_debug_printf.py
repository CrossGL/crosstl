"""The two debug printf macros in spirv-std have a known literal format and value operands."""

import pytest

from crosstl.backend.import_refusals import RustImportRefused
from tests.test_backend.test_rust.test_rust_input_round_trip import (
    round_trip,
    translate,
)
from tests.test_backend.test_rust.test_spirv_arch_calls import kernel


def _shader(call, element="u32"):
    return kernel(
        f"    unsafe {{ {call} }};\n    outp[i] = uin[i];", element=element
    ).replace("#![no_std]", "#![no_std]\n#![feature(asm_experimental_arch)]")


@pytest.mark.parametrize(
    "call, expected",
    [
        ("spirv_std::debug_printf!()", 'printf("")'),
        ("spirv_std::debug_printfln!()", 'printf("\\n")'),
        ('spirv_std::debug_printf!("")', 'printf("")'),
        ('spirv_std::debug_printfln!("")', 'printf("\\n")'),
        (
            'spirv_std::debug_printf!("x=%u", uin[i] + 1u32,)',
            'printf("x=%u", (uin[i] + 1u))',
        ),
        (
            'spirv_std::debug_printfln![r#"a,b=%u"#, uin[i]]',
            'printf("a,b=%u\\n", uin[i])',
        ),
        (
            'spirv_std::debug_printf!{"a=%u,b=%u", uin[i], id.x}',
            'printf("a=%u,b=%u", uin[i], id.x)',
        ),
    ],
)
def test_debug_format_and_arguments_round_trip(call, expected, tmp_path):
    cgl, rust = round_trip(_shader(call), tmp_path)
    assert expected in cgl
    assert rust.count("spirv_std::debug_printf!(") == 1


@pytest.mark.parametrize("element, fmt", [("f32", "%f"), ("i32", "%d"), ("u32", "%u")])
def test_binary_debug_values_use_their_inferred_scalar_type(element, fmt, tmp_path):
    source = _shader(f'spirv_std::debug_printf!("{fmt}", uin[i] + uin[i])', element)
    cgl, rust = round_trip(source, tmp_path)
    assert f'printf("{fmt}", (uin[i] + uin[i]))' in cgl
    assert f'spirv_std::debug_printf!("{fmt}"' in rust


@pytest.mark.parametrize(
    "call",
    [
        'other::debug_printf!("")',
        'other::debug_printfln!("")',
        'debug_printf!("")',
        "spirv_std::debug_printf!(uin[i])",
    ],
)
def test_unknown_or_nonliteral_macro_stays_refused(call):
    with pytest.raises(RustImportRefused):
        translate(_shader(call), "cgl")
