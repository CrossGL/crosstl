"""Expensive numeric passes should run only when the CUDA shader names them."""

import importlib

import crosstl


def test_no_numeric_helpers_for_plain_integer_kernel(tmp_path, monkeypatch):
    module = importlib.import_module("crosstl.backend.CUDA.CudaCrossGLCodeGen")

    def unexpected(*args, **kwargs):
        raise AssertionError("An absent numeric feature caused a whole-program walk")

    monkeypatch.setattr(module, "resolve_numeric_limits", unexpected)
    monkeypatch.setattr(module, "lower_minifloats", unexpected)
    source = tmp_path / "add.cu"
    source.write_text("__global__ void add(int* out) { out[0] += 1; }")
    assert "add(" in crosstl.translate(str(source), backend="cgl", format_output=False)


def test_primitive_types_retain_alias_and_declarator_precedence():
    from crosstl.backend.CUDA.CudaCrossGLCodeGen import CudaToCrossGLConverter

    generator = CudaToCrossGLConverter()
    convert = generator.convert_cuda_type_to_crossgl
    for name, expected in generator.CUDA_TYPE_MAPPING.items():
        assert convert(name) == expected
    assert convert("const unsigned int") == "u32"
    assert convert("unsigned int *") != "u32"
    generator.built_in_aliases = {"int": "test_alias"}
    assert convert("int") == "test_alias"
    assert CudaToCrossGLConverter().convert_cuda_type_to_crossgl("int") == "i32"
