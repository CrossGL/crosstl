"""Expensive numeric passes should run only when the CUDA shader names them."""

import importlib

import pytest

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


@pytest.mark.parametrize("language", ["cuda", "hip"])
def test_resource_hints_follow_accesses_across_consecutive_programs(
    language, monkeypatch
):
    from crosstl.backend.CUDA.CudaCrossGLCodeGen import CudaToCrossGLConverter
    from crosstl.backend.CUDA.CudaLexer import CudaLexer
    from crosstl.backend.CUDA.CudaParser import CudaParser
    from crosstl.backend.HIP.HipCrossGLCodeGen import HipToCrossGLConverter
    from crosstl.backend.HIP.HipParser import parse_hip_code

    def parse_cuda(source):
        return CudaParser(CudaLexer(source).tokenize()).parse()

    if language == "cuda":
        converter, parse = CudaToCrossGLConverter(), parse_cuda
    else:
        converter, parse = HipToCrossGLConverter(), parse_hip_code

    # The kernel sees only a helper call. The helper supplies the texture type.
    tex = f"{language}TextureObject_t"
    fetch = f"""
    __device__ float load_at({tex} t, int i) {{ return tex1Dfetch<float>(t, i); }}
    __global__ void copy_texel({tex} tex, float* outp) {{
        outp[0] = load_at(tex, 4);
    }}
    """
    translated = converter.generate(parse(fetch))
    assert "samplerBuffer" in translated
    assert converter.callee_parameter_resource_hints["load_at"][0] == "samplerBuffer"

    def unexpected(*args, **kwargs):
        raise AssertionError("A kernel without resource accesses triggered a hint walk")

    with monkeypatch.context() as patch:
        for name in (
            "collect_global_resource_object_type_hints",
            "collect_callee_parameter_resource_hints",
            "collect_resource_object_type_hints",
            "collect_struct_resource_member_hints",
        ):
            if hasattr(converter, name):
                patch.setattr(converter, name, unexpected)
        plain = parse("__global__ void add(int* outp) { outp[0] += 1; }")
        assert "add(" in converter.generate(plain)
        assert not converter.global_resource_object_type_hints
        assert not converter.callee_parameter_resource_hints
    assert converter.generate(parse(fetch)) == translated


def test_record_type_words_keep_pointer_and_reference_boundaries():
    from crosstl.backend.CUDA.record_types import type_words

    assert type_words("int64_t") == "int64_t"
    assert type_words("const") == ""
    assert type_words(" const  unsigned  int ") == "unsigned int"
    assert type_words("const T*const&") == "T *"
    assert type_words("Pair<float, int> &&") == "Pair<float, int>"
