"""Every explicit kernel instantiation becomes a kernel, however many the source declares.

A source with more ``template [[host_name(...)]] [[kernel]] decltype(f<T>) f<T>;`` declarations than the
specialization limit (512) was refused. The limit is for the helper templates that translation discovers; the source
enumerates its kernels itself.
"""

import textwrap

import pytest

import crosstl
from crosstl.backend.Metal.MetalLexer import MetalLexer
from crosstl.backend.Metal.MetalParser import MetalParser
from crosstl.backend.Metal.preprocessor import (
    DEFAULT_EXPLICIT_TEMPLATE_SPECIALIZATION_LIMIT,
    MetalPreprocessor,
    MetalTemplateSpecializationError,
)

KERNEL = textwrap.dedent("""
    #include <metal_stdlib>
    using namespace metal;

    template <typename T>
    T twice(T value) { return value + value; }
    template float twice<float>(float);

    template <typename T>
    [[kernel]] void fill(device T* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
        out[gid] = twice(T(gid));
    }
""")


def _source(tmp_path, count):
    declarations = "\n".join(
        f'template [[host_name("fill{index}")]] [[kernel]] decltype(fill<float>) fill<float>;'
        for index in range(count)
    )
    path = tmp_path / "fill.metal"
    path.write_text(KERNEL + declarations + "\n")
    return str(path)


@pytest.mark.parametrize("backend", ["metal", "cgl"])
def test_every_instantiation_is_kept_however_many_there_are(tmp_path, backend):
    count = DEFAULT_EXPLICIT_TEMPLATE_SPECIALIZATION_LIMIT + 1

    output = crosstl.translate(
        _source(tmp_path, count), backend=backend, format_output=False
    )

    for index in range(count):
        assert f"void fill{index}(" in output


def test_the_default_helper_limit_grows_with_the_instantiated_kernels():
    """Each kernel reaches a helper of its own, so more helpers than the default limit are needed."""
    count = DEFAULT_EXPLICIT_TEMPLATE_SPECIALIZATION_LIMIT + 1
    source = """
template <int N>
int plus(int value) { return value + N; }
template <int N>
[[kernel]] void fill(device int* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    out[gid] = plus<N>(int(gid));
}
""" + "\n".join(
        f'template [[host_name("fill{index}")]] [[kernel]] decltype(fill<{index}>) fill<{index}>;'
        for index in range(count)
    )

    output = MetalPreprocessor().preprocess(source)

    assert "plus<" not in output
    assert output.count("return value + ") == count
    with pytest.raises(MetalTemplateSpecializationError) as raised:
        MetalPreprocessor(max_template_specializations=count - 1).preprocess(source)
    assert raised.value.limit == count - 1


def test_an_instantiation_that_reaches_the_parser_is_refused():
    source = KERNEL + (
        'template [[host_name("fill0")]] [[kernel]] decltype(fill<float>) fill<float>;\n'
    )
    tokens = MetalLexer(source, preprocess=False).tokenize()

    with pytest.raises(MetalTemplateSpecializationError) as raised:
        MetalParser(tokens).parse()

    assert (
        raised.value.project_diagnostic_code
        == "project.translate.metal-template-specialization"
    )
    assert 'host_name("fill0")' in str(raised.value)


def test_instantiations_keep_every_kernel(tmp_path):
    output = crosstl.translate(
        _source(tmp_path, 3), backend="metal", format_output=False
    )

    for index in range(3):
        assert f"kernel void fill{index}(" in output
    # The explicit instantiation of a helper template is not an entry point and is accepted.
    assert "decltype" not in output
