"""GLSL output types each node of an expression a bounded number of times.

Generating ``max(z, max(z, ...))`` typed the arguments of each call more than once per level, which made
GLSL output exponential in the nesting depth, and a long ``a + b + ...`` sum retyped the whole left operand
at every operator, which made it quadratic. The tests count the uncached type computations, so they are
independent of the machine's speed, and check that the memoised types leave the output unchanged.
"""

import pytest

import crosstl.translator.codegen.opengl_call_arguments as call_arguments
from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser


def _program(expression):
    return f"""
shader Probe {{
    compute {{
        layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
        buffer float* data;
        float helper(float a, float b) {{ return a * b + 1.0; }}
        void main() {{
            uint i = gl_GlobalInvocationID.x;
            float z = data[i];
            data[i] = {expression};
        }}
    }}
}}
"""


def _nested(form, depth):
    expression = "z"
    for level in range(depth):
        expression = form.format(inner=expression, level=level)
    return expression


def _sum(terms):
    return " + ".join(f"data[{index}]" for index in range(terms))


FORMS = {
    "max": "max(z * {level}.0, {inner})",
    "clamp": "clamp({inner}, z, 2.0)",
    "mix": "mix(z, {inner}, 0.5)",
    "helper": "helper({inner}, z)",
    "vector": "vec3(z, {inner}, 1.0).y",
    "integer-max": "max(1, int({inner}))",
}


def _generate(source):
    ast = Parser(Lexer(source).get_tokens()).parse()
    return GLSLCodeGen().generate(ast)


def _counted_generation(monkeypatch, source):
    calls = [0]
    uncached = GLSLCodeGen.glsl_source_expression_type_uncached

    def counting(self, expression):
        calls[0] += 1
        return uncached(self, expression)

    monkeypatch.setattr(GLSLCodeGen, "glsl_source_expression_type_uncached", counting)
    code = _generate(source)
    monkeypatch.undo()
    return code, calls[0]


def _uncached_generation(monkeypatch, source):
    monkeypatch.setattr(
        call_arguments,
        "cached_glsl_source_expression_type",
        lambda generator, expression, compute: compute(expression),
    )
    code = _generate(source)
    monkeypatch.undo()
    return code


@pytest.mark.parametrize("form", sorted(FORMS))
def test_nested_call_typing_grows_linearly(monkeypatch, form):
    _, shallow = _counted_generation(monkeypatch, _program(_nested(FORMS[form], 6)))
    _, deep = _counted_generation(monkeypatch, _program(_nested(FORMS[form], 12)))
    # Linear growth doubles the count; the exponential form multiplied it by about 2**6.
    assert deep <= 3 * shallow, (form, shallow, deep)


def test_long_sum_typing_grows_linearly(monkeypatch):
    _, shallow = _counted_generation(monkeypatch, _program(_sum(20)))
    _, deep = _counted_generation(monkeypatch, _program(_sum(40)))
    assert deep <= 3 * shallow, (shallow, deep)


@pytest.mark.parametrize("form", sorted(FORMS))
def test_memoised_types_leave_the_output_unchanged(monkeypatch, form):
    source = _program(_nested(FORMS[form], 5))
    assert _generate(source) == _uncached_generation(monkeypatch, source)


def test_memoised_sum_leaves_the_output_unchanged(monkeypatch):
    source = _program(_sum(12))
    assert _generate(source) == _uncached_generation(monkeypatch, source)
