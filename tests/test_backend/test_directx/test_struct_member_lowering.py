"""Base structs, static members, overloaded member functions and operators of HLSL structs."""

import shutil
import subprocess

import pytest

import crosstl

SOURCE = """
struct Shape
{
    static const int SIDES = 3;
    static const float SCALE = SIDES * 2.0;
    float edges[SIDES];
    float first() { return edges[0]; }
    float scaled() { return first() * SCALE; }
    float area(float k);
    float widened(float by = 4.0) { return edges[0] + by; }
};
float Shape::area(float k) { return edges[1] * k + this.first(); }

struct Prism : Shape
{
    float height;
    float corners[SIDES];
    float first() { return height + Shape::first(); }
    float volume() { return area(2.0) * height + first() + scaled(); }
    float grow(float by) { return height + by; }
    float grow(float2 by) { return height * by.x + by.y; }
};

struct Complex
{
    float re, im;
    Complex operator*(Complex o)
    {
        Complex r;
        r.re = re * o.re - im * o.im;
        r.im = re * o.im + im * o.re;
        return r;
    }
    Complex operator+(Complex o) { Complex r = {re + o.re, im + o.im}; return r; }
    float operator[](int k) { return k == 0 ? re : im; }
};

RWStructuredBuffer<float> values : register(u0);

float firstEdge(Shape shape) { return shape.edges[0]; }

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    Prism prism = (Prism)0;
    prism.edges[0] = values[0];
    prism.edges[1] = 2;
    prism.height = 3;
    float r = 0;
    BODY
    values[id.x] = r;
}
"""

CASES = {
    "r = prism.volume();": ["Prism_volume(prism)"],
    "r = prism.scaled();": ["Shape_first(in Prism __this)", "Prism_Shape_first("],
    "r = prism.grow(1.0) + prism.grow(float2(1, 2));": [
        "Prism_grow(in Prism __this, float by)",
        "Prism_grow(in Prism __this, vec2 by)",
    ],
    "r = prism.widened() + prism.widened(5.0);": [
        "Prism_widened(prism, 4.0) + Prism_widened(prism, 5.0)"
    ],
    "r = Shape::SIDES + Prism::SIDES + prism.SIDES;": [
        "static const int Shape_SIDES = 3;",
        "(Shape_SIDES + Shape_SIDES) + Shape_SIDES",
        "float edges[3];",
        "float corners[3];",
    ],
    "r = firstEdge(prism); Shape s = prism; s = prism; r += s.edges[1];": [
        "firstEdge(Shape(prism.edges))",
        "Shape s = Shape(prism.edges);",
        "s = Shape(prism.edges);",
    ],
    "Complex a = {1, r}; r = (a * a + a)[1];": [
        "Complex_operator_subscript(Complex_operator_add(Complex_operator_multiply(a, a), a), 1)"
    ],
}


def _translate(tmp_path, body, backend, source=SOURCE):
    path = tmp_path / "shader.hlsl"
    path.write_text(source.replace("BODY", body))
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("body", CASES)
def test_members_are_lowered(tmp_path, body):
    text = _translate(tmp_path, body, "cgl")
    for expected in CASES[body]:
        assert expected in text


def test_a_derived_struct_starts_with_its_base(tmp_path):
    text = _translate(tmp_path, "", "cgl")
    prism = text[text.index("struct Prism") :]
    assert prism.index("edges[3]") < prism.index("height") < prism.index("corners[3]")


@pytest.mark.parametrize("body", CASES)
@pytest.mark.parametrize("backend", ["directx", "opengl", "vulkan"])
def test_output_compiles(tmp_path, body, backend):
    text = _translate(tmp_path, body, backend)
    tool, suffix, options = {
        "directx": ("dxc", "hlsl", ["-T", "cs_6_6", "-E", "CSMain"]),
        "opengl": ("glslangValidator", "comp", ["-S", "comp"]),
        "vulkan": ("spirv-as", "spvasm", ["-o", str(tmp_path / "out.spv")]),
    }[backend]
    if shutil.which(tool) is None:
        pytest.skip(f"{tool} is not installed")
    output = tmp_path / f"out.{suffix}"
    output.write_text(text)
    result = subprocess.run(
        [tool, *options, str(output)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr + text


def test_a_field_that_hides_a_base_field_is_refused(tmp_path):
    source = """
    struct A { float x; };
    struct B : A { float x; };
    RWStructuredBuffer<float> values : register(u0);
    [numthreads(1, 1, 1)] void main() { B b; b.x = 1; values[0] = b.x; }
    """
    with pytest.raises(Exception, match="declares the member 'x' of its base 'A'"):
        _translate(tmp_path, "", "cgl", source)
