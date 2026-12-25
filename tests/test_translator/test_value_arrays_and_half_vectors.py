"""CUDA and HIP output: arrays that a function changes in its own copy, and arithmetic on half vectors."""

import pytest

import crosstl
from tools.coverage import validators

CLOBBER = """
shader Copies {
    int clobber(int v[3]) { v[0] = 100; return v[0]; }
    int keep(int v[3]) { return v[1]; }
    void change(inout int v[3]) { v[2] = 5; }
    buffer float* outp;
    compute {
        layout(local_size_x = 1) in;
        void main() {
            int a[3] = {7, 8, 9};
            int r = clobber(a);
            change(a);
            outp[0] = float(a[0] * 1000 + r + keep(a) + a[2]);
        }
    }
}
"""

OPERATIONS = [
    "a + b",
    "a - s",
    "s - a",
    "a * s + b",
    "s / a",
    "a % s",
    "-a",
    "a * 2.0",
    "abs(a)",
    "sign(a)",
    "floor(a)",
    "min(a, s)",
    "clamp(a, s, b.x)",
    "mix(a, b, s)",
    "smoothstep(s, s, a)",
    "fma(a, b, a)",
    "normalize(a)",
    "T(s)",
    "T(1.5)",
    "T(F(a))",
    "T(I(1))",
]


def translate(source, target, tmp_path):
    path = tmp_path / "source.cgl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def check(target, code):
    if validators.available(target):
        verdict = validators.validate(target, code, "compute")
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_a_function_changes_its_own_copy(tmp_path, target):
    code = translate(CLOBBER, target, tmp_path)
    assert "clobber(int v_crosstl_input[3])" in code
    assert "keep(int v[3])" in code
    assert "change(int (&v)[3])" in code
    check(target, code)


@pytest.mark.parametrize("lanes", [2, 3, 4])
@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_every_operation_on_half_vectors_compiles(tmp_path, target, lanes):
    names = {"T": f"f16vec{lanes}", "F": f"vec{lanes}", "I": f"ivec{lanes}"}
    lines = []
    for index, operation in enumerate(OPERATIONS):
        for name, spelled in names.items():
            operation = operation.replace(f"{name}(", f"{spelled}(")
        lines.append(f"{names['T']} r{index} = {operation};")
        lines.append(f"o[{index}] = r{index}.x + r{index}.y;")
    source = f"""
shader Halves {{
    buffer half* o;
    compute {{
        layout(local_size_x = 1) in;
        void main() {{
            half s = o[3];
            {names['T']} a = {names['T']}(o[1]);
            {names['T']} b = {names['T']}(o[2]);
            {' '.join(lines)}
            o[50] = dot(a, b) + length(a) + distance(a, b);
        }}
    }}
}}
"""
    code = translate(source, target, tmp_path)
    check(target, code)
