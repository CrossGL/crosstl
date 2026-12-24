"""A Mojo ``mut`` parameter is a reference to the caller's variable.

The importer dropped the convention, so ``def bump(mut a: Float32)`` became ``void bump(float a)`` and the caller never
saw the new value (#5738, #5739, #5740 and #5742). It is a CrossGL ``inout`` parameter. The tests run the CUDA and HIP
translations as C++, and each case of ``CASES`` fails on that code.
"""

import textwrap

import pytest

import crosstl
from tests.test_translator.test_cuda_hip_matrix_helpers import run_on_host

HEADER = "from max.gpu import global_idx\n\n"
KERNEL = """
def probe(fin: UnsafePointer[Float32, MutAnyOrigin], outp: UnsafePointer[Float32, MutAnyOrigin]):
    var i: Int = global_idx.x
"""
# run_on_host calls the kernel compute_main and sets the global buffers it names.
CALLER = """
static float *fin, *outp;
void compute_main() { probe(fin, outp); }
"""

BUMP = """
def bump(mut k: Int32) -> Float32:
    k = k + 1
    return Float32(k)

def leap(mut k: Int32) -> Float32:
    k = k + 16
    return Float32(k) * 2.0
"""
CONDITIONAL = """
var k = Int32(fin[i])
var r = bump(k) if (k & 1) == 0 else leap(k)
var s: Float32 = leap(k) if k > 20 else 0.5
outp[i] = r + Float32(k) * 64.0 + s * 4096.0
"""

# (functions, the rest of the kernel, fin[0], outp[0])
CASES = {
    "scalar": (
        "def bump(mut a: Float32):\n    a = a + 1.0\n",
        "var a: Float32 = fin[i]\nbump(a)\noutp[i] = a",
        3,
        4,
    ),
    "forwarded": (
        """
def inner(x: Float32, mut r: Float32, mut s: Float32):
    r = x * 2.0
    s = s + r

def outer(x: Float32, mut r: Float32, mut s: Float32):
    inner(x + 1.0, r, s)
    r = r + 0.5
    s = s * 2.0
""",
        "var a: Float32 = 0.0\nvar b: Float32 = 5.0\nouter(fin[i], a, b)\noutp[i] = a + b * 16.0",
        2,
        358.5,
    ),
    "early return": (
        """
def limit(mut x: Float32, hi: Float32):
    if x > hi:
        x = hi
        return
    x = x * 2.0
""",
        "var x = fin[i]\nlimit(x, 9.0)\nvar y: Float32 = 1.0\nlimit(y, 2.0)\noutp[i] = x + y * 32.0",
        12,
        73,
    ),
    "first branch": (BUMP, CONDITIONAL, 4, 2373),
    "second branch": (BUMP, CONDITIONAL, 5, 305514),
    "vector lane": (
        "def widen(mut v: SIMD[DType.float32, 4]):\n    v[2] = v[1] * 3.0\n",
        "var v = SIMD[DType.float32, 4](1.0, fin[i], 3.0, 4.0)\nwiden(v)\noutp[i] = v[2]",
        5,
        15,
    ),
    "member": (
        """
struct Pair:
    var x: Float32
    var y: Float32

def double(mut a: Float32):
    a += a
""",
        "var p = Pair(1.0, fin[i])\ndouble(p.y)\noutp[i] = p.x + p.y",
        4,
        9,
    ),
    "buffer element": (
        "def double(mut a: Float32):\n    a += a\n",
        "outp[i] = fin[i]\ndouble(outp[i])",
        4,
        8,
    ),
    "generic": (
        "def bump[T: DType](mut a: SIMD[T, 1]):\n    a = a + 1\n",
        "var a: Float32 = fin[i]\nbump(a)\noutp[i] = a",
        3,
        4,
    ),
}


def translate(tmp_path, functions, body, backend):
    source = tmp_path / "kernel.mojo"
    source.write_text(
        HEADER + functions + KERNEL + textwrap.indent(body.strip() + "\n", "    "),
        encoding="utf-8",
    )
    return crosstl.translate(
        str(source), source_backend="mojo", backend=backend, format_output=False
    )


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize("functions, body, value, result", CASES.values(), ids=CASES)
def test_mut_parameter_changes_the_callers_variable(
    tmp_path, functions, body, value, result, backend
):
    output = translate(tmp_path, functions, body, backend) + CALLER
    buffers = run_on_host(tmp_path, output, {"fin": [value], "outp": [0]})
    assert buffers["outp"] == [result]


@pytest.mark.parametrize("convention", ["mut", "mut[_]", "inout"])
def test_mut_parameter_is_inout(tmp_path, convention):
    output = translate(
        tmp_path,
        f"def bump({convention} a: Float32):\n    a = a + 1.0\n",
        "var a: Float32 = fin[i]\nbump(a)\noutp[i] = a",
        "crossgl",
    )
    assert "void bump(inout float a)" in output


def test_mut_array_is_inout(tmp_path):
    # C++ passes an array by reference anyway, so the GLSL text shows the difference.
    output = translate(
        tmp_path,
        "def put(mut a: InlineArray[Float32, 4]):\n    a[2] = 9.0\n",
        "var a: InlineArray[Float32, 4] = [1.0, 2.0, 3.0, 4.0]\nput(a)\noutp[i] = a[2]",
        "opengl",
    )
    assert "void put(inout float a[4])" in output


@pytest.mark.parametrize("convention", ["", "var", "read", "owned"])
def test_other_conventions_pass_a_value(tmp_path, convention):
    output = translate(
        tmp_path,
        f"def twice({convention} a: Float32) -> Float32:\n    return a * 2.0\n",
        "outp[i] = twice(fin[i])",
        "crossgl",
    )
    assert "float twice(float a)" in output


@pytest.mark.parametrize(
    "statement, parameter",
    [("p[0] = 3.0", "ptr<float> p"), ("p = p + 1", "inout ptr<float> p")],
)
def test_mut_pointer_is_inout_only_when_it_is_assigned(tmp_path, statement, parameter):
    # What a function stores through a pointer reaches the caller without a reference to the pointer.
    output = translate(
        tmp_path,
        f"def put(mut p: UnsafePointer[Float32, MutAnyOrigin]):\n    {statement}\n",
        "var q = outp\nput(q)",
        "crossgl",
    )
    assert f"void put({parameter})" in output
