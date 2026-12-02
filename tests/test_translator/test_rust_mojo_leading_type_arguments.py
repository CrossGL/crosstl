"""Leading type arguments of a generic call in the Rust and Mojo output.

CrossGL can name a generic function's type parameters with leading arguments: ``bump(vec2, w, step)`` calls
``void bump<T>(inout T value, T step)`` with ``T = vec2``. The type is not a value, so neither target passes it:
Mojo calls the ``bump_vec2`` specialization with ``(w, step)``, and Rust writes the turbofish
``bump::<Vec2>(&mut w, step)`` (:mod:`crosstl.translator.codegen.rust_leading_type_arguments`). A leading argument
that names a value in scope stays a value. Each program compiles with the target's compiler when it is installed.
"""

from __future__ import annotations

import subprocess

import pytest

from crosstl.translator import parse
from crosstl.translator.codegen.mojo_codegen import MojoCodeGen
from crosstl.translator.codegen.rust_refusals import RustLoweringRefused
from tests.test_translator.test_codegen.test_mojo_codegen import find_mojo_compiler

from .test_codegen.test_rust_codegen import (
    assert_generated_rust_smoke_compiles,
    generate_code,
    parse_code,
    tokenize_code,
)


def _program(
    call, helper="void bump<T>(inout T value, T step) { value = value + step; }"
):
    return f"""
shader main {{
    buffer float* results;
    {helper}
    compute {{
        @ numthreads(1, 1, 1)
        void main() {{
            vec2 w = vec2(1.0);
            vec2 step = vec2(2.0);
            {call};
            results[0] = w.x;
        }}
    }}
}}
"""


def _rust(source):
    return generate_code(parse_code(tokenize_code(source)))


def _mojo(source):
    return MojoCodeGen().generate(parse(source))


def _assert_mojo_compiles(code, tmp_path):
    mojo = find_mojo_compiler()
    path = tmp_path / "probe.mojo"
    path.write_text(code)
    result = subprocess.run(
        [mojo, "build", "--emit", "llvm", "--disable-warnings", str(path)]
        + ["-o", str(tmp_path / "probe.ll")],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr[-2000:] + "\n\n" + code


def test_mojo_drops_the_leading_type_argument(tmp_path):
    code = _mojo(_program("bump(vec2, w, step)"))
    assert "bump_vec2(w, step)" in code, code
    assert "bump_vec2(vec2" not in code, code
    _assert_mojo_compiles(code, tmp_path)


def test_mojo_drops_the_leading_type_argument_of_an_aliased_call(tmp_path):
    # The reproducer of #3549: the same variable is the inout value and the step.
    code = _mojo(_program("bump(vec2, w, w)"))
    assert "bump_vec2(w, w)" in code, code
    _assert_mojo_compiles(code, tmp_path)


def test_rust_writes_the_leading_type_argument_as_a_turbofish(tmp_path):
    code = _rust(_program("bump(vec2, w, step)"))
    assert "bump::<Vec2>(&mut w, step);" in code, code
    assert_generated_rust_smoke_compiles(code, tmp_path)


def test_rust_leading_type_argument_matches_the_explicit_form():
    leading = _rust(_program("bump(vec2, w, step)"))
    explicit = _rust(_program("bump<vec2>(w, step)"))
    assert leading == explicit


def test_rust_reads_a_leading_value_argument_as_a_value(tmp_path):
    # ``pick(w, step)`` passes the variable ``w``; with one argument per value parameter there is no type argument.
    helper = "T pick<T>(T a, T b) { return a + b; }"
    code = _rust(_program("w = pick(w, step)", helper))
    assert "pick(w, step)" in code, code
    assert "pick::<" not in code, code
    assert_generated_rust_smoke_compiles(code, tmp_path)


def test_rust_struct_type_argument(tmp_path):
    helper = """struct Acc { vec2 total; };
    T keep<T>(T value) { return value; }"""
    code = _rust(
        _program("Acc a; a.total = step; Acc b = keep(Acc, a); w = b.total", helper)
    )
    assert "keep::<Acc>(a)" in code, code
    assert_generated_rust_smoke_compiles(code, tmp_path)


def test_rust_still_refuses_an_aliased_inout_argument():
    # Rust cannot borrow ``w`` mutably while the same call reads it; the refusal names the call.
    with pytest.raises(RustLoweringRefused, match="call to bump passes w"):
        _rust(_program("bump(vec2, w, w)"))
