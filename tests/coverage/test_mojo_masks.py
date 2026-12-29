"""Check the translated Mojo functions as emitted, including their signatures."""

import subprocess

import pytest

import crosstl
from tools.coverage import validators


def _functions(n):
    return f"""
    bvec{n} both{n}(bvec{n} a, bvec{n} b) {{ return a && b; }}
    bvec{n} either{n}(bvec{n} a, bvec{n} b) {{ return a || b; }}
    bool any_both{n}(bvec{n} a, bvec{n} b) {{ return any(a && b); }}
    bool all_either{n}(bvec{n} a, bvec{n} b) {{ return all(a || b); }}
    bvec{n} mask_and{n}(bvec{n} a, bool s) {{ return a && s; }}
    bvec{n} scalar_or{n}(bvec{n} a, bool s) {{ return s || a; }}
    bvec{n} not_eq{n}(vec{n} a, vec{n} b) {{ return !(a == b); }}
    bool either_lt{n}(vec{n} a, vec{n} b) {{ return any(!(a < b)); }}
    bool every_ne{n}(vec{n} a, vec{n} b) {{ return all(!(a == b)); }}
    bool either_le{n}(vec{n} a, vec{n} b) {{ return any(a <= b); }}
    bool every_lt{n}(vec{n} a, vec{n} b) {{ return all(a < b); }}
    """


def _caller(n, lines, expected):
    """Use complementary masks and ordered inputs with a known truth table."""
    width = 4 if n == 3 else n

    def seed(name, kind, values, padding):
        lanes = [*values, *([padding] if n == 3 else [])]
        args = ", ".join(map(str, lanes))
        lines.append(f"    var {name}{n} = SIMD[DType.{kind}, {width}]({args})")

    def check(name, args, result):
        call = f"{name}{n}({args})"
        if isinstance(result, list):
            # Only the logical lanes belong to the returned CrossGL vector.
            var = f"v{len(expected)}"
            lines.append(f"    var {var} = {call}")
            values = ", ".join(f"{var}[{i}]" for i in range(n))
        else:
            values = call
            result = [result]
        lines.append(f'    print("{call}", {values})')
        expected.append(" ".join([call, *map(str, result)]))

    mask = [i % 2 == 0 for i in range(n)]
    inverse = [not value for value in mask]
    seed("a", "bool", mask, False)
    seed("b", "bool", inverse, False)
    seed("low", "float32", [0.0] * n, 0.0)
    seed("high", "float32", [1.0] * n, 0.0)
    seed("mixed", "float32", list(map(float, mask)), 0.0)

    # The fourth lane must not veto all(), nor supply a spurious true for any().
    ab = f"a{n}, b{n}"
    check("both", ab, [False] * n)
    check("either", ab, [True] * n)
    check("both", f"a{n}, a{n}", mask)
    check("either", f"b{n}, b{n}", inverse)
    check("any_both", ab, False)
    check("all_either", ab, True)
    if n == 3:
        seed("c", "bool", mask, True)
        seed("d", "bool", inverse, True)
        check("any_both", "c3, d3", False)
    for bit in (False, True):
        check("mask_and", f"a{n}, {bit}", mask if bit else [False] * n)
        check("scalar_or", f"a{n}, {bit}", [True] * n if bit else mask)

    ordered = f"low{n}, high{n}"
    check("not_eq", ordered, [True] * n)
    check("not_eq", f"low{n}, mixed{n}", mask)
    check("either_lt", ordered, False)
    check("every_ne", ordered, True)
    check("either_le", f"high{n}, low{n}", False)
    check("every_lt", ordered, True)
    check("any_both", f"a{n}, a{n}", True)
    check("all_either", f"a{n}, a{n}", False)
    check("either_lt", f"high{n}, low{n}", True)
    check("every_ne", f"high{n}, high{n}", False)
    check("either_le", ordered, True)
    check("every_lt", f"high{n}, high{n}", False)


def test_mojo_boolean_vectors_on_cpu(tmp_path):
    mojo = validators.command("mojo")
    if not mojo:
        pytest.skip("requires Mojo 1.x")
    widths = (2, 3, 4)
    source = "shader Masks {\n" + "".join(map(_functions, widths)) + "}"
    shader = tmp_path / "masks.cgl"
    shader.write_text(source, encoding="utf-8")
    module = crosstl.translate(str(shader), backend="mojo", format_output=False)
    caller = ["", "def main():"]
    expected = []
    for n in widths:
        _caller(n, caller, expected)

    # One compilation exercises the real imports, signatures and bodies together.
    path = tmp_path / "masks.mojo"
    program = (module + "\n" + "\n".join(caller) + "\n").encode()
    path.write_bytes(program)
    result = subprocess.run(
        [*mojo, "run", str(path)], text=True, capture_output=True, timeout=60
    )
    assert shader.read_bytes() == source.encode()
    assert path.read_bytes() == program
    assert result.returncode == 0, result.stderr
    actual = result.stdout.splitlines()
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected):
        assert got == want
