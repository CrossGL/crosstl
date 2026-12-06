"""HLSL output drops the leading type arguments of a generic call.

A CrossGL call may name every type parameter of a generic function with its first arguments: ``bump(vec2, w, w)``
calls ``bump<vec2>(w, w)``. HLSL output selected the specialization ``bump_vec2`` but still passed the type as a value
argument, ``bump_vec2(vec2, w, w)``, which DXC rejects as an undeclared identifier (#3549). The other generators pass
only the value arguments.
"""

import re
import shutil
import subprocess
import textwrap

import crosstl

BUMP = """
shader main {
    buffer float* results;
    void bump<T>(inout T value, T step) { value = value + step; }
    compute {
        @ numthreads(1, 1, 1)
        void main() {
            vec2 w = vec2(1.0);
            bump(vec2, w, w);
            results[0] = w.x;
        }
    }
}
"""

SEVERAL = """
shader main {
    struct Pair { float a; float b; };
    buffer float* results;
    T twice<T>(T v) { return v + v; }
    U pick<T, U>(T a, U b) { return b + U(a); }
    float sum_pair<T>(T p) { return p.a + p.b; }
    compute {
        @ numthreads(1, 1, 1)
        void main() {
            Pair p;
            p.a = 1.0;
            p.b = 2.0;
            int i = 3;
            results[0] = twice(float, 2.0);
            results[1] = pick(int, float, i, 0.5);
            results[2] = sum_pair(Pair, p);
            results[3] = twice(results[0]);
        }
    }
}
"""


def translate(tmp_path, source):
    path = tmp_path / "probe.cgl"
    path.write_text(textwrap.dedent(source), encoding="utf-8")
    return crosstl.translate(str(path), backend="directx", format_output=False)


def compile_with_dxc(tmp_path, code):
    dxc = shutil.which("dxc")
    if dxc is None:
        return
    (tmp_path / "out.hlsl").write_text(code, encoding="utf-8")
    result = subprocess.run(
        [dxc, "-T", "cs_6_6", "-E", "CSMain", "out.hlsl"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def entry_body(code):
    return code[code.index("CSMain") :]


def test_inout_generic_call_passes_only_the_value_arguments(tmp_path):
    code = translate(tmp_path, BUMP)
    body = entry_body(code)
    assert re.search(r"\bbump_vec2\(w, w\);", body), body
    assert not re.search(r"\bvec2\b", body), body
    compile_with_dxc(tmp_path, code)


def test_every_leading_type_argument_is_dropped(tmp_path):
    code = translate(tmp_path, SEVERAL)
    body = entry_body(code)
    assert "results[0] = twice_float(2.0);" in body
    assert "results[1] = pick_int_float(i, 0.5);" in body
    assert "results[2] = sum_pair_Pair(p);" in body
    # A call that deduces T from its argument keeps every argument.
    assert "results[3] = twice_float(results[0]);" in body
    compile_with_dxc(tmp_path, code)
