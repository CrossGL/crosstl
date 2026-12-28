"""GLSL call arguments keep their values and locations at their evaluation point."""

import json
import re
import subprocess
import sys

import pytest

from crosstl import translate
from tests.test_translator.test_metal_builtin_ownership import _compile
from tests.test_translator.test_views_of_pointer_members import GUARD, RUN

HEADER = """#version 450
layout(local_size_x = 8) in;
layout(std430,binding=0) readonly buffer Input {int a[];};
layout(std430,binding=1) buffer Output {int o[];};
int bump(inout int n) { n = 3 * n + 1; return n - 2; }
int two(int p, int q) { return 100 * p + q; }
int update(inout int p, int q) { p = p * 10 + q; return p + 9; }
void scale(inout int p, int q) { p = p * 10 + q; }
void put(out int p, int q) { p = q; }
"""

BODY = """
    int i = int(gl_GlobalInvocationID.x);
    int x = a[i];
    int y = x;
    o[10*i] = two(y, bump(y));
    o[10*i+1] = y;
    int m = x;
    scale(m, bump(m));
    o[10*i+2] = m;
    y = x;
    o[10*i+3] = clamp(y, bump(y), y + 100);
    int s[8] = int[8](0,0,0,0,0,0,0,0);
    int k = x & 1;
    put(s[k], bump(k));
    o[10*i+4] = s[x & 1] * 16 + s[k];
    y = x;
    o[10*i+5] = (x > 2) ? update(y, bump(y)) : 0;
    o[10*i+6] = y;
    int total = 0;
    for (int j=0; j<2; j++) total += two(y, bump(y));
    o[10*i+7] = total;
    o[10*i+8] = y;
    o[10*i+9] = two(y, y++);
"""


def _shader(tmp_path, body=BODY, header=HEADER):
    source = tmp_path / "order.comp"
    source.write_text(header + "void main() {\n" + body + "\n}\n")
    return translate(str(source), backend="opengl", format_output=False)


def test_arguments_use_call_local_captures(tmp_path):
    code = _shader(tmp_path)
    assert re.search(r"\((\w+) = y, two\(\1, bump\(y\)\)\)", code)
    assert re.search(r"\((\w+) = m, scale\(\1, bump\(m\)\), m = \1\)", code)
    assert re.search(r"\((\w+) = k, put\(s\[\1\], bump\(k\)\)\)", code)
    assert re.search(r"\((\w+) = y, clamp\(\1, bump\(y\),", code)
    assert code.count("y++") == 1
    _compile(code, "opengl", tmp_path)


def test_captures_do_not_shadow_user_names(tmp_path):
    code = _shader(
        tmp_path,
        """
    int crossglArgument = a[0];
    int x = a[1];
    o[0] = two(x, bump(x)) + crossglArgument + crossglArgument_2;
    """,
        HEADER + "const int crossglArgument_2 = 23;\n",
    )
    assert "int crossglArgument;" not in code
    assert "int crossglArgument_2;" not in code
    assert re.search(r"\((\w+) = x, two\(\1, bump\(x\)\)\)", code)
    _compile(code, "opengl", tmp_path)


def test_reads_without_a_later_write_and_atomic_addresses_are_not_copied(tmp_path):
    code = _shader(
        tmp_path,
        """
    int x = a[0];
    int y = a[1];
    o[0] = two(x, bump(y));
    o[1] = two(bump(x), x);
    o[2] = atomicAdd(tile[0], bump(tile[0]));
    """,
        HEADER + "shared int tile[8];\n",
    )
    assert "crossglArgument" not in code
    assert "atomicAdd(tile[0], bump(tile[0]))" in code
    _compile(code, "opengl", tmp_path)


def test_overloaded_read_only_call_is_not_a_write(tmp_path):
    code = _shader(
        tmp_path,
        """
    float x = float(a[0]);
    o[0] = int(max(x, bump(x)));
    """,
        HEADER + "float bump(float x) { return 2.0*x; }\n",
    )
    assert "crossglArgument" not in code
    _compile(code, "opengl", tmp_path)


def test_overloaded_inout_still_captures_at_the_ordered_call(tmp_path):
    code = _shader(
        tmp_path,
        """
    int x = a[0];
    o[0] = (x > 0 && two(x, bump(x)) != 0) ? x : 0;
    """,
        HEADER + "float bump(float x) { return 2.0*x; }\n",
    )
    assert re.search(r"&& .*?\((\w+) = x, two\(\1, bump\(x\)\)\)", code)
    _compile(code, "opengl", tmp_path)


def test_multiple_output_addresses_keep_their_copy_order(tmp_path):
    code = _shader(
        tmp_path,
        """
    int x = a[0];
    twice(x, bump(x), x);
    o[0] = x;
    """,
        HEADER + "void twice(inout int p, int q, out int r) {p += q; r = q;}\n",
    )
    assert "crossglArgument" not in code
    _compile(code, "opengl", tmp_path)


def test_native_copy_in_writeback_and_conditional_evaluation(tmp_path):
    code = _shader(tmp_path)
    values = list(range(8))
    expected = []
    for x in values:
        updated = 13 * x - 1
        y = updated if x > 2 else x
        k = x & 1
        expected.extend(
            [
                103 * x - 1,
                3 * x + 1,
                updated,
                max(x, 3 * x - 1),
                (3 * k - 1) * 16,
                updated + 9 if x > 2 else 0,
                y,
            ]
        )
        total = 0
        for _ in range(2):
            total += 103 * y - 1
            y = 3 * y + 1
        expected.extend([total, y, 101 * y])
    expected = [v & 0xFFFFFFFF for v in expected] + [GUARD] * 4
    run = subprocess.run(
        [sys.executable, "-c", RUN],
        input=json.dumps([code, values, len(expected)]),
        capture_output=True,
        text=True,
        timeout=60,
    )
    if "ModuleNotFoundError" in run.stderr or "create_standalone" in run.stderr:
        pytest.skip("no OpenGL 4.3 context")
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout) == expected
