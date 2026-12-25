"""Mojo output: a storage block with members before a runtime array is two kernel arguments, both at its address."""

import re
import subprocess

import pytest

import crosstl
from crosstl.translator.refusals import MojoRefusal
from tools.coverage import validators

SOURCE = """#version 450
layout(local_size_x = 1) in;
struct Item { vec3 place; float weight; };
layout(binding = 2, std430) buffer Items { uint count; vec3 center; Item items[]; } b;
void grow(int i) { b.items[i].weight += 1.0; }
void main() {
    b.items[1].place = b.items[0].place + b.center;
    grow(1);
    b.count++;
}
"""


def _translate(tmp_path, source):
    path = tmp_path / "kernel.comp"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="mojo", format_output=False)


def test_the_runtime_array_shares_the_binding_of_its_block(tmp_path):
    code = _translate(tmp_path, SOURCE)
    bindings = dict(
        re.findall(
            r"resource metadata: name=(\w+) kind=buffer set=0 binding=(\d)", code
        )
    )
    assert bindings == {"b": "2", "b_items": "2"}
    assert "def grow(i: Int32, b_items: UnsafePointer[" in code
    if validators.available("mojo"):
        verdict = validators.validate("mojo", code, "compute")
        assert verdict.accepted, verdict.log


def test_both_arguments_see_the_bytes_of_the_block(tmp_path):
    if not validators.available("mojo"):
        pytest.skip("mojo is not installed")
    code = _translate(tmp_path, SOURCE)
    # count at byte 0, center at 16, and items of 16 bytes from 32 on: words 4 to 6, and 8 to 15.
    values = {4: 10.0, 5: 20.0, 6: 30.0, 8: 1.0, 9: 2.0, 10: 3.0, 11: 4.0, 15: 0.5}
    program = tmp_path / "kernel.mojo"
    program.write_text(
        code + "\ndef main() raises:\n"
        "    var p = alloc[Float32](16)\n"
        "    for i in range(16):\n"
        "        p[i] = 0.0\n"
        + "".join(f"    p[{word}] = {value}\n" for word, value in values.items())
        + "    var q = p.unsafe_origin_cast[MutAnyOrigin]()\n"
        "    compute_main(q.bitcast[Items](), q.bitcast[UInt32]())\n"
        "    print(q.bitcast[UInt32]()[0])\n"
        "    for i in range(4, 16):\n"
        "        print(p[i])\n",
        encoding="utf-8",
    )
    ran = subprocess.run(
        [*validators.command("mojo"), "run", str(program)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ran.returncode == 0, ran.stderr
    printed = [float(line) for line in ran.stdout.split()]
    assert printed == [1, 10, 20, 30, 0, 1, 2, 3, 4, 11, 22, 33, 1.5]


def test_an_array_between_two_of_its_strides_is_refused(tmp_path):
    source = SOURCE.replace("vec3 center; ", "").replace(" + b.center", "")
    source = source.replace(
        "vec3 place; float weight;", "mat4 m; vec3 place; float weight;"
    )
    with pytest.raises(MojoRefusal, match="b"):
        _translate(tmp_path, source)
