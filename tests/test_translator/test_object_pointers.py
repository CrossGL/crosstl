"""Pointers to one local object in HLSL, GLSL and SPIR-V output.

``thread Item* p = &item`` is another name of ``item``. The outputs, whose languages have no such pointer, refused it.
"""

import re
import shutil

import pytest

import crosstl
from tests.test_translator.test_slang_value_resizes import run_compute, run_tool

SOURCE = """#include <metal_stdlib>
using namespace metal;
struct Inner {{ float2 v; int n[2]; }};
struct Item {{ int count; Inner inner; }};
void bump(thread Item* q, int by) {{ q->count += by; q->inner.v.y = 3.0; }}
void twice(thread Item* q) {{ bump(q, 1); (*q).count += 1; }}
void touch(thread Inner* q) {{ q->v.x += 1.0; q->n[1] += 1; }}
int peek(const thread Item* q) {{ const thread Item* r = q; return r->count + r->inner.n[0]; }}
void both(thread Item* a, thread Item* b) {{ a->count = b->count + 1; b->count = a->count * 2; }}
kernel void k(device float* x [[buffer(0)]], device float* o [[buffer(1)]], uint t [[thread_position_in_grid]]) {{
    Item item; Item items[3];
    item.count = int(x[t]); item.inner.v = float2(1.0); item.inner.n[0] = 4; item.inner.n[1] = 5;
    for (int i = 0; i < 3; i++) {{ items[i] = item; }}
{body}
}}
"""
BODY = """
    thread Item* p = &item;
    p->count += 2;
    (*p).inner.n[1] = 7;
    bump(p, 3);
    twice(&item);
    thread Inner* m = &p->inner;
    m->v.x = 9.0;
    touch(m);
    thread int* e = &item.count;
    *e += 1;
    int j = 1;
    thread Item* s = &items[j];
    j = 2;
    s->count += 10;
    bump(&items[j], 20);
    both(s, &item);
    for (int i = 0; i < 3; i++) { const thread Item* r = &items[i]; o[t] += float(r->count) * float(i + 1); }
    o[t] = float(item.count) + item.inner.v.x * 1000.0 + item.inner.n[1] * 100000.0 + o[t] * 0.125
        + float(peek(p)) * 0.5 + items[2].inner.v.y * 0.0625;
"""
RUNS = {
    "directx": ["dxc", "-T", "cs_6_2", "-E", "CSMain", "-spirv"],
    "opengl": ["glslangValidator", "--target-env", "vulkan1.1", "-S", "comp"],
    "vulkan": ["spirv-as", "--target-env", "vulkan1.1"],
}


def _translate(tmp_path, backend, body):
    path = tmp_path / "program.metal"
    path.write_text(SOURCE.format(body=body), encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _expected(x):
    count = int(x) + 2 + 3 + 1 + 1 + 1
    items = [int(x), int(x) + 10, int(x) + 20]
    items[1] = count + 1
    count = items[1] * 2
    total = sum(value * (i + 1) for i, value in enumerate(items))
    return (
        count
        + 10.0 * 1000
        + 8 * 100000.0
        + total * 0.125
        + (count + 4) * 0.5
        + 3 * 0.0625
    )


def _run(tmp_path, backend, body, values):
    code = _translate(tmp_path, backend, body)
    command = RUNS[backend]
    if shutil.which(command[0]) is None:
        pytest.skip(f"{command[0]} is not installed")
    shader, binary = tmp_path / "target.txt", tmp_path / "target.spv"
    shader.write_text(code, encoding="utf-8")
    if backend == "directx":
        sizes = [f"-DCROSSGL_WORKGROUP_SIZE_{axis}=1" for axis in "XYZ"]
        command = [*command, *sizes, "-fspv-target-env=vulkan1.1", str(shader), "-Fo"]
    else:
        command = [*command, str(shader), "-o"]
    run_tool([*command, str(binary)])
    return run_compute(tmp_path, binary, [("f", values), ("f", [0.0] * 3)])[1]


@pytest.mark.parametrize("backend", list(RUNS))
def test_a_pointer_to_one_object_reaches_it(tmp_path, backend):
    values = [1.0, 2.0, 5.0]
    result = _run(tmp_path, backend, BODY, values)
    assert result == [_expected(x) for x in values]


@pytest.mark.parametrize("backend", list(RUNS))
def test_two_pointers_to_one_object_write_it(tmp_path, backend):
    body = "    both(&item, &item); o[t] = float(item.count);"
    values = [1.0, 2.0, 5.0]
    result = _run(tmp_path, backend, body, values)
    assert result == [(x + 1) * 2 for x in values]


def test_the_object_is_written_in_place_of_the_pointer(tmp_path):
    code = _translate(tmp_path, "directx", BODY)
    assert "void bump(inout Item q, int by)" in code, code
    assert re.search(r"int peek\((?:in |const )*Item q\)", code), code
    # The index is the one the pointer was declared with.
    declared = code.index("int s_index = int(j);")
    assert declared < code.index("j = 2;") < code.index("items[s_index].count"), code


@pytest.mark.parametrize("backend", ["directx", "opengl"])
def test_a_pointer_that_leaves_its_object_is_refused(tmp_path, backend):
    body = "    thread Item* p = &item; p += 1; o[t] = float(p->count);"
    with pytest.raises(ValueError):
        _translate(tmp_path, backend, body)


@pytest.mark.parametrize("backend", list(RUNS))
def test_a_pointer_may_change_to_another_object(tmp_path, backend):
    body = (
        "    thread Item* p = &item; if (t > 1) { p = &items[1]; } p->count += 1;"
        " o[t] = float(item.count * 100 + items[1].count);"
    )
    values = [1.0, 2.0, 5.0]
    result = _run(tmp_path, backend, body, values)
    assert result == [201.0, 302.0, 506.0]
