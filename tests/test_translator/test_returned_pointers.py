"""Metal helpers that take a pointer to a structure, return a pointer or return a reference.

HLSL, GLSL, WGSL and SPIR-V cannot return a pointer, and store a Metal structure's buffer as words, which no pointer
to the structure can name. Calls of functions that only return a pointer or a reference are replaced by what they
return (``semantics.returned_pointers``), and pointers to structures become the buffer and an index.
"""

from __future__ import annotations

import re
import shutil

import pytest

import crosstl
from crosstl.translator import ast as A
from crosstl.translator.diagnostics import TranslationDiagnostic
from crosstl.translator.semantics import returned_pointers
from crosstl.translator.semantics.returned_pointers import WrittenCallError
from tests.test_translator.test_memory_pointers import _run, _vulkan_runtime
from tools.coverage import execution, lowering

HEAD = """#include <metal_stdlib>
using namespace metal;
struct P { float3 pos; float m; float4 v[2]; };
"""

STRUCT_POINTERS = """void move(device P* p, float dt) { p->pos += dt; p->v[1].x = p->m; }
float mass(device const P* p, uint i) { return p[i].m; }
void bump(thread P* p) { p->m += 1.0; }
void move_at(device P* ps, uint i) { device P* q = ps + i; q->m = 2.0; (*q).pos.x = 1.0; move(q, 0.5); }
device P* pick(device P* ps, uint i) { return &ps[i]; }
kernel void k(device P* ps [[buffer(0)]], device float* out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    move(&ps[i], 0.1);
    move(ps + i, 0.2);
    move_at(ps, i);
    P loc = ps[i];
    bump(&loc);
    out[i] = mass(ps, i) + loc.m;
    device P* q = pick(ps, i + 1);
    q->m = 7.0;
    q--;
    out[1] = q->m;
}
"""

REFERENCES = """device float& at(device float* p, uint i) { return p[i * 2]; }
device float& next(device float* p, uint i) { uint j = i + 1; return p[j]; }
thread float& element(thread float* a, int i) { return a[i]; }
thread float& mass(thread P& p) { return p.m; }
device float& stored(device P* p, uint i) { return p[i].m; }
kernel void k(device P* ps [[buffer(0)]], device float* out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    float l[4] = {0, 1, 2, 3};
    P loc;
    loc.m = 1.0;
    at(out, i + 3) += 2.0;
    element(l, 2) = 7.0;
    element(l, 1)++;
    out[1] = l[2] + element(l, 1);
    mass(loc) *= 5.0;
    stored(ps, 1) *= 3.0;
    out[2] = at(out, 3) + stored(ps, 1);
    uint n = i + 3;
    next(out, n++) = mass(loc);
    out[n + 1] = 8.0;
}
"""


def _compute(tmp_path, body):
    """The Metal kernel as CrossGL source with a workgroup size, which Metal leaves to the host."""
    path = tmp_path / "kernel.metal"
    path.write_text(HEAD + body)
    source = crosstl.translate(str(path), backend="cgl", format_output=False)
    path = tmp_path / "kernel.cgl"
    path.write_text(source.replace("host_workgroup_size", "numthreads(1, 1, 1)"))
    return path


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl", "slang"])
@pytest.mark.parametrize(
    "body, stored, out",
    [
        (
            STRUCT_POINTERS,
            {0: 1.5, 1: 2.8, 2: 3.8, 4: 2.0, 12: 2.0, 20: 7.0},
            {0: 5.0, 1: 2.0},
        ),
        (REFERENCES, {20: 63.0}, {1: 9.0, 2: 72.0, 4: 5.0, 5: 8.0, 6: 9.0}),
    ],
    ids=["pointers", "references"],
)
def test_helpers_write_the_memory_they_write_in_metal(
    tmp_path, target, body, stored, out
):
    code = crosstl.translate(
        str(_compute(tmp_path, body)), backend=target, format_output=False
    )
    language = {"directx": "hlsl", "opengl": "glsl", "vulkan": "spirv"}.get(
        target, target
    )
    if not shutil.which("spirv-as") or not (
        language == "spirv" or lowering.can_lower(language)
    ):
        pytest.skip(f"the {language} compiler or spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    assembly = execution.as_spirv(language, code)
    assert assembly, code
    structures = [float(value) for value in range(1, 33)]
    numbers = [float(value) for value in range(1, 9)]
    ran = _run(tmp_path, env, assembly, [("f", structures), ("f", numbers)])
    for values, changes, got in zip(
        (structures, numbers), (stored, out), ran, strict=True
    ):
        expected = [changes.get(index, value) for index, value in enumerate(values)]
        assert got == pytest.approx(expected, rel=1e-6), code


@pytest.mark.parametrize("target", ["metal", "cuda", "rust", "mojo"])
def test_a_written_accessor_call_is_the_element_it_returns(tmp_path, target):
    path = tmp_path / "kernel.metal"
    path.write_text(HEAD + """device float& at(device float* p, uint i) { return p[i]; }
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) { at(out, 3) = 2.0; }
""")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "at(" not in code.replace("float(", ""), code
    assert "[3" in code, code


@pytest.mark.parametrize("target", ["metal", "directx", "opengl", "wgsl", "vulkan"])
@pytest.mark.parametrize(
    "helper, call",
    [
        # The index is evaluated twice.
        (
            "device float& at(device float* p, uint i) { return p[i * i]; }",
            "at(o, n++)",
        ),
        # The function does more than return.
        (
            "device float& at(device float* p, uint i) { p[0] = 1.0; return p[i]; }",
            "at(o, n)",
        ),
    ],
)
def test_other_written_calls_are_refused(tmp_path, target, helper, call):
    path = tmp_path / "kernel.metal"
    path.write_text(f"""{HEAD}{helper}
kernel void k(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {{ uint n = i; {call} = 2.0; }}
""")
    with pytest.raises(WrittenCallError) as refused:
        crosstl.translate(str(path), backend=target, format_output=False)
    assert isinstance(refused.value, TranslationDiagnostic)
    assert refused.value.code == "project.translate.written-call"
    assert "at()" in str(refused.value)


@pytest.mark.parametrize("target", ["directx", "opengl", "wgsl", "slang"])
def test_a_written_accessor_chooses_the_element(tmp_path, target):
    path = tmp_path / "kernel.metal"
    path.write_text(
        HEAD
        + """device float& at(device float* p, uint i) { if (i > 2) { return p[0]; } return p[i]; }
kernel void k(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { at(o, i) = 2.0; }
"""
    )
    code = crosstl.translate(str(path), backend=target, format_output=False)
    code = re.sub(r"\s+", "", code)
    assert re.search(r"if\(.*?>2\)+{o\[0\]=2\.0f?;}else{o\[.*?\]=2\.0f?;}", code), code


def test_crossgl_output_keeps_the_accessor(tmp_path):
    path = tmp_path / "kernel.metal"
    path.write_text(HEAD + REFERENCES)
    code = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert "at(out" in code.replace("out_", "out")


def test_written_and_addressed_calls_have_distinct_uses():
    def call(name, *args):
        return A.FunctionCallNode(A.IdentifierNode(name), list(args))

    number = A.PrimitiveType("int")
    body = A.BlockNode(
        [
            A.AssignmentNode(
                A.MemberAccessNode(
                    A.ArrayAccessNode(call("table"), call("index")), "n"
                ),
                call("value"),
            ),
            A.UnaryOpNode("++", call("before")),
            A.UnaryOpNode("--", call("after"), is_postfix=True),
            A.UnaryOpNode("&", A.MemberAccessNode(call("address"), "q")),
            A.VariableNode("alias", A.ReferenceType(number), call("ref")),
            call("write", call("input"), A.MemberAccessNode(call("dest"), "y")),
        ]
    )
    # Resolve a later declaration. Only the second argument can be changed.
    writer = A.FunctionNode(
        "write",
        number,
        [
            A.ParameterNode("src", number),
            A.ParameterNode("dst", number, qualifiers=["inout"]),
        ],
        A.BlockNode([]),
    )
    caller = A.FunctionNode("caller", number, [], body)
    program = A.ShaderNode(
        "Test",
        A.ExecutionModel.COMPUTE_KERNEL,
        functions=[caller, writer],
        global_variables=[
            A.VariableNode(name, number) for name in ("src", "alias", "keep")
        ],
    )
    written, addressed, shared = returned_pointers._call_places(program)
    assert written == {"table", "before", "after", "ref", "dest"}
    assert addressed == {"address"}
    assert shared == {"keep"}


def test_an_unchanged_body_is_scanned_once_per_pass(monkeypatch):
    number = A.PrimitiveType("int")
    body = A.BlockNode([])
    function = A.FunctionNode("run", number, [], body)
    program = A.ShaderNode(
        "Test", A.ExecutionModel.COMPUTE_KERNEL, functions=[function]
    )
    visits = []
    walk = returned_pointers.iter_subtree_nodes

    def record(node):
        if node is body:
            visits.append(node)
        yield from walk(node)

    monkeypatch.setattr(returned_pointers, "iter_subtree_nodes", record)
    assert returned_pointers.inline_pointer_functions(program, "spirv") == 0
    assert visits == [body]

    # A subsequent pass must see a new store, even on the same program.
    body.statements.append(
        A.AssignmentNode(
            A.FunctionCallNode(A.IdentifierNode("run"), []),
            A.IdentifierNode("x"),
        )
    )
    with pytest.raises(WrittenCallError):
        returned_pointers.inline_pointer_functions(program, "spirv")
    assert visits == [body, body]
