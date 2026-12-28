"""Member calls on receivers other than a plain variable, and members read beside a same-named assignment."""

import pytest

import crosstl
from crosstl.backend.Metal.crossgl_codegen.support import (
    MetalStructMethodCallResolutionError,
)
from crosstl.backend.Metal.parenthesized_receivers import (
    unwrap_parenthesized_receivers,
)
from crosstl.backend.Metal.preprocessor import MetalPreprocessor

CELL = """
struct Cell {
    float weight;
    float scaled(float factor) const { return weight * factor; }
    float stored(float factor) const device { return weight * factor; }
    float shared(float factor) const constant { return weight * factor; }
    void add(float amount) device { weight += amount; }
    device float& slot() device { return weight; }
    uint next() const device { return uint(weight); }
    Cell doubled() const { Cell result; result.weight = weight * 2; return result; }
    void reset(float value) { weight = value; }
    template <typename T> T product(T factor) const device { return T(weight) * factor; }
    float operator()(float factor) const { return weight * factor; }
};
struct Grid { Cell center; Cell cells[4]; };
struct Functor {
    Cell cell;
    Cell cells[2];
    float apply(float x) const { return cell(x) + cells[1](x); }
};
static Cell make(float weight) { Cell cell; cell.weight = weight; return cell; }
"""


def translate(statement, tmp_path, target="metal"):
    path = tmp_path / "receivers.metal"
    path.write_text(f"""
    #include <metal_stdlib>
    using namespace metal;
    {CELL}
    kernel void run(device float* output [[buffer(0)]],
                    device Cell* cells [[buffer(1)]],
                    device Grid* grids [[buffer(2)]],
                    constant Cell* table [[buffer(3)]],
                    uint id [[thread_position_in_grid]]) {{
        Cell local[4];
        for (uint i = 0; i < 4; i++) {{ local[i].weight = float(i); }}
        {statement}
    }}
    """)
    return crosstl.translate(str(path), target, format_output=False)


def test_plain_operands_skip_receiver_lookup_but_commented_subscripts_still_lower(
    monkeypatch,
):
    preprocessor = MetalPreprocessor()
    resolve = preprocessor._receiver_struct_type_at
    receivers = []

    def track(code, receiver, *args, **kwargs):
        receivers.append(receiver)
        return resolve(code, receiver, *args, **kwargs)

    monkeypatch.setattr(preprocessor, "_receiver_struct_type_at", track)
    generated = preprocessor.preprocess("""
struct Scale {
    float weight;
    float apply(float x) const device { return weight * x; }
};
kernel void run(device Scale* factors [[buffer(0)]], device float* out [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
    float scalar = 2.0f;
    out[i] = factors /* current */ [i].apply(scalar) + factors // next
        [i + 1].apply(scalar) + scalar;
}
""")
    assert "scalar" not in receivers
    assert generated.count("Scale__apply(factors") == 2


@pytest.mark.parametrize(
    ("call", "lowered"),
    [
        ("cells[id].stored(2.0f)", "Cell__stored(cells[id], 2.0)"),
        ("cells->stored(2.0f)", "Cell__stored(cells[0], 2.0)"),
        ("(*cells).stored(2.0f)", "Cell__stored(cells[0], 2.0)"),
        ("(cells + id)->stored(2.0f)", "Cell__stored(*(cells + id), 2.0)"),
        ("grids[id].center.stored(2.0f)", "Cell__stored(grids[id].center, 2.0)"),
        ("grids[id].cells[1].stored(2.0f)", "Cell__stored(grids[id].cells[1], 2.0)"),
        ("table[id].shared(2.0f)", "Cell__shared(table[id], 2.0)"),
        ("local[min(id, 3u)].scaled(2.0f)", "Cell__scaled(local[min(id, 3u)], 2.0)"),
        ("cursor[id].scaled(2.0f)", "Cell__scaled(cursor[id], 2.0)"),
        ("(local[1]).scaled(2.0f)", "Cell__scaled(local[1], 2.0)"),
        ("make(3.0f).scaled(2.0f)", "Cell__scaled(make(3.0), 2.0)"),
        (
            "local[0].doubled().scaled(2.0f)",
            "Cell__scaled(Cell__doubled(local[0]), 2.0)",
        ),
        (
            "cells[cells[id].next()].stored(2.0f)",
            "Cell__stored(cells[Cell__next(cells[id])], 2.0)",
        ),
        ("cells[id].product(2.0f)", "Cell__product__float(cells[id], 2.0)"),
        ("local[id](2.0f)", "Cell__operator_call(local[id], 2.0)"),
        ("cursor[id](2.0f)", "Cell__operator_call(cursor[id], 2.0)"),
    ],
)
def test_method_call_receiver(call, lowered, tmp_path):
    assert f"output[id] = {lowered};" in translate(
        f"thread Cell* cursor = local; output[id] = {call};", tmp_path
    )


def test_mutating_call_on_a_buffer_element(tmp_path):
    assert "Cell__add(cells[id], 2.0);" in translate("cells[id].add(2.0f);", tmp_path)


def test_reference_accessor_on_a_buffer_element(tmp_path):
    assert "cells[id].weight = 2.0;" in translate("cells[id].slot() = 2.0f;", tmp_path)


def test_functor_member_is_called_inside_and_outside_its_struct(tmp_path):
    output = translate(
        "Functor f; f.cell = local[0]; output[id] = f.cell(2.0f) + f.apply(1.0f);",
        tmp_path,
    )
    assert "Cell__operator_call(f.cell, 2.0) + Functor__apply(f, 1.0)" in output
    assert (
        "return Cell__operator_call(self.cell, x) + Cell__operator_call(self.cells[1], x);"
        in output
    )


def test_member_is_read_beside_an_assignment_to_the_same_member(tmp_path):
    output = translate("output[id] = local[0].doubled().weight;", tmp_path)
    assert "result.weight = self.weight * 2;" in output


@pytest.mark.parametrize("target", ["directx", "opengl"])
def test_buffer_element_receiver_reaches_other_targets(target, tmp_path):
    output = translate("output[id] = local[id].scaled(2.0f);", tmp_path, target)
    assert ".scaled(" not in output


def test_mutating_call_on_a_value_is_refused(tmp_path):
    with pytest.raises(MetalStructMethodCallResolutionError, match="const thread"):
        translate("make(3.0f).reset(2.0f);", tmp_path)


def test_call_in_a_function_no_entry_calls_is_not_refused(tmp_path):
    path = tmp_path / "uncalled.metal"
    path.write_text(f"""
    #include <metal_stdlib>
    using namespace metal;
    {CELL}
    static void uncalled(Cell value) {{ value.reset(2.0f); make(3.0f).reset(2.0f); }}
    kernel void run(device float* output [[buffer(0)]]) {{ output[0] = 1.0f; }}
    """)
    output = crosstl.translate(str(path), "metal", format_output=False)
    assert "output[0] = 1.0;" in output


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("(*p).f(1);", "p->f(1);"),
        ("x = ( v ).f<int>(1);", "x = v.f<int>(1);"),
        ("return (*p).f();", "return p->f();"),
        ("pick(v).f();", "pick(v).f();"),
        ("table[0](v).f();", "table[0](v).f();"),
        ("pick<int>(v).f();", "pick<int>(v).f();"),
        ("(*this).f();", "(*this).f();"),
        ("(*p).field = 1;", "(*p).field = 1;"),
    ],
)
def test_parenthesized_receiver(source, expected):
    assert unwrap_parenthesized_receivers(source) == expected
