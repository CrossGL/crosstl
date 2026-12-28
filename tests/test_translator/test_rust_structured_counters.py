"""Rust binds a structured buffer's hidden counter as a separate storage buffer."""

import pytest

import crosstl
from crosstl.translator.refusals import RustRefusal
from tests.kernel_value_helpers import kernel_values, run_code

_COUNTERS = """
RWStructuredBuffer<uint> items : register(u0);
uint reserve(RWStructuredBuffer<uint> values) {
    return values.IncrementCounter();
}
[numthreads(1, 1, 1)]
void main() {
    uint first = reserve(items);
    uint next = items.IncrementCounter();
    items[0] = first;
    items[1] = next;
    items[2] = items.DecrementCounter();
}
"""

_QUEUE = """
ConsumeStructuredBuffer<uint> source : register(u0);
AppendStructuredBuffer<uint> target : register(u1);
void record(AppendStructuredBuffer<uint> values, uint item) {
    values.Append(item + 7u);
}
[numthreads(1, 1, 1)] void main() {
    uint item = source.Consume();
    record(target, item);
}
"""


def _translate(tmp_path, source, suffix=".hlsl"):
    path = tmp_path / ("shader" + suffix)
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="rust", format_output=False)


def test_structured_counter_helper_shares_the_counter(tmp_path):
    code = _translate(tmp_path, _COUNTERS)
    assert "binding = 0)] items: &mut [u32]" in code
    assert "binding = 1)] itemsCounter: &mut [u32]" in code
    assert code.count("spirv_std::arch::atomic_i_add") == 3
    assert "buffer_increment_counter" not in code


def test_increment_returns_old_and_decrement_returns_new_across_wrap(tmp_path):
    maximum = 2**32 - 1
    items, counter = kernel_values(
        tmp_path, _COUNTERS, "rust", [("I", [13] * 3), ("I", [maximum])], 1, ".hlsl"
    )
    assert items == [maximum, 0, 0]
    assert counter == [0]


def test_consume_then_append_touch_separate_counters(tmp_path):
    buffers = [("I", [12, 40, 90]), ("I", [33, 44, 55]), ("I", [2]), ("I", [1])]
    source, target, read, written = kernel_values(
        tmp_path, _QUEUE, "rust", buffers, 1, ".hlsl"
    )
    assert source == [12, 40, 90]
    assert target == [33, 47, 55]
    assert read == [1] and written == [2]


def test_counter_cannot_write_a_read_only_buffer(tmp_path):
    with pytest.raises(RustRefusal, match="not an RWStructuredBuffer"):
        _translate(
            tmp_path,
            """shader main {
                StructuredBuffer<uint> data;
                RWStructuredBuffer<uint> results;
                compute {
                    @ numthreads(1, 1, 1)
                    void main() { results[0] = buffer_increment_counter(data); }
                }
            }""",
            ".cgl",
        )


def test_queue_index_with_side_effects_is_not_evaluated_twice(tmp_path):
    with pytest.raises(RustRefusal, match="index has side effects"):
        _translate(
            tmp_path,
            """shader main {
                AppendStructuredBuffer<uint> queues[2];
                compute {
                    @ numthreads(1, 1, 1)
                    void main() {
                        uint i = 0u;
                        buffer_append(queues[i++], 1u);
                    }
                }
            }""",
            ".cgl",
        )


def test_ordinary_storage_access_skips_counter_analysis(tmp_path, monkeypatch):
    from crosstl.translator.semantics.passes import stages

    def unexpected_walk(*args, **kwargs):
        pytest.fail("ordinary storage does not require queue or counter lowering")

    monkeypatch.setattr(stages, "lower_buffer_objects", unexpected_walk)
    code = _translate(
        tmp_path,
        """RWStructuredBuffer<uint> values;
        [numthreads(1, 1, 1)] void main() { values[0] = 7u; }""",
    )
    assert "values" in code


@pytest.mark.parametrize(
    "body",
    [
        "uint item = pending[0];",
        "buffer_append(pending, 1u);",
        "uint item = buffer_consume(moved);",
        "uint item = buffer_increment_counter(moved);",
    ],
)
def test_replacing_the_queue_does_not_enable_invalid_operations(tmp_path, body):
    with pytest.raises(RustRefusal, match="StructuredBuffer"):
        _translate(
            tmp_path,
            f"""shader main {{
                ConsumeStructuredBuffer<uint> pending;
                AppendStructuredBuffer<uint> moved;
                compute {{
                    @ numthreads(1, 1, 1) void main() {{ {body} }}
                }}
            }}""",
            ".cgl",
        )


def test_packed_vector_append_advances_one_element(tmp_path):
    source = """
    AppendStructuredBuffer<float3> moved : register(u0);
    RWStructuredBuffer<float> values : register(u1);
    [numthreads(1, 1, 1)] void main() {
        moved.Append(float3(values[0], values[1], values[2]));
    }
    """
    buffers = [("f", [-1.0] * 9), ("f", [6.0, 2.5, 0.0]), ("I", [1])]
    moved, values, count = kernel_values(tmp_path, source, "rust", buffers, 1, ".hlsl")
    assert moved == [-1.0] * 3 + values + [-1.0] * 3
    assert count == [2]


def test_sparse_append_matches_dxc_for_the_counter_and_appended_element(tmp_path):
    source = """
    RWStructuredBuffer<float> fin : register(u0);
    RWStructuredBuffer<uint> outp : register(u1);
    AppendStructuredBuffer<float> obj : register(u8);
    [numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
        uint i = id.x;
        obj.Append(fin[i]);
        outp[i] = 0u;
    }
    """
    # u2 is the hidden counter. The declared output alone cannot detect a
    # dropped append, a wrong index, or an extra increment.
    buffers = [
        ("f", [6.5]),
        ("I", [404, 404]),
        ("I", [1]),
        ("f", [4.25, -0.5, 3.0]),
    ]
    expected = [[6.5], [0, 404], [2], [4.25, 6.5, 3.0]]
    assert run_code(tmp_path, "hlsl", source, buffers, 1) == expected
    assert kernel_values(tmp_path, source, "rust", buffers, 1, ".hlsl") == expected
