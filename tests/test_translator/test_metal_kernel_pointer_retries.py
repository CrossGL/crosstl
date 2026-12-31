"""A word-backed retry shares only the work before pointer layout selection."""

import pytest

import crosstl
from crosstl.translator.semantics.memory_pointers import WORD_VIEWS
from crosstl.translator.semantics.passes import names, stages

SOURCE = """
#include <metal_stdlib>
using namespace metal;

float second(thread float* data, int i) { return data[i]; }

kernel void sample(device float* outp [[buffer(0)]]) {
    float values[2] = {3, 5};
    thread float* q = values;
    outp[0] = second(q, 1);
}

kernel void plain(device float* outp [[buffer(0)]]) {
    outp[0] = 7.0f;
}

kernel void put(device void* a [[buffer(0)]], device void* b [[buffer(1)]]) {
    ((device float*)a)[0] = ((device float*)b)[0];
}
"""


@pytest.mark.parametrize("target", ["directx", "opengl"])
@pytest.mark.parametrize("jobs", [1, 2])
@pytest.mark.parametrize("first", [False, True])
def test_lower_the_prefix_once_and_retry_only_the_word_layout(
    tmp_path, monkeypatch, target, jobs, first
):
    path = tmp_path / "views.metal"
    path.write_text(SOURCE)
    entries = ["sample", "plain", "put"]
    if not first:
        entries.reverse()
    expected = {
        name: crosstl.translate(path, target, entry_point=name, format_output=False)
        for name in entries
    }
    calls, forms = [], []
    before, select = names.run, stages.run

    def count(program, report, entry_point):
        calls.append(tuple(entry_point))
        return before(program, report, entry_point)

    def observe(program, report, entry_point):
        forms.append((program, report, bool(program.annotations.get(WORD_VIEWS))))
        return select(program, report, entry_point)

    monkeypatch.setattr(names, "run", count)
    monkeypatch.setattr(stages, "run", observe)
    outputs = crosstl.translate_entries(
        path, target, entries, format_output=False, max_workers=jobs
    )
    assert list(outputs) == entries
    assert outputs == expected
    assert [words for _, _, words in forms] == [False, True]
    assert forms[0][0] is not forms[1][0]
    assert forms[0][1] is not forms[1][1]
    assert calls == [tuple(entries)]


def test_no_saved_program_without_a_possible_private_pointer_retry(
    tmp_path, monkeypatch
):
    from crosstl.translator.semantics.word_view_fallback import WordViewRetry

    path = tmp_path / "views.metal"
    path.write_text(SOURCE)
    remember = WordViewRetry.remember
    calls = []

    def check(retry, program, report, entry_point):
        remember(retry, program, report, entry_point)
        calls.append(tuple(entry_point))
        assert retry.saved is None

    monkeypatch.setattr(WordViewRetry, "remember", check)
    crosstl.translate_entries(path, "glsl", ["sample"], format_output=False)
    assert not calls

    path.write_text(
        SOURCE[: SOURCE.index("float second")]
        + SOURCE[SOURCE.index("kernel void plain") :]
    )
    crosstl.translate_entries(path, "glsl", ["plain", "put"], format_output=False)
    assert calls == [("plain", "put")]


@pytest.mark.parametrize("jobs", [1, 2])
def test_a_refused_word_layout_keeps_the_typed_error(tmp_path, monkeypatch, jobs):
    path = tmp_path / "views.metal"
    path.write_text(SOURCE)
    select = stages.run

    def reject(program, report, entry_point):
        if program.annotations.get(WORD_VIEWS):
            raise ValueError("word layout refused")
        return select(program, report, entry_point)

    monkeypatch.setattr(stages, "run", reject)
    with pytest.raises(ValueError, match="second.data") as single:
        crosstl.translate(path, "glsl", entry_point="sample", format_output=False)
    with pytest.raises(type(single.value)) as batch:
        crosstl.translate_entries(
            path, "glsl", ["plain", "sample"], format_output=False, max_workers=jobs
        )
    assert str(batch.value) == str(single.value)
