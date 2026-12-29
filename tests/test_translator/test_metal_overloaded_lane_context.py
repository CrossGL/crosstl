"""Implicit Metal arguments preserve every overload's explicit arguments."""

import pytest

from crosstl import translate
from tests.test_translator.test_metal_builtin_ownership import _compile

INDEX = "uint lane() { return WaveGetLaneIndex(); }"
PLAIN = "uint lane(uint x) { return x; }"
OFFSET = "uint lane(uint x) { return x + WaveGetLaneIndex(); }"


def _metal(tmp_path, declarations, expression="lane() + lane(7u)"):
    path = tmp_path / "lanes.cgl"
    path.write_text(
        f"""shader Rows {{
        {declarations}
        compute {{
            RWStructuredBuffer<uint> output @buffer(0);
            @numthreads(32,1,1)
            void main(uint3 tid @gl_GlobalInvocationID) {{
                output[tid.x] = {expression};
            }}
        }}
        }}""",
        encoding="utf-8",
    )
    result = translate(str(path), backend="metal", format_output=False)
    _compile(result, "metal", tmp_path)
    return result


@pytest.mark.parametrize("unary", [PLAIN, OFFSET])
@pytest.mark.parametrize("first", [True, False])
def test_each_arity_receives_the_lane_in_either_order(tmp_path, unary, first):
    output = _metal(tmp_path, INDEX + unary if first else unary + INDEX)
    assert output.count("[[thread_index_in_simdgroup]]") == 1
    assert "[[threads_per_simdgroup]]" not in output
    assert "uint lane(uint crossglWaveLaneIndex)" in output
    assert "uint lane(uint x, uint crossglWaveLaneIndex)" in output
    # lane(7u) alone could still compile by selecting the zero-argument overload.
    assert "lane(crossglWaveLaneIndex) + lane(7u, crossglWaveLaneIndex)" in output


def test_transitive_lane_requirements_survive_an_unrelated_overload(tmp_path):
    output = _metal(
        tmp_path,
        "uint query() { return WaveGetLaneIndex(); }"
        "uint lane() { return query(); }" + PLAIN + "uint caller() { return lane(); }",
        "caller() + lane(7u)",
    )
    assert "return query(crossglWaveLaneIndex);" in output
    assert "return lane(crossglWaveLaneIndex);" in output
    assert "caller(crossglWaveLaneIndex) + lane(7u, crossglWaveLaneIndex)" in output


def test_each_overload_reserves_locals_and_parameters(tmp_path):
    output = _metal(
        tmp_path,
        """uint lane(uint crossglWaveLaneIndex) {
            uint crossglWaveLaneCount = WaveGetLaneCount();
            return crossglWaveLaneIndex + crossglWaveLaneCount;
        }""" + INDEX,
    )
    params = "uint crossglWaveLaneIndex_1, uint crossglWaveLaneCount_1"
    assert f"uint lane(uint crossglWaveLaneIndex, {params})" in output
    assert f"uint lane({params})" in output
    assert "uint crossglWaveLaneCount = crossglWaveLaneCount_1;" in output
    assert "return crossglWaveLaneIndex_1;" in output
    args = "crossglWaveLaneIndex, crossglWaveLaneCount"
    assert f"lane({args}) + lane(7u, {args})" in output


def test_other_implicit_arguments_still_precede_the_lane(tmp_path):
    output = _metal(
        tmp_path,
        """cbuffer Params @buffer(1) { uint add; }
        uint lane() { return WaveGetLaneIndex() + add; }
        uint lane(uint x) { return x + add; }""",
    )
    args = "params, crossglWaveLaneIndex"
    assert f"lane({args}) + lane(7u, {args})" in output


def test_ordinary_overloads_need_no_context(tmp_path):
    output = _metal(tmp_path, "uint lane() { return 3u; }" + PLAIN)
    assert "lane() + lane(7u)" in output
    assert "crossglWave" not in output
